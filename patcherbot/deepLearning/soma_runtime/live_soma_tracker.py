"""Causal, single-seed soma tracking. All public coordinates are native camera XY."""
from time import perf_counter
from concurrent.futures import ThreadPoolExecutor
from collections import deque

import cv2
import numpy as np


class LiveSomaTracker:
    """infer(gray, box) returns (ROI mask, ROI origin_xy, native interior_xy or None).

    Optional detector(gray) returns PIDNet rows (x, y, confidence, native XYXY).
    A held result always has xy=None. No hardware APIs are used.
    """

    def __init__(self, infer, detector=None, *, detector_mode="async", on_detector_result=None):
        if detector_mode not in ("async","sync"):
            raise ValueError("Expected async or sync detector mode")
        self.infer = infer
        self.detector = detector
        self.detector_mode = detector_mode
        self.on_detector_result=on_detector_result
        self.worker = ThreadPoolExecutor(max_workers=1,thread_name_prefix="soma-recovery") if detector and detector_mode=="async" else None
        self.job = None
        self.generation = 0
        self.detector_measurements = deque(maxlen=256)
        self.reset()

    def reset(self):
        self.generation += 1
        self.anchor = self.xy = self.initial_shape = self.last_shape = None
        self.bank = []
        self.context_bank=[]
        self.last_template = None
        self.last_frame = None
        self.steps = self.holds = 0
        self.last_detection_step = -100
        self.shape = None
        self.pending_xy = None
        self.weak_probe=None
        self.accepted_streak=0

    def close(self):
        """Wait for a pending optional detector job and release its single worker."""
        if self.worker:
            self.worker.shutdown(wait=True,cancel_futures=True)
            self.worker=None
        if self.job and not self.job[0].cancelled():
            self._record_detection(self.job[0].result(),self.job[-1])
        self.job=None

    def _detect(self,gray):
        start=perf_counter()
        try:
            rows=self.detector(gray)
            error=None
        except (RuntimeError,ValueError,OSError) as exc:
            rows=[]
            error=str(exc)
        return rows,(perf_counter()-start)*1000,error

    def _record_detection(self,result,frame_id):
        rows,elapsed,error=result
        self.detector_measurements.append(elapsed)
        if self.on_detector_result:
            self.on_detector_result(frame_id,rows,elapsed,error)
        return rows,elapsed

    def _context(self,gray,xy):
        return [self._patch(gray,xy+d,65) for d in self.context_offsets]

    def _context_support(self,gray,xy,index):
        """At least three separate tissue patches must register near the soma hypothesis."""
        offsets=[]
        for d,t in zip(self.context_offsets,self.context_bank[index]):
            pos=xy+d
            search=self._patch(gray,pos,65+2*20)
            registered=self._match(search,t,pos,20)
            if registered["score"]>=.61 and registered["margin"]>=.06:
                offsets.append(registered["xy"]-pos)
        if len(offsets)<3:
            return False,len(offsets)
        shifts=np.array(offsets)
        coherent=(np.linalg.norm(shifts-np.median(shifts,axis=0),axis=1)<=6) & (np.linalg.norm(shifts,axis=1)<=14)
        return bool(coherent.sum()>=3),int(coherent.sum())

    def _remember(self,gray,xy,view):
        """Keep the seed and distinct accepted appearances; merge redundant views."""
        # Updating a near duplicate preserves the most recent verified optical
        # appearance instead of repeatedly retaining the first frame at a depth.
        for i in range(1,len(self.bank)):
            if cv2.matchTemplate(self.bank[i],view,cv2.TM_CCOEFF_NORMED)[0,0]>=.9:
                self.bank[i]=view
                self.context_bank[i]=self._context(gray,xy)
                return
        if len(self.bank)>=9:
            # Drop the least distinctive non-seed template. This retains views from
            # different focal planes when a sequence dwells on one plane.
            similarity=np.eye(len(self.bank),dtype=float)*-2
            for i,first in enumerate(self.bank):
                for j,second in enumerate(self.bank[:i]):
                    similarity[i,j]=similarity[j,i]=cv2.matchTemplate(first,second,cv2.TM_CCOEFF_NORMED)[0,0]
            evicted=1+int(np.argmax(similarity.max(axis=1)[1:]))
            self.bank.pop(evicted)
            self.context_bank.pop(evicted)
        self.bank.append(view)
        self.context_bank.append(self._context(gray,xy))

    @staticmethod
    def _image(gray):
        gray = np.asarray(gray)
        if gray.ndim != 2 or gray.dtype != np.uint8 or min(gray.shape) < 200:
            raise ValueError("Expected a native uint8 gray camera frame of at least 200x200")
        return gray

    @staticmethod
    def _box(gray, xy):
        origin = np.clip(np.rint(xy)-100, 0, np.asarray(gray.shape[::-1])-200)
        return tuple(map(int,np.r_[origin,origin+200]))

    @staticmethod
    def _patch(gray, xy, side):
        patch = cv2.getRectSubPix(gray,(side,side),(float(xy[0]),float(xy[1])))
        smooth = cv2.GaussianBlur(patch,(0,0),1.6)
        return np.ascontiguousarray(smooth[::2,::2])

    @staticmethod
    def _match(search, template, origin, radius, refine=False):
        corr = cv2.matchTemplate(search,template,cv2.TM_CCOEFF_NORMED)
        _,best,_,(x,y) = cv2.minMaxLoc(corr)
        # Refine a peak of the half-resolution grid. Integer maxima alone can
        # accumulate a full pixel of error per frame under slow diagonal motion.
        def offset(a,b,c):
            curvature=2*b-a-c
            return float(np.clip(.5*(c-a)/curvature,-.5,.5)) if curvature>1e-6 else 0.
        dx=offset(float(corr[y,x-1]),best,float(corr[y,x+1])) if refine and 0<x<corr.shape[1]-1 else 0.
        dy=offset(float(corr[y-1,x]),best,float(corr[y+1,x])) if refine and 0<y<corr.shape[0]-1 else 0.
        exclusion = max(5,template.shape[0]//5)
        corr[max(0,y-exclusion):y+exclusion+1,max(0,x-exclusion):x+exclusion+1] = -1
        xy=origin+np.array([2*x-radius,2*y-radius],float)
        return dict(score=float(best), margin=float(best-corr.max()),xy=xy,fine_xy=xy+[2*dx,2*dy])

    @staticmethod
    def _relative_mask(mask, origin, anchor):
        x,y = np.rint(np.asarray(anchor)-origin).astype(int)
        patch = cv2.getRectSubPix(np.uint8(mask!=0),(200,200),(float(x),float(y)))
        return cv2.resize(patch,(50,50),interpolation=cv2.INTER_NEAREST)!=0

    @staticmethod
    def _iou(a,b):
        return float((a & b).sum()/max(1,(a | b).sum()))

    def _result(self,status,reason,box=None,mask=None,origin=None,xy=None,**evidence):
        return dict(status=status,reason=reason,xy=xy,box_xyxy=box,mask=mask,
                    origin_xy=None if origin is None else tuple(map(int,origin)),**evidence)

    def start(self,gray,seed_xyxy,*,frame_id=None):
        gray = self._image(gray)
        seed = np.asarray(seed_xyxy,dtype=float)
        if seed.shape!=(4,) or not np.isfinite(seed).all() or np.any(seed[2:]<=seed[:2]):
            raise ValueError("Expected finite, positive native seed XYXY bounds")
        if np.any(seed[:2]<0) or np.any(seed[2:]>gray.shape[::-1]):
            raise ValueError("Seed must lie in the camera frame")
        self.reset()
        xy = np.rint((seed[:2]+seed[2:])/2)
        box = self._box(gray,xy)
        mask,origin,point = self.infer(gray,box)
        if point is None:
            return self._result("hold","empty seed mask",box)
        self.shape = gray.shape
        self.side = 2*int(np.clip(np.max(seed[2:]-seed[:2])*.62,48,82))+1
        self.anchor,self.xy = xy,np.asarray(point,float)
        self.last_template = self._patch(gray,xy,self.side)
        if np.std(self.last_template)<1:
            self.reset()
            return self._result("hold","featureless seed",box)
        self.bank = [self.last_template]
        width=int(np.clip(self.side*.58,64,88))
        self.context_offsets=np.array([[-width,-width//2],[width,-width//2],[-width,width//2],[width,width//2]])
        self.context_bank=[self._context(gray,xy)]
        self.initial_shape = self.last_shape = self._relative_mask(mask,origin,xy)
        self.seed_area = int(np.count_nonzero(mask))
        if frame_id is not None:
            self.last_frame = frame_id
        return self._result("target","seed",box,mask,origin,tuple(map(int,point)),
                            archive_ncc=1., recent_ncc=1., margin=1., detector_called=False,
                            detector_used=False,detector_ms=0.,shape_iou=1.,bank_size=1)

    def update(self,gray,*,frame_id=None,detections=None,expected_xy=None):
        if self.anchor is None:
            return self._result("hold","awaiting seed")
        if frame_id is not None and self.last_frame is not None and frame_id<=self.last_frame:
            return self._result("hold","stale frame")
        gray=self._image(gray)
        if gray.shape!=self.shape:
            self.reset()
            return self._result("hold","camera geometry changed")
        if frame_id is not None:
            self.last_frame = frame_id
        self.steps += 1
        prior = self.anchor if expected_xy is None else np.asarray(expected_xy,float)
        if prior.shape!=(2,) or not np.isfinite(prior).all():
            raise ValueError("Expected a finite stage-projected native XY")
        if np.any(prior<0) or np.any(prior>=gray.shape[::-1]):
            self.holds+=1
            return self._result("hold","stage projection outside frame")
        prior = np.rint(prior)
        radius = 64 if self.holds else 40
        search=self._patch(gray,prior,self.side+2*radius)
        bank_matches=[self._match(search,t,prior,radius) for t in self.bank]
        bank_index=max(range(len(bank_matches)),key=lambda i:bank_matches[i]["score"])
        historical=bank_matches[bank_index]
        current=self._match(search,self.last_template,prior,radius,refine=True)
        agreement=np.linalg.norm(current["xy"]-historical["xy"])
        recent_ok=not self.holds and current["score"]>=.77 and current["margin"]>=.08
        historical_ok=historical["score"]>=.66 and historical["margin"]>=.09
        historical_weak=historical["score"]>=.46 and historical["margin"]>=.08
        stable_current=(current["score"]>=.89 and current["margin"]>=.14 and
                        historical["score"]>=.38 and historical["margin"]>=.08 and agreement<=14)
        confirmed_return=bool(self.holds and stable_current and self.pending_xy is not None and
                              np.linalg.norm(current["xy"]-self.pending_xy)<=8)
        matched=current if agreement<=14 and (recent_ok and historical_weak or stable_current) else historical
        accepted=historical_ok or (recent_ok and historical_weak and agreement<=14) or (
                    stable_current and (not self.holds or confirmed_return))
        context_ok=False
        context_votes=0
        if not accepted and historical["score"]>=.44 and historical["margin"]>=.10:
            context_ok,context_votes=self._context_support(gray,historical["xy"],bank_index)
            accepted=context_ok
        repeated_probe=False
        if not accepted and historical["score"]>=.50 and historical["margin"]>=.14 and context_votes>=1:
            prospect=historical["xy"]
            if self.weak_probe is not None:
                old_xy,view,count=self.weak_probe
                probe_match=self._match(search,view,prior,radius)
                if (np.linalg.norm(prospect-old_xy)<=12 and np.linalg.norm(probe_match["xy"]-prospect)<=8
                        and probe_match["score"]>=.87 and probe_match["margin"]>=.12):
                    count+=1
                else:
                    count=1
            else:
                count=1
            self.weak_probe=(prospect,self._patch(gray,prospect,self.side),count)
            repeated_probe=count>=3
            accepted=repeated_probe
        else:
            self.weak_probe=None
        possible_recovery=not accepted and historical_weak
        xy=matched["xy"].copy()
        called=False
        detector_ms=0.
        late_used=False
        if self.job and self.job[0].done():
            future,generation,step,source_xy,source_patch,submitted,source_id=self.job
            self.job=None
            dets,elapsed=self._record_detection(future.result(),source_id)
            if generation==self.generation and self.steps-step<=12 and perf_counter()-submitted<=.5:
                hits=[d for d in dets if np.linalg.norm((np.array(d[3][:2])+d[3][2:])/2-source_xy)<=.27*self.side]
                if len(hits)==1:
                    rep=self._match(search,source_patch,prior,radius)
                    if (rep["score"]>=.78 and rep["margin"]>=.12 and historical["score"]>=.4 and
                            np.linalg.norm(rep["xy"]-historical["xy"])<=14):
                        xy=rep["xy"].copy(); accepted=True; late_used=True
        wants_detection=(possible_recovery or (accepted and self.steps-self.last_detection_step>=24))
        if detections is None and self.detector and wants_detection and self.steps-self.last_detection_step>=8:
            if self.worker and self.job is None:
                # Camera backends can reuse a mutable buffer. Keep exactly one independent frame.
                self.job=(self.worker.submit(self._detect,gray.copy()),self.generation,self.steps,xy.copy(),
                          self._patch(gray,xy,self.side),perf_counter(),frame_id)
                self.last_detection_step=self.steps
                called=True
            elif self.detector_mode=="sync":
                detections,detector_ms=self._record_detection(self._detect(gray),frame_id)
                called=True
        nearby=[]
        if detections is not None and (historical_weak or accepted):
            self.last_detection_step=self.steps
            for detection in detections:
                if len(detection)<4:
                    raise ValueError("Detector must supply native XYXY boxes")
                b=np.asarray(detection[3],float)
                if b.shape==(4,) and np.isfinite(b).all():
                    c=(b[:2]+b[2:])/2
                    if np.linalg.norm(c-xy)<=.27*self.side:
                        nearby.append((c,float(detection[2])))
        reason="registered late PIDNet" if late_used else ("tissue corroborated" if context_ok or repeated_probe else
                    ("tracking" if accepted else "appearance unsupported"))
        if len(nearby)>1 and not (recent_ok and historical_ok and agreement<=8):
            accepted=False
            reason="competing PIDNet cells"
        elif len(nearby)==1:
            accepted=accepted or possible_recovery
            reason="PIDNet corroborated" if accepted else reason
            # Bound any box correction. An agreeing detector may still put its center
            # off-axis on an elongated cell while native tissue registration remains stable.
            xy+=np.clip(.15*(nearby[0][0]-xy),-3,3)
        box=self._box(gray,xy)
        evidence=dict(archive_ncc=historical["score"],recent_ncc=current["score"],margin=matched["margin"],
                      detector_called=called,detector_ms=detector_ms,detector_used=bool(late_used or accepted and len(nearby)==1),
                      late_detector_used=late_used,
                      context_votes=context_votes,
                      detector_confidence=nearby[0][1] if len(nearby)==1 else None,
                      bank_size=len(self.bank),shape_iou=None)
        if not accepted:
            self.holds+=1
            self.accepted_streak=0
            self.pending_xy=current["xy"].copy() if stable_current else None
            return self._result("hold",reason,box,**evidence)
        mask,origin,point=self.infer(gray,box)
        relative=self._relative_mask(mask,origin,xy)
        shape_iou=max(self._iou(relative,self.initial_shape),self._iou(relative,self.last_shape))
        area_ratio=float(np.count_nonzero(mask)/self.seed_area)
        evidence["shape_iou"]=shape_iou
        if point is None or not .28<=area_ratio<=2.8 or shape_iou<(.50 if repeated_probe else .46 if context_ok else .29):
            self.holds+=1
            self.accepted_streak=0
            self.pending_xy=None
            return self._result("hold","soma mask inconsistent",box,**evidence)
        offset=np.asarray(origin,int)
        precision=(current["fine_xy"]-current["xy"] if current["score"]>=.77 and
                   np.linalg.norm(current["xy"]-xy)<=6 else np.zeros(2))
        proposed=np.rint(self.xy+xy-self.anchor+precision).astype(int)-offset
        distances=cv2.distanceTransform(np.pad(np.uint8(mask!=0),1),cv2.DIST_L2,3)[1:-1,1:-1]
        x,y=map(int,proposed)
        if 0<=y<mask.shape[0] and 0<=x<mask.shape[1] and distances[y,x]>=max(2,.60*distances.max()):
            point=tuple(map(int,proposed+offset))
        reacquired=bool(self.holds)
        self.holds=0
        self.accepted_streak+=1
        self.pending_xy=None
        self.anchor=xy
        self.xy=np.asarray(point,float)
        self.last_shape=relative
        self.last_template=self._patch(gray,xy,self.side)
        externally_confirmed=(len(nearby)==1 or late_used)
        stable_sequence=(self.accepted_streak>=6 and current["score"]>=.88 and shape_iou>=.65 and
                         agreement<=12 and historical["score"]>=.46 and self.steps%12==0)
        if (shape_iou>=.48 and ((self.steps%5==0 and historical_ok and historical["score"]<.89)
                or externally_confirmed or confirmed_return or context_ok or repeated_probe or stable_sequence)):
            self._remember(gray,xy,self.last_template)
        return self._result("target","reacquired" if reacquired else reason,box,mask,origin,
                            tuple(map(int,point)),reacquired=reacquired,**evidence)
