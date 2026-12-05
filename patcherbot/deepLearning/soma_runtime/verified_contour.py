"""Frame-local contour propagation, anchored directly to a recent accepted neural segmentation."""
from copy import copy
from time import perf_counter

import cv2
import numpy as np

if __package__:
    from .live_soma_tracker import LiveSomaTracker
else:
    from live_soma_tracker import LiveSomaTracker


def _field(gray,xy):
    x,y=xy
    return np.ascontiguousarray(gray[y:y+256,x:x+256])


def _texture(patch):
    half=cv2.pyrDown(patch)
    mean,sd=cv2.meanStdDev(half)
    lut=np.uint8(np.clip(128+(np.arange(256)-mean.item())*(40/max(1.,sd.item())),0,255))
    return cv2.LUT(half,lut)


def _profiles(patch,coords):
    # Sample both sides of the outline in a mildly smoothed current exposure.
    smooth=cv2.GaussianBlur(patch,(5,5),1.1)
    return cv2.remap(smooth,coords[:,:,0],coords[:,:,1],cv2.INTER_LINEAR).astype(np.float32)


def _anchor(gray,result,frame,stamp):
    return _anchor_patch(gray,result,frame,stamp,full_image=True)


def _anchor_patch(patch,result,frame,stamp,*,full_image=False):
    mask=result['mask'];origin=np.array(result['origin_xy'],int)
    if mask is None or mask.shape!=(256,256) or np.any(np.r_[mask[0],mask[-1],mask[:,0],mask[:,-1]]):return None
    contours,_=cv2.findContours(mask,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_NONE)
    if not contours:return None
    contour=max(contours,key=cv2.contourArea)[:,0].astype(np.float32)
    if len(contour)<70:return None
    if full_image:
        patch=_field(patch,origin)
    texture=_texture(patch)
    region=cv2.resize(mask,(128,128),interpolation=cv2.INTER_NEAREST)
    region=cv2.dilate(region,cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(5,5)))
    features=cv2.goodFeaturesToTrack(texture,48,.02,3,mask=region,blockSize=5)
    if features is None or len(features)<15:return None
    idx=np.linspace(0,len(contour),64,endpoint=False,dtype=int)
    tangent=contour[(idx+4)%len(contour)]-contour[(idx-4)%len(contour)]
    normal=np.c_[-tangent[:,1],tangent[:,0]]/np.maximum(1,np.linalg.norm(tangent,axis=1,keepdims=True))
    coords=np.float32(contour[idx,None,:]+normal[:,None,:]*np.arange(-6,7,2,dtype=np.float32)[None,:,None])
    values=_profiles(patch,coords);values-=values.mean(axis=1,keepdims=True)
    strength=np.linalg.norm(values,axis=1)
    valid=(strength>=max(2.,np.quantile(strength,.25))) & (coords.min(axis=(1,2))>=1) & (coords.max(axis=(1,2))<=254)
    if valid.sum()<28:return None
    return dict(texture=texture,mask=mask.copy(),origin=origin,features=features,coords=coords[valid],
                profiles=values[valid],strength=strength[valid],point=np.asarray(result['xy'])-origin,frame=frame,stamp=stamp)


def _transport(anchor,gray,box):
    l,t,r,b=box;h,w=gray.shape
    origin=np.array([np.clip(round((l+r-256)/2),0,w-256),np.clip(round((t+b-256)/2),0,h-256)],int)
    patch=_field(gray,origin);texture=_texture(patch);old=anchor['features']
    lk=dict(winSize=(15,15),maxLevel=2,criteria=(cv2.TERM_CRITERIA_EPS|cv2.TERM_CRITERIA_COUNT,15,.02))
    new,s1,_=cv2.calcOpticalFlowPyrLK(anchor['texture'],texture,old,None,**lk)
    if new is None:return None,'unregistered',{}
    back,s2,_=cv2.calcOpticalFlowPyrLK(texture,anchor['texture'],new,None,**lk)
    if back is None:return None,'unregistered',{}
    ok=(s1[:,0]>0)&(s2[:,0]>0)&(np.linalg.norm((old-back)[:,0],axis=1)<.55)
    a=2*old[ok,0];b=2*new[ok,0]
    if len(a)<max(12,.70*len(old)):return None,'flow closure',{}
    matrix,inliers=cv2.estimateAffinePartial2D(a,b,method=cv2.RANSAC,ransacReprojThreshold=1.65,maxIters=65,confidence=.98,refineIters=3)
    if matrix is None:return None,'flow fit',{}
    good=inliers[:,0]!=0;scale=float(np.hypot(matrix[0,0],matrix[1,0]))
    if good.sum()<max(12,.80*len(old)) or not .965<=scale<=1.035 or abs(matrix[1,0])>.075:
        return None,'flow consensus',{}
    src=a[good];center=src.mean(axis=0)
    if np.ptp(src,axis=0).min()<28 or len(set((src[:,0]>center[0]).astype(int)+2*(src[:,1]>center[1]).astype(int)))<4:
        return None,'flow coverage',{}
    coords=np.float32(anchor['coords']@matrix[:,:2].T+matrix[:,2])
    if coords.min()<1 or coords.max()>254:return None,'boundary outside field',{}
    current=_profiles(patch,coords);current-=current.mean(axis=1,keepdims=True)
    strength=np.linalg.norm(current,axis=1);reference=anchor['strength']
    corr=(current*anchor['profiles']).sum(axis=1)/np.maximum(strength*reference,1e-6)
    supported=(corr>=.72)&(strength>.45*reference)&(strength<2.25*reference)
    # The contour is ordered. Insist on distributed edge support around the entire soma.
    sectors=[np.mean(chunk) for chunk in np.array_split(supported,4)]
    evidence=dict(edge_support=float(supported.mean()),weakest_sector=float(min(sectors)),inliers=int(good.sum()),
                  fb_error_px=float(np.max(2*np.linalg.norm((old-back)[ok,0],axis=1))))
    if supported.mean()<.78 or min(sectors)<.55:return None,'current edge mismatch',evidence
    mask=cv2.warpAffine(anchor['mask'],matrix,(256,256),flags=cv2.INTER_NEAREST,borderMode=cv2.BORDER_CONSTANT)
    p=np.rint(matrix[:,:2]@anchor['point']+matrix[:,2]).astype(int)
    x,y=p
    if min(x,y)<3 or max(x,y)>252 or not mask[y-3:y+4,x-3:x+4].all():return None,'interior unsupported',evidence
    if np.any(np.r_[mask[0],mask[-1],mask[:,0],mask[:,-1]]):return None,'contour cropped',evidence
    # The neural callback supplies the deepest pixel as its fallback. The outer tracker
    # separately preserves an existing projected point when its current depth is sufficient.
    bx,by,bw,bh=cv2.boundingRect(mask)
    distance=cv2.distanceTransform(np.pad(mask[by:by+bh,bx:bx+bw],1),cv2.DIST_L2,cv2.DIST_MASK_PRECISE)
    iy,ix=np.unravel_index(distance.argmax(),distance.shape)
    deepest=(int(origin[0]+bx+ix-1),int(origin[1]+by+iy-1))
    return (mask,tuple(map(int,origin)),deepest),'current edges and flow',evidence


class VerifiedContourTracker:
    """The original appearance, identity, shape and target checks still run on every actual frame."""
    uses_capture_timestamps = True

    def __init__(self,neural,detector=None,max_updates=3,max_age_s=.155):
        self.infer=neural
        self.track=LiveSomaTracker(self._infer,detector)
        self.max_updates=max_updates;self.max_age=max_age_s
        self._reference=None;self.step=0

    @property
    def anchor(self):
        return self.track.anchor

    def snapshot_for_roi(self):
        """Keep association templates while requiring a new neural contour in measured ROI coordinates."""
        source = copy(self.track)
        source.infer_roi = self.infer
        return source

    def reset(self):
        self.track.reset();self._reference=None;self.step=0

    def _infer(self,gray,box):
        if self._reference is not None:
            self.info['age_ms']=1000*(self.stamp-self._reference['stamp'])
            self.info['anchor_frame']=self._reference['frame']
            age=self.step-self._reference['step']
            if 0<age<=self.max_updates and 0<self.info['age_ms']<=1000*self.max_age:
                start=perf_counter();candidate,reason,evidence=_transport(self._reference,gray,box)
                self.info.update(reason=reason,prop_ms=(perf_counter()-start)*1000,**evidence)
                if candidate is not None:
                    self.info['kind']='propagated'
                    return candidate
            else:self.info['reason']='scheduled neural refresh'
        start=perf_counter();result=self.infer(gray,box)
        self.info.update(kind='neural',neural_ms=(perf_counter()-start)*1000)
        return result

    def _set_neural_reference(self,gray,result,frame_id):
        self._reference=_anchor(gray,result,frame_id,self.stamp)
        if self._reference is not None:self._reference['step']=self.step

    def _run(self,start,gray,seed,frame_id,stamp,kwargs):
        self.step+=1;self.stamp=perf_counter() if stamp is None else stamp
        if start:self._reference=None
        self.info=dict(kind='hold before mask',reason='needs neural anchor',prop_ms=0.,neural_ms=0.,age_ms=None,anchor_frame=None)
        result=(self.track.start(gray,seed,frame_id=frame_id) if start else self.track.update(gray,frame_id=frame_id,**kwargs))
        if result['xy'] is None:self._reference=None
        elif self.info['kind']=='neural':
            self._set_neural_reference(gray,result,frame_id)
        result['contour_evidence']=dict(self.info)
        return result

    def start(self,gray,seed_xyxy,*,frame_id=None,stamp=None):
        return self._run(True,gray,seed_xyxy,frame_id,stamp,{})

    def update(self,gray,*,frame_id=None,stamp=None,**kwargs):
        return self._run(False,gray,None,frame_id,stamp,kwargs)

    def close(self):self.track.close()
