"""Experimental current-edge tracking with one asynchronous, same-exposure neural anchor refresh."""
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from threading import Lock
from time import perf_counter

import numpy as np

if __package__:
    from .verified_contour import VerifiedContourTracker, _anchor, _anchor_patch
else:
    from verified_contour import VerifiedContourTracker, _anchor, _anchor_patch


class PipelinedContourTracker(VerifiedContourTracker):
    """Each published XY still comes from the current frame's normal identity, contour and shape gates."""

    def __init__(self, neural, detector=None, *, max_updates=3, max_age_s=.155, clock=perf_counter, async_foreground_anchor=False):
        self._neural = neural
        self._runner_lock = Lock()
        self._clock = clock
        self._worker = ThreadPoolExecutor(max_workers=1, thread_name_prefix="SomaNeuralRefresh")
        self._job = None
        self.async_foreground_anchor = async_foreground_anchor
        self._foreground = None
        self._foreground_future = None
        self._epoch = 0
        self._closed = False
        self.counts = Counter()
        self.decisions = {}
        super().__init__(self._serialized_neural, detector, max_updates=max_updates, max_age_s=max_age_s)

    def _serialized_neural(self, gray, box):
        # The same TensorRT/CUDA executor and its scratch may be shared by foreground and refresh.
        with self._runner_lock:
            mask, origin, point = self._neural(gray, box)
            return np.array(mask, copy=True), tuple(origin), None if point is None else tuple(point)

    def _refresh(self, gray, box, accepted_mask, accepted_origin, accepted_point, frame_id, stamp, step):
        mask, origin, neural_point = self._serialized_neural(gray, box)
        if neural_point is None or tuple(origin) != accepted_origin or mask.shape != accepted_mask.shape:
            return None, "geometry", None
        foreground = mask != 0
        reference = accepted_mask != 0
        union = np.count_nonzero(foreground | reference)
        iou = np.count_nonzero(foreground & reference)/union if union else 0.
        if iou < .8:
            return None, "overlap", iou
        # Use the target accepted on this exact exposure. A 7x7 neighborhood must survive
        # in the fresh contour (the same interior convention as the current-edge transport).
        x, y = np.rint(np.subtract(accepted_point, origin)).astype(int)
        if (x < 3 or y < 3 or x+3 >= mask.shape[1] or y+3 >= mask.shape[0]
                or not foreground[y-3:y+4,x-3:x+4].all()):
            return None, "interior", iou
        candidate = _anchor(gray, dict(mask=np.uint8(foreground), origin_xy=origin, xy=accepted_point),
                            frame_id, stamp)
        if candidate is None:
            return None, "neural edge support", iou
        candidate["step"] = step
        return candidate, "validated", iou

    def _invalidate(self):
        self._epoch += 1
        self._reference = None
        if self._foreground is not None:
            self._foreground['future'].cancel()
            self._foreground = None
        if self._job is not None and self._job["future"].cancel():
            self._job = None
            self.counts["cancelled_before_start"] += 1
        # Running inference is non-preemptible. Its epoch can never be promoted.

    def _set_neural_reference(self,gray,result,frame_id):
        if not self.async_foreground_anchor:
            return super()._set_neural_reference(gray,result,frame_id)
        self._invalidate()
        if frame_id is None or not 0 <= self._clock()-self.stamp <= self.max_age:
            return
        if ((self._foreground_future is not None and not self._foreground_future.done()) or
                (self._job is not None and not self._job['future'].done())):
            self.counts['foreground_anchor_busy'] += 1
            return
        x,y = map(int,result['origin_xy'])
        patch = gray[y:y+256,x:x+256].copy(order='C')
        owned = dict(mask=result['mask'].copy(),origin_xy=(x,y),xy=tuple(result['xy']))
        future = self._worker.submit(_anchor_patch,patch,owned,frame_id,self.stamp)
        self._foreground_future = future
        self._foreground = dict(future=future,epoch=self._epoch,frame=frame_id,stamp=self.stamp,step=self.step)
        self.counts['foreground_anchor_queued'] += 1

    def _take_foreground(self,frame,stamp):
        job = self._foreground
        if job is None:
            return
        self._foreground = None
        future = job['future']
        if (job['epoch']!=self._epoch or job['step']!=self.step or frame is None or frame<=job['frame']
                or not 0 < stamp-job['stamp'] <= self.max_age or not 0 <= self._clock()-job['stamp'] <= self.max_age
                or not future.done()):
            future.cancel()
            self.counts['foreground_anchor_unavailable'] += 1
            return
        try:
            anchor = future.result()
        except Exception as error:
            self.decisions['foreground_anchor_error'] = type(error).__name__
            return
        if anchor is not None:
            anchor['step'] = job['step']
            self._reference = anchor
            self.counts['foreground_anchor_promoted'] += 1
            self.decisions['foreground_anchor_frame'] = job['frame']

    def invalidate_motion(self):
        """Call on movement or field-coordinate changes. This only invalidates state and never joins."""
        self._invalidate()

    def reset(self):
        self._invalidate()
        super().reset()

    def _take_completed(self, now_frame, stamp):
        job = self._job
        if job is None or not job["future"].done():
            return
        self._job = None
        try:
            candidate, reason, iou = job["future"].result()
        except Exception as exc:
            self.counts["refresh_error"] += 1
            self.decisions["refresh_error"] = type(exc).__name__ + ": " + str(exc)
            return
        current = self._reference
        source = job["frame"]
        if job["epoch"] != self._epoch or current is None:
            reason = "generation"
        elif not (0 < stamp-job["stamp"] <= self.max_age and 0 <= self._clock()-job["stamp"] <= self.max_age):
            reason = "age"
        elif (now_frame is None or source >= now_frame or (current["frame"] is not None and source <= current["frame"])
              or job["stamp"] <= current["stamp"] or job["step"] <= current["step"]):
            reason = "superseded"
        elif candidate is not None:
            self._reference = candidate
            reason = "promoted"
        self.counts["refresh_"+reason] += 1
        self.decisions.update(refresh_result=reason, refresh_source_frame=source, refresh_iou=iou)

    def _queue(self, gray, result, frame_id, stamp):
        if self._job is not None:
            self.counts["refresh_busy"] += 1
            return
        if frame_id is None or not 0 <= self._clock()-stamp <= self.max_age:
            return
        box, origin, point = (tuple(result[k]) for k in ("box_xyxy","origin_xy","xy"))
        future = self._worker.submit(self._refresh, np.array(gray,copy=True,order="C"), box,
                                     np.array(result["mask"],copy=True), origin, point, frame_id, stamp, self.step)
        self._job = dict(future=future,epoch=self._epoch,frame=frame_id,stamp=stamp,step=self.step)
        self.counts["refresh_queued"] += 1
        self.decisions["queued_source_frame"] = frame_id

    def _run(self, start, gray, seed, frame_id, stamp, kwargs):
        if self._closed:
            raise RuntimeError("Pipelined contour tracker is closed")
        stamp = self._clock() if stamp is None else stamp
        self.decisions = {}
        # SomaTrackingSession supplies a new expected position on its first post-movement frame.
        if start or kwargs.get("expected_xy") is not None:
            self._invalidate()
        self._take_completed(frame_id, stamp)
        self._take_foreground(frame_id,stamp)
        result = super()._run(start, gray, seed, frame_id, stamp, kwargs)
        kind = result["contour_evidence"]["kind"]
        if kind == "neural":
            self.counts["synchronous_neural_calls"] += 1
        if result["xy"] is None:
            self.counts["current_hold"] += 1
            self._invalidate()
        elif kind == "propagated":
            self.counts["current_edge_contours"] += 1
            self._queue(gray, result, frame_id, stamp)
        elif kind == "neural":
            self.counts["current_neural_contours"] += 1
        result["contour_evidence"].update(self.decisions)
        return result

    def close(self):
        if self._closed:
            return
        self._closed = True
        self._invalidate()
        try:
            self._worker.shutdown(wait=True,cancel_futures=True)
        finally:
            self._job = None
            self._foreground_future = None
            super().close()
