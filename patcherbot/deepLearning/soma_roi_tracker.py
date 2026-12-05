"""Associate a measured, stationary sensor rectangle with the identity accepted on the wide image."""
from copy import copy

import numpy as np


class ShiftRoiTracker:
    """A local tracker forks the established image templates; wide state survives every outcome."""

    def __init__(self, wide, lease):
        if wide.detector is not None or wide.anchor is None or wide.holds or wide.job is not None:
            raise ValueError("Private Shift requires an image-supported wide lock")
        self.lease = lease
        self.origin = np.array(lease.geometry.rect[:2], dtype=int)
        local = copy(wide)
        # The tracker replaces individual template arrays on learning, so private list mutations
        # must never alter the wider hunt's preserved bank. All existing pixel templates are kept.
        local.bank = list(wide.bank)
        local.context_bank = [list(row) for row in wide.context_bank]
        local.anchor = np.asarray(wide.anchor, float) - self.origin
        local.xy = np.asarray(wide.xy, float) - self.origin
        local.pending_xy = None
        local.weak_probe = None
        local.worker = local.job = None
        local.detector = None
        local.infer = getattr(wide, "infer_roi", wide.infer)
        l,t,r,b = lease.geometry.rect
        local.shape = (b-t, r-l)
        self.local = local

    def update(self, gray, frame_id, optical):
        lease = self.lease
        rect = lease.geometry
        if not lease.eligible() or gray.shape != self.local.shape or gray.dtype != np.uint8:
            lease.cancel()
            return dict(status="hold", reason="unavailable private sensor geometry", xy=None)
        if not rect.contains_support(self.local.anchor + self.origin):
            lease.cancel()
            return dict(status="hold", reason="private track near measured field edge", xy=None)
        visual = self.local.update(gray, frame_id=frame_id)
        result = optical(gray, visual)
        if result["status"] != "target" or result.get("optical_eligible_xy") is None:
            lease.cancel()
            return dict(status="hold", reason=result.get("contrast_reason") or result["reason"], xy=None)
        if not rect.contains_support(self.local.anchor + self.origin):
            lease.cancel()
            return dict(status="hold", reason="cell approaching private field edge", xy=None)
        # Mask pixels stay in their actual ROI array. Only their origin and point/box change coordinates.
        ox, oy = result["origin_xy"]
        mask = result["mask"]
        px, py = result["xy"]
        if (mask.ndim != 2 or min(ox, oy) < 0 or ox+mask.shape[1] > gray.shape[1]
                or oy+mask.shape[0] > gray.shape[0] or not 0 <= px-ox < mask.shape[1]
                or not 0 <= py-oy < mask.shape[0] or not mask[int(py-oy),int(px-ox)]):
            lease.cancel()
            return dict(status="hold", reason="unmeasured private contour geometry", xy=None)
        result = dict(result)
        for key in ("xy", "optical_eligible_xy", "origin_xy"):
            result[key] = tuple(map(int, np.asarray(result[key]) + self.origin))
        if result.get("box_xyxy") is not None:
            result["box_xyxy"] = tuple(map(int, np.asarray(result["box_xyxy"]) + np.tile(self.origin, 2)))
        return result
