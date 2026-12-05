"""Output-only targeting on a confirmed, measured native soma contour."""
import cv2
import numpy as np


POLICY = "anchored_interior_v1"


class AnchoredInteriorTarget:
    def __init__(self):
        self.reset()

    def reset(self):
        self.point = self.box_center = self.scope = None

    def apply(self, result, scope=None):
        """Select a native point after association, preserving the original mask and all vetoes."""
        if result.get("status") != "target" or result.get("xy") is None:
            self.reset()
            return result
        box = np.asarray(result.get("box_xyxy"), dtype=float)
        if box.shape != (4,) or not np.isfinite(box).all():
            return self._hold(result)
        center = (box[:2] + box[2:]) / 2
        projected = None
        if self.point is not None and self.scope is scope and not result.get("reacquired") and result.get("reason") not in ("seed","reacquired"):
            projected = self.point + center - self.box_center
        kind = (result.get("contour_evidence") or {}).get("kind", "neural")
        point = self._point(result, projected, 2. if kind == "neural" else 0.)
        if point is None:
            return self._hold(result)
        self.point = point
        self.box_center = center
        self.scope = scope
        output = tuple(map(int, point))
        return dict(result, association_xy=result["xy"], xy=output, target_policy=POLICY,
                    optical_eligible_xy=output if result.get("optical_eligible_xy") is not None else None)

    def _hold(self, result):
        self.reset()
        return dict(result, status="hold", reason="no sufficiently deep current soma target",
                    association_xy=result.get("xy"), xy=None, optical_eligible_xy=None, target_policy=POLICY)

    @staticmethod
    def _point(result, projected, allowance):
        mask, origin = result.get("mask"), result.get("origin_xy")
        if mask is None or np.ndim(mask) != 2 or origin is None:
            return None
        foreground = np.uint8(mask != 0)
        left, top, width, height = cv2.boundingRect(foreground)
        offset = np.asarray(origin, dtype=int) + (left, top)
        accepted = np.asarray(result["xy"], dtype=float)
        if accepted.shape != (2,) or not np.isfinite(accepted).all():
            return None
        x, y = np.rint(accepted - offset).astype(int)
        if not 0 <= x < width or not 0 <= y < height:
            return None
        crop = foreground[top:top+height, left:left+width]
        if not crop[y,x]:
            return None
        n, labels = cv2.connectedComponents(crop, connectivity=8)
        if n > 2:
            crop = np.uint8(labels == labels[y,x])
        depth = cv2.distanceTransform(np.pad(crop,1), cv2.DIST_L2,3)[1:-1,1:-1]
        minimum = max(3., .65*float(depth.max()))
        ys, xs = np.nonzero(depth >= minimum)
        if not len(xs):
            return None
        moments = cv2.moments(crop, binaryImage=True)
        centroid = np.array((moments["m10"],moments["m01"])) / moments["m00"]
        distance = (xs-centroid[0])**2 + (ys-centroid[1])**2
        nearest = np.flatnonzero(distance == distance.min())
        index = nearest[np.argmax(depth[ys[nearest],xs[nearest]])]
        canonical = np.array((xs[index],ys[index]))
        if projected is None:
            return canonical + offset
        prior = projected - offset
        delta = canonical - prior
        size = np.linalg.norm(delta)
        desired = prior + delta*(min(allowance,size)/size if size else 0.)
        # Common case: the closest pixel is unique and satisfies the current contour constraint.
        rounded = np.rint(desired).astype(int)
        x, y = rounded
        if (0 <= x < width and 0 <= y < height and np.all(np.abs(desired-rounded) < .5)
                and depth[y,x] >= minimum):
            return rounded + offset
        distance = (xs-desired[0])**2 + (ys-desired[1])**2
        nearest = np.flatnonzero(distance == distance.min())
        index = nearest[np.argmin((xs[nearest]-canonical[0])**2 + (ys[nearest]-canonical[1])**2)]
        return np.array((xs[index],ys[index])) + offset
