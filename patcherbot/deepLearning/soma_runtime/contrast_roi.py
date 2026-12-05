"""Tight native ROI version of the existing signed optical contrast calculation."""
import cv2
import numpy as np


def soma_contrast(gray, mask, origin):
    if mask is None or origin is None:
        return None
    x, y = map(int, origin)
    mask = np.asarray(mask)
    if mask.dtype != np.uint8:
        mask = (mask != 0).astype(np.uint8)
    u, v, w, h = cv2.boundingRect(mask)
    if not w or not h:
        return None
    left, top = x + u, y + v
    right, bottom = left + w, top + h
    if left < 0 or top < 0 or right > gray.shape[1] or bottom > gray.shape[0]:
        return None
    tight = mask[v:v+h, u:u+w]
    if cv2.countNonZero(tight) < 10:
        return None
    roi_x, roi_y = max(0, left - 30), max(0, top - 30)
    image = np.ascontiguousarray(gray[roi_y:bottom+30, roi_x:right+30])
    foreground = np.zeros(image.shape, np.uint8)
    dy, dx = top - roi_y, left - roi_x
    np.not_equal(tight, 0, out=foreground[dy:dy+h, dx:dx+w])
    inside = cv2.distanceTransform(foreground, cv2.DIST_L2, 3)
    outside = cv2.distanceTransform(1-foreground, cv2.DIST_L2, 3)
    smooth = cv2.GaussianBlur(image, (0,0), 4)
    soma = smooth[inside >= inside.max()*.45].astype(float)
    ring = smooth[(outside >= 8) & (outside <= 22)].astype(float)
    if len(soma) < 5 or len(ring) < 5:
        return None
    return float((soma.mean() - ring.mean()) / max(1., ring.std()))
