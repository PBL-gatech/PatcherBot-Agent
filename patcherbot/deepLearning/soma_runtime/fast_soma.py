"""Single-frame native ROI inference for a 200 px soma prompt and 4-channel GTR model."""
from functools import lru_cache
from math import ceil, sqrt
from threading import Lock

import cv2
import numpy as np
import torch


VERSION = 'gtr_local_grid_v1'
FIELD, SIZE, SIDE = 256, 160, 200
STRIDE = 4
HALO = 52


@lru_cache(maxsize=32)
def _axis(length):
    """Original np.array_split tile edges and OpenCV half-pixel percentile-grid coordinates."""
    count = ceil(length / 256)
    width, extra = divmod(length, count)
    indices = np.arange(count + 1)
    edges = width * indices + np.minimum(indices, extra)
    coord = np.clip((np.arange(length, dtype=np.float64)+.5)*count/length-.5, 0, count-1)
    low = coord.astype(np.int32)
    return edges, low, np.minimum(low+1, count-1), np.float32(coord-low)


@lru_cache(maxsize=64)
def _ranks(count):
    ranks = (count-1) * np.array([.01,.99])
    indices = np.floor(ranks).astype(np.intp)
    return indices, np.ceil(ranks).astype(np.intp), ranks-indices


def _stretch_limits(pixels):
    """Exact NumPy linear P1/P99 of a native uint8 tile using a 256-bin histogram."""
    cumulative = cv2.calcHist([pixels], [0], None, [256], [0,256]).ravel().cumsum()
    below, above, fraction = _ranks(pixels.size)
    a = np.searchsorted(cumulative, below, 'right')
    b = np.searchsorted(cumulative, above, 'right')
    return np.float32(a + fraction*(b-a))


def _sample_limits(samples):
    values = samples.flatten()
    below, above, fraction = _ranks(values.size)
    values.partition([below[0],above[0],below[1],above[1]])
    a,b = values[below], values[above]
    # Match np.percentile's endpoint-relative interpolation, including its >= 0.5 branch.
    delta = b-a
    return np.where(fraction < .5, a+fraction*delta, b-(1-fraction)*delta)


def _grid_for_roi(gray, x0,y0,x1,y1):
    """Evaluate only contributing full-frame percentile lattice tiles and their Gaussian halo."""
    h,w = gray.shape
    xe, xi, xj, wx = _axis(w)
    ye, yi, yj, wy = _axis(h)
    xa, xb, ya, yb = xi[x0], xj[x1-1], yi[y0], yj[y1-1]
    # Keep the decimation phase fixed to the native frame while retargeting.
    px = max(0,int(xe[xa])-HALO)//STRIDE*STRIDE
    py = max(0,int(ye[ya])-HALO)//STRIDE*STRIDE
    qx, qy = min(w,int(xe[xb+1])+HALO), min(h,int(ye[yb+1])+HALO)
    patch = gray[py:qy,px:qx].astype(np.float32)
    fine = cv2.GaussianBlur(patch,(0,0),1.5)
    sampled = np.ascontiguousarray(fine[::STRIDE,::STRIDE])
    broad = cv2.GaussianBlur(sampled,(0,0), sqrt(12**2-1.5**2)/STRIDE)
    band = sampled-broad
    bounds = np.empty((yb-ya+1, xb-xa+1, 4),np.float32)
    for ky in range(ya,yb+1):
        yl,yr = int(ye[ky]),int(ye[ky+1])
        for kx in range(xa,xb+1):
            xl,xr = int(xe[kx]),int(xe[kx+1])
            cell = bounds[ky-ya,kx-xa]
            cell[:2] = _stretch_limits(gray[yl:yr,xl:xr])
            samples = band[(yl-py+STRIDE-1)//STRIDE:(yr-py+STRIDE-1)//STRIDE,
                           (xl-px+STRIDE-1)//STRIDE:(xr-px+STRIDE-1)//STRIDE]
            cell[2:] = _sample_limits(samples)
    # Same full-image sample centers as cv2.resize(bounds,(width,height)), with no re-anchoring.
    left = bounds.take(xi[x0:x1]-xa,axis=1)
    horizontal = bounds.take(xj[x0:x1]-xa,axis=1)
    horizontal -= left
    horizontal *= wx[x0:x1][None,:,None]
    horizontal += left
    top = horizontal.take(yi[y0:y1]-ya,axis=0)
    limits = horizontal.take(yj[y0:y1]-ya,axis=0)
    limits -= top
    limits *= wy[y0:y1,None,None]
    limits += top
    transform = np.array([[1/STRIDE,0,(x0-px)/STRIDE],[0,1/STRIDE,(y0-py)/STRIDE]],np.float64)
    broad_roi = cv2.warpAffine(broad,transform,(x1-x0,y1-y0),flags=cv2.INTER_LINEAR|cv2.WARP_INVERSE_MAP,
                               borderMode=cv2.BORDER_REFLECT_101)
    detail = fine[y0-py:y1-py,x0-px:x1-px]-broad_roi
    return limits, detail


def prepare_fast(gray, box):
    """Return uint8 [4,160,160] and native placement. All work is for this frame, with no pixel cache."""
    gray = np.asarray(gray)
    box = np.asarray(box, dtype=np.float64)
    if gray.ndim!=2 or gray.dtype!=np.uint8 or box.shape!=(4,) or not np.isfinite(box).all():
        raise ValueError('Expected a native uint8 gray image and four finite box coordinates')
    h,w = gray.shape
    l,t,r,b = box
    if abs(r-l-SIDE)>1e-5 or abs(b-t-SIDE)>1e-5 or l<0 or t<0 or r>w or b>h:
        raise ValueError('Expected a 200 by 200 box entirely inside the frame')
    x = max(0,min(round((l+r-FIELD)/2),w-FIELD))
    y = max(0,min(round((t+b-FIELD)/2),h-FIELD))
    x1,y1 = min(x+FIELD,w),min(y+FIELD,h)
    # One extra pixel gives Sobel its true image neighbors; real frame edges retain OpenCV reflection.
    left,top,right,bottom = max(0,x-1),max(0,y-1),min(w,x1+1),min(h,y1+1)
    limits,detail = _grid_for_roi(gray,left,top,right,bottom)
    intensity = np.clip((gray[top:bottom,left:right]-limits[:,:,0])/np.maximum(limits[:,:,1]-limits[:,:,0],.001),0,1)
    detail = np.clip((detail-limits[:,:,2])/np.maximum(limits[:,:,3]-limits[:,:,2],.001),0,1)
    dx = cv2.Sobel(intensity,cv2.CV_32F,1,0)
    dy = cv2.Sobel(intensity,cv2.CV_32F,0,1)
    edge = np.minimum(cv2.magnitude(dx,dy)*np.float32(1/sqrt(32)),1)
    roi = np.s_[y-top:y1-top,x-left:x1-left]
    rgb = np.uint8(np.rint(np.stack((intensity[roi],detail[roi],edge[roi]),axis=-1)*255))
    result = np.empty((4,SIZE,SIZE),np.uint8)
    result[:3] = cv2.resize(rgb,(SIZE,SIZE),interpolation=cv2.INTER_AREA).transpose(2,0,1)
    xs = x+(np.arange(SIZE)+.5)*(x1-x)/SIZE
    ys = y+(np.arange(SIZE)+.5)*(y1-y)/SIZE
    result[3] = ((xs>=l)&(xs<r))[None,:] * ((ys>=t)&(ys<b))[:,None] * 255
    return result, (x,y,x1,y1,0,0,SIZE,SIZE)


class _CudaProbability:
    """Pinned staging and captured fixed-shape operations for one initialized model."""
    def __init__(self, net):
        parameter = next(net.parameters())
        self.device = parameter.device
        self.lock = Lock()
        self.staging = torch.zeros((1,4,SIZE,SIZE),dtype=torch.uint8,pin_memory=True)
        self.result = torch.empty((SIZE,SIZE),dtype=torch.float32,pin_memory=True)
        self.device_input = torch.empty_like(self.staging,device=self.device)
        current = torch.cuda.current_stream(self.device)
        stream = torch.cuda.Stream(device=self.device)
        stream.wait_stream(current)
        with torch.cuda.device(self.device),torch.cuda.stream(stream):
            def forward():
                self.device_input.copy_(self.staging,non_blocking=True)
                pixels = self.device_input.to(dtype=parameter.dtype).div_(255.)
                self.result.copy_(net(pixels).sigmoid()[0,0],non_blocking=True)
            for _ in range(4):
                forward()
            stream.synchronize()
            self.graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(self.graph,stream=stream):
                forward()
        current.wait_stream(stream)
        self.host_input = self.staging.numpy()[0]
        self.host_result = self.result.numpy()

    def __call__(self, planes):
        with self.lock,torch.cuda.device(self.device):
            np.copyto(self.host_input,planes)
            self.graph.replay()
            torch.cuda.current_stream(self.device).synchronize()
            return self.host_result.copy()


@torch.inference_mode()
def prime_fast_cuda(net):
    """Call once after moving the finalized eval model to its deployment GPU and before live acquisition."""
    if net.training or next(net.parameters()).device.type != 'cuda':
        raise ValueError('CUDA graph setup requires a frozen eval-mode CUDA network')
    net._soma_probability = _CudaProbability(net)
    return net


@torch.inference_mode()
def infer_fast(net, gray, box):
    """Return the native ROI mask, (left,top), and global interior point, or None for no support."""
    planes, (x,y,x1,y1,*_) = prepare_fast(gray,box)
    accelerated = getattr(net,'_soma_probability',None)
    if accelerated is None:
        parameter = next(net.parameters())
        tensor = torch.from_numpy(planes[None]).to(device=parameter.device,dtype=parameter.dtype).div_(255.)
        probability = net(tensor).sigmoid()[0,0].cpu().numpy()
    else:
        probability = accelerated(planes)
    native = cv2.resize(probability,(x1-x,y1-y),interpolation=cv2.INTER_LINEAR)
    mask = np.uint8(native>=.5)
    count, labels = cv2.connectedComponents(mask)
    if count == 1:
        return mask, (x,y), None
    l,t,r,b = np.ceil(np.asarray(box)-[x,y,x,y]-.5).astype(int)
    support = np.bincount(labels[t:b,l:r].ravel(),minlength=count)
    support[0] = 0
    if not support.max():
        return np.zeros_like(mask), (x,y), None
    mask = np.uint8(labels==support.argmax())
    a,c,w,h = cv2.boundingRect(mask)
    distances = cv2.distanceTransform(np.pad(mask[c:c+h,a:a+w],1),cv2.DIST_L2,cv2.DIST_MASK_PRECISE)
    py,px = np.unravel_index(distances.argmax(),distances.shape)
    return mask, (x,y), (int(x+a+px-1),int(y+c+py-1))
