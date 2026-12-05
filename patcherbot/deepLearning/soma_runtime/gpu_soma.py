"""Optional native-1280 CUDA feature encoder for the fixed 200 px soma model, using PyTorch's bundled NVRTC."""
import ctypes as ct
from functools import lru_cache
from pathlib import Path
from threading import Lock

import cv2
import numpy as np
import torch

try:
    from .fast_soma import infer_fast, prime_fast_cuda
except ImportError:
    from fast_soma import infer_fast, prime_fast_cuda


def _check(code, operation):
    if code:
        raise RuntimeError(f'{operation} returned CUDA status {code}')


@lru_cache(maxsize=4)
def _ptx(capability):
    lib = Path(torch.__file__).resolve().parent / 'lib'
    candidates = sorted(lib.glob('nvrtc64*.dll'))
    runtime = next((x for x in candidates if '.alt.' not in x.name), None)
    if runtime is None:
        raise RuntimeError('PyTorch NVRTC DLL unavailable')
    nvrtc = ct.WinDLL(str(runtime)); program = ct.c_void_p()
    source = Path(__file__).with_name('fast_soma_cuda.cu').read_bytes()
    _check(nvrtc.nvrtcCreateProgram(ct.byref(program),source,b'fast_soma_cuda.cu',0,None,None),'nvrtcCreateProgram')
    try:
        args = [f'--gpu-architecture=compute_{capability[0]}{capability[1]}'.encode(),'--std=c++11'.encode(),b'--fmad=false']
        code = nvrtc.nvrtcCompileProgram(program,len(args),(ct.c_char_p*len(args))(*args))
        if code:
            n=ct.c_size_t();nvrtc.nvrtcGetProgramLogSize(program,ct.byref(n));log=ct.create_string_buffer(n.value)
            nvrtc.nvrtcGetProgramLog(program,log);raise RuntimeError(log.value.decode(errors='replace'))
        n=ct.c_size_t();_check(nvrtc.nvrtcGetPTXSize(program,ct.byref(n)),'nvrtcGetPTXSize')
        assembly=ct.create_string_buffer(n.value);_check(nvrtc.nvrtcGetPTX(program,assembly),'nvrtcGetPTX')
        return assembly.raw
    finally:
        nvrtc.nvrtcDestroyProgram(ct.byref(program))


class _Module:
    def __init__(self, device):
        self.driver=ct.WinDLL('nvcuda.dll');self.module=ct.c_void_p();self.functions={}
        _check(self.driver.cuModuleLoadData(ct.byref(self.module),ct.c_char_p(_ptx(torch.cuda.get_device_capability(device)))), 'cuModuleLoadData')
        self.driver.cuLaunchKernel.argtypes=[ct.c_void_p]+[ct.c_uint]*7+[ct.c_void_p,ct.POINTER(ct.c_void_p),ct.c_void_p]

    def launch(self,name,grid,args,stream):
        if name not in self.functions:
            fn=ct.c_void_p();_check(self.driver.cuModuleGetFunction(ct.byref(fn),self.module,name.encode()),'cuModuleGetFunction')
            self.functions[name]=fn
        values=[ct.c_void_p(a.data_ptr()) for a in args]
        params=(ct.c_void_p*len(values))(*[ct.addressof(v) for v in values])
        _check(self.driver.cuLaunchKernel(self.functions[name],*grid,256,1,1,0,stream.cuda_stream,params,None),name)


class NativeCudaSoma:
    """Prepare once for a fixed eval model. Each call stages a fresh full 1280×1280 native uint8 field."""
    @torch.inference_mode()
    def __init__(self, net):
        self.net=net;self.lock=Lock();self.device=next(net.parameters()).device
        if self.device.type!='cuda' or net.training:
            raise ValueError('Native CUDA serving requires an eval-mode CUDA model')
        with torch.cuda.device(self.device):
            self._initialize()

    def _initialize(self):
        device=self.device;stream=torch.cuda.Stream(device=device)
        stream.wait_stream(torch.cuda.current_stream(device)); host=dict(pin_memory=True)
        self.image_host=torch.zeros((1280,1280),dtype=torch.uint8,**host)
        self.box_host=torch.zeros(6,dtype=torch.float64,**host)
        self.prob_host=torch.empty((160,160),dtype=torch.float32,**host)
        self.image_array=self.image_host.numpy();self.box_array=self.box_host.numpy();self.prob_array=self.prob_host.numpy()
        module=_Module(device);self.module=module
        def new(shape,dtype=torch.float32):return torch.empty(shape,device=device,dtype=dtype)
        with torch.cuda.stream(stream):
            image=new((1280,1280),torch.uint8);box=new(6,torch.float64)
            weights=[torch.as_tensor(cv2.getGaussianKernel(k,s,cv2.CV_32F).ravel(),device=device) for k,s in [(13,1.5),(25,np.sqrt(12**2-1.5**2)/4)]]
            tmp=new((1280,1280));fine=torch.empty_like(tmp);mid=new((320,320));broad=torch.empty_like(mid)
            band=new((25,4096));partial=new((25,32,256),torch.int32);limits=new((25,4))
            intensity=new((258,258));detail=torch.empty_like(intensity);rgb=new((3,256,256),torch.uint8)
            self.planes=planes=new((1,4,160,160),torch.uint8)
            # Graph-external storage must remain live; CUDA kernel parameters hold device pointers.
            self.buffers=(image,box,weights,tmp,fine,mid,broad,band,partial,limits,intensity,detail,rgb)
            def encode():
                def launch(name,grid,*args):module.launch(name,grid,args,stream)
                image.copy_(self.image_host,non_blocking=True);box.copy_(self.box_host,non_blocking=True)
                launch('blur_x',(6400,1,1),image,weights[0],tmp)
                launch('blur_y',(6400,1,1),tmp,weights[0],fine)
                launch('coarse_x',(400,1,1),fine,weights[1],mid)
                launch('coarse_y',(400,1,1),mid,fine,weights[1],broad,band)
                launch('tile_hist',(25,32,1),image,partial)
                ranked=band.sort(dim=1).values
                launch('tile_limits',(25,1,1),partial,ranked,limits)
                launch('local_planes',((258*258+255)//256,1,1),image,fine,broad,limits,box,intensity,detail)
                launch('pack_native',(256,1,1),intensity,detail,rgb)
                launch('downsample',(100,1,1),rgb,box,planes)
                p=self.net(planes.float().div_(255.)).sigmoid()[0,0]
                self.prob_host.copy_(p,non_blocking=True)
            for _ in range(3):encode()
            stream.synchronize();self.graph=torch.cuda.CUDAGraph()
            with torch.cuda.graph(self.graph,stream=stream):encode()
        torch.cuda.current_stream(device).wait_stream(stream)

    def _stage(self,gray,box,inspect=False):
        if gray.dtype!=np.uint8 or gray.shape!=(1280,1280):raise ValueError('Expected a 1280-square native uint8 frame')
        l,t,r,b=map(float,box)
        if not (0<=l<r<=1280 and 0<=t<b<=1280 and abs(r-l-200)<1.e-5 and abs(b-t-200)<1.e-5):
            raise ValueError('Expected a finite in-frame 200 × 200 box')
        x=max(0,min(1024,round((l+r-256)/2)));y=max(0,min(1024,round((t+b-256)/2)))
        with self.lock,torch.cuda.device(self.device):
            np.copyto(self.image_array,gray);self.box_array[:]=(l,t,r,b,x,y)
            self.graph.replay();torch.cuda.current_stream(self.device).synchronize()
            features=self.planes[0].cpu().numpy().copy() if inspect else None
            return self.prob_array.copy(),x,y,features

    @torch.inference_mode()
    def inspect_features(self,gray,box):
        return self._stage(gray,box,True)[3]

    @torch.inference_mode()
    def __call__(self,gray,box):
        if gray.shape!=(1280,1280):return infer_fast(self.net,gray,box)
        p,x,y,_=self._stage(gray,box)
        native=cv2.resize(p,(256,256),interpolation=cv2.INTER_LINEAR)
        mask=np.uint8(native>=.5);n,labels=cv2.connectedComponents(mask)
        if n==1:return mask,(x,y),None
        l,t,r,b=np.ceil(np.asarray(box)-[x,y,x,y]-.5).astype(int)
        support=np.bincount(labels[t:b,l:r].ravel(),minlength=n);support[0]=0
        if not support.max():return np.zeros_like(mask),(x,y),None
        mask=np.uint8(labels==support.argmax());a,c,w,h=cv2.boundingRect(mask)
        d=cv2.distanceTransform(np.pad(mask[c:c+h,a:a+w],1),cv2.DIST_L2,cv2.DIST_MASK_PRECISE)
        py,px=np.unravel_index(d.argmax(),d.shape)
        return mask,(x,y),(int(x+a+px-1),int(y+c+py-1))


def prepare_native_cuda(net):
    """Build the optional encoder. On unsupported hosts use prime_fast_cuda(net) and infer_fast."""
    return NativeCudaSoma(net)
