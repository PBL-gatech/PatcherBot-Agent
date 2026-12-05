"""Serving experiment for a real native 512/640 optical field. All geometry is sensor-ROI-local."""
import ctypes as ct
from functools import lru_cache
from pathlib import Path
from threading import Lock

import cv2
import numpy as np
import torch

try:
    from .gpu_soma import _Module, _check
except ImportError:
    from gpu_soma import _Module, _check


@lru_cache(maxsize=4)
def assembly(side,capability,sparse=False):
    here=Path(__file__).parent
    source=(here/'fast_soma_cuda.cu').read_bytes()+b'\n'+(here/'subfield_soma.cu').read_bytes()
    if sparse:source+=b'\n'+(here/'sparse_soma.cu').read_bytes()
    path=next(p for p in (Path(torch.__file__).parent/'lib').glob('nvrtc64*.dll') if '.alt.' not in p.name)
    lib=ct.WinDLL(str(path));prog=ct.c_void_p()
    _check(lib.nvrtcCreateProgram(ct.byref(prog),source,b'subfield_soma.cu',0,None,None),'nvrtcCreateProgram')
    try:
        options=[f'--gpu-architecture=compute_{capability[0]}{capability[1]}'.encode(),b'--std=c++11',b'--fmad=false',
                 f'-DSIDE={side}'.encode(),f'-DGRID={(side+255)//256}'.encode()]
        status=lib.nvrtcCompileProgram(prog,len(options),(ct.c_char_p*len(options))(*options))
        n=ct.c_size_t()
        if status:
            lib.nvrtcGetProgramLogSize(prog,ct.byref(n));log=ct.create_string_buffer(n.value)
            lib.nvrtcGetProgramLog(prog,log);raise RuntimeError(log.value.decode())
        _check(lib.nvrtcGetPTXSize(prog,ct.byref(n)),'nvrtcGetPTXSize')
        data=ct.create_string_buffer(n.value);_check(lib.nvrtcGetPTX(prog,data),'nvrtcGetPTX')
        return data.raw
    finally:
        lib.nvrtcDestroyProgram(ct.byref(prog))


class SubfieldModule(_Module):
    def __init__(self,side,device,sparse=False):
        self.driver=ct.WinDLL('nvcuda.dll');self.module=ct.c_void_p();self.functions={}
        code=assembly(side,torch.cuda.get_device_capability(device),sparse)
        _check(self.driver.cuModuleLoadData(ct.byref(self.module),ct.c_char_p(code)),'cuModuleLoadData')
        self.driver.cuLaunchKernel.argtypes=[ct.c_void_p]+[ct.c_uint]*7+[ct.c_void_p,ct.POINTER(ct.c_void_p),ct.c_void_p]


class NativeSubfieldSoma:
    """Uses measured native pixels. The caller maps calibrated subfield coordinates after inference."""
    @torch.inference_mode()
    def __init__(self,net,side,network_size=160,device=None,sparse=False,replay_priority=None):
        if (side,network_size) not in ((512,160),(640,160),(1280,128),(1280,160)) or sparse and side!=1280:
            raise ValueError('Unsupported optical field and input size combination')
        parameter=next(net.parameters(),None)
        self.device=torch.device(device) if device is not None else (parameter.device if parameter is not None else torch.device('cuda',torch.cuda.current_device()))
        self.side=side;self.size=network_size;self.net=net;self.lock=Lock()
        self.sparse=sparse
        if getattr(net,'training',False) or self.device.type!='cuda':raise ValueError('Expected eval CUDA model')
        with torch.cuda.device(self.device):
            self._initialize()
            self.replay_stream = None
            if replay_priority is not None:
                self.replay_stream = torch.cuda.Stream(device=self.device,priority=replay_priority)
                self.replay_stream.wait_stream(torch.cuda.current_stream(self.device))
                self.replay_stream.synchronize()

    def _initialize(self):
        side=self.side;c=side//4;grid=(side+255)//256;device=self.device;stream=torch.cuda.Stream(device=device)
        stream.wait_stream(torch.cuda.current_stream(device))
        self.image_host=torch.zeros((side,side),dtype=torch.uint8,pin_memory=True)
        self.box_host=torch.zeros(6,dtype=torch.float64,pin_memory=True)
        self.prob_host=torch.empty((self.size,self.size),dtype=torch.float32,pin_memory=True)
        self.image_array=self.image_host.numpy();self.box_array=self.box_host.numpy();self.prob_array=self.prob_host.numpy()
        self.module=module=SubfieldModule(side,device,self.sparse)
        def allocate(shape,dtype=torch.float32):return torch.empty(shape,device=device,dtype=dtype)
        def launch(name,gr,*args):module.launch(name,gr,args,stream)
        with torch.cuda.stream(stream):
            image=allocate((side,side),torch.uint8);box=allocate(6,torch.float64)
            kernels=[torch.as_tensor(cv2.getGaussianKernel(k,s,cv2.CV_32F).ravel(),device=device)
                     for k,s in [(13,1.5),(25,np.sqrt(12**2-1.5**2)/4)]]
            tmp=allocate((side,c) if self.sparse else (side,side));fine=allocate((side,side))
            roi_mid=allocate((270,258)) if self.sparse else None
            mid=allocate((c,c));broad=torch.empty_like(mid)
            bands=allocate((grid**2,4096)).fill_(float('inf'))
            partial=allocate((grid**2,32,256),torch.int32);limits=allocate((grid**2,4))
            intensity=allocate((258,258));detail=torch.empty_like(intensity);rgb=allocate((3,256,256),torch.uint8)
            self.planes=planes=allocate((1,4,self.size,self.size),torch.uint8)
            self.buffers=(image,box,kernels,tmp,fine,mid,broad,bands,partial,limits,intensity,detail,rgb,roi_mid)
            full=side==1280
            blur_x,blur_y,coarse_x,coarse_y,hist,calc_limits,local=(
                ('blur_x','blur_y','coarse_x','coarse_y','tile_hist','tile_limits','local_planes') if full else
                ('sf_blur_x','sf_blur_y','sf_coarse_x','sf_coarse_y','sf_hist','sf_limits','sf_planes'))
            resample='direct_128' if self.size==128 else 'downsample'
            def run():
                image.copy_(self.image_host,non_blocking=True);box.copy_(self.box_host,non_blocking=True)
                if self.sparse:
                    launch('sparse_fine_x',(side*c//256,1,1),image,kernels[0],tmp)
                    launch('sparse_fine_y',(c*c//256,1,1),tmp,kernels[0],fine)
                else:
                    launch(blur_x,(side**2//256,1,1),image,kernels[0],tmp)
                    launch(blur_y,(side**2//256,1,1),tmp,kernels[0],fine)
                launch(coarse_x,(c**2//256,1,1),fine,kernels[1],mid)
                launch(coarse_y,(c**2//256,1,1),mid,fine,kernels[1],broad,bands)
                launch(hist,(grid**2,32,1),image,partial)
                ranked=bands.sort(dim=1).values
                launch(calc_limits,(grid**2,1,1),partial,ranked,limits)
                if self.sparse:
                    launch('roi_fine_x',((270*258+255)//256,1,1),image,kernels[0],box,roi_mid)
                    launch('roi_fine_y',((258**2+255)//256,1,1),roi_mid,kernels[0],box,fine)
                launch(local,((258**2+255)//256,1,1),image,fine,broad,limits,box,intensity,detail)
                launch('pack_native',(256,1,1),intensity,detail,rgb)
                launch(resample,(self.size**2//256,1,1),rgb,box,planes)
                probability=self.net(planes.float().div_(255.)).sigmoid()[0,0]
                self.prob_host.copy_(probability,non_blocking=True)
            for _ in range(3):run()
            stream.synchronize();self.graph=torch.cuda.CUDAGraph()
            with torch.cuda.graph(self.graph,stream=stream):run()
        torch.cuda.current_stream(device).wait_stream(stream)

    @torch.inference_mode()
    def run(self,gray,box,inspect=False):
        n=self.side
        if gray.dtype!=np.uint8 or gray.shape!=(n,n):raise ValueError('Expected matching measured subfield')
        l,t,r,b=map(float,box)
        if not (0<=l<r<=n and 0<=t<b<=n and abs(r-l-200)<1e-5 and abs(b-t-200)<1e-5):
            raise ValueError('Expected complete 200-square box in subfield coordinates')
        x=max(0,min(n-256,round((l+r-256)/2)));y=max(0,min(n-256,round((t+b-256)/2)))
        with self.lock,torch.cuda.device(self.device):
            np.copyto(self.image_array,gray);self.box_array[:]=(l,t,r,b,x,y)
            stream = self.replay_stream or torch.cuda.current_stream(self.device)
            with torch.cuda.stream(stream):
                self.graph.replay()
            stream.synchronize()
            if inspect:return self.planes[0].cpu().numpy().copy()
            probability=self.prob_array.copy()
        mask=np.uint8(cv2.resize(probability,(256,256),interpolation=cv2.INTER_LINEAR)>=.5)
        count,labels=cv2.connectedComponents(mask)
        if count==1:return mask,(x,y),None
        a,c,rr,bb=np.ceil(np.asarray(box)-[x,y,x,y]-.5).astype(int)
        support=np.bincount(labels[c:bb,a:rr].ravel(),minlength=count);support[0]=0
        if not support.max():return np.zeros_like(mask),(x,y),None
        mask=np.uint8(labels==support.argmax());left,top,w,h=cv2.boundingRect(mask)
        dist=cv2.distanceTransform(np.pad(mask[top:top+h,left:left+w],1),cv2.DIST_L2,cv2.DIST_MASK_PRECISE)
        py,px=np.unravel_index(dist.argmax(),dist.shape)
        return mask,(x,y),(int(x+left+px-1),int(y+top+py-1))

    def __call__(self,gray,box):return self.run(gray,box)
