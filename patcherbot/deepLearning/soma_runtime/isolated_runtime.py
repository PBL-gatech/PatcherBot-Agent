"""Single-owner Windows soma worker. One fixed shared frame and mask, one synchronous request."""
from ctypes import WinDLL, byref, c_uint32, c_void_p, create_string_buffer
from hashlib import sha256
import os
from pathlib import Path
import json
from multiprocessing.shared_memory import SharedMemory
import socket
import struct
import subprocess
import sys
from threading import Lock
from time import perf_counter

import numpy as np


FRAME = (1280, 1280)
MASK = (256, 256)
FRAME_BYTES = FRAME[0]*FRAME[1]
TOTAL_BYTES = FRAME_BYTES + MASK[0]*MASK[1]
MAX_MESSAGE = 128*1024
ORIGINAL = 'f5ea5a45aec0aa2579beb0551a57aef8ddd3df118fd4350491bad3428c437ca0'
ENGINE_SHA = '55972ea119cd6a85062bb1ec23cd1d2903634439c4c40a498e6c11fe56a47f37'
REQUEST_KEYS = {'close':set(),'reset':set(),'ping':set(),'snapshot':set(),'infer':{'box'},'infer_roi':{'box','side'},
                'prime_roi':{'side'},'start':{'seed_xyxy','frame_id','stamp'},
                'update':{'frame_id','stamp','expected_xy','detections'}}
SNAPSHOT_FIELDS = ('anchor','xy','initial_shape','last_shape','bank','context_bank','last_template',
                   'last_frame','steps','holds','last_detection_step','shape','pending_xy','weak_probe',
                   'accepted_streak','side','context_offsets','seed_area')
SNAPSHOT_DTYPES = {np.dtype(t).str for t in (np.bool_,np.uint8,np.int32,np.int64,np.float32,np.float64)}


def _json_value(value):
    if isinstance(value,(np.ndarray,np.generic)):
        return value.tolist()
    if isinstance(value,Path):
        return str(value)
    raise TypeError(f'Unsupported soma metadata type: {type(value).__name__}')


def _send(channel, value):
    data = json.dumps(value,default=_json_value,allow_nan=False,separators=(',',':')).encode('utf-8')
    if len(data)>MAX_MESSAGE:
        raise ValueError('Soma request metadata exceeds its bound')
    channel.sendall(struct.pack('!I',len(data))+data)


def _receive_bytes(channel, size):
    data = bytearray(size)
    view = memoryview(data)
    while view:
        amount = channel.recv_into(view)
        if not amount:
            raise EOFError('Soma process connection closed')
        view = view[amount:]
    return data


def _receive(channel):
    size, = struct.unpack('!I',_receive_bytes(channel,4))
    if size>MAX_MESSAGE:
        raise ValueError('Soma response header exceeds its bound')
    return json.loads(_receive_bytes(channel,size))


def _views(memory):
    return np.ndarray(FRAME,np.uint8,memory.buf), np.ndarray(MASK,np.uint8,memory.buf,FRAME_BYTES)


def _pack_state(value,slot,cursor):
    if isinstance(value,np.ndarray):
        raw = np.ascontiguousarray(value).view(np.uint8).ravel()
        start,end = cursor[0],cursor[0]+raw.size
        if value.dtype.str not in SNAPSHOT_DTYPES or end>slot.size:
            raise ValueError('Tracker state exceeds the bounded numeric snapshot')
        slot[start:end] = raw
        cursor[0] = end
        return {'array':[start,end,value.dtype.str,value.shape]}
    if isinstance(value,(tuple,list)):
        values = [_pack_state(item,slot,cursor) for item in value]
        return {'tuple':values} if isinstance(value,tuple) else values
    return value


def _unpack_state(value,slot):
    if isinstance(value,list):
        return [_unpack_state(item,slot) for item in value]
    if not isinstance(value,dict):
        return value
    if set(value)=={'tuple'}:
        return tuple(_unpack_state(item,slot) for item in value['tuple'])
    if set(value)!={'array'}:
        raise ValueError('Malformed association snapshot')
    start,end,dtype,shape = value['array']
    if (dtype not in SNAPSHOT_DTYPES or type(start) is not int or type(end) is not int or
        not 0<=start<=end<=slot.size or len(shape)>3 or any(type(v) is not int or not 0<=v<=1280 for v in shape)):
        raise ValueError('Association snapshot field exceeds its slot')
    return slot[start:end].view(np.dtype(dtype)).reshape(shape).copy()


def _schedule(rescue_threads=None):
    import psutil
    proc = psutil.Process()
    kernel = WinDLL('kernel32',use_last_error=True)
    topology = kernel.GetSystemCpuSetInformation
    topology.argtypes = [c_void_p,c_uint32,c_void_p,c_void_p,c_uint32]
    size = c_uint32()
    topology(None,0,byref(size),None,0)
    buf = create_string_buffer(size.value)
    if not size.value or not topology(buf,size.value,byref(size),None,0):
        raise OSError('Cannot identify eligible Windows performance cores')
    eligible = set(proc.cpu_affinity())
    records = []
    offset = 0
    while offset<size.value:
        length,kind = struct.unpack_from('<II',buf,offset)
        if length<8 or offset+length>size.value:
            raise ValueError('Invalid Windows CPU-set record')
        if kind==0 and length>=19:
            _,group,logical,core,_,_,eff = struct.unpack_from('<IHBBBBB',buf,offset+8)
            if group==0 and logical in eligible:
                records.append((eff,core,logical))
        offset+=length
    if not records:
        raise ValueError('No eligible group-zero cores for soma inference')
    best = max(row[0] for row in records)
    cores = {}
    for eff,core,logical in sorted(records):
        if eff==best:
            cores.setdefault(core,logical)
    ordered = list(cores.values())
    # Existing rig capture uses positions 2:4 and the parent Hunt thread uses the last two.
    chosen = ordered[4:6] if len(ordered)>=8 else ordered[:2]
    if rescue_threads:
        if len(ordered)<8:
            raise RuntimeError('Measured rescue profile requires at least eight eligible physical P-cores')
        chosen=(ordered[4:6]+ordered[:2])[:rescue_threads]
    proc.cpu_affinity(chosen)
    proc.nice(psutil.ABOVE_NORMAL_PRIORITY_CLASS)
    return {'pid':proc.pid,'priority':int(proc.nice()),'cores':proc.cpu_affinity()}


def _build(options):
    import cv2
    import torch
    from live_soma_tracker import LiveSomaTracker
    from verified_contour import VerifiedContourTracker

    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    manifest_path = Path(options['manifest']).resolve()
    manifest = json.loads(manifest_path.read_bytes())
    path = manifest_path.with_name('selected.ts')
    if manifest['files']['selected.ts']!=ORIGINAL or sha256(path.read_bytes()).hexdigest()!=ORIGINAL:
        raise ValueError('Installed original160 TorchScript does not match the expected fingerprint')
    accelerator = {}
    if options['backend'] in ('intelgpu2','intelgpu3','intelgpu4'):
        from intel_soma import make_infer
        if options.get('intel_root'):
            infer,accelerator = make_infer(options['ort_path'],options['intel_root'])
        else:
            infer,accelerator = make_infer(options['ort_path'])
        def roi_encoder(side):
            return infer
    elif options['backend'] in ('ortcpu2','ortcpu3','ortcpu4','tscpu2','tscpu3','tscpu4'):
        from rescue_ort import cpu_infer,torch_channels_last
        threads=int(options['backend'][-1])
        infer=(cpu_infer(options['ort_path'],threads) if options['backend'].startswith('ortcpu')
               else torch_channels_last(path,threads))
        def roi_encoder(side):
            return infer
    elif options['backend']=='cpu':
        from fast_soma import infer_fast
        net = torch.jit.load(str(path),map_location='cpu').eval()
        def infer(gray,box):
            return infer_fast(net,gray,box)
        def roi_encoder(side):
            return infer
    elif options['backend']=='tensorrt':
        from tensorrt_soma import prepare_tensorrt
        from subfield_soma import NativeSubfieldSoma
        profile = manifest['accelerator']
        root = Path(profile['runtime_root']).resolve()
        engine_path = root/'engines/original160_fp32.engine'
        if (profile['name']!='tensorrt_fp32' or profile['model']!='original160' or
            profile['checkpoint_sha256']!=ORIGINAL or profile['engine_sha256']!=ENGINE_SHA or
            sha256(engine_path.read_bytes()).hexdigest()!=ENGINE_SHA):
            raise ValueError('Installed original160 TensorRT profile or engine differs from selection')
        infer = prepare_tensorrt('original160','fp32',root=root,sparse=options['sparse'])
        roi_graphs = {}
        def roi_encoder(side):
            if side not in roi_graphs:
                roi_graphs[side] = NativeSubfieldSoma(infer.net,side,160,sparse=False)
            return roi_graphs[side]
    else:
        raise ValueError('Unknown isolated soma backend')
    tracker = VerifiedContourTracker(infer) if options['propagate'] else LiveSomaTracker(infer)
    return tracker, roi_encoder, {'opencv_threads':cv2.getNumThreads(),'torch_threads':torch.get_num_threads(),
                     'torch_interop':torch.get_num_interop_threads(),**accelerator}


def _serve(channel, memory, options):
    import torch
    frame,mask = _views(memory)
    rescue = options['backend'] in ('ortcpu2','ortcpu3','ortcpu4','tscpu2','tscpu3','tscpu4',
                                    'intelgpu2','intelgpu3','intelgpu4')
    scheduling = _schedule(int(options['backend'][-1]) if rescue else None)
    worker,roi_encoder,threads = _build(options)
    _send(channel,(0,True,dict(scheduling,**threads)))
    try:
        with torch.inference_mode():
            previous = 0
            while True:
                sequence,operation,kwargs = _receive(channel)
                if (type(sequence) is not int or sequence!=previous+1 or operation not in REQUEST_KEYS or
                        not isinstance(kwargs,dict) or set(kwargs)!=REQUEST_KEYS[operation]):
                    raise ValueError('Invalid or out-of-order soma request')
                previous = sequence
                start = perf_counter()
                if operation=='close':
                    _send(channel,(sequence,True,None))
                    return
                if operation=='reset':
                    worker.reset()
                    result = {}
                elif operation=='snapshot':
                    source = getattr(worker,'track',worker)
                    if source.anchor is None:
                        raise ValueError('ROI snapshot requires a seeded soma')
                    slot = frame.ravel()
                    cursor = [0]
                    result = {'snapshot':{key:_pack_state(getattr(source,key),slot,cursor) for key in SNAPSHOT_FIELDS}}
                elif operation=='infer':
                    m,origin,point = worker.infer(frame,kwargs['box'])
                    result = {'mask':m,'origin_xy':origin,'xy':point}
                elif operation in ('infer_roi','prime_roi'):
                    side = kwargs['side']
                    if type(side) is not int or side not in (512,640):
                        raise ValueError('Expected a native 512 or 640 pixel sensor field')
                    encoder = roi_encoder(side)
                    result = {}
                    if operation=='infer_roi':
                        true_roi = frame.ravel()[:side*side].reshape(side,side)
                        m,origin,point = encoder(true_roi,kwargs['box'])
                        result = {'mask':m,'origin_xy':origin,'xy':point}
                elif operation=='ping':
                    result = {}
                elif operation in ('start','update'):
                    if not options['propagate']:
                        kwargs.pop('stamp',None)
                    result = getattr(worker,operation)(frame,**kwargs)
                else:
                    raise ValueError('Unknown soma process operation')
                native = result.pop('mask',None)
                if native is not None:
                    if native.shape!=MASK or native.dtype!=np.uint8:
                        raise ValueError('Unexpected native model mask layout')
                    np.copyto(mask,native)
                anchor = None if worker.anchor is None else tuple(worker.anchor)
                _send(channel,(sequence,True,(result,native is not None,anchor,(perf_counter()-start)*1000)))
    finally:
        worker.close()


def _child():
    # Windows duplicates this one already-connected socket into this child only.
    # Starting this module directly avoids importing or executing the rig GUI entry point.
    channel = socket.fromshare(bytes.fromhex(sys.stdin.buffer.readline().decode().strip()))
    memory = None
    try:
        name,options = _receive(channel)
        memory = SharedMemory(name=name)
        _serve(channel,memory,options)
    except (EOFError,ConnectionError):
        pass
    except Exception as error:
        try:
            _send(channel,(-1,False,f'{type(error).__name__}: {error}'))
        except OSError:
            pass
    finally:
        channel.close()
        if memory is not None:
            memory.close()


class IsolatedSomaTracker:
    """Native tracker client. Returned masks are caller-owned and immutable across requests."""
    uses_capture_timestamps = True
    model_sha256 = ORIGINAL

    def __init__(self,*,propagate=False,backend='tensorrt',sparse=True,manifest=None,timeout_s=2.,startup_s=45.,ort_path=None,intel_root=None):
        if os.name!='nt':
            raise OSError('This soma worker uses Windows socket handle duplication')
        self.lock = Lock()
        self.sequence = 0
        self.anchor = None
        self.last_timing = {}
        self.process = self.channel = self.memory = None
        self.inference_backend = f'isolated_{backend}_original160' + ('_propagation' if propagate else '')
        try:
            self.memory = SharedMemory(create=True,size=TOTAL_BYTES)
            self.frame,self.mask = _views(self.memory)
            self.channel,peer = socket.socketpair()
            try:
                env = dict(os.environ,CUDA_VISIBLE_DEVICES='-1') if backend.startswith('intelgpu') else None
                self.process = subprocess.Popen([sys.executable,'-u',str(Path(__file__).resolve())],stdin=subprocess.PIPE,
                    stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL,creationflags=subprocess.CREATE_NO_WINDOW,env=env)
                self.process.stdin.write(peer.share(self.process.pid).hex().encode()+b'\n')
                self.process.stdin.close()
            finally:
                peer.close()
            self.channel.settimeout(startup_s)
            profile = Path(manifest or Path(__file__).with_name('manifest.json')).resolve()
            _send(self.channel,(self.memory.name,dict(propagate=propagate,backend=backend,sparse=sparse,manifest=str(profile),ort_path=ort_path,intel_root=intel_root)))
            sequence,ok,receipt = _receive(self.channel)
            if sequence!=0 or not ok:
                raise RuntimeError(f'Failed to initialize soma child: {receipt}')
            self.child_settings = receipt
            self.timeout_s = timeout_s
            self.startup_s = startup_s
            self.channel.settimeout(timeout_s)
        except BaseException:
            self._dispose()
            raise

    def _dispose(self):
        self.anchor = None
        if self.channel is not None:
            self.channel.close()
            self.channel = None
        if self.process is not None:
            try:
                self.process.wait(timeout=.5)
            except subprocess.TimeoutExpired:
                self.process.terminate()
                self.process.wait(timeout=2.)
        if self.memory is not None:
            self.frame = self.mask = None
            self.memory.close()
            self.memory.unlink()
            self.memory = None

    def _call(self,operation,gray,kwargs):
        with self.lock:
            if self.channel is None:
                raise RuntimeError('Soma process is closed')
            start = perf_counter()
            if gray is not None:
                shape = (kwargs['side'],kwargs['side']) if operation=='infer_roi' else FRAME
                if gray.shape!=shape or gray.dtype!=np.uint8:
                    raise ValueError(f'Isolated tracker requires a native {shape} uint8 frame')
                np.copyto(self.frame.ravel()[:gray.size].reshape(shape),gray)
            try:
                if operation=='prime_roi':
                    self.channel.settimeout(self.startup_s)
                self.sequence+=1
                _send(self.channel,(self.sequence,operation,kwargs))
                sequence,ok,reply = _receive(self.channel)
                if not ok or sequence!=self.sequence:
                    raise RuntimeError(f'Soma child failed request {self.sequence}: {reply}')
                result,has_mask,anchor,compute = reply
                if type(has_mask) is not bool or not isinstance(result,dict):
                    raise ValueError('Invalid soma response')
                for field in ('xy','origin_xy','box_xyxy'):
                    if result.get(field) is not None:
                        result[field] = tuple(result[field])
                if operation=='snapshot':
                    data = result['snapshot']
                    if set(data)!=set(SNAPSHOT_FIELDS):
                        raise ValueError('Incomplete soma association snapshot')
                    result['snapshot'] = {key:_unpack_state(value,self.frame.ravel()) for key,value in data.items()}
                self.anchor = None if anchor is None else np.asarray(anchor,dtype=float)
                result['mask'] = self.mask.copy() if has_mask else None
                self.last_timing = dict(child_ms=compute,total_ms=(perf_counter()-start)*1000)
                if operation=='prime_roi':
                    self.channel.settimeout(self.timeout_s)
                return result
            except BaseException:
                # A late response can never publish a target for a later camera frame.
                self._dispose()
                raise

    def start(self,gray,seed_xyxy,*,frame_id=None,stamp=None):
        return self._call('start',gray,dict(seed_xyxy=seed_xyxy,frame_id=frame_id,stamp=stamp))

    def update(self,gray,*,frame_id=None,stamp=None,expected_xy=None,detections=None):
        return self._call('update',gray,dict(frame_id=frame_id,stamp=stamp,expected_xy=expected_xy,detections=detections))

    def infer(self,gray,box):
        result = self._call('infer',gray,dict(box=box))
        return result['mask'],result['origin_xy'],result['xy']

    def reset(self):
        self._call('reset',None,{})

    def prime_roi(self,side):
        if type(side) is not int or side not in (512,640):
            raise ValueError('Expected a native 512 or 640 pixel sensor field')
        self._call('prime_roi',None,dict(side=side))

    def infer_roi(self,gray,box):
        if gray.shape not in ((512,512),(640,640)):
            raise ValueError('Expected a true 512x512 or 640x640 native ROI')
        result = self._call('infer_roi',gray,dict(box=box,side=gray.shape[0]))
        return result['mask'],result['origin_xy'],result['xy']

    def snapshot_for_roi(self):
        if __package__:
            from .live_soma_tracker import LiveSomaTracker
        else:
            from live_soma_tracker import LiveSomaTracker
        if self.anchor is None:
            raise ValueError('ROI snapshot requires a seeded soma')
        state = self._call('snapshot',None,{})['snapshot']
        tracker = LiveSomaTracker(self.infer_roi)
        for key,value in state.items():
            setattr(tracker,key,value)
        return tracker

    def close(self):
        with self.lock:
            if self.channel is None:
                return
            try:
                self.sequence+=1
                _send(self.channel,(self.sequence,'close',{}))
                _receive(self.channel)
            except (OSError,EOFError):
                pass
            finally:
                self._dispose()


if __name__=='__main__':
    _child()
