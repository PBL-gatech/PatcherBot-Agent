"""Persistent, bounded PIDNet batch worker for a local Windows process."""
import hashlib
import os
from pathlib import Path
from multiprocessing.shared_memory import SharedMemory
import socket
import subprocess
import sys
from threading import Lock
from time import perf_counter

import numpy as np

if __package__:
    from .isolated_runtime import _send, _receive
else:
    from isolated_runtime import _send, _receive


HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[2]
RIG=ROOT if HERE.name=="soma_runtime" else ROOT.parent/"PatcherBot-Agent"
MODEL=RIG/"patcherbot/deepLearning/cellModel/pidnet_best_map50.pt"
DIGEST="4930fd178878c03b565cfd54b4b54c3eebfc5be7c230b04976705344cebce12a"
SHAPE=(10,1280,1280)
BATCHES=(1,2,10)


def _settings(device,microbatch,threads):
    if device not in ("cpu","cuda:0") or microbatch not in BATCHES or threads not in (1,2,4):
        raise ValueError("Expected CPU or cuda:0, 1/2/10 images per forward and 1/2/4 child CPU threads")


def _child_schedule(threads):
    import ctypes as ct
    import struct
    import psutil
    proc=psutil.Process()
    eligible=set(proc.cpu_affinity())
    fn=ct.windll.kernel32.GetSystemCpuSetInformation
    size=ct.c_ulong()
    fn(None,0,ct.byref(size),None,0)
    buf=ct.create_string_buffer(size.value)
    if not fn(buf,size.value,ct.byref(size),None,0):
        raise OSError("Cannot query eligible Windows CPU sets")
    records=[];offset=0
    while offset<size.value:
        length,kind=struct.unpack_from("<II",buf,offset)
        if length<8 or offset+length>size.value:raise ValueError("Invalid CPU-set record")
        if kind==0 and length>=19:
            _,group,logical,core,_,_,efficiency=struct.unpack_from("<IHBBBBB",buf,offset+8)
            if group==0 and logical in eligible:records.append((efficiency,core,logical))
        offset+=length
    physical={}
    for efficiency,core,logical in sorted(records):
        physical.setdefault((efficiency,core),logical)
    chosen=list(physical.items())[:threads]
    if len(chosen)!=threads:raise RuntimeError("Insufficient eligible physical cores for Search isolation")
    proc.cpu_affinity([logical for _,logical in chosen])
    proc.nice(psutil.BELOW_NORMAL_PRIORITY_CLASS)
    return dict(pid=proc.pid,logical_cores=proc.cpu_affinity(),efficiency_classes=[key[0] for key,_ in chosen],priority=int(proc.nice()))


def _child():
    line=sys.stdin.buffer.readline(4096)
    channel=socket.fromshare(bytes.fromhex(line.decode().strip()))
    memory=None
    try:
        name,device,threads=_receive(channel)
        _settings(device,10,threads)
        cfg=_child_schedule(threads)
        import cv2
        import torch
        cv2.setNumThreads(1)
        torch.set_num_threads(threads);torch.set_num_interop_threads(1)
        sys.path.insert(0,str(RIG))
        from patcherbot.deepLearning.CellDetector import CellDetector2
        if hashlib.sha256(MODEL.read_bytes()).hexdigest()!=DIGEST:raise ValueError("Wrong frozen Search checkpoint")
        detector=CellDetector2(model_type="pidnet",model_path=MODEL,device=device,conf=.20)
        memory=SharedMemory(name=name)
        if memory.size<np.prod(SHAPE):raise ValueError("Invalid Search shared memory capacity")
        frames=np.ndarray(SHAPE,np.uint8,memory.buf)
        _send(channel,[0,True,dict(**cfg,device=detector.device,threshold=detector.conf_threshold,torch_threads=torch.get_num_threads(),cv_threads=cv2.getNumThreads(),sha256=DIGEST)])
        expected=1
        while True:
            seq,op,step=_receive(channel)
            if seq!=expected:raise ValueError("Out-of-order Search request")
            expected+=1
            if op=="shutdown":
                _send(channel,[seq,True,None]);break
            if op!="detect" or step not in BATCHES:raise ValueError("Invalid Search operation")
            start=perf_counter();output=[];spans=[]
            for first in range(0,SHAPE[0],step):
                tick=perf_counter()
                output.extend(detector.detect_cells_batch(list(frames[first:first+step]),include_boxes=True))
                spans.append([tick,perf_counter()])
            _send(channel,[seq,True,dict(outputs=output,child_ms=(perf_counter()-start)*1000,microbatch_spans_qpc=spans)])
    except (OSError,EOFError,ConnectionError):
        pass
    except BaseException as e:
        try:_send(channel,[-1,False,f"{type(e).__name__}: {e}"])
        except OSError:pass
    finally:
        channel.close()
        if memory is not None:memory.close()


class IsolatedPidnetSearch:
    model_type="pidnet"
    model_path=MODEL
    conf_threshold=.20

    def __init__(self,*,device="cpu",microbatch=10,threads=2,timeout_s=60,capture_outputs=True):
        _settings(device,microbatch,threads)
        self.device=device;self.microbatch=microbatch;self.sequence=0
        self.capture_outputs=bool(capture_outputs)
        self.lock=Lock();self.receipts=[]
        self.channel=self.process=self.memory=self.frames=None
        try:
            self.memory=SharedMemory(create=True,size=int(np.prod(SHAPE)))
            self.frames=np.ndarray(SHAPE,np.uint8,self.memory.buf)
            self.channel,peer=socket.socketpair()
            try:
                env=dict(os.environ,OMP_NUM_THREADS=str(threads),MKL_NUM_THREADS=str(threads),OPENBLAS_NUM_THREADS=str(threads))
                if device=="cpu":env["CUDA_VISIBLE_DEVICES"]=""
                self.process=subprocess.Popen([sys.executable,"-u",str(Path(__file__).resolve())],stdin=subprocess.PIPE,
                    stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL,creationflags=subprocess.CREATE_NO_WINDOW,env=env)
                self.process.stdin.write(peer.share(self.process.pid).hex().encode()+b"\n");self.process.stdin.close()
            finally:peer.close()
            self.channel.settimeout(timeout_s)
            _send(self.channel,[self.memory.name,device,threads])
            seq,ok,self.child_settings=_receive(self.channel)
            if seq!=0 or not ok:raise RuntimeError(f"PIDNet child initialization failed: {self.child_settings}")
        except BaseException:
            self._dispose();raise

    def _dispose(self):
        if self.channel is not None:self.channel.close();self.channel=None
        if self.process is not None:
            try:self.process.wait(timeout=.5)
            except subprocess.TimeoutExpired:self.process.terminate();self.process.wait(timeout=3)
            self.process=None
        if self.memory is not None:
            self.frames=None;self.memory.close();self.memory.unlink();self.memory=None

    def detect_cells_batch(self,images,*,include_boxes=False):
        if len(images)!=10 or any(im.shape!=SHAPE[1:] or im.dtype!=np.uint8 for im in images):
            raise ValueError("Search requires ten chronological native uint8 frames")
        if not self.lock.acquire(blocking=False):raise RuntimeError("Search batch already active")
        try:
            if self.channel is None:raise RuntimeError("Search child closed")
            if self.microbatch not in BATCHES:raise ValueError("Invalid PIDNet microbatch")
            start=perf_counter()
            for dst,src in zip(self.frames,images):np.copyto(dst,src)
            copied=perf_counter();self.sequence+=1
            _send(self.channel,[self.sequence,"detect",self.microbatch])
            seq,ok,value=_receive(self.channel)
            if seq!=self.sequence or not ok:raise RuntimeError(f"Search child returned invalid sequence or status: {value}")
            out=value.pop("outputs")
            if len(out)!=10 or any(len(frame)>100 for frame in out):raise ValueError("Invalid PIDNet detection count")
            result=[]
            for detections in out:
                frame=[]
                for x,y,confidence,box in detections:
                    if (type(x)!=int or type(y)!=int or not 0<=x<1280 or not 0<=y<1280 or not .20<=confidence<=1
                        or len(box)!=4 or not all(np.isfinite(v) for v in box)):raise ValueError("Invalid PIDNet detection")
                    row=(x,y,confidence,tuple(box))
                    frame.append(row if include_boxes else row[:3])
                result.append(frame)
            timing=dict(sequence=seq,microbatch=self.microbatch,shared_copy_ms=1000*(copied-start),
                        total_ms=1000*(perf_counter()-start),**value)
            if self.capture_outputs:
                timing["ordered_detections"]=out
            if len(self.receipts)==16:
                self.receipts.pop(0)
            self.receipts.append(timing)
            return result
        except BaseException:
            self._dispose();raise
        finally:self.lock.release()

    def close(self):
        with self.lock:
            if self.channel is None:return
            try:
                self.sequence+=1;_send(self.channel,[self.sequence,"shutdown",0]);_receive(self.channel)
            except (OSError,EOFError):pass
            finally:self._dispose()

    def __enter__(self):return self
    def __exit__(self,*args):self.close()


def run_hil(*,device="cuda:0",microbatch=10,threads=2,priority=None,label=None,cpu_rescue=None,always_cpu=False,instrument=False):
    from search_stream_replay import run_hil as run
    name=label or f"production_isolated_pidnet_{device.split(':')[0]}_mb{microbatch}_t{threads}"
    with IsolatedPidnetSearch(device=device,microbatch=microbatch,threads=threads,capture_outputs=True) as detector:
        return run(priority=priority,label=name,detector=detector,cpu_rescue=cpu_rescue,always_cpu=always_cpu,instrument=instrument)


if __name__=="__main__":
    _child()
