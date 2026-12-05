"""Hardware-signaled single-frame acquisition for the USB PCO panda camera."""
import ctypes as ct
import os
import struct
import time
from collections import deque
from statistics import median
from threading import current_thread, get_native_id

import numpy as np


class _GroupAffinity(ct.Structure):
    _fields_=[('mask',ct.c_size_t),('group',ct.c_ushort),('reserved',ct.c_ushort*3)]


class CapturePriority:
    """Request the Windows Capture task only for the lifetime of this thread's acquisition."""
    def __init__(self, enabled=True):
        self.handle=None
        self.pinned=False
        self.effective_affinity=None
        self.owner=get_native_id()
        if enabled and os.name=='nt':
            self._use_performance_cores()
            try:
                self.lib=ct.WinDLL('avrt',use_last_error=True)
                register=self.lib.AvSetMmThreadCharacteristicsW
                register.argtypes=[ct.c_wchar_p,ct.POINTER(ct.c_uint32)]
                register.restype=ct.c_void_p
                self.lib.AvRevertMmThreadCharacteristics.argtypes=[ct.c_void_p]
                if self.pinned:
                    priority=self.lib.AvSetMmThreadPriority
                    priority.argtypes=[ct.c_void_p,ct.c_int]
            except (OSError,AttributeError):
                return
            self.handle=register('Capture',ct.byref(ct.c_uint32()))
            if self.handle and self.pinned:
                # AVRT_PRIORITY_HIGH for acquisition and AVRT_PRIORITY_NORMAL for analysis.
                relative=1 if current_thread().name=='image_acquire_thread' else 0
                if not priority(self.handle,relative):
                    if self.lib.AvRevertMmThreadCharacteristics(self.handle):
                        self.handle=None
                        self.k.SetThreadAffinityMask(self.thread,self.pin_mask)
                        self.k.SetThreadPriority(self.thread,2)
                # MMCSS can widen the requested P-core affinity. Expose the actual group/mask.
                read_affinity=getattr(self.k,'GetThreadGroupAffinity',None)
                if read_affinity is not None:
                    read_affinity.argtypes=[ct.c_void_p,ct.POINTER(_GroupAffinity)]
                    current=_GroupAffinity()
                    if read_affinity(self.thread,ct.byref(current)):
                        self.effective_affinity=(current.group,current.mask)

    def _use_performance_cores(self):
        role=current_thread().name
        if role not in ('image_acquire_thread','HuntSomaFrames'):
            return False
        k=ct.WinDLL('kernel32',use_last_error=True)
        size=ct.c_uint32()
        k.GetCurrentProcess.restype=ct.c_void_p
        k.GetCurrentThread.restype=ct.c_void_p
        k.GetProcessAffinityMask.argtypes=[ct.c_void_p,ct.POINTER(ct.c_size_t),ct.POINTER(ct.c_size_t)]
        k.SetThreadAffinityMask.argtypes=[ct.c_void_p,ct.c_size_t]
        k.SetThreadAffinityMask.restype=ct.c_size_t
        k.GetThreadPriority.argtypes=[ct.c_void_p]
        k.SetThreadPriority.argtypes=[ct.c_void_p,ct.c_int]
        try:
            topology=k.GetSystemCpuSetInformation
        except AttributeError:
            return False
        topology.argtypes=[ct.c_void_p,ct.c_uint32,ct.POINTER(ct.c_uint32),ct.c_void_p,ct.c_uint32]
        topology(None,0,ct.byref(size),None,0)
        if not size.value:
            return False
        buf=ct.create_string_buffer(size.value)
        if not topology(buf,size.value,ct.byref(size),None,0):
            return False
        allowed=ct.c_size_t()
        system=ct.c_size_t()
        if not k.GetProcessAffinityMask(k.GetCurrentProcess(),ct.byref(allowed),ct.byref(system)):
            return False
        rows=[];offset=0
        while offset<size.value:
            length,kind=struct.unpack_from('<II',buf.raw,offset)
            if not length or offset+length>size.value:
                return False
            if kind==0 and length>=19:
                _,group,logical,core,_,_,efficiency=struct.unpack_from('<IHBBBBB',buf.raw,offset+8)
                if group==0 and allowed.value & (1<<logical):
                    rows.append((efficiency,core,logical))
            offset+=length
        if not rows or len({r[0] for r in rows})<2:
            return False
        best=max(r[0] for r in rows)
        first={}
        for efficiency,core,logical in sorted(rows):
            if efficiency==best:
                first.setdefault(core,logical)
        cores=[first[c] for c in sorted(first)]
        if len(cores)<6:
            return False
        chosen=cores[2:4] if role=='image_acquire_thread' else cores[-2:]
        self.k,self.thread=k,k.GetCurrentThread()
        self.old_priority=k.GetThreadPriority(self.thread)
        self.pin_mask=sum(1<<c for c in chosen)
        self.old_mask=k.SetThreadAffinityMask(self.thread,self.pin_mask)
        if not self.old_mask:
            return False
        if not k.SetThreadPriority(self.thread,2):
            k.SetThreadAffinityMask(self.thread,self.old_mask)
            return False
        self.pinned=True
        return True

    def close(self):
        if (self.handle or self.pinned) and get_native_id()!=self.owner:
            raise RuntimeError('Capture scheduling must be restored on its owning thread')
        if self.handle:
            if not self.lib.AvRevertMmThreadCharacteristics(self.handle):
                raise ct.WinError(ct.get_last_error())
            self.handle=None
        if self.pinned:
            self.k.SetThreadPriority(self.thread,self.old_priority)
            self.k.SetThreadAffinityMask(self.thread,self.old_mask)
            self.pinned=False


class EventBuffer:
    """One active camera transfer, one verified SDK completion event for each software trigger."""
    def __init__(self, cam, shape):
        self.cam=cam
        self.h,self.w=shape
        self.dll=cam.sdk.SC2_Cam
        self.handle=cam.sdk.camera_handle
        pointer=ct.POINTER
        handle=ct.c_void_p
        short,word,dword=ct.c_int16,ct.c_uint16,ct.c_uint32
        self.k=ct.WinDLL('kernel32',use_last_error=True)
        self.k.WaitForSingleObject.argtypes=[handle,dword]
        self.k.ResetEvent.argtypes=[handle]
        for name,args in dict(PCO_SetImageParameters=[handle,word,word,dword,handle,ct.c_int],
                PCO_AllocateBuffer=[handle,pointer(short),dword,pointer(pointer(word)),pointer(handle)],
                PCO_AddBufferEx=[handle,dword,dword,short,word,word,word],
                PCO_GetBufferStatus=[handle,short,pointer(dword),pointer(dword)],
                PCO_CancelImages=[handle],PCO_FreeBuffer=[handle,short]).items():
            getattr(self.dll,name).argtypes=args
        self.index=short(-1)
        self.pointer=pointer(word)()
        self.event=handle()
        self.sdk_status,self.driver_status=dword(),dword()
        self.count=0
        self.bounded_event_wait=False
        self._wait_samples=deque(maxlen=31)

    def _wait_for_image(self):
        wait = self.k.WaitForSingleObject
        if not self.bounded_event_wait:
            return wait(self.event, 300)
        start = time.perf_counter()
        if len(self._wait_samples) < 8:
            status = wait(self.event, 300)
        else:
            predicted = median(self._wait_samples)
            status = wait(self.event, max(0, int(1000*predicted-1.3)))
            if status == 258:  # WAIT_TIMEOUT
                stop = min(time.perf_counter()+.0025, start+predicted+.0007)
                while status == 258 and time.perf_counter() < stop:
                    status = wait(self.event, 0)
                if status == 258:
                    remaining = max(1, int(300-1000*(time.perf_counter()-start)))
                    status = wait(self.event, remaining)
        if status == 0:
            self._wait_samples.append(time.perf_counter()-start)
        return status

    def _call(self,name,*args):
        rc=getattr(self.dll,name)(self.handle,*args)
        if rc:
            raise RuntimeError(f'{name} failed 0x{rc & 0xffffffff:08x}')

    def start(self):
        self.cam.sdk.arm_camera()
        sizes = self.cam.sdk.get_sizes()
        if (sizes['x'], sizes['y']) != (self.w, self.h):
            raise RuntimeError("Armed PCO transfer size differs from the requested optical field")
        self._call('PCO_SetImageParameters',self.w,self.h,2,None,0)
        # Reserve a full sensor frame even across an SDK recorder-to-direct mode transition.
        # Keep the checked guard beyond transfer alignment, outside the visible image.
        pixels = self.w*self.h
        guard_offset = ((pixels+2047)//2048)*2048+4096
        capacity = max(guard_offset, int(sizes['x max'])*int(sizes['y max']))+4096
        self._call('PCO_AllocateBuffer',ct.byref(self.index),capacity*2,
                   ct.byref(self.pointer),ct.byref(self.event))
        storage = np.ctypeslib.as_array(self.pointer,shape=(capacity,))
        self.image = storage[:pixels].reshape(self.h,self.w)
        self.guard = storage[guard_offset:guard_offset+128]
        self.guard.fill(0xa55a)
        self.cam.sdk.set_recording_state('on')
        self.sensor_count=self.cam.sdk.get_sensor_signal_status()['image count']

    def snap(self):
        before=time.perf_counter()
        if not self.k.ResetEvent(self.event):
            raise ct.WinError(ct.get_last_error())
        self._call('PCO_AddBufferEx',0,0,self.index,self.w,self.h,16)
        trigger=time.perf_counter()
        if self.cam.sdk.force_trigger()['triggered']!='successful':
            raise RuntimeError('Camera declined direct transfer trigger')
        if self._wait_for_image()!=0:
            raise TimeoutError('No successful PCO SDK transfer completion event')
        ready=time.perf_counter()
        self._call('PCO_GetBufferStatus',self.index,ct.byref(self.sdk_status),ct.byref(self.driver_status))
        if self.driver_status.value or not (self.sdk_status.value & 0x8000):
            raise RuntimeError(f'PCO transfer failed {self.sdk_status.value:x} / {self.driver_status.value:x}')
        if not np.all(self.guard == 0xa55a):
            raise RuntimeError("PCO transfer wrote beyond the agreed active sensor field")
        current=self.cam.sdk.get_sensor_signal_status()['image count']
        if ((current-self.sensor_count) & 0xffffffff) != 1:
            raise RuntimeError(f'PCO sensor counter changed from {self.sensor_count} to {current}')
        self.sensor_count=current
        self.count+=1
        return self.image,before,trigger,ready

    def close(self):
        try:
            if self.cam.sdk.get_recording_state()['recording state']=='on':
                self.cam.sdk.set_recording_state('off')
        finally:
            if self.index.value>=0:
                # A failed cancellation can leave a live DMA request. Retain the SDK
                # allocation so shutdown can retry before any recorder is reconfigured.
                self._call('PCO_CancelImages')
                self._call('PCO_FreeBuffer',self.index)
                self.index.value=-1
