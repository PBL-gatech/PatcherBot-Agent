"""Reuse uncompressed PCO recorder buffers for a single-owner physical acquisition stream."""
import ctypes as C
import numpy as np


class PcoFrameBuffer:
    def __init__(self, recorder, shape):
        self.recorder = recorder
        height,width = shape
        self.pixels = np.empty((height,width),dtype=np.uint16)
        self.count = C.c_uint32()
        self.frame_id = C.c_uint32()
        self.running = C.c_bool()
        self.error = C.c_uint32()
        self.status_outputs = [self.running,C.c_bool(),self.error,self.count,C.c_uint32(),C.c_bool(),
                               C.c_bool(),C.c_uint32(),C.c_uint32()]
        self._status = C.WINFUNCTYPE(C.c_int,C.c_void_p,C.c_void_p,*([C.c_void_p]*9))(
            ("PCO_RecorderGetStatus",recorder.PCO_Recorder))
        self._status_args = [recorder.recorder_handle,recorder.camera_handle,
                             *(C.byref(v) for v in self.status_outputs)]
        self._copy = C.WINFUNCTYPE(C.c_int,C.c_void_p,C.c_void_p,C.c_uint32,
                                   C.c_uint16,C.c_uint16,C.c_uint16,C.c_uint16,
                                   C.c_void_p,C.c_void_p,C.c_void_p,C.c_void_p)(
            ("PCO_RecorderCopyImage",recorder.PCO_Recorder))
        self._copy_args = (recorder.recorder_handle,recorder.camera_handle,0xffffffff,1,1,width,height,
                           self.pixels.ctypes.data,C.byref(self.frame_id))
        self.metadata = None

    def ready_count(self):
        error = self._status(*self._status_args)
        if error or self.error.value:
            raise RuntimeError(f"PCO recorder status error {error or self.error.value:#x}")
        return self.count.value

    def read_latest(self):
        if self.metadata is None:
            h,w=self.pixels.shape
            first=self.recorder.copy_image(0xffffffff,1,1,w,h)
            argtypes=self.recorder.PCO_Recorder.PCO_RecorderCopyImage.argtypes
            self.metadata=argtypes[-2]._type_()
            self.timestamp=argtypes[-1]._type_()
            self.metadata.wSize=C.sizeof(self.metadata)
            self.timestamp.wSize=C.sizeof(self.timestamp)
            self._copy_args += (C.byref(self.metadata),C.byref(self.timestamp))
            return first['recorder image number'],np.asarray(first['image']).reshape(h,w)
        error=self._copy(*self._copy_args)
        if error:
            raise RuntimeError(f"PCO recorder frame copy error {error:#x}")
        return self.frame_id.value,self.pixels

