"""Short camera polls on Windows without altering the process-wide timer resolution."""
import ctypes
import os
import time


class CameraPoll:
    def __init__(self, seconds=.00025):
        self.seconds = seconds
        self.handle = None
        if os.name == "nt":
            kernel = ctypes.WinDLL("kernel32", use_last_error=True)
            kernel.CreateWaitableTimerExW.argtypes = [ctypes.c_void_p, ctypes.c_wchar_p, ctypes.c_ulong, ctypes.c_ulong]
            kernel.CreateWaitableTimerExW.restype = ctypes.c_void_p
            kernel.SetWaitableTimer.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_longlong), ctypes.c_long,
                                                ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int]
            kernel.WaitForSingleObject.argtypes = [ctypes.c_void_p, ctypes.c_ulong]
            kernel.CloseHandle.argtypes = [ctypes.c_void_p]
            self.kernel = kernel
            self.handle = kernel.CreateWaitableTimerExW(None, None, 2, 0x1f0003)
            self.interval = ctypes.c_longlong(-max(1, round(seconds*1e7)))

    def wait(self):
        self.wait_for(self.seconds)

    def wait_for(self,seconds):
        if seconds<=0:
            return
        if self.handle is None:
            time.sleep(seconds)
            return
        self.interval.value=-max(1,round(seconds*1e7))
        if not self.kernel.SetWaitableTimer(self.handle, ctypes.byref(self.interval), 0, None, None, 0):
            raise ctypes.WinError(ctypes.get_last_error())
        if self.kernel.WaitForSingleObject(self.handle, 100) != 0:
            raise RuntimeError("Camera polling timer failed to signal")

    def close(self):
        if self.handle is not None:
            self.kernel.CloseHandle(self.handle)
            self.handle = None

