'''
Camera for a PCO Panda Camera
'''
import numpy as np

from . import *
import warnings
from .pco_panda import PandaCamera


try:
    import cv2
except ImportError:
    warnings.warn('OpenCV is not installed.')

# ? See __init__.py for the following line
# __all__ = ['PcoCamera']


class PcoCamera(Camera):
    '''A camera class for the PCO Panda microscope camera.
       more info on the camera can be found here: https://www.pco.de/fileadmin/fileadmin/user_upload/pco-manuals/pco.panda_manual.pdf
    '''

    PCO_RECORDER_LATEST_IMAGE = 0xFFFFFFFF

    def __init__(self, width: int = 1280, height: int = 1280, soma_exposure_ms=None,
                 soma_binning=(1, 1), soma_direct_transfer=True, soma_frame_period_ms=0., soma_shift_roi_profile=None, soma_bounded_event_wait=False):
        super().__init__()

        self.width = width # update superclass img width / height vars
        self.height = height
        self.auto_normalize = False
        self._soma_capture = None
        self._shift_roi_lease = None
        self.soma_shift_roi_profile = soma_shift_roi_profile
        self.soma_exposure_ms = soma_exposure_ms
        self.soma_binning = tuple(soma_binning)
        self.soma_direct_transfer = bool(soma_direct_transfer)
        self.soma_frame_period_ms = soma_frame_period_ms
        self.soma_bounded_event_wait = bool(soma_bounded_event_wait)

        #setup the pco camera for continuous streaming
        self.cam = PandaCamera()

        print(f"CAMERA {self.cam}")

        # self.ca .sdk.set_timestamp_mode('binary & ascii')
        config = {'exposure time': 20e-3,
                    'roi': (385, 385, 1664, 1664),
                    'timestamp': 'off',
                    'trigger': 'auto sequence',
                    'acquire': 'auto',
                    'metadata': 'on',
                    'binning': (1, 1)}

        self.cam.configuration = config

        self.cam.record(number_of_images = 10, mode='ring buffer') #use "ring buffer" mode for continuous streaming from camera
        self.cam.wait_for_first_image()

        self.frameno = None

        self.currExposure = 0

        self.upperBound = 255
        self.lowerBound = 0

        self.last_frame_time = None
        self.fps = 0
        self.lastFrame = None



        self.normalize() #normalize image on startup

        self.start_acquisition() #start thread that updates camera gui

    def snap_soma_frame(self):
        if self.soma_exposure_ms is None:
            raw, processed = self.snap()
            return raw, processed, None
        if self._soma_capture is None:
            from .soma_capture import PcoSomaCapture
            capture = PcoSomaCapture(self, self.soma_exposure_ms, self.soma_binning)
            self._soma_capture = capture
            try:
                capture.start()
            except Exception:
                self._soma_capture = None
                raise
        try:
            raw, timing = self._soma_capture.snap()
        except Exception:
            self.end_soma_capture()
            raise
        self.frameno = timing["source_frame_number"]
        return raw, self.preprocess(raw), timing

    def open_shift_roi(self, callback, center, stationary):
        from .soma_roi import open_shift_roi
        return open_shift_roi(self, callback, center, stationary)

    def snap_private_soma_frame(self, frame_id, retrieval_qpc):
        from .soma_roi import capture_private
        return capture_private(self, frame_id, retrieval_qpc)

    def _copy_for_display(self, input_img):
        capture = getattr(self, "_soma_capture", None)
        if capture is not None:
            return capture.copy_for_display(input_img)
        return super()._copy_for_display(input_img)

    def end_soma_capture(self):
        self.require_wide_field()
        self._shift_roi_lease = None
        if self._soma_capture is not None:
            self._soma_capture.restore()
            self._soma_capture = None

    def set_exposure(self, value: float) -> None:
        self.require_wide_field()
        capture = self._soma_capture
        if capture is None:
            self.cam.set_exposure_time(value / 1000)
        else:
            capture.request_exposure(value)

    def get_exposure(self):
        '''return the exposure time of the camera in ms
        '''
        capture = getattr(self, "_soma_capture", None)
        if capture is not None and capture._wide_sensor is not None:
            return capture._wide_sensor[3] * 1000  # live UI reports the public acquisition profile
        exposure = self.cam.get_exposure_time() # this is in seconds
        self.currExposure = exposure
        return exposure * 1000 #convert to ms

    def close(self):
        self.stop_acquisition()
        if self._acquisition_thread is not None and self._acquisition_thread.is_alive():
            self._acquisition_thread.join(timeout=5)
            if self._acquisition_thread.is_alive():
                raise RuntimeError("Camera acquisition thread did not stop")
        if self.cam:
            self.cam.stop()
            self.cam.close()

    def reset(self) -> None:
        self.cam.close()
        self.cam = PandaCamera()
        
        config = {'exposure time': 10e-3,
                    'roi': (0, 0, 2048, 2048),
                    'timestamp': 'off',
                    'pixel rate': 500_000_000,
                    'trigger': 'auto sequence',
                    'acquire': 'auto',
                    'metadata': 'on',
                    'binning': (1, 1)}
        self.cam.configuration = config

        self.cam.record(number_of_images=10, mode='ring buffer')
        self.cam.wait_for_first_image()

    def normalize(self, img = None) -> None:
        self.require_wide_field()

        if not self.auto_normalize:
            print("NORMALIZING")   

        # print(f"BEFORE IMAGE: {img}")
        if img is None:
            img = self.get_16bit_image()
            # print(f"IMAGE after get_16bit_image: {img}")
            # print(type(img))
        if img is None:
            return
        # print(f"AFTER IMAGE: {img}")
        #is there a better way to do this?
        #maybe 2 stdevs instead?
        self.lowerBound = img.min()
        self.upperBound = img.max()
        capture = getattr(self, '_soma_capture', None)
        if capture is not None:
            capture.set_bounds(float(self.lowerBound),float(self.upperBound))

    def unnormalize(self, img = None) -> None:
        self.require_wide_field()
        if not self.auto_normalize:
            print("UNNORMALIZING")
        self.lowerBound = 0
        self.upperBound = 255
        capture = getattr(self, '_soma_capture', None)
        if capture is not None:
            capture.set_bounds(0.,255.)

    def autonormalize(self,flag = None):
        self.require_wide_field()
        self.auto_normalize = flag
        return self.auto_normalize

    def get_frame_no(self) -> int:
        return self.frameno
        
    def get_16bit_image(self) -> np.ndarray:
        '''get a 16 bit color image from the camera (no normalization)
           this compares to raw_snap which returns a 8 bit image with normalization
        '''
        # if self.frameno == self.cam.rec.get_status()['dwProcImgCount'] and self.lastFrame is not None:
        #     return self.lastFrame
        # else:
        # print('-----get 16 bit image----- PcoCamera.py')
        capture = getattr(self, '_soma_capture', None)
        if capture is not None:
            self.require_wide_field()
            return capture.latest_native16()
        self.frameno = self.cam.rec.get_status()['dwProcImgCount']
        # self.get_frame_rate()
        
        try:
            # print(f"IMAGE NUMBER: {PcoCamera.PCO_RECORDER_LATEST_IMAGE}")
            # img, meta = self.cam.image(PcoCamera.PCO_RECORDER_LATEST_IMAGE)
            # this is the line that is causing an error if pco <= 2.1.2
            img, meta = self.cam.image(image_number=PcoCamera.PCO_RECORDER_LATEST_IMAGE)
            self.lastFrame = img
            # logging.debug(f"Got image from camera: {datetime.now()}")
            # print(meta)
        except Exception as e:
            print(f"ERROR in get_16bit_image: {e}")
            return self.lastFrame # there was an error grabbing the most recent frame

        return img

    def raw_snap(self):
        '''
        Returns the current image (8 bit color, with normalization).
        This is a blocking call (wait until next frame is available)
        '''
        img = self.get_16bit_image()

        if self.auto_normalize:
            # print("AutoNormalizing")
            self.normalize(img)

        if img is None:
            return None

        # apply upper / lower bounds (normalization)
        span = np.maximum(self.upperBound - self.lowerBound, 1)  # Avoid division by zero

        img = np.clip((img.astype(np.float32) - self.lowerBound) / span * 255, 0, 255).astype(np.uint8)

        # # resize if needed
        # if self.width != None and self.height != None:
        #     img = cv2.resize(img, (self.width, self.height), interpolation = cv2.INTER_LINEAR)

        return img
