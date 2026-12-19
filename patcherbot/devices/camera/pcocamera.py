'''
Camera for a PCO Panda Camera
'''
import logging
import threading
import warnings

import numpy as np

from . import *
import pco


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

    def __init__(self, width: int = 1280, height: int = 1280, ring_buffer_images: int = 60):
        super().__init__()
        # One lock around every pco SDK call: the live-view thread, GUI/worker
        # threads and a fluorescence recording all read the camera.
        self._sdk_lock = threading.RLock()
        # Ring-buffer slots: at 20 fps, 60 slots give a recording 3 s of slack
        # (each slot is a full 1280 x 1280 16-bit image, ~3.3 MB of SDK memory).
        self.ring_buffer_images = int(ring_buffer_images)
        self._index_reads_ok = True  # False once ring-buffer index reads fail: use latest-image polling

        self.width = width # update superclass img width / height vars
        self.height = height
        self.auto_normalize = False

        #setup the pco camera for continuous streaming
        self.cam = pco.Camera()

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

        self.cam.record(number_of_images=self.ring_buffer_images, mode='ring buffer') #use "ring buffer" mode for continuous streaming from camera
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

    def set_exposure(self, value: float) -> None:
        with self._sdk_lock:
            self.cam.set_exposure_time(value / 1000)

    def get_exposure(self):
        '''return the exposure time of the camera in ms
        '''
        with self._sdk_lock:
            exposure = self.cam.get_exposure_time() # this is in seconds
        self.currExposure = exposure
        return exposure * 1000 #convert to ms

    def close(self):
        if self.cam:
            self.cam.stop()
            self.cam.close()

    def reset(self) -> None:
        self.cam.close()
        self.cam = pco.Camera()
        
        config = {'exposure time': 10e-3,
                    'roi': (0, 0, 2048, 2048),
                    'timestamp': 'off',
                    'pixel rate': 500_000_000,
                    'trigger': 'auto sequence',
                    'acquire': 'auto',
                    'metadata': 'on',
                    'binning': (1, 1)}
        self.cam.configuration = config

        self.cam.record(number_of_images=self.ring_buffer_images, mode='ring buffer')
        self.cam.wait_for_first_image()

    def normalize(self, img = None) -> None:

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

    def unnormalize(self, img = None) -> None:
        if not self.auto_normalize:
            print("UNNORMALIZING")
        self.lowerBound = 0
        self.upperBound = 255

    def autonormalize(self,flag = None):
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
        try:
            with self._sdk_lock:
                self.frameno = self.cam.rec.get_status()['dwProcImgCount']
                # this is the line that is causing an error if pco <= 2.1.2
                img, meta = self.cam.image(image_number=PcoCamera.PCO_RECORDER_LATEST_IMAGE)
            self.lastFrame = img
            # logging.debug(f"Got image from camera: {datetime.now()}")
            # print(meta)
        except Exception as e:
            print(f"ERROR in get_16bit_image: {e}")
            return self.lastFrame # there was an error grabbing the most recent frame

        return img

    def read_new_frames(self, last_number=None):
        '''Every frame recorded after frame number ``last_number``, oldest first,
        as [(frame_number, uint16 image)], read from the ring buffer.

        Frame n (1-based count, dwProcImgCount) sits in slot (n - 1) % slots.
        If more than ``ring_buffer_images`` frames arrived since the last call,
        the oldest were overwritten: only the newest are returned, and the gap
        in the numbers marks the loss. If index reads fail (older pco, or the
        SDK's own image number disagrees with the slot arithmetic), this falls
        back for good to latest-image polling (Camera.read_new_frames), which
        loses frames between calls but stays correct.
        '''
        if not self._index_reads_ok:
            return super().read_new_frames(last_number)
        with self._sdk_lock:
            count = int(self.cam.rec.get_status()['dwProcImgCount'])
            if last_number is None:
                last_number = count - 1  # start: just the newest frame
            first = max(int(last_number) + 1, count - self.ring_buffer_images + 1, 1)
            frames = []
            try:
                for number in range(first, count + 1):
                    img, meta = self.cam.image(image_number=(number - 1) % self.ring_buffer_images)
                    sdk_number = (meta or {}).get('recorder image number') if isinstance(meta, dict) else None
                    if sdk_number is not None and int(sdk_number) != number:
                        raise RuntimeError(f"slot for frame {number} holds frame {sdk_number}")
                    frames.append((number, img))
            except Exception as exc:
                logging.warning("PcoCamera: ring-buffer index reads unavailable (%s); "
                                "recording falls back to latest-image polling", exc)
                self._index_reads_ok = False
                return super().read_new_frames(last_number)
        return frames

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
