"""The webcam. While it is on, a recording starts the instant the key goes down, and even a
little before: the last few frames are always kept ready. Frames come back at the 25 per
second the lip reader was trained on."""
import collections
import threading
import time

import cv2

from nirob import settings


class Camera:
    def __init__(self, look):
        """look: called on every recorded frame; its result is what gets stored."""
        self.look = look
        self.on = False         # is the camera switched on?
        self.live = False       # True once real pictures are arriving
        self.recording = False
        self.shots = []
        self.rate = 0.0         # frames per second the camera really gave in the last recording
        self.recent = collections.deque(maxlen=round(settings.HEAD_SECONDS * 30))  # frames from just before the key press
        self.index = settings.CAMERA_INDEX
        self.device = None
        self.gate = threading.Lock()  # held while the device is read or let go
        self.lock = threading.Lock()  # guards the recording
        threading.Thread(target=self._run, daemon=True).start()

    def open(self):
        """Switch the camera on. The first time, call this on the main thread: macOS only asks
        for camera permission there. Raises RuntimeError when no camera gives a picture."""
        if self.on:
            return
        device = self._find() if self.index is None else self._device(self.index)
        if device is None:
            raise RuntimeError("The camera did not open. Allow it under System Settings > Privacy & Security > Camera.")
        self.device, self.on = device, True

    def _device(self, index):
        device = cv2.VideoCapture(index, cv2.CAP_AVFOUNDATION)
        if not device.isOpened():
            return None
        device.set(cv2.CAP_PROP_FRAME_WIDTH, settings.CAMERA_WIDTH)
        device.set(cv2.CAP_PROP_FRAME_HEIGHT, settings.CAMERA_HEIGHT)
        device.read()  # the first picture has to be asked for on this (the main) thread, or none ever come
        return device

    def close(self):
        """Switch the camera off (its light goes out)."""
        self.on = False  # the reading loop stops asking for frames
        with self.gate:
            if self.device is not None:
                self.device.release()
            self.device = None
        with self.lock:
            self.live = self.recording = False
            self.recent.clear()

    def _find(self):
        """Try each camera and keep the first that shows a real picture. A phone used as a
        camera shows black while it lies flat, and it is often first in the list. The chosen
        camera stays open."""
        opened = False
        for index in range(4):
            device = self._device(index)
            if device is None:
                continue
            opened, light = True, 0.0
            for _ in range(25):  # the first frames are dark while the camera adjusts
                ok, frame = device.read()
                light = float(frame.mean()) if ok else light
            print(f"camera {index}: brightness {light:.0f} of 255")
            if light > 12:
                self.index = index
                return device
            device.release()
        if opened:
            raise RuntimeError("Every camera shows a black picture. Is the camera covered, or is the room dark?")
        raise RuntimeError("No camera opened. Allow it under System Settings > Privacy & Security > Camera.")

    def _run(self):
        while True:
            if not self.on:
                time.sleep(0.05)
                continue
            with self.gate:
                ok, frame = self.device.read() if self.device is not None else (False, None)
            now = time.monotonic()
            if not ok or (not self.live and frame[::16, ::16].mean() < 12):
                continue  # a camera that was just switched on sends a few black frames first
            with self.lock:
                self.live = self.on
                if not self.recording:
                    self.recent.append((now, frame))
                elif now - self.began < settings.MAX_SECONDS:
                    while self.recent:
                        moment, earlier = self.recent.popleft()
                        self.shots.append((moment, self.look(earlier)))
                    self.shots.append((now, self.look(frame)))

    def start(self):
        with self.lock:
            if not self.recording:
                self.recording, self.began, self.shots = True, time.monotonic(), []

    def stop(self):
        """Stop recording and return what look() stored, evenly spaced at 25 frames per second."""
        time.sleep(settings.TAIL_SECONDS)  # people release the key a little before the mouth stops
        with self.lock:
            self.recording, shots = False, self.shots
        if len(shots) < 2:
            return []
        first, last = shots[0][0], shots[-1][0]
        self.rate = (len(shots) - 1) / (last - first)
        out, j = [], 0
        for k in range(int((last - first) * 25) + 1):
            moment = first + k / 25
            while j + 1 < len(shots) and abs(shots[j + 1][0] - moment) <= abs(shots[j][0] - moment):
                j += 1
            out.append(shots[j][1])
        return out
