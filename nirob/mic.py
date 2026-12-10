"""The microphone, used only in whisper mode. Like the camera it stays on while the tool is
awake and keeps the last moment ready, so a recording includes the start of the sentence.
Nothing is stored or sent unless a recording is running."""
import collections
import threading

import numpy as np
import sounddevice

from nirob import settings

BLOCK = settings.MIC_RATE // 10  # the microphone hands over a tenth of a second at a time


class Mic:
    def __init__(self):
        self.recording = False
        self.blocks = []
        self.recent = collections.deque(maxlen=round(settings.HEAD_SECONDS * 10) + 1)
        self.lock = threading.Lock()
        self.stream = None
        self.name = ""    # which microphone is in use
        self.level = 0.0  # how loud the last recording was; 1.0 is the loudest the microphone can record

    def open(self):
        if self.stream is None:
            # Ask the Mac again which microphones exist, so headphones connected since last time are found.
            sounddevice._terminate(), sounddevice._initialize()
            self.name = sounddevice.query_devices(kind="input")["name"]  # the Mac's current input
            self.stream = sounddevice.InputStream(samplerate=settings.MIC_RATE, channels=1, dtype="float32",
                                                  blocksize=BLOCK, callback=self._hear)
            self.stream.start()

    def close(self):
        if self.stream is not None:
            self.stream.close()
            self.stream = None
        with self.lock:
            self.recording = False
            self.recent.clear()

    def _hear(self, block, frames, when, status):
        with self.lock:
            (self.blocks if self.recording else self.recent).append(block[:, 0].copy())

    def start(self):
        with self.lock:
            if not self.recording:
                self.blocks, self.recording = list(self.recent), True
                self.recent.clear()

    def stop(self):
        """Stop recording and return the sound: 16-bit samples, made as loud as they can go.
        A whisper is faint, and the speech service hears a louder copy better."""
        with self.lock:
            self.recording, blocks = False, self.blocks
        if not blocks:
            return np.zeros(0, dtype=np.int16)
        sound = np.concatenate(blocks)[: int((settings.MAX_SECONDS + 1) * settings.MIC_RATE)]
        self.level = float(np.abs(sound).max())
        return (sound / max(self.level, 1e-4) * 0.9 * 32767).astype(np.int16)
