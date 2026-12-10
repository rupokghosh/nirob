"""Everything between pressing the key and having a sentence. The Mac app (app.py) and the
terminal test (check.py) both use this."""
import math
import os
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass

os.environ.setdefault("GLOG_minloglevel", "3")
os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")

import numpy as np

import settings
from camera import Camera
from lipreader import LipReader
from mouth import MouthCropper
from pick import Picker


def confidence(guesses):
    """The lip reader's score for its best guess, per word. Near 0 means sure. The end of the
    sentence counts as one more word, which keeps short sentences from looking unsure."""
    sentence, score = guesses[0]
    return score / (len(sentence.split()) + 1)


def clipboard():
    return subprocess.run(["pbpaste"], capture_output=True, text=True).stdout.strip()


@dataclass
class Result:
    crops: np.ndarray = None  # the mouth pictures, or None when no face was seen
    guesses: tuple = ()       # the lip reader's guesses: (sentence, score), best first
    heard: tuple = ()         # whisper mode: (word, confidence) for each word the speech service heard
    heard_fit: float = None   # how well the kept heard words fit the lips (same scale as the guesses' scores)
    loud: float = None        # whisper mode: how loud the recording was, 1.0 is the loudest the microphone can record
    text: str = ""            # what to type; empty when the tool is not sure
    source: str = ""          # where the text came from: "heard" or "lips"
    lip_seconds: float = 0.0
    all_seconds: float = 0.0


class Tool:
    def __init__(self):
        self.cropper = MouthCropper()
        self.camera = Camera(self.cropper.look)
        self.reader = LipReader()
        self.mic = self.hearer = None
        self.pool = ThreadPoolExecutor(1)
        self.set_mode(settings.MODE)
        self.set_whisper(settings.WHISPER)

    def set_mode(self, mode):
        """Choose the helpers: "lips", "llm", "jev" or "jev+llm"."""
        self.picker = Picker(mode)
        settings.MODE = mode

    def set_whisper(self, on):
        if on and self.hearer is None:
            from hear import Hearer
            from mic import Mic
            self.hearer, self.mic = Hearer(), Mic()
        settings.WHISPER = on
        if self.mic:
            self.mic.open() if on and self.camera.on else self.mic.close()

    def wake(self):
        """Camera on, and in whisper mode the microphone too. Raises RuntimeError when no
        camera gives a picture (for example before macOS has allowed the camera)."""
        self.camera.open()
        if settings.WHISPER:
            self.mic.open()

    def sleep(self):
        """Camera and microphone off."""
        self.camera.close()
        if self.mic:
            self.mic.close()

    def start(self):
        self.camera.start()
        if settings.WHISPER:
            self.mic.start()
            self.pool.submit(self.hearer.connect)  # the line to the speech service opens while you speak

    def stop(self):
        """Returns the recording: (what the camera saw, what the microphone heard or None)."""
        looks = self.camera.stop()
        return looks, (self.mic.stop() if settings.WHISPER else None)

    def understand(self, looks, sound):
        result, started = Result(), time.monotonic()
        # The speech service answers over the internet; let it work while the lips are read here.
        listening = self.pool.submit(self.hearer.hear, sound) if sound is not None and len(sound) else None
        if len(looks) >= settings.MIN_FRAMES:
            result.crops = self.cropper.crops(looks)
        if result.crops is not None:
            result.guesses = self.reader.read(result.crops)
        result.lip_seconds = time.monotonic() - started
        if listening:
            try:
                result.heard = listening.result()
            except Exception as problem:
                print(f"(the speech service did not answer: {problem})")
        result.loud = self.mic.level if sound is not None else None
        result.text, result.source = self.trust(result), "heard"
        # Lips alone are often wrong. In whisper mode they are typed only when they read the clip well;
        # typing nothing is better than typing a sentence you did not say.
        needed = settings.SURE_CONFIDENCE if settings.WHISPER else settings.MIN_CONFIDENCE
        if not result.text and result.guesses and confidence(result.guesses) >= needed:
            context = clipboard() if settings.CLIPBOARD_AS_CONTEXT else ""
            result.text, result.source = self.picker.pick(result.guesses, context)[0][0], "lips"
        result.all_seconds = time.monotonic() - started
        return result

    def trust(self, result):
        """Which heard words should be typed? Returns them as text, or "" for none.

        The microphone also hears a voice next to you, and a faint whisper can make the speech
        service invent words, so heard words must fit the lips too. Every run of heard words
        gets a total: how well it fits the video, plus a bonus per word for how sure the
        service is. The best run is typed if its total beats the lips' own best guess."""
        heard = result.heard
        if not heard:
            return ""
        if not result.guesses:  # no lips to compare with
            return " ".join(word for word, _ in heard) if min(sure for _, sure in heard) >= 0.9 else ""
        plain = ["".join(ch for ch in word.lower() if ch.isalpha() or ch == "'") for word, _ in heard]
        # The service is often 99.99% sure of a word, also of words someone else said, so its
        # confidence counts as 95% at most. Otherwise sureness alone would outvote the lips.
        bonus = [math.log(sure) - math.log(1 - sure) for sure in (min(max(sure, 0.01), 0.95) for _, sure in heard)]

        def best(runs, weight):
            fits = self.reader.fits([" ".join(plain[a:b]) for a, b in runs])
            totals = [fit + weight * sum(bonus[a:b]) for fit, (a, b) in zip(fits, runs)]
            top = max(range(len(runs)), key=totals.__getitem__)
            return runs[top], fits[top], totals[top]

        count = len(heard)
        if confidence(result.guesses) >= settings.SURE_CONFIDENCE:
            # The lips read this clip well, so they may cut words that were not on them:
            # first find where your words start, then where they end.
            weight = settings.WEIGHT_HEARD_SURE
            (start, _), _, _ = best([(a, count) for a in range(count)], weight)
            runs = [(start, b) for b in range(start + 1, count + 1)]
        else:
            # Lips that read badly cannot tell your words from someone else's: all or nothing.
            weight, runs = settings.WEIGHT_HEARD, [(0, count)]
        (a, b), result.heard_fit, total = best(runs, weight)
        return " ".join(word for word, _ in heard[a:b]) if total > result.guesses[0][1] else ""


def report(result):
    if result.crops is None:
        print("No face seen, or the recording was too short.")
    else:
        print(f"{len(result.crops) / 25:.1f}s of video | lips {result.lip_seconds:.2f}s | everything {result.all_seconds:.2f}s")
        for sentence, score in result.guesses[:3]:
            print(f"  lips  {score:7.2f}  {sentence}")
        if result.guesses:
            needed = settings.SURE_CONFIDENCE if settings.WHISPER else settings.MIN_CONFIDENCE
            print(f"  lips confidence {confidence(result.guesses):.2f} (lips alone are typed from {needed})")
    if result.heard:
        sure = sum(sure for _, sure in result.heard) / len(result.heard)
        fits = "" if result.heard_fit is None else f"   (the kept words fit the lips: {result.heard_fit:.2f})"
        print(f"  heard {sure:7.2f}  {' '.join(word for word, _ in result.heard)}{fits}")
    elif settings.WHISPER:
        print(f"  heard nothing (microphone level {result.loud or 0:.3f} of 1)")
    print(f"  TYPED ({result.source}): {result.text}" if result.text else "  Not sure, nothing typed.")
