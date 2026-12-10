"""Everything between pressing the key and having a sentence, in any of the four modes. The
Mac app (app.py), the terminal test (check.py) and the comparison (compare.py) all use this."""
import math
import os
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass

os.environ.setdefault("GLOG_minloglevel", "3")
os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")

import numpy as np

from nirob import settings
from nirob.camera import Camera
from nirob.judges import Picker
from nirob.lipreader import LipReader
from nirob.mouth import MouthCropper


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

    def set_mode(self, mode):
        """Choose how a recording becomes text: "lips", "lips+jev", "lips+llm" or "whisper"."""
        self.picker = Picker(mode)  # whisper mode has no judges: the lips only check there
        if mode == "whisper" and self.hearer is None:
            from nirob.hear import Hearer
            from nirob.mic import Mic
            self.hearer, self.mic = Hearer(), Mic()
        settings.MODE = mode
        if self.mic:
            self.mic.open() if mode == "whisper" and self.camera.on else self.mic.close()

    def wake(self):
        """Camera on, and in whisper mode the microphone too. Raises RuntimeError when no
        camera gives a picture (for example before macOS has allowed the camera)."""
        self.camera.open()
        if settings.MODE == "whisper":
            self.mic.open()

    def sleep(self):
        """Camera and microphone off."""
        self.camera.close()
        if self.mic:
            self.mic.close()

    def start(self):
        self.camera.start()
        if settings.MODE == "whisper":
            self.mic.start()
            self.pool.submit(self.hearer.connect)  # the line to the speech service opens while you speak

    def stop(self):
        """Returns the recording: (what the camera saw, what the microphone heard or None)."""
        looks = self.camera.stop()
        return looks, (self.mic.stop() if settings.MODE == "whisper" else None)

    def understand(self, looks, sound):
        """From what the camera saw (and the microphone heard) to a Result."""
        return self.decide(self.cropper.crops(looks) if len(looks) >= settings.MIN_FRAMES else None, sound)

    def decide(self, crops, sound=None, careful=True):
        """crops: the mouth pictures, or None. sound: the recording in whisper mode.
        careful=False gives the mode's best answer even when it is not sure (for compare.py)."""
        result, started = Result(crops=crops), time.monotonic()
        whisper = settings.MODE == "whisper"
        # The speech service answers over the internet; let it work while the lips are read here.
        listening = self.pool.submit(self.hearer.hear, sound) if whisper and sound is not None and len(sound) else None
        if crops is not None:
            result.guesses = self.reader.read(crops)
        result.lip_seconds = time.monotonic() - started
        if listening:
            try:
                result.heard = listening.result()
            except Exception as problem:
                print(f"(the speech service did not answer: {problem})")
        result.loud = self.mic.level if whisper else None
        result.text, result.source = self.trust(result), "heard"
        # Lips alone are often wrong. In whisper mode they are typed only when they read the clip well;
        # typing nothing is better than typing a sentence you did not say.
        needed = (settings.SURE_CONFIDENCE if whisper else settings.MIN_CONFIDENCE) if careful else -math.inf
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
            needed = settings.SURE_CONFIDENCE if settings.MODE == "whisper" else settings.MIN_CONFIDENCE
            print(f"  lips confidence {confidence(result.guesses):.2f} (lips alone are typed from {needed})")
    if result.heard:
        sure = sum(sure for _, sure in result.heard) / len(result.heard)
        fits = "" if result.heard_fit is None else f"   (the kept words fit the lips: {result.heard_fit:.2f})"
        print(f"  heard {sure:7.2f}  {' '.join(word for word, _ in result.heard)}{fits}")
    elif settings.MODE == "whisper":
        print(f"  heard nothing (microphone level {result.loud or 0:.3f} of 1)")
    print(f"  TYPED ({result.source}): {result.text}" if result.text else "  Not sure, nothing typed.")
