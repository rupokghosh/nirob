"""Compare the four modes on saved recordings.

    python compare.py          the recordings in samples/
    python compare.py mine     another folder of recordings

check.py makes the recordings: the mouth pictures (NAME.npy), the sound if it was recorded in
whisper mode (NAME.wav), and a line in said.txt with the sentence that was said. Here every
mode gives its best answer for every recording, and an answer is scored by how many of its
words are wrong. Whisper mode is scored only on the recordings that have sound.

Jev and the speech service are paid by the request: this sends one request per recording.
"""
import os
import sys
import wave

import numpy as np

from nirob import settings
from nirob.tool import Tool

MODES = ("lips", "lips+jev", "lips+llm", "whisper")


def plain(text):
    """Lowercase words without punctuation, so "How are you?" and "how are you" count as equal."""
    return "".join(ch for ch in text.lower() if ch.isalnum() or ch in " '").split()


def wrong(said, got):
    """How many words must be changed, added or removed to turn got into said."""
    a, b = plain(said), plain(got)
    row = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        corner, row[0] = row[0], i
        for j, y in enumerate(b, 1):
            corner, row[j] = row[j], min(row[j] + 1, row[j - 1] + 1, corner + (x != y))
    return row[-1]


def recordings(folder):
    """[(name, sentence, mouth pictures, sound or None)]"""
    clips = []
    for line in open(os.path.join(folder, "said.txt")):
        name, said = line.rstrip("\n").split("\t")
        if not said or not os.path.exists(os.path.join(folder, name + ".npy")):
            continue
        sound = None
        if os.path.exists(os.path.join(folder, name + ".wav")):
            with wave.open(os.path.join(folder, name + ".wav")) as file:
                sound = np.frombuffer(file.readframes(file.getnframes()), dtype=np.int16)
        clips.append((name, said, np.load(os.path.join(folder, name + ".npy")), sound))
    return clips


def compare(folder):
    clips = recordings(folder)
    tool, table = Tool(), []
    for mode in MODES:
        tool.set_mode(mode)
        print(f"\n{mode}")
        count = words = errors = 0
        for name, said, crops, sound in clips:
            if mode == "whisper" and sound is None:
                continue
            got = tool.decide(crops, sound, careful=False).text
            count, words, errors = count + 1, words + len(plain(said)), errors + wrong(said, got)
            print(f"  {name}  {wrong(said, got):2} of {len(plain(said)):2} wrong  {' '.join(plain(got))}")
        table.append((mode, count, words, errors))
    print(f"\n{'mode':10} {'recordings':>10} {'words':>6} {'wrong':>6} {'word error':>11}")
    for mode, count, words, errors in table:
        print(f"{mode:10} {count:10} {words:6} {errors:6} {errors / max(words, 1):11.0%}")


if __name__ == "__main__":
    compare(os.path.join(settings.ROOT, sys.argv[1] if len(sys.argv) > 1 else "samples"))
