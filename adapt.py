"""Teach the lip reader your own mouth, step 2: train it on the recordings from teach.py.

    python adapt.py

Every fifth recording is kept aside as a test. The lip reader trains on the rest, and after
each round it reads the test recordings. The best version is saved to models/mine.pth, but
only if it reads the test better than the lip reader you started with. The tool uses that
file from then on. Delete the file to go back.

Only the parts that look at the video are trained. The part that writes English is left
alone, so the lip reader cannot simply learn the practice sentences by heart.
"""
import os
import random

import numpy as np
import torch
import torch.nn.functional as F

import settings
from lipreader import BLANK, END, LipReader
from teach import FOLDER, recordings

ROUNDS = 8       # times the lip reader goes through all training recordings
RATE = 2e-5      # size of each correction; small, because the lip reader already knows a lot
TOGETHER = 4     # recordings looked at before each correction
TEST_EVERY = 5   # every fifth recording is test only


def wrong(said, got):
    """How many words must be changed, added or removed to turn got into said."""
    a, b = said.split(), got.split()
    row = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        corner, row[0] = row[0], i
        for j, y in enumerate(b, 1):
            corner, row[j] = row[j], min(row[j] + 1, row[j - 1] + 1, corner + (x != y))
    return row[-1]


def test(reader, clips):
    """Wrong words over all test recordings."""
    total = 0
    for crops, sentence in clips:
        guesses = reader.read(crops)
        total += wrong(sentence, guesses[0][0]) if guesses else len(sentence.split())
    return total


def vary(crops):
    """A slightly different copy of a recording each round, so the lip reader learns your mouth
    and not the exact pictures: mirrored, shifted a few pixels, a short gap, ends trimmed."""
    crops = crops[random.randint(0, 5):len(crops) - random.randint(0, 5)]
    if random.random() < 0.5:
        crops = crops[:, :, ::-1]
    dy, dx = random.randint(-3, 3), random.randint(-3, 3)
    crops = np.roll(crops, (dy, dx), axis=(1, 2)).copy()
    gap = random.randint(0, 8)
    start = random.randint(0, len(crops) - gap)
    crops[start:start + gap] = crops.mean()
    return crops


def loss(reader, crops, sentence):
    """How surprised the lip reader is by the true sentence. Training makes this smaller.
    It is the same mix of two opinions that reading uses: word by word, and frame by frame."""
    net, tokens = reader.net, reader.split(sentence)
    memory = reader.see(crops)
    views = net.decoder.prepare(memory)
    written, cache, by_word = [END], [None] * len(net.decoder.decoders), 0.0
    for token in tokens + [END]:
        logp, cache = net.decoder.step(torch.tensor([written]), views, cache)
        by_word = by_word - logp[0, token]
        written.append(token)
    frame_logp = torch.log_softmax(net.ctc.ctc_lo(memory[0]), dim=-1)
    by_frame = F.ctc_loss(frame_logp[:, None], torch.tensor([tokens]), [len(frame_logp)], [len(tokens)],
                          blank=BLANK, reduction="sum", zero_infinity=True)
    return ((1 - settings.CTC_WEIGHT) * by_word + settings.CTC_WEIGHT * by_frame) / (len(tokens) + 1)


def adapt(clips, rounds=ROUNDS, save=settings.MY_WEIGHTS):
    """clips: [(crops, sentence)]. Returns (wrong words on the test before, and at the best round)."""
    held = clips[TEST_EVERY - 1::TEST_EVERY]
    train = [clip for i, clip in enumerate(clips) if (i + 1) % TEST_EVERY]
    words = sum(len(sentence.split()) for _, sentence in held)
    reader = LipReader(mine=None)  # always start from the original lip reader
    net = reader.net
    for part in net.decoder.parameters():
        part.requires_grad_(False)
    eyes = [p for name, p in net.named_parameters() if not name.startswith("decoder.")]
    step = torch.optim.AdamW(eyes, lr=RATE)
    before = best = test(reader, held)
    print(f"{len(train)} recordings to train on, {len(held)} to test on ({words} words).")
    print(f"before training: {before} of {words} test words wrong")
    for round_number in range(1, rounds + 1):
        random.shuffle(train)
        surprise = 0.0
        for count, (crops, sentence) in enumerate(train, 1):
            with torch.enable_grad():
                value = loss(reader, vary(crops), sentence)
                value.backward()
            surprise += value.item()
            if count % TOGETHER == 0 or count == len(train):
                torch.nn.utils.clip_grad_norm_(eyes, 5.0)
                step.step()
                step.zero_grad()
        now = test(reader, held)
        print(f"round {round_number}: surprise {surprise / len(train):.2f}, {now} of {words} test words wrong", flush=True)
        if now < best and save:
            best = now
            torch.save({name: value for name, value in net.state_dict().items() if not name.startswith("decoder.")}, save)
        best = min(best, now)
    return before, best


if __name__ == "__main__":
    clips = [(np.load(os.path.join(FOLDER, name + ".npy")), sentence) for name, sentence in recordings()]
    if len(clips) < 20:
        raise SystemExit(f"Only {len(clips)} recordings in mine/. Record at least 20 with teach.py (60 or more is better).")
    if os.path.exists(settings.MY_WEIGHTS):
        os.remove(settings.MY_WEIGHTS)  # a new training run replaces the old result
    before, best = adapt(clips)
    if best < before:
        print(f"\nSaved models/mine.pth: {before} wrong words before, {best} after. Restart the app to use it.")
    else:
        print("\nTraining did not help on the test recordings, so nothing was saved. More recordings may help.")
