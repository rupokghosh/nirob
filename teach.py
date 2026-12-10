"""Teach the lip reader your own mouth, step 1: record yourself saying known sentences.

    python teach.py

A sentence is shown. Press Enter, say it the way you will when you use the tool (mouthed
without sound, at your normal pace), then press Enter again. The recordings go to mine/.
Stop any time with Ctrl+C and go on later: sentences you already did are skipped.
Step 2 is adapt.py.
"""
import os
import time

import numpy as np

import settings
from tool import Tool

FOLDER = os.path.join(settings.ROOT, "mine")
SAID = os.path.join(FOLDER, "said.txt")  # one line per recording: file name, tab, sentence
SENTENCES = os.path.join(settings.ROOT, "teach_sentences.txt")


def recordings(folder=FOLDER):
    """Every saved recording: [(file name, sentence)]."""
    said = os.path.join(folder, "said.txt")
    return [tuple(line.rstrip("\n").split("\t")) for line in open(said)] if os.path.exists(said) else []


def teach():
    os.makedirs(FOLDER, exist_ok=True)
    done = recordings()
    sentences = [line.strip() for line in open(SENTENCES) if line.strip()]
    todo = [s for s in sentences if s not in {sentence for _, sentence in done}]
    settings.MODE, settings.WHISPER = "lips", False  # no helpers and no microphone are needed here
    tool = Tool()
    try:
        tool.wake()
    except RuntimeError as problem:
        raise SystemExit(problem)
    while not tool.camera.live:
        time.sleep(0.02)
    print(f"\n{len(done)} of {len(sentences)} sentences recorded so far. About 60 are enough for a first try of adapt.py.")
    print("Before a sentence, type x and Enter to throw the last recording away. Ctrl+C stops.")
    while todo:
        sentence = todo[0]
        try:
            answer = input(f"\n({len(done) + 1})  {sentence}\nPress Enter, say it, then press Enter again. ")
            if answer.strip().lower() == "x" and done:
                name, again = done.pop()
                os.remove(os.path.join(FOLDER, name + ".npy"))
                open(SAID, "w").writelines(f"{n}\t{s}\n" for n, s in done)
                todo.insert(0, again)
                print("Thrown away.")
                continue
            tool.start()
            input("RECORDING... ")
        except (KeyboardInterrupt, EOFError):
            break
        looks, _ = tool.stop()
        crops = tool.cropper.crops(looks) if len(looks) >= settings.MIN_FRAMES else None
        if crops is None:
            print("No face seen, or too short. Once more.")
            continue
        guesses = tool.reader.read(crops)
        print(f"  the lip reader saw: {guesses[0][0] if guesses else '(nothing)'}")
        name = time.strftime("%m%d-%H%M%S")
        np.save(os.path.join(FOLDER, name + ".npy"), crops)
        open(SAID, "a").write(f"{name}\t{sentence}\n")
        done.append((name, todo.pop(0)))
    print(f"\n{len(done)} recordings are in mine/. Next: python adapt.py")


if __name__ == "__main__":
    teach()
