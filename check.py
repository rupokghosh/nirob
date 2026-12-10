"""A test in the terminal, without the hotkey and without typing. Press Enter to start and
to stop. Each recording is kept in samples/ with the sentence you said, so the tool can be
tuned on you.

    python check.py                 lips only
    python check.py --whisper       whisper mode: the microphone listens too
    python check.py --mode jev+llm  choose the helpers: lips, llm, jev or jev+llm
"""
import os
import sys
import time
import wave

import cv2
import numpy as np

import settings
from tool import Tool, report


def check():
    tool = Tool()
    try:
        tool.wake()
    except RuntimeError as problem:
        raise SystemExit(problem)
    while not tool.camera.live:
        time.sleep(0.02)
    os.makedirs("samples", exist_ok=True)
    print(f"\nUsing camera {tool.camera.index}, helpers: {settings.MODE}. Ctrl+C to quit.")
    if settings.WHISPER:
        print(f"Whisper mode is on, microphone: {tool.mic.name}")
    while True:
        try:
            said = input("\nType the sentence you are going to say (or leave empty), then press Enter: ")
            tool.start()
            input("RECORDING. Say it, then press Enter. ")
        except (KeyboardInterrupt, EOFError):
            print("\nDone. Recordings are in samples/.")
            return
        looks, sound = tool.stop()
        result = tool.understand(looks, sound)
        name = time.strftime("%H%M%S")
        said = "".join(ch for ch in said.lower() if ch.isalnum() or ch in " '").strip()
        open("samples/said.txt", "a").write(f"{name}\t{said}\n")
        if result.crops is not None:
            np.save(f"samples/{name}.npy", result.crops)
            pick = result.crops[np.linspace(0, len(result.crops) - 1, 24).astype(int)]
            sheet = np.vstack([np.hstack(list(pick[r * 8:r * 8 + 8])) for r in range(3)])
            cv2.imwrite("check.png", cv2.resize(sheet, None, fx=2, fy=2, interpolation=cv2.INTER_NEAREST))
        if sound is not None and len(sound):
            with wave.open(f"samples/{name}.wav", "wb") as out:
                out.setnchannels(1), out.setsampwidth(2), out.setframerate(settings.MIC_RATE)
                out.writeframes(sound.tobytes())
            print(f"  microphone level {tool.mic.level:.3f} of 1")
        report(result)


if __name__ == "__main__":
    if "--mode" in sys.argv:
        settings.MODE = sys.argv[sys.argv.index("--mode") + 1]
    settings.WHISPER = settings.WHISPER or "--whisper" in sys.argv
    check()
