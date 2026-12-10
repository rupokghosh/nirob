# Nirob

Nirob (নীরব, Bangla for "silent") is a small Mac menu bar app for dictating quietly, for
example when talking to an AI assistant in a public place.

Hold Option, whisper at the laptop, let go. The sentence is typed where the cursor is.

## How it works

1. While Option is held, the microphone records the whisper and the camera records the mouth.
2. The sound goes to the AssemblyAI speech service, which returns the words.
3. A lip reader (Auto-AVSR) reads the mouth on the laptop and checks the heard words against it.
   Words from a voice next to you are not on your lips, so they are cut.
4. The words that pass are typed at the cursor.

A small pill at the bottom of the screen shows each step: opening the camera, listening,
reading, and the sentence that was typed.

If the microphone hears nothing, the lips are used alone, and only when the lip reader is
very sure. On ten test recordings of silent mouthing the lip reader got 42 of 80 words wrong,
so the whisper does most of the work.

## What leaves the laptop

- The sound of each recording is sent to AssemblyAI.
- If the Jev helper is on, the lip reader's text guesses are sent to Jev.
- The video never leaves the laptop.
- With whisper mode switched off in the menu, the microphone is never opened.

## Setup

This needs a Mac with Apple silicon, Python 3 and Go.

```bash
python3 -m venv .venv
./.venv/bin/pip install -r requirements.txt
```

Put these four files in a folder called `models/`:

| File | From |
|---|---|
| `vsr_trlrs2lrs3vox2avsp_base.pth` | The model list of https://github.com/mpc001/auto_avsr (about 1 GB, for personal and research use) |
| `unigram5000_units.txt` | https://raw.githubusercontent.com/mpc001/auto_avsr/main/spm/unigram/unigram5000_units.txt |
| `20words_mean_face.npy` | https://raw.githubusercontent.com/mpc001/auto_avsr/main/preparation/detectors/mediapipe/20words_mean_face.npy |
| `blaze_face_short_range.tflite` | https://storage.googleapis.com/mediapipe-models/face_detector/blaze_face_short_range/float16/latest/blaze_face_short_range.tflite |

Put the API keys in a file called `.env` in this folder. This file is not in the repository.

```
ASSEMBLYAI_API_KEY=...
JEV_API_KEY=...
```

The Jev key is only needed for the Jev helper. Set `MODE = "lips"` in `settings.py` to run without it.

Build the app and open it:

```bash
./mac/build.sh
open Nirob.app
```

macOS asks for three permissions the first time: Camera, Microphone and Accessibility.
Accessibility is what lets Nirob see the Option key and type the sentence.

## Files

| File | What it does |
|---|---|
| `app.py` | The menu bar app: the hotkey, the pill, the menu, typing at the cursor |
| `tool.py` | Everything between pressing the key and having a sentence |
| `camera.py`, `mic.py` | The webcam and the microphone |
| `mouth.py` | Finds the face and cuts out the mouth |
| `lipreader.py` | The Auto-AVSR network in plain PyTorch, with beam search |
| `hear.py` | Sends a recording to AssemblyAI |
| `judges.py`, `pick.py` | Helpers that pick the most likely of the lip reader's guesses (Jev, a local language model) |
| `settings.py` | Every setting in one place |
| `check.py` | A test in the terminal, without the hotkey and without typing |
| `teach.py`, `adapt.py` | Record practice sentences and train the lip reader on your own mouth |
| `mac/` | The Go launcher and the script that builds `Nirob.app` |

## Credits

- Lip reading model and weights: Auto-AVSR by Ma et al. (https://github.com/mpc001/auto_avsr)
- Face finder: MediaPipe
- Speech to text: AssemblyAI
