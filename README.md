# Nirob

**Say it without saying it.**

Nirob is a Mac menu bar app for talking to your computer in public without being heard.
Hold Option, whisper or mouth a sentence at your laptop, let go, and the sentence is typed
where your cursor is.

It is also a small research playground: one lip-reading model and four ways to turn what it
sees into text.

## The four modes

| Mode | How a recording becomes text | Words wrong |
|---|---|---|
| `lips` | The lip reader alone (Auto-AVSR, runs on the laptop) | 52% |
| `lips+jev` | Jev picks the most likely of the lip reader's 20 guesses | 51% |
| `lips+llm` | A local language model picks the most likely of the 20 guesses | 52% |
| `whisper` | A speech model hears your whisper, and the lips check that it was you | not measured yet |

The numbers come from `python compare.py` on ten recordings of silent mouthing (80 words).
Whisper mode is the default and the one that works day to day. Truly silent mouthing is the
open problem.

Pick the mode in the menu bar, or set `MODE` in `nirob/settings.py`.

## Try it

You need a Mac with Apple silicon, Python 3 and Go.

```bash
git clone https://github.com/rupokghosh/nirob && cd nirob
python3 -m venv .venv && ./.venv/bin/pip install -r requirements.txt
```

Put these files in a folder called `models/`:

| File | From |
|---|---|
| `vsr_trlrs2lrs3vox2avsp_base.pth` | The model list at [mpc001/auto_avsr](https://github.com/mpc001/auto_avsr) (about 1 GB) |
| `unigram5000_units.txt` | [auto_avsr/spm/unigram](https://raw.githubusercontent.com/mpc001/auto_avsr/main/spm/unigram/unigram5000_units.txt) |
| `20words_mean_face.npy` | [auto_avsr/preparation](https://raw.githubusercontent.com/mpc001/auto_avsr/main/preparation/detectors/mediapipe/20words_mean_face.npy) |
| `blaze_face_short_range.tflite` | [MediaPipe face detector](https://storage.googleapis.com/mediapipe-models/face_detector/blaze_face_short_range/float16/latest/blaze_face_short_range.tflite) |

Put your keys in a file called `.env`. Whisper mode needs `ASSEMBLYAI_API_KEY`, and
`lips+jev` needs `JEV_API_KEY`. The `lips` and `lips+llm` modes need no key.

```bash
./mac/build.sh && open Nirob.app
```

macOS asks for Camera, Microphone and Accessibility the first time.

## Use it

1. Click where you want the text to go.
2. Hold **Option** (left or right). A small pill at the bottom of the screen says "Opening the
   camera..." and then "Listening".
3. Whisper your sentence at the laptop.
4. Let go. The pill shows the sentence and it is typed at your cursor.

Shortcuts such as Option+arrow still work: Nirob only starts when Option is held alone. The
mouth icon in the menu bar has the rest: the four modes, undo for the last sentence, what the
lips and the microphone each understood, and "Open when I log in".

## Play with it

Fork it and break it. Some places to start:

- `python check.py --mode lips` records you in the terminal and shows what each step saw.
- `python compare.py` scores all four modes on your recordings.
- `python teach.py` and `python adapt.py` train the lip reader on your own mouth.
- `nirob/judges.py` is where a better way to pick among the guesses would go.
- `nirob/lipreader.py` is the whole network in one file, if you want to swap the model.

If you make silent mouthing work better, open a pull request.

## How the code is laid out

```
app.py            the Mac menu bar app
check.py          try it in the terminal
compare.py        score the four modes on saved recordings
teach.py          record practice sentences
adapt.py          train the lip reader on them
nirob/            the pipeline
  settings.py     every setting in one place
  camera.py       the webcam
  mic.py          the microphone
  mouth.py        finds the face and cuts out the mouth
  lipreader.py    the lip-reading network and its beam search
  hear.py         sends a whisper to the speech model
  judges.py       Jev and the local language model
  tool.py         ties the steps together, in any of the four modes
mac/              builds Nirob.app
```

## What leaves your laptop

The video never does. In whisper mode the sound of each recording goes to AssemblyAI. In
`lips+jev` the lip reader's text guesses go to Jev. In `lips` and `lips+llm` nothing leaves.

## Credits and license

The lip-reading model is [Auto-AVSR](https://github.com/mpc001/auto_avsr) by Ma et al. Its
weights have their own terms and are not part of this repository. The face finder is
MediaPipe and the speech model is AssemblyAI.

The code here is under the MIT license.
