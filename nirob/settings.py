"""Every setting of the tool in one place."""
import os

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))  # the project folder, one above this file

# Hold this key while you whisper; letting go inserts the sentence. Left or right, both work.
# "option", "control", "command" or "fn". Shortcuts with the key (Option+arrow) still work as before.
HOTKEY = "option"

# How a recording becomes text. Four modes:
#   "lips"      the lip reader alone
#   "lips+jev"  the lip reader's guesses, and Jev picks the most likely one
#   "lips+llm"  the lip reader's guesses, and a local language model picks the most likely one
#   "whisper"   a speech service turns your whisper into words, and the lips check them
MODE = "whisper"

# Local language model. It scores each guess; it never writes text itself.
LLM_MODEL = "mlx-community/Qwen2.5-3B-4bit"

# Jev, a hosted model that returns a probability for each option.
JEV_URL = "https://api.typesafe.ai/v1/systemone"
JEV_MODEL = "jev-1.14.0"
JEV_TIMEOUT = 8  # seconds; when Jev is slow or offline the tool goes on without it

# How much each helper counts next to the lip reader (1.0 = as much as the lips).
# Start low: a helper that counts too much replaces what you said with what sounds likely.
WEIGHT_LLM = 0.3
WEIGHT_JEV = 0.3

# How many guesses the lip reader hands over.
GUESSES = 20

# The lip reader's own confidence, per word (0 is certain, more negative is less sure).
# Below MIN_CONFIDENCE the tool types nothing and shows its guesses instead of typing nonsense.
# From SURE_CONFIDENCE up, the lips read the clip well. Whisper mode needs that much before it
# types from the lips alone, when the microphone heard nothing.
MIN_CONFIDENCE = -0.95
SURE_CONFIDENCE = -0.5

# Lip reader files (downloaded once into models/).
LIP_WEIGHTS = os.path.join(ROOT, "models", "vsr_trlrs2lrs3vox2avsp_base.pth")
LIP_PIECES = os.path.join(ROOT, "models", "unigram5000_units.txt")
FACE_MODEL = os.path.join(ROOT, "models", "blaze_face_short_range.tflite")
MY_WEIGHTS = os.path.join(ROOT, "models", "mine.pth")  # made by adapt.py from your own recordings; used when it exists
BEAM = 20          # sentence starts kept alive while reading; smaller is faster
CTC_WEIGHT = 0.1   # how much the frame-by-frame second opinion counts

# Camera.
CAMERA_INDEX = None       # None picks the first camera that shows a picture; or set 0, 1, ...
CAMERA_WIDTH, CAMERA_HEIGHT = 1280, 720
HEAD_SECONDS = 0.35       # a recording also includes this much from just before the key press
MAX_SECONDS = 15          # longest single recording; the app ends it for you at this point
TAIL_SECONDS = 0.3        # keep recording this long after the key is let go
MIN_FRAMES = 12           # shorter recordings are ignored
REST_SECONDS = 120        # camera and microphone stay on this long after a sentence, so the next one starts at once

# Whisper mode. The microphone listens while you record, and the speech service AssemblyAI
# turns a faint whisper into text. The sound of each recording is sent to that service.
# In the three lips modes the microphone is never opened.
HEAR_URL = "https://sync.assemblyai.com/v1/transcribe"
HEAR_MODEL = "universal-3-6-pro"
HEAR_TIMEOUT = 5          # seconds; when the service is slow or offline the lips decide alone
HEAR_WORDS = []           # names the service should know, for example ["Claude"]
MIC_RATE = 16000
# The heard words are typed only if they also fit the lips. Each heard word gets a bonus for
# how sure the service is, times one of these weights, and loses what it costs in lip fit.
WEIGHT_HEARD = 1.5        # lips unsure: the heard text is taken whole or not at all
WEIGHT_HEARD_SURE = 0.8   # lips sure: they may also cut heard words off the front and the back
                          # (a voice next to you is heard too, but it is not on your lips)

# The assistant's last reply helps the helpers guess. Copy it, and it is used as context.
CLIPBOARD_AS_CONTEXT = False
