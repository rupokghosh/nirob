"""Whisper mode's ears. One recording goes to AssemblyAI and the words come back in the
same request. This is the only place where sound leaves the laptop."""
import http.client
import io
import json
import urllib.parse
import uuid
import wave

from nirob import settings
from nirob.keys import key


def as_wav(sound):
    """int16 samples -> the bytes of a WAV file."""
    data = io.BytesIO()
    with wave.open(data, "wb") as out:
        out.setnchannels(1), out.setsampwidth(2), out.setframerate(settings.MIC_RATE)
        out.writeframes(sound.tobytes())
    return data.getvalue()


class Hearer:
    def __init__(self):
        self.key = key("ASSEMBLYAI_API_KEY")
        self.address = urllib.parse.urlsplit(settings.HEAR_URL)
        self.line = None

    def connect(self):
        """Open the line to the service. Called when the key goes down, so the greeting between
        the two computers is over by the time the recording is ready to send."""
        line = http.client.HTTPSConnection(self.address.netloc, timeout=settings.HEAR_TIMEOUT)
        line.connect()
        self.line = line

    def hear(self, sound):
        """sound: int16 samples at settings.MIC_RATE. Returns the words the service heard,
        each with how sure it is: [(word, confidence from 0 to 1), ...]."""
        edge = uuid.uuid4().hex
        body = (f'--{edge}\r\nContent-Disposition: form-data; name="audio"; filename="clip.wav"\r\n'
                f"Content-Type: audio/wav\r\n\r\n").encode() + as_wav(sound) + b"\r\n"
        if settings.HEAR_WORDS:
            body += (f'--{edge}\r\nContent-Disposition: form-data; name="config"\r\n'
                     f"Content-Type: application/json\r\n\r\n"
                     + json.dumps({"keyterms_prompt": settings.HEAR_WORDS}) + "\r\n").encode()
        body += f"--{edge}--\r\n".encode()
        if self.line is None:
            self.connect()
        line, self.line = self.line, None  # one line per recording; the next key press opens a fresh one
        try:
            line.request("POST", self.address.path, body, {
                "Authorization": self.key, "X-AAI-Model": settings.HEAR_MODEL,
                "Content-Type": f"multipart/form-data; boundary={edge}"})
            reply = line.getresponse()
            data = reply.read()
        finally:
            line.close()
        if reply.status != 200:
            raise RuntimeError(f"AssemblyAI said {reply.status}: {data.decode(errors='replace')[:200]}")
        return [(word["text"], float(word.get("confidence") or 0.0)) for word in json.loads(data).get("words", [])]
