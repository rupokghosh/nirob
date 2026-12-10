"""Judges look at the lip reader's guesses and say how likely each one is, and the Picker
adds their opinions to the lip reader's own.

Every judge has one method, score(context, sentences), which returns one
log-probability per sentence, normalised over the list. A judge never writes text.
"""
import json
import math
import urllib.request

from nirob import settings
from nirob.keys import key

EXAMPLES = ("can you run the tests again and tell me what fails",
            "ok now make the button a bit bigger",
            "what does this error mean",
            "thanks that works can you also add a dark mode")


def _normalise(scores):
    top = max(scores)
    total = top + math.log(sum(math.exp(s - top) for s in scores))
    return [s - total for s in scores]


class LLMJudge:
    """A local language model. The score is how likely the model finds each sentence
    as the user's next message, read from its own word probabilities, per word."""

    def __init__(self, name=settings.LLM_MODEL):
        from mlx_lm import load
        self.model, self.tok = load(name)

    def _prompt(self, context):
        text = ("Messages that a user dictated to an AI assistant, written in lowercase with no punctuation.\n"
                + "".join(f"Message: {e}\n" for e in EXAMPLES))
        if context:
            text += f'\nThe assistant said: "{context[-1500:]}"\nThe user\'s next message, written the same way.\n'
        return text + "Message:"

    def score(self, context, sentences):
        import mlx.core as mx
        from mlx_lm.models.cache import KVCache, make_prompt_cache

        enc = lambda t: self.tok.encode(t, add_special_tokens=False)
        rows = [enc(" " + s) for s in sentences]
        n, width = len(rows), max(len(r) for r in rows)

        # Read the prompt once, then reuse its memory for every sentence.
        cache = make_prompt_cache(self.model)
        last = self.model(mx.array([enc(self._prompt(context))]), cache=cache)[0, -1].astype(mx.float32)
        first = last - mx.logsumexp(last)
        batch = []
        for layer in cache:
            keys, values, used = layer.state
            copy = KVCache()
            copy.state = (mx.repeat(keys[..., :used, :], n, axis=0), mx.repeat(values[..., :used, :], n, axis=0), used)
            batch.append(copy)

        tokens = mx.array([r + [0] * (width - len(r)) for r in rows])
        logits = self.model(tokens, cache=batch).astype(mx.float32)
        # Log-probability of each next token, summed over the real (unpadded) part.
        nxt = tokens[:, 1:]
        lp = mx.take_along_axis(logits[:, :-1], nxt[..., None], axis=-1).squeeze(-1) - mx.logsumexp(logits[:, :-1], axis=-1)
        keep = mx.array([[1.0 if j + 1 < len(r) else 0.0 for j in range(width - 1)] for r in rows])
        total = ((lp * keep).sum(axis=1) + first[tokens[:, 0]]).tolist()
        # Average per word. A plain sum always likes the shortest guess best, and the judge
        # would then delete words the lip reader got right.
        return _normalise([t / len(s.split()) for t, s in zip(total, sentences)])


class JevJudge:
    """Jev picks among the guesses in one request and returns a probability for each."""

    def __init__(self):
        self.key = key("JEV_API_KEY")

    def score(self, context, sentences):
        state = "A user silently mouthed a short message to an AI assistant and a lip reader produced several guesses.\n"
        if context:
            state += f'Just before this, the assistant said: "{context[-1500:]}"\n'
        state += "Examples of how this user writes:\n" + "".join(f"- {e}\n" for e in EXAMPLES)
        question = {"type": "choice", "instructions": "Which guess is the message the user most likely meant?",
                    "criteria": {str(i + 1): s for i, s in enumerate(sentences)}}
        body = json.dumps({"model": settings.JEV_MODEL, "state": state, "questions": {"pick": question}}).encode()
        request = urllib.request.Request(settings.JEV_URL, data=body, headers={
            "Authorization": "Bearer " + self.key, "Content-Type": "application/json"})
        answer = json.load(urllib.request.urlopen(request, timeout=settings.JEV_TIMEOUT))["answers"]["pick"]
        probs = answer["probabilities"]
        return _normalise([math.log(max(probs.get(str(i + 1), 0.0), 1e-9)) for i in range(len(sentences))])


class Picker:
    def __init__(self, mode=settings.MODE):
        self.judges = []
        if "llm" in mode:
            self.judges.append((LLMJudge(), settings.WEIGHT_LLM))
        if "jev" in mode:
            self.judges.append((JevJudge(), settings.WEIGHT_JEV))

    def pick(self, guesses, context=""):
        """guesses: list of (sentence, lip score), best first. Returns the list re-ranked."""
        sentences = [s for s, _ in guesses]
        totals = _normalise([score for _, score in guesses])
        for judge, weight in self.judges:
            try:
                scores = judge.score(context, sentences)
            except Exception as err:  # a judge that fails must never block dictation
                print(f"{type(judge).__name__} skipped: {type(err).__name__}")
                continue
            totals = [t + weight * s for t, s in zip(totals, scores)]
        return sorted(zip(sentences, totals), key=lambda pair: -pair[1])
