"""Choose the final sentence from the lip reader's guesses."""
import settings
from judges import JevJudge, LLMJudge, _normalise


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
