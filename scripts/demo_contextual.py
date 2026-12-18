"""Show how synthetic neighboring words affect the same corrupted token."""

import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from spellcontext.bigram_model import BigramLanguageModel
from spellcontext.candidate_generator import CandidateGenerator
from spellcontext.contextual_corrector import ContextualCorrector
from spellcontext.error_model import ErrorModel
from spellcontext.noisy_channel import NoisyChannelCorrector
from spellcontext.unigram_model import UnigramLanguageModel

TRAIN = (
    "we walked across the road", "they walked across the bridge", "i walked across the river",
    "it has ten acres of pasture", "the estate sold ten acres of woodland", "they farm ten acres of wheat",
    "the painter met the actress", "the yard has acres of flowers",
)
ERRORS = (("across", "acress"), ("acres", "acress"), ("actress", "acress"), ("acres", "acrs"))
EXAMPLES = (
    ("I walked acress the street.", ("i", "walked", "acress", "the", "street"), 2, "across"),
    ("The farm has ten acress of land.", ("the", "farm", "has", "ten", "acress", "of", "land"), 4, "acres"),
)


def demo():
    sentences = [sentence.split() for sentence in TRAIN]
    unigram = UnigramLanguageModel.fit(word for sentence in sentences for word in sentence)
    bigram = BigramLanguageModel.fit(sentences, unigram.vocabulary, alpha=0.1)
    baseline = NoisyChannelCorrector(CandidateGenerator(unigram.vocabulary), unigram, ErrorModel.fit(ERRORS))
    corrector = ContextualCorrector(baseline, bigram, context_weight=1.0)
    rows = []
    for display, tokens, position, target in EXAMPLES:
        m1, m2 = corrector.compare_sentence(tokens, position)
        rows.append({"sentence": display, "target": target,
                     "left": tokens[position - 1], "right": tokens[position + 1],
                     "M1": [row.word for row in m1], "M2": [row.word for row in m2], "scores": [
                         {"word": row.word, "distance": row.edit_distance, "M1": row.baseline.log_score,
                          "left_log": row.left_log_probability, "right_log": row.right_log_probability,
                          "context": row.context_score, "M2": row.log_score}
                         for row in m2
                     ]})
    return bigram, rows


def main():
    bigram, examples = demo()
    print("Synthetic Phase 6 demonstration | illustrative corpus, errors, and sentences")
    print(f"alpha={bigram.alpha}; lambda=1; lexical vocabulary={len(bigram.vocabulary)}; support={len(bigram.support)}")
    for row in examples:
        print(json.dumps(row, indent=2, allow_nan=False))
        if row["M2"] and row["M2"][0] == row["target"]:
            print(f"M2 selected the intended word {row['target']!r}.")
        else:
            print(f"M2 did not select {row['target']!r}; inspect the prior and the two transitions above.")


if __name__ == "__main__":
    main()
