"""Fit and compare M0 and M1 on a fully synthetic word and error fixture."""

from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from spellcontext.candidate_generator import CandidateGenerator
from spellcontext.error_model import ErrorModel
from spellcontext.noisy_channel import NoisyChannelCorrector
from spellcontext.unigram_model import UnigramLanguageModel

QUERIES = ("helo", "adress", "acress", "recieve", "teh")
WORD_COUNTS = {
    "access": 14, "acres": 10, "across": 12, "actress": 8, "address": 6, "caress": 4,
    "cress": 2, "dress": 16, "he": 9, "held": 16, "hello": 7, "help": 12, "hero": 9,
    "receive": 7, "receiver": 5, "recipe": 14, "tea": 17, "tech": 12, "ten": 15,
    "the": 8, "them": 9, "then": 12, "tie": 8,
}
PAIR_COUNTS = (
    ("hello", "helo", 10), ("address", "adress", 12), ("actress", "acress", 10),
    ("receive", "recieve", 9), ("the", "teh", 14), ("he", "hee", 3), ("ten", "tehn", 2),
    ("access", "acxess", 3), ("across", "acress", 2), ("tea", "teh", 2),
    ("ten", "teh", 3), ("hello", "heloo", 2), ("dress", "dres", 3), ("abc", "ca", 2),
)


def demo_models() -> tuple[UnigramLanguageModel, ErrorModel, NoisyChannelCorrector]:
    prior = UnigramLanguageModel.fit(word for word, count in WORD_COUNTS.items() for _ in range(count))
    channel = ErrorModel.fit((word, observed) for word, observed, count in PAIR_COUNTS for _ in range(count))
    return prior, channel, NoisyChannelCorrector(CandidateGenerator(prior.vocabulary), prior, channel)


def main() -> None:
    prior, channel, engine = demo_models()
    print("SpellContext M0/M1 demonstration | Synthetic training tokens, errors, and queries only")
    print(f"Unigram tokens={prior.total_tokens}, vocabulary={prior.vocabulary_size}, smoothing=0 (MLE)")
    print("Word | Count | P(word)")
    for word in sorted(prior.vocabulary):
        print(f"{word} | {prior.counts[word]} | {prior.probability(word):.6f}")
    stats = channel.training_stats
    print(f"Edit training: {stats.seen} seen, {stats.used} used, {stats.identical} identical, "
          f"{stats.beyond_radius} beyond radius; alpha={channel.config.alpha:g}, identity mass=0")
    print(f"Edit budget counts: {dict(channel.edit_budget_counts)}")
    print(f"Operation counts: {dict(channel.operation_counts)}")
    confusions = [
        f"{original}->{emitted}: {count}" for original, row in channel.substitution_counts.items()
        for emitted, count in row.items() if count
    ]
    print("Directed substitution counts: " + ", ".join(confusions))
    for observed in QUERIES:
        print(f"\nObserved {observed}")
        for mode in ("M0", "M1"):
            print(f"  {mode} top 3 | word | distance | prior | likelihood used | log prior | log error | log score")
            for row in engine.top_k(observed, 3, mode=mode):
                likelihood = "-" if row.error_likelihood is None else f"{row.error_likelihood:.8f}"
                log_error = "-" if row.log_error_likelihood is None else f"{row.log_error_likelihood:.4f}"
                print(f"  {row.rank} | {row.word} | {row.edit_distance} | {row.unigram_probability:.6f} | "
                      f"{likelihood} | {row.log_prior:.4f} | {log_error} | {row.log_score:.4f}")


if __name__ == "__main__":
    main()
