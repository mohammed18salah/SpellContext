"""Print candidate lists and measure lookup using synthetic fixtures only."""

import argparse
from itertools import product
from pathlib import Path
import random
from string import ascii_lowercase
import sys
from time import perf_counter

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from spellcontext.candidate_generator import Candidate, CandidateGenerator
from spellcontext.datasets import SEED
from spellcontext.edit_distance import damerau_levenshtein_distance

EXAMPLES = ("helo", "adress", "acress", "recieve", "teh", "happnes")
SYNTHETIC_VOCABULARY = (
    "access", "acres", "across", "actress", "address", "caress", "cress", "crest",
    "dress", "happen", "happens", "happiness", "happy", "he", "held", "hello",
    "help", "hero", "press", "receive", "receiver", "recipe", "stress", "tea",
    "tech", "ten", "the", "them", "then", "tie", "tenth",
)


def _reference_scan(query: str, vocabulary: list[str]) -> list[Candidate]:
    results = []
    for word in vocabulary:
        if word == query or abs(len(query) - len(word)) > 2:
            continue
        distance = damerau_levenshtein_distance(query, word)
        if distance <= 2:
            results.append(Candidate(word, distance))
    return sorted(results, key=lambda candidate: (candidate.edit_distance, candidate.word))


def benchmark() -> None:
    rng = random.Random(SEED)
    alphabet = ascii_lowercase
    family = {"spell" + "".join(pair) for pair in product(alphabet, repeat=2)}
    words = set(family)
    while len(words) < 2400:
        words.add("".join(rng.choices(alphabet, k=rng.randint(6, 9))))
    vocabulary = sorted(words)
    anchors = [*rng.sample(sorted(family), 24), *rng.sample(sorted(words - family), 24)]
    queries = []
    for index, word in enumerate(anchors):
        cut = 2 + index % 3
        transposed = word[:cut] + word[cut + 1] + word[cut] + word[cut + 2:]
        queries.append(transposed if index % 2 else transposed[:-1])

    start = perf_counter()
    generator = CandidateGenerator(vocabulary)
    build = perf_counter() - start
    start = perf_counter()
    actual = [generator.generate(query) for query in queries]
    indexed = perf_counter() - start
    start = perf_counter()
    expected = [_reference_scan(query, vocabulary) for query in queries]
    scanned = perf_counter() - start
    if actual != expected:
        raise RuntimeError("indexed candidates disagree with the full vocabulary scan")

    print()
    print(f"Synthetic performance check | seed={SEED} | vocabulary={len(words):,} | queries={len(queries)}")
    print("Fixture mixes a shared-prefix family with random strings. Scan uses full exact distance after a length check.")
    print(f"Candidate lists matched the vocabulary scan for {len(queries)}/{len(queries)} queries.")
    print(f"Index build: {build * 1000:.2f} ms")
    print(f"Indexed lookup total: {indexed * 1000:.2f} ms")
    print(f"Exact vocabulary scan total: {scanned * 1000:.2f} ms")
    print(f"Lookup speedup, excluding index build: {scanned / indexed:.1f}x")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--benchmark", action="store_true", help="Compare indexed lookup with an exact vocabulary scan")
    args = parser.parse_args()
    generator = CandidateGenerator(SYNTHETIC_VOCABULARY)
    print(f"SpellContext synthetic candidate demonstration | vocabulary={len(SYNTHETIC_VOCABULARY)} | radius=2")
    print("Hand-built vocabulary and queries. Timings are from this run.")
    print("Input | Candidates | Lookup ms | Words (exact distance)")
    for query in EXAMPLES:
        start = perf_counter()
        candidates = generator.generate(query)
        elapsed = (perf_counter() - start) * 1000
        words = ", ".join(f"{candidate.word} ({candidate.edit_distance})" for candidate in candidates)
        print(f"{query} | {len(candidates)} | {elapsed:.3f} | {words or 'none'}")
    if args.benchmark:
        benchmark()


if __name__ == "__main__":
    main()
