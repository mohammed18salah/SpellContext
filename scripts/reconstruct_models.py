"""Reconstruct a local model bundle on Kaggle CPU from authorized training files."""
import argparse
import csv
from hashlib import sha256
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from spellcontext.bigram_model import BigramLanguageModel
from spellcontext.error_model import ErrorModel
from spellcontext.model_artifact import save_model_artifact
from spellcontext.unigram_model import UnigramLanguageModel


def reconstruct(train: Path, output: Path):
    text = (train / "big.txt").read_bytes()
    pairs = (train / "birkbeck.csv").read_bytes()
    expected = json.loads((ROOT / "data/source_checksums.json").read_bytes())["training_split_sha256"]
    for name, payload in (("big.txt", text), ("birkbeck.csv", pairs)):
        if sha256(payload).hexdigest() != expected[name]:
            raise ValueError(f"Historical training split digest differs: {name}")
    sentences = [line.split() for line in text.decode("utf-8").splitlines() if line.strip()]
    records = list(csv.DictReader(pairs.decode("utf-8").splitlines()))
    prior = UnigramLanguageModel.fit(word for sentence in sentences for word in sentence)
    channel = ErrorModel.fit((row["correct_normalized"], row["misspelling_normalized"]) for row in records)
    bigram = BigramLanguageModel.fit(sentences, prior.vocabulary, alpha=.01)
    output.mkdir(parents=True, exist_ok=True)
    model = save_model_artifact(output / "noisy_channel.json", prior, channel, {
        "purpose": "local_reconstruction", "training_split_sha256": expected,
    })
    bigram_raw = (json.dumps(bigram.to_dict(), sort_keys=True, allow_nan=False) + "\n").encode()
    (output / "bigram.json").write_bytes(bigram_raw)
    (output / "checksums.json").write_text(json.dumps({
        "m1_sha256": model["sha256"], "bigram_sha256": sha256(bigram_raw).hexdigest(),
    }, indent=2) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    reconstruct(args.train, args.output)


if __name__ == "__main__":
    main()
