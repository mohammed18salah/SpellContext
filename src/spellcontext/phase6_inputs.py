"""Read only approved development inputs for a future Kaggle runner."""

import csv
from contextlib import contextmanager
from itertools import product
import json
from pathlib import Path

from ._probability import finite_number
from .contextual_benchmark import HeldOutSentence, build_contextual_benchmark
from .data_sources import sha256_file
from .phase5_validation import Pair


class DevelopmentInputs:
    """Bind an extracted Phase 6 package to the manifest digest pinned by the runner."""

    def __init__(self, root: Path, manifest_sha256: str) -> None:
        self._root = root.resolve()
        manifest_path = self._root / "manifest.json"
        if sha256_file(manifest_path) != manifest_sha256:
            raise ValueError("Phase 6 manifest does not match the release digest")
        self._manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        fields = ("spellcontext.phase6.development", 1, "train", "validation", 42)
        if tuple(self._manifest[key] for key in ("package_kind", "schema_version", "fit_split", "selection_split", "seed")) != fields:
            raise ValueError("unexpected Phase 6 development scope")

    def _verified(self, name: str) -> Path:
        path = self._root / name
        record = self._manifest["files"][name]
        if (not path.resolve().is_relative_to(self._root) or not path.is_file()
                or path.stat().st_size != record["bytes"] or sha256_file(path) != record["sha256"]):
            raise ValueError(f"development input checksum mismatch: {name}")
        return path

    def baseline_artifact(self) -> Path:
        path = self._verified("baseline/noisy_channel.json")
        receipt = json.loads(self._verified("baseline/model_checksums.json").read_text(encoding="utf-8"))
        expected = self._manifest["baseline_model_sha256"]
        if sha256_file(path) != expected or receipt["sha256"] != expected or receipt["run_key"] != self._manifest["phase5_run_key"]:
            raise ValueError("baseline receipt does not identify the frozen Phase 5 artifact")
        return path

    @contextmanager
    def training_sentences(self):
        """Yield token sequences from Norvig training only; consume inside with."""
        with self._verified("train/big.txt").open(encoding="utf-8") as stream:
            yield (line.split() for line in stream)

    def validation_benchmark(self, *, exclude_training_observed: bool = False):
        """Join only the validation partition, optionally excluding training observations."""
        with self._verified("validation/big.txt").open(encoding="utf-8") as stream:
            sentences = [tuple(line.split()) for line in stream]
        with self._verified("validation/big_sentences.csv").open(encoding="utf-8", newline="") as stream:
            annotations = list(csv.DictReader(stream))
        if len(annotations) != len(sentences) or any(
            int(row["text_line"]) != index for index, row in enumerate(annotations, 1)
        ):
            raise ValueError("sentence IDs do not align with validation text")
        with self._verified("validation/birkbeck.csv").open(encoding="utf-8", newline="") as stream:
            pairs = [Pair(row["pair_id"], row["misspelling_normalized"], row["correct_normalized"])
                     for row in csv.DictReader(stream)]
        excluded = set()
        if exclude_training_observed:
            with self._verified("train/birkbeck.csv").open(encoding="utf-8", newline="") as stream:
                excluded.update(row["misspelling_normalized"] for row in csv.DictReader(stream))
        return build_contextual_benchmark(
            (HeldOutSentence(row["sentence_id"], sentence) for row, sentence in zip(annotations, sentences, strict=True)),
            pairs, sentence_split="validation", pair_split="validation", excluded_observed=excluded,
        )

    def tuning_grid(self) -> tuple[tuple[float, float], ...]:
        config = json.loads(self._verified("shared/kaggle/configs/phase6.json").read_text(encoding="utf-8"))
        if (config["selection_split"], config["fit_split"], config["seed"], config["max_distance"],
                config["include_original"]) != ("validation", "train", 42, 2, False):
            raise ValueError("tuning config must preserve the validation-only comparison")
        alphas = [finite_number(value, "bigram alpha") for value in config["bigram_alpha"]]
        weights = [finite_number(value, "context weight") for value in config["context_weight"]]
        if not alphas or not weights or min(alphas) <= 0 or min(weights) < 0:
            raise ValueError("invalid contextual tuning grid")
        return tuple(product(sorted(set(alphas)), sorted(set(weights))))
