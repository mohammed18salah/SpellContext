"""Train-only baseline fitting from a verified development export."""

import csv
from dataclasses import asdict, dataclass
from hashlib import sha256
import io
import json
from pathlib import Path
import platform
import sys

from .data_sources import sha256_file
from .error_model import ErrorModel, ErrorModelConfig
from .unigram_model import UnigramLanguageModel

TRAIN_FILES = ("train/big.txt", "train/birkbeck.csv")
CODE_FILES = (
    "_probability.py", "candidate_generator.py", "data_sources.py", "datasets.py", "edit_alignment.py",
    "edit_distance.py", "error_model.py", "model_artifact.py", "noisy_channel.py", "training.py", "unigram_model.py",
)


@dataclass(frozen=True, slots=True)
class TrainingConfig:
    dataset_id: str
    unigram_alpha: float
    unknown_policy: str
    max_edit_distance: int
    error_model: dict
    seed: int
    artifact_output_directory: str

    def __post_init__(self) -> None:
        if (not isinstance(self.dataset_id, str) or not self.dataset_id.strip()
                or not isinstance(self.artifact_output_directory, str) or not self.artifact_output_directory.strip()
                or type(self.seed) is not int or self.seed < 0):
            raise ValueError("training requires a dataset ID, output directory, and nonnegative integer seed")
        if not isinstance(self.error_model, dict) or not self.error_model.keys() <= {
            "alpha", "alphabet", "identity_probability",
        }:
            raise ValueError("invalid error model training configuration")
        self.channel_config()

    def channel_config(self) -> ErrorModelConfig:
        return ErrorModelConfig(max_distance=self.max_edit_distance, **self.error_model)


def fit_from_development(
    root: Path, config: TrainingConfig,
) -> tuple[UnigramLanguageModel, ErrorModel, dict]:
    """Fit from the two named train files only. The CLI gates corpus fits to Kaggle."""
    manifest = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
    if (manifest.get("purpose") != "train_and_validate" or manifest.get("dataset_id") != config.dataset_id
            or type(manifest.get("seed")) is not int):
        raise ValueError("development manifest does not match the configured training inputs")
    training = {}
    fingerprints = {}
    for name in TRAIN_FILES:
        content = (root / name).read_bytes()
        digest = sha256(content).hexdigest()
        if manifest.get("files", {}).get(name) != {"bytes": len(content), "sha256": digest}:
            raise ValueError(f"training file failed manifest verification: {name}")
        training[name] = content.decode("utf-8")
        fingerprints[name] = digest
    unigram = UnigramLanguageModel.fit(
        (token for line in io.StringIO(training[TRAIN_FILES[0]]) for token in line.split()),
        alpha=config.unigram_alpha, unknown_policy=config.unknown_policy,
    )
    reader = csv.DictReader(io.StringIO(training[TRAIN_FILES[1]], newline=""))
    if reader.fieldnames != ["pair_id", "correct_normalized", "misspelling_normalized"]:
        raise ValueError("unexpected Birkbeck training CSV schema")
    channel = ErrorModel.fit(
        ((row["correct_normalized"], row["misspelling_normalized"]) for row in reader), config.channel_config(),
    )
    if not channel.training_stats.used:
        raise ValueError("the approved training pairs contain no eligible errors")
    package = Path(__file__).resolve().parent
    code = {name: sha256_file(package / name) for name in CODE_FILES}
    metadata = {
        "dataset_id": config.dataset_id, "configuration": asdict(config), "seed": config.seed,
        "dataset_split_seed": manifest["seed"],
        "training_data_sha256": fingerprints,
        "source_code_sha256": sha256(json.dumps(code, sort_keys=True).encode("utf-8")).hexdigest(),
        "source_files_sha256": code,
        "training_statistics": {
            "unigram_tokens": unigram.total_tokens, "vocabulary_size": unigram.vocabulary_size,
            "error_pairs_seen": channel.training_stats.seen, **asdict(channel.training_stats),
        },
        "environment": {"python": platform.python_version(), "platform": platform.platform(),
                        "implementation": sys.implementation.name},
    }
    return unigram, channel, metadata
