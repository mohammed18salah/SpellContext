"""Fit M0/M1 from verified development training files on Kaggle."""

import argparse
from dataclasses import replace
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from spellcontext.data_sources import write_json
from spellcontext.model_artifact import save_model_artifact
from spellcontext.training import TrainingConfig, fit_from_development


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--development-root", required=True, type=Path)
    parser.add_argument("--config", type=Path, default=ROOT / "kaggle" / "configs" / "phase4.json")
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args()
    if sys.platform != "linux" or not all(Path(path).is_dir() for path in ("/kaggle/input", "/kaggle/working")):
        parser.error("real training is limited to a Kaggle notebook")
    try:
        config = TrainingConfig(**json.loads(args.config.read_text(encoding="utf-8")))
        if args.output_dir is not None:
            config = replace(config, artifact_output_directory=str(args.output_dir))
        output = Path(config.artifact_output_directory)
        output.parent.mkdir(parents=True, exist_ok=True)
        if output.exists():
            raise FileExistsError(f"choose an unused artifact directory: {output}")
        unigram, channel, metadata = fit_from_development(args.development_root, config)
        with TemporaryDirectory(dir=output.parent) as temporary:
            stage = Path(temporary) / "baseline"
            stage.mkdir()
            checksum = save_model_artifact(stage / "noisy_channel.json", unigram, channel, metadata)
            write_json(stage / "model_manifest.json", {"artifact": checksum, "metadata": metadata})
            stage.rename(output)
        print(f"Saved {output / 'noisy_channel.json'} · SHA-256 {checksum['sha256']}")
        return 0
    except (OSError, ValueError, TypeError, KeyError) as error:
        print(f"Training failed: {error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
