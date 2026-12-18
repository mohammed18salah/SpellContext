"""Export two local Kaggle archives. This command performs no upload."""

import argparse
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from spellcontext.kaggle_package import build_package


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=ROOT / "kaggle" / "export" / "phase4")
    args = parser.parse_args()
    try:
        result = build_package(ROOT, args.output_dir)
    except (OSError, ValueError, KeyError) as error:
        print(f"Kaggle export failed: {error}", file=sys.stderr)
        return 1
    for package in result["packages"].values():
        print(f"{package['archive']}: {package['files']} files, "
              f"{package['bytes']:,} bytes, SHA-256 {package['sha256']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
