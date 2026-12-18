"""Prepare the audited Birkbeck and Norvig dataset partitions."""

import argparse
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from spellcontext.prepare import prepare_data


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw-dir", type=Path, default=ROOT / "data" / "raw")
    parser.add_argument("--output-root", type=Path, default=ROOT)
    args = parser.parse_args()
    os.environ.setdefault("MPLCONFIGDIR", str(args.output_root.resolve() / "results" / "tmp" / "matplotlib"))
    try:
        stats = prepare_data(args.raw_dir, args.output_root)
    except (OSError, ValueError) as error:
        print(f"Dataset preparation failed: {error}", file=sys.stderr)
        return 1
    birkbeck, text = stats["birkbeck"], stats["big_txt"]
    print(f"{stats['dataset_id']}: {birkbeck['eligible_pairs']:,} Birkbeck pairs "
          f"({birkbeck['excluded_pairs']:,} excluded), {text['unique_sentences']:,} Norvig sentences")
    print(f"Report: {args.output_root.resolve() / 'docs' / 'DATASET_REPORT.md'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
