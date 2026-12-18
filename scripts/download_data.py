"""Download both official corpora without rewriting originals."""

import argparse
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from spellcontext.data_sources import SOURCES, acquire_source


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw-dir", type=Path, default=ROOT / "data" / "raw")
    parser.add_argument("--timeout", type=float, default=30, help="Socket timeout in seconds")
    parser.add_argument("--attempts", type=int, default=3, help="Maximum attempts per URL")
    args = parser.parse_args()
    if args.timeout <= 0 or args.attempts < 1:
        parser.error("timeout and attempts must be positive")
    failed = False
    for source in SOURCES:
        try:
            meta = acquire_source(source, args.raw_dir, args.timeout, args.attempts)
        except (OSError, ValueError) as error:
            print(error, file=sys.stderr)
            failed = True
            continue
        for attempt in meta.get("failed_attempts", []):
            print(f"{attempt['url']}: {attempt['error']}", file=sys.stderr)
        print(f"{source.filename}: {meta['bytes']:,} bytes | SHA-256 {meta['sha256']} | "
              f"{meta.get('response_url') or meta['origin']}")
    return int(failed)


if __name__ == "__main__":
    sys.exit(main())
