"""Check links and image references in repository Markdown."""
import re
from pathlib import Path
from subprocess import run
from urllib.parse import unquote, urlsplit

ROOT = Path(__file__).resolve().parents[1]
LINK = re.compile(r"!?\[[^\]\n]*\]\((?:<([^>]+)>|([^\s)]+))(?:\s+\"[^\"]*\")?\)")


def main():
    paths = run(
        ["git", "ls-files", "-z", "--cached", "--others", "--exclude-standard"],
        cwd=ROOT, check=True, capture_output=True, text=True, encoding="utf-8",
    ).stdout.split("\0")
    failures = []
    pages = sorted({ROOT / name for name in paths if name.endswith(".md")})
    for document in pages:
        content = document.read_text(encoding="utf-8-sig")
        content = re.sub(r"^(?:`{3,}|~{3,}).*?^(?:`{3,}|~{3,})[^\n]*", "", content, flags=re.M | re.S)
        for match in LINK.finditer(content):
            address = urlsplit(match.group(1) or match.group(2))
            if address.scheme or address.netloc or not address.path:
                continue
            path = (document.parent / unquote(address.path)).resolve()
            if not path.is_relative_to(ROOT) or not path.exists():
                failures.append(f"{document.relative_to(ROOT)}: {address.path}")
    if failures:
        raise SystemExit("\n".join(failures))
    print(f"Verified Markdown links in {len(pages)} files.")


if __name__ == "__main__":
    main()
