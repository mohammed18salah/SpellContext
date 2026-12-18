# %% [markdown]
# # SpellContext · Phase 7
#
# ## Noisy-channel spelling correction with bigram context
#
# This notebook fits the training-only bigram and measures the effect of context on a frozen, synthetic contextual validation benchmark. The frozen M1 and both data development partitions come from a checksummed package. Run every cell in order on a Kaggle CPU with Internet off. Mount the Phase 7 development ZIP or its extracted contents as notebook input.
#
# The experiment corrects one designated token, with an edit radius of two. Candidate generation and M1 scoring are shared by all models. With $x$ the observed spelling and $w$ a candidate, the frozen model uses
#
# $$s_{\mathrm{M1}}(w;x)=\log P(w)+\log P(x\mid w).$$

# %%
"""Standard-library bootstrap embedded in the notebook before project imports."""

import json
from hashlib import file_digest, sha256
from pathlib import Path, PurePosixPath
import stat
from tempfile import mkdtemp
from zipfile import BadZipFile, ZipFile

def checked_zip_members(archive, paths):
    """Require an exact archive file list and reject links and unsafe names."""
    entries = {}
    directory_names = set()
    allowed_dirs = {parent.as_posix() for path in paths for parent in PurePosixPath(path).parents}
    for info in archive.infolist():
        name = info.filename.rstrip("/") if info.is_dir() else info.filename
        leaf = PurePosixPath(name)
        mode = stat.S_IFMT(info.external_attr >> 16)
        if (name != leaf.as_posix() or leaf.is_absolute() or ".." in leaf.parts
                or "\\" in name or ":" in name or mode not in (0, stat.S_IFREG, stat.S_IFDIR)
                or name in entries or name in directory_names or info.flag_bits & 1):
            raise ValueError(f"unsafe or repeated archive member: {info.filename}")
        if info.is_dir():
            if name not in allowed_dirs or mode == stat.S_IFREG:
                raise ValueError(f"unexpected archive directory: {name}")
            directory_names.add(name)
        else:
            if name not in paths or mode == stat.S_IFDIR:
                raise ValueError(f"unexpected archive file: {name}")
            entries[name] = info
    if entries.keys() != paths:
        raise ValueError(f"archive is missing files: {sorted(paths - entries.keys())}")
    return entries


def digest_file(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


DEVELOPMENT_NAME = "SpellContext_Development.zip"
INPUT_KIND = "spellcontext.phase7.development"
PREFIX = "phase6/shared/src/spellcontext/"


def verify_manifest(raw, pin, synthetic=False):
    if sha256(raw).hexdigest() != pin:
        raise ValueError("unexpected Phase 7 package manifest digest")
    manifest = json.loads(raw)
    if (manifest["package_kind"], manifest["schema_version"], manifest["synthetic_fixture"]) != (
        INPUT_KIND, 1, synthetic,
    ):
        raise ValueError("unexpected Phase 7 package kind or scope")
    return manifest


def verify_paths(root, manifest):
    expected = {name for name in manifest["files"] if name.startswith("phase6/")}
    actual = {path.relative_to(root).as_posix() for path in (root / "phase6").rglob("*")
              if path.is_file() or path.is_symlink()}
    if actual != expected:
        raise ValueError("unexpected or missing files in the extracted Phase 6 payload")
    for name, record in manifest["files"].items():
        path = root / name
        if (not path.is_file() or path.resolve() != root / name
                or path.stat().st_size != record["bytes"] or digest_file(path) != record["sha256"]):
            raise ValueError(f"invalid extracted development file: {name}")


def verify_zip(path, pin, *, synthetic=False, extract_to=None):
    with ZipFile(path) as archive:
        entry = archive.getinfo("manifest.json")
        if entry.file_size > 65536:
            raise ValueError("oversize development manifest")
        raw = archive.read(entry)
        manifest = verify_manifest(raw, pin, synthetic)
        entries = checked_zip_members(archive, manifest["files"].keys() | {"manifest.json"})
        for name, record in manifest["files"].items():
            if entries[name].file_size != record["bytes"]:
                raise ValueError(f"invalid development file size: {name}")
            body = archive.read(entries[name])
            if sha256(body).hexdigest() != record["sha256"]:
                raise ValueError(f"invalid development file checksum: {name}")
            if extract_to is not None:
                target = extract_to / name
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_bytes(body)
        if extract_to is not None:
            (extract_to / "manifest.json").write_bytes(raw)
    return manifest


def find_package(input_root, work, pin, *, synthetic=False):
    """Discover only the pinned package and never extract unrelated archives."""
    failures = []
    for marker in sorted(input_root.rglob("manifest.json")):
        if (not (marker.parent / "phase6/manifest.json").is_file()
                or marker.is_symlink() or marker.stat().st_size > 65536):
            continue
        raw = marker.read_bytes()
        if sha256(raw).hexdigest() != pin:
            continue
        root = marker.parent.resolve()
        try:
            manifest = verify_manifest(raw, pin, synthetic)
            verify_paths(root, manifest)
        except (OSError, ValueError) as error:
            failures.append(f"{marker}: {error}")
            continue
        return root, manifest
    for archive_path in sorted(input_root.rglob(DEVELOPMENT_NAME)):
        try:
            cached = work / f".spellcontext_phase7_inputs_{pin[:16]}"
            if cached.is_dir():
                manifest = verify_zip(archive_path, pin, synthetic=synthetic)
                verify_paths(cached.resolve(), manifest)
            else:
                from shutil import rmtree

                staging = Path(mkdtemp(prefix="phase7-input-", dir=work))
                try:
                    manifest = verify_zip(archive_path, pin, synthetic=synthetic, extract_to=staging)
                    staging.rename(cached)
                finally:
                    if staging.exists():
                        rmtree(staging)
            return cached.resolve(), manifest
        except (OSError, ValueError, KeyError, RuntimeError, BadZipFile) as error:
            failures.append(f"{archive_path}: {error}")
    detail = "\n".join(failures) or "No matching archive or extracted manifest was found."
    raise FileNotFoundError(f"Attach the verified Phase 7 development package.\n{detail}")

# %% [markdown]
# ## Verify inputs and record the runtime
#
# The pinned manifest identifies the exact input inventory and its SHA256 hashes. The run identity includes the split hashes, code, configuration and frozen M1 hash. Phase 5 used isolated spelling-pair validation. Its 5,266-pair denominator differs from the contextual benchmark denominator, so its metrics are printed separately.

# %%
import sys

INPUT = Path('\\kaggle\\input')
WORK = Path('\\kaggle\\working')
MANIFEST_SHA256 = 'b738c23aae31f7dd96c90fbb31f20c267c6c98fb99200616329373bd466fe6b1'
SYNTHETIC_FIXTURE = False

WORK.mkdir(parents=True, exist_ok=True)
package, manifest = find_package(INPUT, WORK, MANIFEST_SHA256, synthetic=SYNTHETIC_FIXTURE)
code_root = (package / 'phase6/shared/src').resolve()
sys.dont_write_bytecode = True
sys.path.insert(0, str(code_root))

from spellcontext.phase7_run import Phase7Run

if not Path(sys.modules['spellcontext'].__file__).resolve().is_relative_to(code_root):
    raise RuntimeError('Restart the kernel before running with a different package path.')

run = Phase7Run(package, manifest, MANIFEST_SHA256, INPUT, WORK)
print((run.output / 'metadata/environment.json').read_text(encoding='utf-8'))
isolated = json.loads((package / 'phase5_verification.json').read_bytes())['primary']
print('Phase 5 isolated validation reference:', isolated)

# %% [markdown]
# ## Fit counts, construct the benchmark and tune
#
# Fit once on Norvig training sentences using the frozen M1 vocabulary $V$. Map external words to $\langle\mathrm{unk}\rangle$ and count start and end boundaries separately. For next-token support $\mathcal{V}=V\cup\{\langle\mathrm{unk}\rangle,\langle/\mathrm{s}\rangle\}$, apply
#
# $$P_{\alpha}(w\mid u)=\frac{c(u,w)+\alpha}{\sum_{v\in\mathcal{V}} c(u,v)+\alpha|\mathcal{V}|}.$$
#
# The runner checks row normalization, freezes the artifact and reuses its counts across smoothing settings.
#
# **Synthetic contextual benchmark constructed from held-out sentences and observed Birkbeck spelling errors.** The Phase 6 builder joins Norvig validation sentences with Birkbeck validation pairs, using seed 42 and at most one injected error per sentence. The output records the two input IDs, both normalized sentence strings, the designated position and the neighboring tokens. Construction favors targets with available context in the corpus. It is a correction benchmark with positions supplied in advance.
#
# For left and right neighbors $\ell$ and $r$, rank the same candidate set by
#
# $$s_{\mathrm{M2}}(w;x,\ell,r)=s_{\mathrm{M1}}(w;x)+\lambda\big[\log P_{\alpha}(w\mid\ell)+\log P_{\alpha}(r\mid w)\big].$$
#
# One M1 computation per observed form supplies all candidate components. Each example and smoothing setting caches both context terms. A fixed preflight subset checks exact agreement against direct scoring. The grid crosses $\alpha\in\{0.01,0.1,1.0\}$ with $\lambda\in\{0,0.25,0.5,1,2\}$. Select highest Top-1, highest Top-3, smallest $\lambda$, then smallest $\alpha$. The three zero-weight rows reuse the exact M1 predictions.
#
# Report $\mathrm{Top}\text{-}k=N_{\mathrm{correct},k}/N_{\mathrm{all}}$ and candidate coverage separately. Coverage-conditional accuracy uses $N_{\mathrm{covered}}$ as denominator. Fixes and regressions use paired Top-1 correctness. Execution records progress and publishes the portable checkpoint if the configured session budget is reached.

# %%
status = run.execute()
print('Phase 7 execution status:', status['status'])

# %% [markdown]
# ## Inspect validation artifacts
#
# The summary, paired error analysis, tuning table and figures use measured contextual validation outputs from this run. The two `acress` probes have a separate file. A complete run publishes the results ZIP and the resume ZIP. An incomplete run publishes a verified resume ZIP and its status. The selection is frozen for a later, separate held-out evaluation.

# %%
if status['status'] == 'complete':
    print((run.output / 'report/summary.md').read_text(encoding='utf-8'))
    print('Results SHA256:', status['results']['sha256'])
print('Resume SHA256:', status['resume']['sha256'])
