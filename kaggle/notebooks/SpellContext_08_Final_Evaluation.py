# %% [markdown]
# # SpellContext · Phase 8 final held-out evaluation
#
# Run all cells in a private Kaggle Python notebook on CPU with Internet off. Attach the final evaluation package as a private input. The manifest pins the final partitions, frozen models, selected parameters, code, and written protocol. The notebook uses the fitted artifacts directly.
#
# ## Experiment A · Isolated correction
#
# Compare M0 with M1 on every frozen Birkbeck test pair. A separate sensitivity cohort contains observed forms absent from the union of Birkbeck training and validation. Use identical radius-two candidates and the known-error unchanged-word policy.
#
# $$s_{\mathrm{M0}}=\log P(w), \qquad s_{\mathrm{M1}}=\log P(w)+\log P(x\mid w).$$

# %%
"""Pinned final-test input bootstrap. The notebook embeds this standard-library module."""

import json
from hashlib import file_digest, sha256
from pathlib import Path, PurePosixPath
from shutil import rmtree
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


PACKAGE = "SpellContext_Final_Evaluation.zip"
KIND = "spellcontext.phase8.final-evaluation"


def verify_manifest(raw, pin, synthetic):
    if sha256(raw).hexdigest() != pin:
        raise ValueError("final evaluation input manifest hash mismatch")
    manifest = json.loads(raw)
    if (manifest["schema_version"], manifest["kind"], manifest["split"], manifest["synthetic"]) != (1, KIND, "test", synthetic):
        raise ValueError("unexpected final evaluation package scope")
    return manifest


def verify_zip(path, pin, *, synthetic=False, target=None):
    with ZipFile(path) as archive:
        marker = archive.getinfo("manifest.json")
        if marker.file_size > 65536:
            raise ValueError("oversize evaluation manifest")
        raw = archive.read(marker)
        manifest = verify_manifest(raw, pin, synthetic)
        entries = checked_zip_members(archive, manifest["files"].keys() | {"manifest.json"})
        for name, record in manifest["files"].items():
            if entries[name].file_size != record["bytes"]:
                raise ValueError(f"unexpected evaluation input size: {name}")
            body = archive.read(entries[name])
            if sha256(body).hexdigest() != record["sha256"]:
                raise ValueError(f"evaluation input SHA256 mismatch: {name}")
            if target is not None:
                destination = target / name
                destination.parent.mkdir(parents=True, exist_ok=True)
                destination.write_bytes(body)
        if target is not None:
            (target / "manifest.json").write_bytes(raw)
    return manifest


def verify_tree(root, manifest):
    expected_source = {name for name in manifest["files"] if name.startswith("shared/src/")}
    local_source = {p.relative_to(root).as_posix() for p in (root / "shared/src").rglob("*") if p.is_file() or p.is_symlink()}
    if expected_source != local_source:
        raise ValueError("unexpected or missing files in evaluation source tree")
    for name, record in manifest["files"].items():
        path = root / name
        if (path.resolve() != path or not path.is_file() or path.stat().st_size != record["bytes"]
                or digest_file(path) != record["sha256"]):
            raise ValueError(f"extracted evaluation input mismatch: {name}")


def find_package(inputs, work, pin, *, synthetic=False):
    failures = []
    for marker in sorted(inputs.rglob("manifest.json")):
        if marker.is_symlink() or not (marker.parent / "evaluation_protocol.md").is_file() or marker.stat().st_size > 65536:
            continue
        try:
            manifest = verify_manifest(marker.read_bytes(), pin, synthetic)
            root = marker.parent.resolve()
            verify_tree(root, manifest)
            return root, manifest
        except (OSError, ValueError) as error:
            failures.append(str(error))
    for zipped in sorted(inputs.rglob(PACKAGE)):
        cache = work / f".spellcontext_phase8_{pin[:16]}"
        try:
            if cache.is_dir():
                manifest = verify_zip(zipped, pin, synthetic=synthetic)
                verify_tree(cache.resolve(), manifest)
            else:
                staging = Path(mkdtemp(prefix="phase8-input-", dir=work))
                try:
                    manifest = verify_zip(zipped, pin, synthetic=synthetic, target=staging)
                    staging.rename(cache)
                finally:
                    if staging.exists():
                        rmtree(staging)
            return cache.resolve(), manifest
        except (BadZipFile, OSError, ValueError, KeyError, RuntimeError) as error:
            failures.append(str(error))
    detail = "\n".join(failures) or "No matching Phase 8 input was mounted."
    raise FileNotFoundError(f"Attach the verified Phase 8 evaluation package.\n{detail}")

# %% [markdown]
# ## Experiment B · Correction with context
#
# **Synthetic contextual benchmark constructed from held-out sentences and observed Birkbeck spelling errors.** The Phase 6 builder uses seed 42 and the final Norvig and Birkbeck partitions. It injects one observed spelling error at a known position of an unused matching sentence. The runner freezes this benchmark before scoring.
#
# $$s_{\mathrm{M2}}=s_{\mathrm{M1}}+\lambda[\log P_{\alpha}(w\mid\ell)+\log P_{\alpha}(r\mid w)].$$
#
# The validation-selected values are $\alpha=0.01$ and $\lambda=1.0$. Test outcomes are read only for evaluation under these frozen choices.

# %%
import sys

INPUT = Path('/kaggle/input')
WORK = Path('/kaggle/working')
MANIFEST_SHA256 = '732af6d4e7fe5486d937044020818c38f86b73e012204c7eb19078fe5b38efaf'
SYNTHETIC_FIXTURE = False

WORK.mkdir(parents=True, exist_ok=True)
package, manifest = find_package(INPUT, WORK, MANIFEST_SHA256, synthetic=SYNTHETIC_FIXTURE)
module_root = (package / 'shared/src').resolve()
sys.dont_write_bytecode = True
sys.path.insert(0, str(module_root))

from spellcontext.phase8_run import FinalEvaluation

if not Path(sys.modules['spellcontext'].__file__).resolve().is_relative_to(module_root):
    raise RuntimeError('Restart the notebook kernel before changing input packages.')
run = FinalEvaluation(package, manifest, MANIFEST_SHA256, INPUT, WORK)
print((run.output / 'metadata/environment.json').read_text(encoding='utf-8'))

# %% [markdown]
# ## Paired evaluation and uncertainty
#
# Top-$k$ divides the number of correct rankings by the full cohort size. Conditional accuracy uses only covered cases. Report absolute differences in percentage points and relative error reduction. In each Top-1 comparison an exact two-sided McNemar test conditions on the discordant pairs, using an equal directional probability under the null.
#
# $$p=\min\left(1,\ 2\textstyle\sum_{i=0}^{\min(b,c)}\binom{b+c}{i}2^{-(b+c)}\right).$$
#
# Repeated targets and observed forms can create dependence. The report provides repetition counts and treats the exact p-values as nominal. It keeps validation, both final populations, and the two illustrative probes traceable as distinct evidence.

# %%
status = run.execute()
print('Phase 8 execution status:', status['status'])

# %% [markdown]
# ## Downloadable evidence
#
# The results ZIP is published only after the frozen benchmarks are fully scored and the archive verifies. The resume ZIP carries the run identity and the compatible committed checkpoint. A session that reaches its budget writes incomplete status and the resume ZIP.

# %%
if status['status'] == 'complete':
    print((run.output / 'report/summary.md').read_text(encoding='utf-8'))
    print('Results SHA256:', status['results']['sha256'])
print('Resume SHA256:', status['resume']['sha256'])
