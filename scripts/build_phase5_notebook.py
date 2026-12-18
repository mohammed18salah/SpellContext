"""Generate a clean nbformat notebook and synced source from the same cells."""

from hashlib import sha256
import json
from pathlib import Path
from textwrap import dedent, indent

ROOT = Path(__file__).resolve().parents[1]
NOTEBOOK = ROOT / "kaggle/notebooks/SpellContext_05_Baseline.ipynb"
SCRIPT = NOTEBOOK.with_suffix(".py")
BOOTSTRAP = ROOT / "src/spellcontext/phase5_input.py"


def _sections():
    return [
        ("01 — Project introduction", r"""
Study isolated English spelling correction on the frozen development splits for Academic NLP Project 7.
M0 ranks the candidate by the Norvig unigram prior. M1 adds the learned Birkbeck edit-channel likelihood.
For observed spelling $x$ and intended word $w$:

$$P(w\mid x)=\frac{P(w)P(x\mid w)}{P(x)},\qquad
\hat w=\underset{w\in C(x)}{\arg\max}\,[\log P(w)+\log P(x\mid w)].$$

$C(x)$ uses the frozen training vocabulary and unrestricted distance one or two. We fit only on training
files, freeze the models, then compare M0 and M1 on Birkbeck **validation** using identical candidates.
The final test partition is excluded from this workflow. See [Kernighan et al. (1990)](https://aclanthology.org/C90-2036/).
""", """
import os
import sys
from pathlib import Path
from pprint import pprint

if sys.version_info < (3, 11):
    raise RuntimeError("Phase 5 requires Python 3.11 or newer")
sys.dont_write_bytecode = True
INPUT_ROOT = Path(@INPUT@)
WORKING_ROOT = Path(@WORK@)
SYNTHETIC_FIXTURE = @SYNTHETIC@
MANIFEST_SHA256 = @MANIFEST@
WORKFLOW_SHA256 = @WORKFLOW@
if not SYNTHETIC_FIXTURE and (sys.platform != "linux" or not WORKING_ROOT.is_dir() or not INPUT_ROOT.is_dir()):
    raise RuntimeError("Run the real Phase 5 notebook only in a Kaggle session")
os.environ["MPLCONFIGDIR"] = str(WORKING_ROOT / ".spellcontext-matplotlib")
print("Synthetic integration fixture" if SYNTHETIC_FIXTURE else "Phase 5 Kaggle baseline validation")
"""),
        ("02 — Environment and package discovery", """
Use a Python CPU session with Matplotlib already available and Internet off. The pinned bootstrap supports
an extracted dataset or the attached ZIP without relying on an account or dataset name. Optional resume
archives are verified separately. The cell records UTC time, versions, available CPUs/RAM, the seed, and
fingerprints for the source code and dataset before importing the verified development modules.
""", BOOTSTRAP.read_text(encoding="utf-8") + """
package_root, manifest, resume_zip = find_development(
    INPUT_ROOT, WORKING_ROOT, MANIFEST_SHA256, synthetic=SYNTHETIC_FIXTURE
)
if any(name == "spellcontext" or name.startswith("spellcontext.") for name in sys.modules):
    raise RuntimeError("Restart the kernel to clear previously imported SpellContext modules")
sys.path.insert(0, str(package_root / "shared/src"))
from spellcontext.phase5_run import Phase5Run

run = Phase5Run(package_root, manifest, MANIFEST_SHA256, WORKING_ROOT, WORKFLOW_SHA256,
                resume_zip, synthetic=SYNTHETIC_FIXTURE)
pprint(run.environment())
"""),
        ("03 — Dataset and split verification", """
The development manifest pins byte counts and SHA-256 values for both splits and the packaged source.
This cell checks the decoded sentence manifests, counts, pair schema, and split boundaries against
the frozen metadata. Expected production counts are **40,608 Norvig training sentences**, **765,773
training tokens**, **8,702 Norvig validation sentences**, **24,305 Birkbeck training pairs**, and
**5,266 Birkbeck validation pairs**. Unknown, duplicate, mismatched, or test attachments fail the input check.
""", "pprint(run.verify_data())"),
        ("04 — Training data exploration", """
Count the frequency and length of training words, lengths of observed misspellings, and exact
unrestricted edit distances before vocabulary filtering. Counts beyond the radius remain visible.
Operation figures use the same replayed training scripts as the channel fit, so their counts are
recorded in Section 6. Section 13 renders these values and labels the unit of each distribution.
""", "pprint(run.explore_training())"),
        ("05 — Fit the unigram distribution", r"""
Use only Norvig training tokens. The unigram probability over its frozen support $V$ is

$$P(w)=\frac{C(w)+\alpha}{N+\alpha|V|}.$$

The default is unsmoothed MLE. If configured, the unknown bucket is an extra support item, never
a candidate. Report the support normalization, training duration, top word frequencies, and memory
observations when available. A compatible resume reuses the frozen model and its recorded timings.
""", "pprint(run.fit_unigram())"),
        ("06 — Fit the error channel", r"""
Use only Birkbeck training pairs in the intended-to-observed direction. Canonical minimum-edit scripts
provide operation counts. The Phase 4 channel smooths those factors and sums legal paths for the
word likelihood, including alternative positions. For this known-error protocol, unchanged words
have zero channel mass. Check budget and character conditional distributions and retain all training
exclusion counts. The operation mix shown here is conditional on all four types being legal.
""", """
pprint(run.fit_channel())
print("Nonzero directed substitution counts:")
pprint({source: {target: count for target, count in row.items() if count}
        for source, row in run.channel.substitution_counts.items() if any(row.values())})
"""),
        ("07 — Build the candidate index", """
Build deletion signatures over the learned training vocabulary. Existing Phase 3 logic verifies the
exact edit distance for each match. Record signature and posting counts, time, and available memory
measurements. M0 and M1 reuse this index and share each retrieved set.
""", "pprint(run.build_index())"),
        ("08 — Freeze models before validation", """
Save inspectable JSON with its model payload and file checksums. Reload it and verify the parameter
round trip. Predictions use the reloaded models. A checkpoint can resume only when its model,
development package, source, configuration, and workflow hashes match.
""", "pprint(run.freeze())"),
        ("09 — Validation performance preflight", """
Sample a fixed set of distinct observed forms with seed 42 and reuse those predictions during full
validation. Measure candidate generation, M0 and M1 scoring, paired inference, and available memory.
The full-runtime estimate is the measured sample mean times the number of distinct observations.
A two-hour budget per invocation can defer an expensive run after saving artifacts and timing evidence.
On a compatible rerun, validation can advance in bounded batches.
""", "pprint(run.preflight())"),
        ("10 — Full paired validation", """
Evaluate both rankers on all expected Birkbeck validation pairs. Unreachable targets and empty
candidate sets count as misses. The primary denominator uses pairs. Conditional accuracy uses covered
pairs only, and the secondary cohort uses observed forms absent from Birkbeck training. Latency uses
one cold sample per distinct observed form, with nearest-rank P95. Checkpointed samples retain their
original timings. An incomplete run reports status and timing evidence rather than primary metrics.
""", "pprint(run.validate_all())\npprint(run.measure_validation())"),
        ("11 — Detailed predictions", """
Write a deterministic row per validation pair. Include exact distance, out-of-vocabulary and coverage
flags, Top-3 lists, target rank and score components, and a failure category. An incomplete run keeps
its distinct-observation checkpoint without presenting a partial table as the full export.
""", "pprint(run.export_predictions())"),
        ("12 — Validation error analysis", """
Inspect changes in both directions, shared failures, unreachable targets, observed forms with distinct
validation targets, and covered words ranked outside Top-3. The CSV gives genuine examples from each
available category with their IDs. Empty categories stay empty. Categories are measurements; causes
should be treated as hypotheses and checked against scores and example context.
""", "pprint(run.analyze_errors())"),
        ("13 — Scientific figures", """
Export PNG at 300 DPI and SVG. Training plots show count and length distributions, minimum edit
counts, operation counts, budget probabilities, and directed substitutions. Complete Validation
plots show M0/M1 Top-1 and Top-3, coverage and failure categories, paired latency, and model
disagreements. Synthetic fixtures are labeled as such throughout.
""", "pprint(run.charts())"),
        ("14 — Downloadable artifacts", """
Export the run report, status, logs, data and code fingerprints, frozen models, and available
results under the working directory. Verify the results ZIP and save a separate resume ZIP. An
incomplete run still exports the model and checkpoint but keeps full evaluation metrics pending.
""", "pprint(run.export())"),
    ]


def render(manifest_sha, *, input_root="/kaggle/input", working_root="/kaggle/working", synthetic=False):
    sections = [(title, dedent(description).strip(), dedent(code).strip()) for title, description, code in _sections()]
    workflow = sha256(json.dumps(sections, ensure_ascii=False).encode()).hexdigest()
    replacements = {"@INPUT@": str(input_root), "@WORK@": str(working_root), "@SYNTHETIC@": synthetic,
                    "@MANIFEST@": manifest_sha, "@WORKFLOW@": workflow}
    cells = []
    script = ['"""Synchronized source for SpellContext_05_Baseline.ipynb."""', "", 'if __name__ == "__main__":']
    for index, (title, description, code) in enumerate(sections, 1):
        for old, value in replacements.items():
            code = code.replace(old, repr(value))
        compile(code, f"phase5-cell-{index}", "exec")
        cells.extend([
            {"cell_type": "markdown", "id": f"section-{index:02d}", "metadata": {},
             "source": f"## {title}\n\n{description}"},
            {"cell_type": "code", "id": f"code-{index:02d}", "metadata": {}, "source": code,
             "execution_count": None, "outputs": []},
        ])
        script.extend(["", f"    # {title}", indent(code, "    ")])
    notebook = {"cells": cells, "metadata": {
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
        "language_info": {"name": "python"},
        "spellcontext": {"workflow_sha256": workflow, "development_manifest_sha256": manifest_sha,
                         "data_class": "synthetic" if synthetic else "frozen"},
    }, "nbformat": 4, "nbformat_minor": 5}
    script_text = "\n".join(script) + "\n"
    compile(script_text, "phase5-script", "exec")
    return notebook, script_text


if __name__ == "__main__":
    checksums = json.loads((ROOT / "kaggle/ready/development_checksums.json").read_text(encoding="utf-8"))
    notebook, script = render(checksums["manifest_sha256"])
    NOTEBOOK.write_text(json.dumps(notebook, indent=2, ensure_ascii=False) + "\n", encoding="utf-8", newline="\n")
    SCRIPT.write_text(script, encoding="utf-8", newline="\n")
    print(f"Generated {len(notebook['cells'])} cells in {NOTEBOOK.name} and {SCRIPT.name}")
