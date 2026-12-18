"""Build matching notebook and Python bodies with host-independent Kaggle paths."""

from inspect import getsource
import json

from build_phase8_package import DESTINATION, ROOT
from spellcontext.phase5_input import checked_zip_members, digest_file

NOTEBOOK = ROOT / "kaggle/notebooks/SpellContext_08_Final_Evaluation.ipynb"
SCRIPT = NOTEBOOK.with_suffix(".py")


def render(pin, input_root="/kaggle/input", working_root="/kaggle/working", *, synthetic=False):
    bootstrap = (ROOT / "src/spellcontext/phase8_input.py").read_text(encoding="utf-8")
    bootstrap = bootstrap.replace("from .phase5_input import checked_zip_members, digest_file",
                                  getsource(checked_zip_members) + "\n\n" + getsource(digest_file))
    blocks = [
        ("markdown", r"""# SpellContext · Phase 8 final held-out evaluation

Run all cells in a private Kaggle Python notebook on CPU with Internet off. Attach the final evaluation package as a private input. The manifest pins the final partitions, frozen models, selected parameters, code, and written protocol. The notebook uses the fitted artifacts directly.

## Experiment A · Isolated correction

Compare M0 with M1 on every frozen Birkbeck test pair. A separate sensitivity cohort contains observed forms absent from the union of Birkbeck training and validation. Use identical radius-two candidates and the known-error unchanged-word policy.

$$s_{\mathrm{M0}}=\log P(w), \qquad s_{\mathrm{M1}}=\log P(w)+\log P(x\mid w).$$"""),
        ("code", bootstrap.rstrip()),
        ("markdown", r"""## Experiment B · Correction with context

**Synthetic contextual benchmark constructed from held-out sentences and observed Birkbeck spelling errors.** The Phase 6 builder uses seed 42 and the final Norvig and Birkbeck partitions. It injects one observed spelling error at a known position of an unused matching sentence. The runner freezes this benchmark before scoring.

$$s_{\mathrm{M2}}=s_{\mathrm{M1}}+\lambda[\log P_{\alpha}(w\mid\ell)+\log P_{\alpha}(r\mid w)].$$

The validation-selected values are $\alpha=0.01$ and $\lambda=1.0$. Test outcomes are read only for evaluation under these frozen choices."""),
        ("code", f"""import sys

INPUT = Path({str(input_root)!r})
WORK = Path({str(working_root)!r})
MANIFEST_SHA256 = {pin!r}
SYNTHETIC_FIXTURE = {synthetic!r}

WORK.mkdir(parents=True, exist_ok=True)
package, manifest = find_package(INPUT, WORK, MANIFEST_SHA256, synthetic=SYNTHETIC_FIXTURE)
module_root = (package / 'shared/src').resolve()
sys.dont_write_bytecode = True
sys.path.insert(0, str(module_root))

from spellcontext.phase8_run import FinalEvaluation

if not Path(sys.modules['spellcontext'].__file__).resolve().is_relative_to(module_root):
    raise RuntimeError('Restart the notebook kernel before changing input packages.')
run = FinalEvaluation(package, manifest, MANIFEST_SHA256, INPUT, WORK)
print((run.output / 'metadata/environment.json').read_text(encoding='utf-8'))"""),
        ("markdown", r"""## Paired evaluation and uncertainty

Top-$k$ divides the number of correct rankings by the full cohort size. Conditional accuracy uses only covered cases. Report absolute differences in percentage points and relative error reduction. In each Top-1 comparison an exact two-sided McNemar test conditions on the discordant pairs, using an equal directional probability under the null.

$$p=\min\left(1,\ 2\textstyle\sum_{i=0}^{\min(b,c)}\binom{b+c}{i}2^{-(b+c)}\right).$$

Repeated targets and observed forms can create dependence. The report provides repetition counts and treats the exact p-values as nominal. It keeps validation, both final populations, and the two illustrative probes traceable as distinct evidence."""),
        ("code", "status = run.execute()\nprint('Phase 8 execution status:', status['status'])"),
        ("markdown", """## Downloadable evidence

The results ZIP is published only after the frozen benchmarks are fully scored and the archive verifies. The resume ZIP carries the run identity and the compatible committed checkpoint. A session that reaches its budget writes incomplete status and the resume ZIP."""),
        ("code", """if status['status'] == 'complete':
    print((run.output / 'report/summary.md').read_text(encoding='utf-8'))
    print('Results SHA256:', status['results']['sha256'])
print('Resume SHA256:', status['resume']['sha256'])"""),
    ]
    cells, scripts = [], []
    for index, (kind, source) in enumerate(blocks, 1):
        cell = {"cell_type": kind, "id": f"phase8-{index:02}", "metadata": {}, "source": source}
        if kind == "code":
            cell.update(execution_count=None, outputs=[])
            scripts.append("# %%\n" + source)
        else:
            scripts.append("# %% [markdown]\n" + "\n".join(f"# {line}" if line else "#" for line in source.splitlines()))
        cells.append(cell)
    metadata = {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                "language_info": {"name": "python", "file_extension": ".py"}}
    return {"cells": cells, "metadata": metadata, "nbformat": 4, "nbformat_minor": 5}, "\n\n".join(scripts) + "\n"


def main():
    pin = json.loads((DESTINATION.parent / "evaluation_checksums.json").read_bytes())["manifest_sha256"]
    notebook, script = render(pin)
    NOTEBOOK.parent.mkdir(parents=True, exist_ok=True)
    NOTEBOOK.write_text(json.dumps(notebook, ensure_ascii=False, indent=2)+"\n", encoding="utf-8")
    SCRIPT.write_text(script, encoding="utf-8")
    print(NOTEBOOK)
    print(SCRIPT)


if __name__ == "__main__":
    main()
