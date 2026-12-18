"""Build the Kaggle notebook and a script with exactly the same code cells."""

from inspect import getsource
import json
from pathlib import Path
import sys

from build_phase7_package import DESTINATION, ROOT
from spellcontext.phase5_input import checked_zip_members, digest_file

NOTEBOOK = ROOT / "kaggle/notebooks/SpellContext_07_Contextual.ipynb"
SCRIPT = NOTEBOOK.with_suffix(".py")


def render(pin, *, input_root=Path("/kaggle/input"), working_root=Path("/kaggle/working"), synthetic=False):
    bootstrap = (ROOT / "src/spellcontext/phase7_input.py").read_text(encoding="utf-8")
    standard_library_helpers = getsource(checked_zip_members) + "\n\n" + getsource(digest_file)
    bootstrap = bootstrap.replace("from .phase5_input import checked_zip_members, digest_file", standard_library_helpers)
    cells = [
        ("markdown", r"""# SpellContext · Phase 7

## Noisy-channel spelling correction with bigram context

This notebook fits the training-only bigram and measures the effect of context on a frozen, synthetic contextual validation benchmark. The frozen M1 and both data development partitions come from a checksummed package. Run every cell in order on a Kaggle CPU with Internet off. Mount the Phase 7 development ZIP or its extracted contents as notebook input.

The experiment corrects one designated token, with an edit radius of two. Candidate generation and M1 scoring are shared by all models. With $x$ the observed spelling and $w$ a candidate, the frozen model uses

$$s_{\mathrm{M1}}(w;x)=\log P(w)+\log P(x\mid w).$$"""),
        ("code", bootstrap.rstrip()),
        ("markdown", r"""## Verify inputs and record the runtime

The pinned manifest identifies the exact input inventory and its SHA256 hashes. The run identity includes the split hashes, code, configuration and frozen M1 hash. Phase 5 used isolated spelling-pair validation. Its 5,266-pair denominator differs from the contextual benchmark denominator, so its metrics are printed separately."""),
        ("code", f"""import sys

INPUT = Path({str(input_root)!r})
WORK = Path({str(working_root)!r})
MANIFEST_SHA256 = {pin!r}
SYNTHETIC_FIXTURE = {synthetic!r}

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
print('Phase 5 isolated validation reference:', isolated)"""),
        ("markdown", r"""## Fit counts, construct the benchmark and tune

Fit once on Norvig training sentences using the frozen M1 vocabulary $V$. Map external words to $\langle\mathrm{unk}\rangle$ and count start and end boundaries separately. For next-token support $\mathcal{V}=V\cup\{\langle\mathrm{unk}\rangle,\langle/\mathrm{s}\rangle\}$, apply

$$P_{\alpha}(w\mid u)=\frac{c(u,w)+\alpha}{\sum_{v\in\mathcal{V}} c(u,v)+\alpha|\mathcal{V}|}.$$

The runner checks row normalization, freezes the artifact and reuses its counts across smoothing settings.

**Synthetic contextual benchmark constructed from held-out sentences and observed Birkbeck spelling errors.** The Phase 6 builder joins Norvig validation sentences with Birkbeck validation pairs, using seed 42 and at most one injected error per sentence. The output records the two input IDs, both normalized sentence strings, the designated position and the neighboring tokens. Construction favors targets with available context in the corpus. It is a correction benchmark with positions supplied in advance.

For left and right neighbors $\ell$ and $r$, rank the same candidate set by

$$s_{\mathrm{M2}}(w;x,\ell,r)=s_{\mathrm{M1}}(w;x)+\lambda\big[\log P_{\alpha}(w\mid\ell)+\log P_{\alpha}(r\mid w)\big].$$

One M1 computation per observed form supplies all candidate components. Each example and smoothing setting caches both context terms. A fixed preflight subset checks exact agreement against direct scoring. The grid crosses $\alpha\in\{0.01,0.1,1.0\}$ with $\lambda\in\{0,0.25,0.5,1,2\}$. Select highest Top-1, highest Top-3, smallest $\lambda$, then smallest $\alpha$. The three zero-weight rows reuse the exact M1 predictions.

Report $\mathrm{Top}\text{-}k=N_{\mathrm{correct},k}/N_{\mathrm{all}}$ and candidate coverage separately. Coverage-conditional accuracy uses $N_{\mathrm{covered}}$ as denominator. Fixes and regressions use paired Top-1 correctness. Execution records progress and publishes the portable checkpoint if the configured session budget is reached."""),
        ("code", "status = run.execute()\nprint('Phase 7 execution status:', status['status'])"),
        ("markdown", r"""## Inspect validation artifacts

The summary, paired error analysis, tuning table and figures use measured contextual validation outputs from this run. The two `acress` probes have a separate file. A complete run publishes the results ZIP and the resume ZIP. An incomplete run publishes a verified resume ZIP and its status. The selection is frozen for a later, separate held-out evaluation."""),
        ("code", """if status['status'] == 'complete':
    print((run.output / 'report/summary.md').read_text(encoding='utf-8'))
    print('Results SHA256:', status['results']['sha256'])
print('Resume SHA256:', status['resume']['sha256'])"""),
    ]
    notebook_cells, script_blocks = [], []
    for index, (kind, source) in enumerate(cells, 1):
        cell = {"cell_type": kind, "id": f"phase7-{index:02}", "metadata": {}, "source": source}
        if kind == "code":
            cell.update(execution_count=None, outputs=[])
            script_blocks.append("# %%\n" + source)
        else:
            script_blocks.append("# %% [markdown]\n" + "\n".join(f"# {line}" if line else "#" for line in source.splitlines()))
        notebook_cells.append(cell)
    notebook = {"cells": notebook_cells, "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python",
                                                                      "name": "python3"},
                                                      "language_info": {"name": "python", "file_extension": ".py"}},
                "nbformat": 4, "nbformat_minor": 5}
    return notebook, "\n\n".join(script_blocks) + "\n"


def main():
    receipt = json.loads((DESTINATION.parent / "development_checksums.json").read_bytes())
    notebook, script = render(receipt["manifest_sha256"])
    NOTEBOOK.parent.mkdir(exist_ok=True, parents=True)
    NOTEBOOK.write_text(json.dumps(notebook, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    SCRIPT.write_text(script, encoding="utf-8")
    print(NOTEBOOK)
    print(SCRIPT)


if __name__ == "__main__":
    main()
