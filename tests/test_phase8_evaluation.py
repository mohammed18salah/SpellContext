import ast
from pathlib import Path, PureWindowsPath

import pytest

from spellcontext.phase8_metrics import exact_mcnemar, paired_metrics


@pytest.mark.parametrize(("fixes", "regressions", "expected"), [(0, 0, 1), (3, 0, .25), (3, 1, .625), (4, 4, 1)])
def test_exact_mcnemar_uses_two_sided_binomial_tails(fixes, regressions, expected):
    assert exact_mcnemar(fixes, regressions) == expected
    assert exact_mcnemar(regressions, fixes) == expected


def test_extreme_exact_mcnemar_retains_scientific_value():
    from spellcontext.phase8_metrics import _mcnemar_decimal

    assert 0 < _mcnemar_decimal(4000, 0) < _mcnemar_decimal(1000, 0)


def test_paired_metrics_include_empty_retrieval_and_report_repeated_targets():
    def record(observed, target, a, b, covered, sentence):
        return {"observed": observed, "target": target, "rankings": {"M1": a, "M2": b}, "covered": covered,
                "candidate_count": 2 if covered else 0, "oov": not covered, "beyond": not covered,
                "sentence_id": sentence, "cold_ms": {"M1": 1.0}, "m2_rerank_ms": .2}

    rows = [record("cte", "cat", ["cut", "cat"], ["cat"], True, "s1"),
            record("kat", "cat", ["cat"], ["bat", "cat"], True, "s2"),
            record("frr", "unicorn", [], [], False, "s3")]
    result = paired_metrics(rows, "M1", "M2", contextual=True)
    assert result["models"]["M1"]["top1"]["denominator"] == 3
    assert result["models"]["M2"]["top3_covered"]["percent"] == 100
    assert result["paired_top1"] == {"both_correct": 0, "fixes": 1, "regressions": 1, "both_wrong": 1}
    assert result["diagnostics"]["beyond_and_oov"]["count"] == 1
    assert result["statistics"]["repeated_targets"]["examples_in_repeated_groups"] == 2
    assert result["statistics"]["repeated_source_sentences"]["repeated_groups"] == 0


def test_notebook_kaggle_paths_do_not_depend_on_host_path_style(monkeypatch):
    root = Path(__file__).resolve().parents[1]
    monkeypatch.syspath_prepend(str(root / "scripts"))
    import build_phase8_notebook

    notebook, script = build_phase8_notebook.render("a"*64)
    code = "\n".join(cell["source"] for cell in notebook["cells"] if cell["cell_type"] == "code")
    for source in (code, script):
        tree = ast.parse(source)
        paths = {node.targets[0].id: node.value.args[0].value for node in tree.body if isinstance(node, ast.Assign)
                 and isinstance(node.targets[0], ast.Name) and node.targets[0].id in {"INPUT", "WORK"}}
        assert paths == {"INPUT": "/kaggle/input", "WORK": "/kaggle/working"}
        assert all(path != str(PureWindowsPath(path)) for path in paths.values())
        compile(source, "kaggle", "exec")
