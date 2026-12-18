"""Read the audited research release and the archived candidate pools."""

from contextlib import closing
from dataclasses import dataclass
from hashlib import sha256
import json
from pathlib import Path
import sqlite3
from zipfile import ZipFile

from pydantic import BaseModel

from .inference import ArtifactsError, verified_bytes

AUDIT_SHA = "c6e07bdb68aba1190d0a7779cbe2c3a8744ba18a4b77c35df1e7797669735017"
STATS_SHA = "a1ed92586d4c6a2b043f684ef386cfee04dfd1b169d2e2e28df00fde60a73256"
PHASE_MANIFESTS = {7: "6e3cc071a9c00dcf97c7d3e4fb90b2e693d7c494a596cc67cca2483572e90422",
                   8: "cc31a65180955344eef78635d4f9fd81f028dff8ec170eb8e2a2c749094e988d"}


class Accuracy(BaseModel):
    id: str
    top1_count: int
    top3_count: int
    top1: float
    top3: float


class Cohort(BaseModel):
    id: str
    label: str
    split: str
    dataset: str
    pairs: int
    covered: int
    coverage: float
    models: list[Accuracy]
    beyond_two: int | None = None
    out_of_vocabulary: int | None = None
    fixes: int
    regressions: int
    top1_gain: float
    top3_gain: float
    exact_mcnemar_p: str | None = None
    source: str


class DatasetSplit(BaseModel):
    name: str
    pairs: int
    sentences: int
    tokens: int


class Metrics(BaseModel):
    dataset_id: str
    vocabulary_size: int
    raw_pairs: int
    eligible_pairs: int
    splits: list[DatasetSplit]
    validation: list[Cohort]
    final_test: list[Cohort]


class TuningRow(BaseModel):
    alpha: float
    weight: float
    top1: float
    top3: float
    pairs: int


class Measurement(BaseModel):
    cohort: str
    stage: str
    value: float
    unit: str


class Experiments(BaseModel):
    selected_alpha: float
    selected_weight: float
    grid: list[TuningRow]
    measurements: list[Measurement]
    contextual_matched: int
    contextual_available: int


class EvidenceCase(BaseModel):
    id: str
    pair_id: str
    cohort: str
    category: str
    observed: str
    target: str
    sentence: str | None = None
    corrupted: str | None = None
    distance: int
    covered: bool
    oov: bool
    rankings: dict[str, list[str]]
    measured: str
    hypothesis: str | None = None
    candidates: list[tuple[str, int]]
    score_components: list[dict] | dict[str, list[dict]]


class Figure(BaseModel):
    id: str
    group: str
    title: str
    svg: str
    png: str
    source: str


@dataclass(slots=True)
class Evidence:
    metrics: Metrics
    experiments: Experiments
    errors: list[EvidenceCase]
    figures: list[Figure]
    assets: dict[str, tuple[bytes, str]]


def _cohort(identifier, label, split, dataset, source, pairs, covered, counts, fixes, regressions,
            *, beyond_two=None, out_of_vocabulary=None, exact_mcnemar_p=None):
    models = []
    for model in dict.fromkeys(key.split("_")[0] for key in counts):
        top1, top3 = counts[f"{model}_top1"], counts[f"{model}_top3"]
        models.append(Accuracy(id=model, top1_count=top1, top3_count=top3, top1=100*top1/pairs, top3=100*top3/pairs))
    before, after = models
    return Cohort(id=identifier, label=label, split=split, dataset=dataset, source=source, pairs=pairs, covered=covered,
                  coverage=100*covered/pairs, models=models, beyond_two=beyond_two, out_of_vocabulary=out_of_vocabulary,
                  fixes=fixes, regressions=regressions, top1_gain=100*(after.top1_count-before.top1_count)/pairs,
                  top3_gain=100*(after.top3_count-before.top3_count)/pairs, exact_mcnemar_p=exact_mcnemar_p)


def _figures(root, audit):
    grouped = {}
    assets = {}
    for figure in audit["figures"]:
        file = Path(figure["file"])
        identifier = f"{file.parent.name}--{file.stem}"
        extension = file.suffix[1:]
        key = f"{identifier}.{extension}"
        assets[key] = (verified_bytes(root / "results/final" / file, figure["sha256"]),
                       "image/svg+xml" if extension == "svg" else "image/png")
        entry = grouped.setdefault(identifier, {"id": identifier, "group": file.parent.name,
            "title": file.stem.removeprefix(file.stem.split("_")[0]+"_") if file.stem[:1].isdigit() else file.stem,
            "source": figure["source"].rsplit(".", 1)[0]})
        entry[extension] = f"/api/research/figures/{key}"
    return [Figure.model_validate({**item, "title": item["title"].replace("_", " ").capitalize()}) for item in grouped.values()], assets


def _error_cases(root, audit, report):
    categories = (
        ("isolated", "fix", "Noisy-channel correction", "birkbeck-000124"),
        ("contextual", "fix", "Contextual correction", "birkbeck-000302"),
        ("contextual", "regression", "Contextual regression", "birkbeck-000152"),
        ("contextual", "beyond", "Beyond two edits", "birkbeck-000148"),
        ("isolated", "out_of_vocabulary", "Outside vocabulary", "birkbeck-000446"),
        ("isolated", "ranked_poorly", "Ranking failure", "birkbeck-000133"),
        ("contextual", "acress_type_fix", "Ambiguous spelling", "birkbeck-001839"),
        ("contextual", "acress_type_fix", "Ambiguous spelling", "birkbeck-002435"),
    )
    from contextlib import closing
    from io import BytesIO

    archive = verified_bytes(root / "evidence/experiments/phase8/archives/SpellContext_Phase8_Resume.zip",
                             audit["final_test"]["archive_sha256"]["Resume"])
    with ZipFile(BytesIO(archive)) as zipped, closing(sqlite3.connect(":memory:")) as database:
        database.deserialize(zipped.read("predictions/checkpoint.sqlite3"))
        database.execute("PRAGMA trusted_schema=OFF")
        result = []
        for cohort, key, label, pair in categories:
            row = next(record for record in report[cohort][key]["examples"] if record["pair_id"] == pair)
            saved = database.execute("SELECT result FROM queries WHERE observed=?", (f"iso:{row['observed']}",)).fetchone()
            candidates = sorted((c["word"], c["edit_distance"]) for c in json.loads(saved[0])["M1"])
            if len(candidates) != row["candidate_count"]:
                raise ArtifactsError("Archived case and ranked candidate pool disagree.")
            result.append(EvidenceCase(id=f"{cohort}-{pair}", pair_id=pair, cohort=cohort, category=label,
                observed=row["observed"], target=row["target"], sentence=row.get("original"), corrupted=row.get("corrupted"),
                distance=row["edit_distance"], covered=row["covered"], oov=row["oov"], rankings=row["rankings"],
                measured=row["verified_facts"], hypothesis=row.get("linguistic_hypothesis"), candidates=candidates,
                score_components=row["scores"]))
    return result


def load_evidence(root: Path) -> Evidence:
    audit = json.loads(verified_bytes(root / "results/final/FINAL_RESULTS.json", AUDIT_SHA))
    stats = json.loads(verified_bytes(root / "data/processed/dataset_stats.json", STATS_SHA))
    archive_records = {phase: json.loads(verified_bytes(root / f"evidence/experiments/phase{phase}/metadata/artifact_manifest.json", pin))
                       for phase, pin in PHASE_MANIFESTS.items()}

    def archived_json(phase, name):
        return json.loads(verified_bytes(root / f"evidence/experiments/phase{phase}" / name, archive_records[phase]["files"][name]))

    def counts(data):
        return {k: v for k, v in data.items() if k in ("M0_top1", "M0_top3", "M1_top1", "M1_top3", "M2_top1", "M2_top3")}

    a = audit["validation"]["phase5_isolated"]["primary"]
    b = audit["validation"]["phase7_contextual"]["primary"]
    validation = [_cohort("isolated_validation", "Isolated validation", "validation", "Observed Birkbeck spellings",
                          "Phase 5 · isolated validation metrics", a["pairs"], a["covered"], counts(a), a["fixes"], a["regressions"],
                          beyond_two=a["beyond_distance_2"], out_of_vocabulary=a["oov"]),
                  _cohort("contextual_validation", "Contextual validation", "validation", "Injected Birkbeck spellings at known positions",
                          "Phase 7 · contextual validation metrics", b["examples"], b["covered"], counts(b), b["fixes"], b["regressions"])]
    final_test = []
    for name, label, dataset in (("isolated", "Isolated final test", "Observed Birkbeck spellings"),
            ("contextual", "Contextual final test", "Injected Birkbeck spellings at known positions"),
            ("isolated_development_unseen_observed", "Isolated sensitivity analysis", "Observed forms absent from development")):
        record = audit["final_test"]["cohorts"][name]
        final_test.append(_cohort(name, label, "test", dataset, "Phase 8 · final held-out evaluation", record["pairs"],
            record["covered"], record["correct"], record["paired_top1"]["fixes"], record["paired_top1"]["regressions"],
            beyond_two=record["diagnostics"]["beyond_distance_2"]["count"], out_of_vocabulary=record["diagnostics"]["out_of_vocabulary"]["count"],
            exact_mcnemar_p=record["exact_mcnemar_p"]))
    metrics = Metrics(dataset_id=audit["dataset_id"], vocabulary_size=audit["frozen_integrity"]["vocabulary_size"],
        raw_pairs=stats["birkbeck"]["parsed_pairs"], eligible_pairs=stats["birkbeck"]["eligible_pairs"],
        splits=[DatasetSplit(name=k, pairs=stats["birkbeck"]["counts"][k]["pairs"], **stats["big_txt"]["split_counts"][k])
                for k in ("train", "validation", "test")], validation=validation, final_test=final_test)
    grid = [TuningRow(alpha=r["alpha"], weight=r["lambda"], top1=r["top1_accuracy"]*100, top3=r["top3_accuracy"]*100,
                      pairs=r["examples"]) for r in archived_json(7, "metrics/tuning_results.json")]
    selected = audit["validation"]["phase7_contextual"]["selected"]
    construction = audit["final_test"]["construction"]
    experiments = Experiments(selected_alpha=selected["alpha"], selected_weight=selected["lambda"], grid=grid,
        contextual_matched=construction["matched_pairs"], contextual_available=construction["input_pairs"], measurements=[
            Measurement(cohort="Phase 7 validation", stage="Bigram fitting", value=archived_json(7, "logs/count_fit.json")["seconds"], unit="s"),
            Measurement(cohort="Phase 8 final test", stage="Session before archive", value=archived_json(8, "logs/status.json")["session_seconds_before_archive"], unit="s"),
            Measurement(cohort="Phase 8 isolated test", stage="M1 cold median", value=audit["final_test"]["cohorts"]["isolated"]["latency_ms"]["M1"]["median"], unit="ms"),
        ])
    figures, assets = _figures(root, audit)
    return Evidence(metrics, experiments, _error_cases(root, audit, archived_json(8,"report/error_analysis.json")), figures, assets)

PUBLIC_EVIDENCE_SHA256 = '70cdbafbaa4e47852e205aa695e3d2595e3a36cadbbfb4ed2ffca7386bfeaa2e'


def load_public_evidence(root: Path) -> Evidence:
    snapshot = json.loads(verified_bytes(root / "results/public_evidence.json", PUBLIC_EVIDENCE_SHA256))
    figures, assets = [], {}
    for record in snapshot["figures"]:
        digests = record.pop("asset_sha256")
        for name, digest in digests.items():
            kind = "image/svg+xml" if name.endswith(".svg") else "image/png"
            assets[name] = (verified_bytes(root / "assets/figures" / name, digest), kind)
        figures.append(Figure.model_validate(record))
    return Evidence(
        Metrics.model_validate(snapshot["metrics"]),
        Experiments.model_validate(snapshot["experiments"]),
        [EvidenceCase.model_validate(case) for case in snapshot["errors"]],
        figures,
        assets,
    )
