"""Render measured Phase 5 validation and synthetic Phase 6 teaching figures."""

import json
from pathlib import Path
from shutil import copyfile

from matplotlib import rc_context
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from matplotlib.patches import Rectangle

from demo_contextual import demo
from render_candidate_figures import BLUE_BG, INK, MUTED, ORANGE, RULE, TEAL, TEAL_BG, panel

ROOT = Path(__file__).resolve().parents[1]


def bigram_probability(model):
    figure, axis = panel("How a bigram probability is computed",
                         "Synthetic fixture · add-alpha smoothing for a next-word event", height=4.1)
    previous, word = "walked", "across"
    numerator = model.bigram_counts[previous][word]
    outgoing = sum(model.bigram_counts[previous].values())
    support = len(model.support)
    probability = model.probability(word, previous)
    axis.text(0.055, .633, r"$P(w\mid l)=\dfrac{C(l,w)+\alpha}{\sum_{v\in V_{out}} C(l,v)+\alpha|V_{out}|}$",
              color=INK, fontsize=24)
    axis.add_patch(Rectangle((.053, .22), .89, .21, facecolor=TEAL_BG, edgecolor=RULE))
    axis.text(.076, .335, f"P(across | walked) = ({numerator} + {model.alpha:g}) / "
              f"({outgoing} + {model.alpha:g} × {support}) = {probability:.4f}", color=TEAL,
              family="monospace", fontsize=17, va="center")
    axis.text(.054, .105, "The outcome vocabulary includes <unk> and </s>. The start marker is context only.",
              color=MUTED, fontsize=11)
    return figure


def pipeline(examples):
    first = examples[0]
    top = first["scores"][0]
    figure, axis = panel("Correct one token with its neighbors",
                         "Synthetic fixture · walked [acress] the", height=4.1)
    stages = (
        ("Retrieve", f"{len(first['M1'])} candidates\nat distance 1–2"),
        ("Score M1", f"Across: log prior\n+ log channel = {top['M1']:.2f}"),
        ("Add both bigrams", f"Across: left + right\n= {top['context']:.2f} (λ = 1)"),
        ("Rerank", f"{first['M2'][0]} ranks first\nM2 score {top['M2']:.2f}"),
    )
    for i, (label, detail) in enumerate(stages):
        x = .053 + i * .227
        axis.add_patch(Rectangle((x, .28), .209, .39, facecolor=TEAL_BG if i == 3 else BLUE_BG, edgecolor=RULE))
        axis.text(x + .014, .558, label, fontsize=12, color=INK, weight="bold")
        axis.text(x + .014, .43, detail, fontsize=10.5, color=MUTED, va="top", linespacing=1.4)
        if i < 3:
            axis.text(x + .218, .46, "→", color=TEAL, ha="center", va="center", fontsize=10)
    axis.text(.054, .12, "M1 and M2 rank the same candidates under the same known-error policy.",
              color=MUTED, fontsize=11)
    return figure


def plots(title, subtitle, *, size=(8.2, 4.7)):
    figure = Figure(figsize=size, layout="constrained", facecolor="white")
    FigureCanvasAgg(figure)
    axis = figure.subplots()
    figure.suptitle(title, color=INK, weight="bold", fontsize=17)
    axis.set_title(subtitle, color=MUTED, fontsize=11)
    axis.spines[["top", "right"]].set_visible(False)
    axis.grid(axis="y", color=RULE, linewidth=.7)
    axis.set_axisbelow(True)
    axis.tick_params(colors=MUTED)
    return figure, axis


def rankings(examples):
    figure, axis = plots("The same typo gets two different corrections",
                         "Synthetic M2 rank scores · higher is better")
    words = ["across", "acres", "actress"]
    for i, (row, color) in enumerate(zip(examples, (TEAL, "#456d98"), strict=True)):
        values = {entry["word"]: entry["M2"] for entry in row["scores"]}
        x = [point + (i - .5) * .23 for point in range(len(words))]
        axis.scatter(x, [values[word] for word in words], color=color, s=70, zorder=3,
                     label=f"{row['left']} … {row['right']}")
        for point, word in zip(x, words, strict=True):
            axis.annotate(f"{values[word]:.2f}", (point, values[word]), xytext=(0, 9),
                          textcoords="offset points", ha="center", fontsize=9, color=color)
    axis.set(xlim=(-.48, 2.48), ylim=(-18, -7), ylabel="Combined M2 log score", xlabel="Candidate",
             xticks=range(len(words)), xticklabels=words)
    axis.legend(loc="lower left", frameon=True)
    return figure


def baseline(metrics):
    figure, axis = plots("The error channel improves the isolated baseline",
                         f"Phase 5 · Birkbeck validation · {metrics['pairs']:,} word pairs")
    for i, (model, color) in enumerate((("M0", "#456d98"), ("M1", TEAL))):
        rows = [metrics["models"][model][k] for k in ("top1", "top3")]
        bars = axis.bar([x + (i - .5) * .33 for x in range(2)], [row["percent"] for row in rows],
                        width=.3, color=color, label=model)
        axis.bar_label(bars, labels=[f"{row['percent']:.2f}%" for row in rows], padding=4, color=INK)
    axis.set(ylim=(0, 57), ylabel="Accuracy (%)", xticks=[0, 1], xticklabels=["Top-1", "Top-3"])
    axis.legend(loc="upper left", frameon=False)
    return figure


def coverage(metrics):
    diagnoses = metrics["diagnostics"]
    beyond = diagnoses["beyond_distance_2"]["count"]
    oov = diagnoses["out_of_vocabulary"]["count"]
    overlap = diagnoses["oov_beyond_overlap"]["count"]
    counts = [diagnoses["candidate_coverage"]["count"], beyond - overlap, oov - overlap, overlap]
    if sum(counts) != metrics["pairs"]:
        raise ValueError("coverage figure groups do not account for the full denominator")
    figure, axis = plots("Candidate retrieval sets the accuracy ceiling",
                         f"Phase 5 · Birkbeck validation · {metrics['pairs']:,} word pairs", size=(8.7, 4.5))
    labels = ["Gold retrieved", "Beyond two edits only", "Out of vocabulary only", "Both limitations"]
    bars = axis.barh(labels, counts, color=[TEAL, ORANGE, "#a26a46", "#667d91"])
    axis.invert_yaxis()
    axis.grid(axis="y", visible=False)
    axis.grid(axis="x", color=RULE, linewidth=.7)
    axis.bar_label(bars, labels=[f"{n:,} ({100*n/metrics['pairs']:.2f}%)" for n in counts], padding=5, color=INK)
    axis.set(xlabel="Validation pairs", xlim=(0, max(counts)*1.3))
    return figure


def main():
    model, examples = demo()
    data = ROOT / "evidence/experiments/phase5/metrics/validation_metrics.json"
    validation = json.loads(data.read_text(encoding="utf-8"))["primary"]
    with rc_context({"font.family": "DejaVu Sans", "svg.fonttype": "none", "svg.hashsalt": "spellcontext-phase6"}):
        for name, figure in (
            ("bigram_probability", bigram_probability(model)), ("contextual_pipeline", pipeline(examples)),
            ("contextual_ranking", rankings(examples)), ("phase5_baseline_comparison", baseline(validation)),
            ("phase5_coverage_limits", coverage(validation)),
        ):
            for extension in ("png", "svg"):
                path = ROOT / "report/figures" / f"phase6_{name}.{extension}"
                figure.savefig(path, dpi=300, metadata={"Date": None} if extension == "svg" else None)
                copyfile(path, ROOT / "presentation/assets" / path.name)
            print(f"{name}: PNG and SVG in report/figures and presentation/assets")


if __name__ == "__main__":
    main()
