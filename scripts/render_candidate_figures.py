"""Render Phase 3's four synthetic teaching figures as PNG and SVG."""

from pathlib import Path
from shutil import copyfile
import sys

from matplotlib import rc_context
from matplotlib.axes import Axes
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from matplotlib.patches import FancyArrowPatch, Rectangle

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from demo_candidates import SYNTHETIC_VOCABULARY
from spellcontext.candidate_generator import CandidateGenerator
from spellcontext.edit_distance import damerau_levenshtein_distance, distance_matrix

INK = "#192d40"
MUTED = "#435c70"
TEAL = "#17665f"
ORANGE = "#8d452d"
BLUE_BG = "#eef4f8"
TEAL_BG = "#e5f3ef"
ORANGE_BG = "#fff0e7"
RULE = "#d8e3eb"


def panel(title: str, subtitle: str, *, height: float) -> tuple[Figure, Axes]:
    figure = Figure(figsize=(10.5, height), facecolor="white")
    FigureCanvasAgg(figure)
    axis = figure.add_axes((0, 0, 1, 1), xlim=(0, 1), ylim=(0, 1))
    axis.set_axis_off()
    axis.text(0.052, 0.91, title, fontsize=25, weight="bold", color=INK, va="center")
    axis.text(0.053, 0.83, subtitle, fontsize=12, color=MUTED, va="center")
    return figure, axis


def edit_operations() -> Figure:
    figure, axis = panel("Four unit-cost edit operations", "Illustrative word pairs · each transformation costs 1.", height=5.2)
    for x, y, label, source, target, detail in (
        (0.053, 0.45, "Insertion", "helo", "hello", "Insert a second l."),
        (0.515, 0.45, "Deletion", "boook", "book", "Remove one o."),
        (0.053, 0.12, "Substitution", "cat", "cot", "Replace a with o."),
        (0.515, 0.12, "Adjacent transposition", "teh", "the", "Swap the neighboring e and h."),
    ):
        assert damerau_levenshtein_distance(source, target) == 1
        axis.add_patch(Rectangle((x, y), 0.432, 0.27, facecolor=BLUE_BG, edgecolor=RULE))
        axis.text(x + 0.025, y + 0.207, label, fontsize=14, weight="bold", color=INK)
        axis.text(x + 0.025, y + 0.112, f"{source}  →  {target}", fontsize=20,
                  family="monospace", weight="bold", color=TEAL)
        axis.text(x + 0.025, y + 0.042, detail, fontsize=11, color=MUTED)
    return figure


def candidate_pipeline() -> Figure:
    figure, axis = panel("Candidate generation pipeline", "Synthetic query acress · search radius 2", height=3.9)
    steps = (
        ("Normalize", "Trim edge space,\nlowercase, apply NFC.\nCheck the alphabet."),
        ("Look up signatures", "Delete 0–2 query\nletters. Unite matching\nvocabulary postings."),
        ("Verify distance", "Filter by length and\ncompute exact distance\nwithin the bound."),
        ("Return candidates", "Keep both distance tiers.\nSort by distance and\nthen alphabetically."),
    )
    for index, (label, description) in enumerate(steps):
        x = 0.053 + index * 0.229
        axis.add_patch(Rectangle((x, 0.27), 0.208, 0.38, facecolor=BLUE_BG, edgecolor=RULE))
        axis.text(x + 0.013, 0.567, label, fontsize=12, weight="bold", color=INK)
        axis.text(x + 0.013, 0.456, description, fontsize=10.2, color=MUTED, va="top", linespacing=1.45)
        if index < len(steps) - 1:
            axis.add_patch(FancyArrowPatch((x + 0.208, 0.46), (x + 0.228, 0.46),
                                           arrowstyle="-|>", color=TEAL, mutation_scale=11))
    axis.text(0.053, 0.135, "The same unranked candidates can feed future scoring models.",
              fontsize=12, color=TEAL, weight="bold")
    return figure


def computed_matrix() -> Figure:
    source, target = "CA", "ABC"
    matrix = distance_matrix(source, target)
    figure, axis = panel("Damerau–Levenshtein prefix matrix",
                         "Computed for CA → ABC · rows are source prefixes and columns are target prefixes.",
                         height=5)
    rows = [[prefix, *costs] for prefix, costs in zip(("∅", "C", "CA"), matrix)]
    table = axis.table(cellText=rows, colLabels=["", "∅", "A", "AB", "ABC"],
                       colWidths=[0.16, 0.21, 0.21, 0.21, 0.21],
                       cellLoc="center", bbox=(0.053, 0.21, 0.58, 0.49))
    table.auto_set_font_size(False)
    table.set_fontsize(15)
    for (row, column), cell in table.get_celld().items():
        cell.set_edgecolor(RULE)
        cell.set_facecolor(BLUE_BG if row == 0 or column == 0 else "white")
        cell.get_text().set_color(INK)
        if row == 0 or column == 0:
            cell.get_text().set_weight("bold")
    last = table[len(source) + 1, len(target) + 1]
    last.set_facecolor(TEAL)
    last.get_text().set_color("white")
    last.get_text().set_weight("bold")
    axis.text(0.70, 0.638, f"Exact distance  {matrix[-1][-1]}", fontsize=17, color=TEAL, weight="bold")
    axis.text(0.70, 0.49, "CA  →  AC  →  ABC", fontsize=14, color=INK, family="monospace", weight="bold")
    axis.text(0.70, 0.391, "Transpose C and A.\nThen insert B between them.",
              fontsize=11, color=MUTED, va="top", linespacing=1.5)
    axis.text(0.053, 0.09, "∅ denotes the empty prefix. This example has Optimal String Alignment distance 3.",
              fontsize=11, color=MUTED)
    return figure


def candidate_distances() -> Figure:
    candidates = CandidateGenerator(SYNTHETIC_VOCABULARY).generate("acress")
    figure, axis = panel("Distance 1 and distance 2 both survive",
                         "Computed for acress using the hand-built teaching vocabulary.", height=4.8)
    for distance, x, fill, color in ((1, 0.053, TEAL_BG, TEAL), (2, 0.515, ORANGE_BG, ORANGE)):
        words = [candidate.word for candidate in candidates if candidate.edit_distance == distance]
        axis.add_patch(Rectangle((x, 0.21), 0.432, 0.51, facecolor=fill, edgecolor="none"))
        axis.text(x + 0.022, 0.646, f"Distance {distance}", fontsize=16, weight="bold", color=color)
        axis.text(x + 0.41, 0.646, str(len(words)), fontsize=16, weight="bold", color=color, ha="right")
        for index, word in enumerate(words):
            row, column = divmod(index, 2)
            axis.text(x + 0.024 + column * 0.215, 0.527 - row * 0.102, word,
                      fontsize=16, family="monospace", color=INK)
    axis.text(0.053, 0.102, "Distance order makes the output reproducible. Word frequency and context belong to scoring.",
              fontsize=11, color=MUTED)
    return figure


def main() -> None:
    report = ROOT / "report" / "figures"
    presentation = ROOT / "presentation" / "assets"
    with rc_context({"font.family": "DejaVu Sans", "svg.fonttype": "none", "svg.hashsalt": "spellcontext-phase3"}):
        for name, make_figure in (
            ("phase3_edit_operations", edit_operations),
            ("phase3_candidate_pipeline", candidate_pipeline),
            ("phase3_distance_matrix", computed_matrix),
            ("phase3_candidate_distances", candidate_distances),
        ):
            figure = make_figure()
            for extension in ("png", "svg"):
                source = report / f"{name}.{extension}"
                figure.savefig(source, dpi=170, metadata={"Date": None} if extension == "svg" else None)
                copyfile(source, presentation / source.name)
            print(f"{name}: PNG and SVG in report/figures and presentation/assets")


if __name__ == "__main__":
    main()
