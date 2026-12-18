"""Render five Phase 4 figures from the synthetic baseline demonstration."""

from pathlib import Path
from shutil import copyfile

from matplotlib import rc_context
from matplotlib.figure import Figure
from matplotlib.patches import Rectangle

from demo_noisy_channel import demo_models
from render_candidate_figures import BLUE_BG, INK, MUTED, ORANGE, RULE, TEAL, TEAL_BG, panel
from spellcontext.edit_alignment import shortest_edit_script

ROOT = Path(__file__).resolve().parents[1]


def bayes(engine) -> Figure:
    figure, axis = panel("The noisy-channel score",
                         "Computed for candidate hello and observation helo in the synthetic fixture.", height=4.5)
    candidate = next(row for row in engine.rank("helo") if row.word == "hello")
    axis.text(0.053, 0.671, r"$P(w\mid x)\ \propto\ P(w)\,P(x\mid w)$",
              fontsize=28, color=INK, va="center")
    columns = (
        ("Unigram prior", f"P(hello) = {candidate.unigram_probability:.5f}", f"log prior  {candidate.log_prior:.4f}"),
        ("Error channel", f"P(helo|hello) = {candidate.error_likelihood:.5f}",
         f"log likelihood  {candidate.log_error_likelihood:.4f}"),
        ("M1 rank score", f"{candidate.log_score:.4f}", "Sum of log terms"),
    )
    for i, (title, value, detail) in enumerate(columns):
        x = 0.053 + 0.306 * i
        axis.add_patch(Rectangle((x, 0.21), 0.279, 0.32, facecolor=(TEAL_BG if i == 2 else BLUE_BG), edgecolor=RULE))
        axis.text(x + 0.016, 0.468, title, fontsize=13, weight="bold", color=INK)
        axis.text(x + 0.016, 0.353, value, fontsize=13, family="monospace", color=TEAL)
        axis.text(x + 0.016, 0.262, detail, fontsize=10.5, color=MUTED)
        if i < 2:
            axis.text(x + 0.292, 0.269, ("+", "=")[i], ha="center", va="center",
                      fontsize=15, weight="bold", color=TEAL)
    axis.text(0.053, 0.082, "The observation is fixed while comparing candidates for the same token.",
              fontsize=11, color=MUTED)
    return figure


def unigram(prior) -> Figure:
    figure, _ = panel("Unigram probabilities from counts",
                      f"Selected words in the synthetic training fixture · {prior.total_tokens} tokens in the denominator.",
                      height=5)
    axis = figure.add_axes((0.12, 0.17, 0.80, 0.56))
    words = ("held", "help", "hero", "hello")
    bars = axis.bar(words, [prior.probability(w) for w in words], color=[TEAL, "#56829b", "#56829b", ORANGE],
                    width=0.56)
    axis.bar_label(bars, labels=[f"{prior.counts[w]}/{prior.total_tokens} = {prior.probability(w):.3f}"
                                for w in words], padding=5, fontsize=12, color=INK)
    axis.set_ylabel("P(word)", fontsize=12, color=INK)
    axis.set_ylim(0, 0.085)
    axis.spines[["top", "right"]].set_visible(False)
    axis.set_axisbelow(True)
    axis.grid(axis="y", color=RULE, linewidth=0.7)
    axis.tick_params(axis="both", labelsize=11, colors=MUTED)
    return figure


def generation(channel) -> Figure:
    figure, axis = panel("Edit events in the spelling channel",
                         "Synthetic likelihoods sum all modeled paths to the shown outcome.", height=5)
    axis.text(0.055, 0.696, "Shortest event", fontsize=12, color=MUTED, weight="bold")
    axis.text(0.371, 0.696, "Intended → observed", fontsize=12, color=MUTED, weight="bold")
    axis.text(0.747, 0.696, "Word likelihood", fontsize=12, color=MUTED, weight="bold")
    for i, (intended, observed) in enumerate((("he", "hee"), ("hello", "helo"), ("ten", "teh"), ("the", "teh"))):
        y = 0.55 - i * 0.13
        script = shortest_edit_script(intended, observed)
        assert script is not None and len(script) == 1
        axis.add_patch(Rectangle((0.053, y - 0.03), 0.89, 0.102, facecolor=BLUE_BG, edgecolor="none"))
        axis.text(0.067, y + 0.02, script[0].operation.capitalize(), fontsize=13, color=INK, va="center")
        axis.text(0.371, y + 0.02, f"{intended}  →  {observed}", fontsize=15,
                  family="monospace", color=INK, va="center")
        axis.text(0.747, y + 0.02, f"{channel.likelihood(observed, intended):.7f}",
                  fontsize=14, color=TEAL, va="center")
    axis.text(0.055, 0.073, "A positional operation is one event. A word likelihood pools every path to its outcome.",
              fontsize=11, color=MUTED)
    return figure


def ranking(engine) -> Figure:
    figure, axis = panel("How the channel changes candidate order",
                         "Observed helo · synthetic vocabulary and training errors.", height=5.2)
    m0 = {row.word: row.rank for row in engine.rank("helo", mode="M0")}
    m1 = {row.word: row.rank for row in engine.rank("helo", mode="M1")}
    locations = (0.295, 0.706)
    winner = min(m1, key=m1.get)
    axis.text(locations[0], 0.724, "M0  Unigram only", ha="center", fontsize=14, color=INK, weight="bold")
    axis.text(locations[1], 0.724, "M1  Unigram + channel", ha="center", fontsize=14, color=INK, weight="bold")
    for word, rank0 in m0.items():
        rank1 = m1[word]
        y0, y1 = 0.611 - 0.10 * (rank0 - 1), 0.611 - 0.10 * (rank1 - 1)
        color = TEAL if word == winner else "#899dad"
        axis.plot(locations, (y0, y1), color=color, lw=3 if word == winner else 1.4)
        axis.scatter(locations, (y0, y1), s=26, color=color)
        axis.text(0.27, y0, f"{rank0}. {word}", ha="right", va="center", fontsize=13, color=INK)
        axis.text(0.73, y1, f"{rank1}. {word}", va="center", fontsize=13, color=INK)
    axis.text(0.053, 0.084, f"{winner} moves from rank {m0[winner]} to rank {m1[winner]} when the likelihood is included.",
              fontsize=12, color=TEAL, weight="bold")
    return figure


def confusions(channel) -> Figure:
    figure, axis = panel("Directed substitution counts",
                         "Synthetic training alignments · rows show intended letters and columns show observed letters.",
                         height=5.4)
    counts = channel.substitution_counts
    rows = [source for source, row in counts.items() if sum(row.values())]
    columns = sorted({symbol for row in counts.values() for symbol, count in row.items() if count})
    cells = [[source, *(counts[source].get(observed, 0) if source != observed else "—" for observed in columns)]
             for source in rows]
    table = axis.table(cellText=cells, colLabels=["Intended", *columns], cellLoc="center",
                       colWidths=[0.24, *[0.76 / len(columns)] * len(columns)], bbox=(0.17, 0.22, 0.66, 0.49))
    table.auto_set_font_size(False)
    table.set_fontsize(15)
    for (r, c), cell in table.get_celld().items():
        highlighted = r > 0 and c > 0 and isinstance(cells[r - 1][c], int) and cells[r - 1][c] > 0
        cell.set_facecolor(TEAL_BG if highlighted else BLUE_BG if (r == 0 or c == 0) else "white")
        cell.set_edgecolor(RULE)
        cell.get_text().set_color(TEAL if highlighted else INK)
        if highlighted or r == 0 or c == 0:
            cell.get_text().set_weight("bold")
    axis.text(0.053, 0.095, "Only letters seen in substitutions are displayed. The channel smooths valid unseen events.",
              fontsize=11, color=MUTED)
    return figure


def main() -> None:
    prior, channel, engine = demo_models()
    report = ROOT / "report" / "figures"
    presentation = ROOT / "presentation" / "assets"
    with rc_context({"font.family": "DejaVu Sans", "svg.fonttype": "none", "svg.hashsalt": "spellcontext-phase4"}):
        for name, figure in (
            ("phase4_bayes_pipeline", bayes(engine)),
            ("phase4_unigram_counts", unigram(prior)),
            ("phase4_edit_channel", generation(channel)),
            ("phase4_m0_m1_ranking", ranking(engine)),
            ("phase4_confusion_matrix", confusions(channel)),
        ):
            for extension in ("png", "svg"):
                path = report / f"{name}.{extension}"
                figure.savefig(path, dpi=170, metadata={"Date": None} if extension == "svg" else None)
                copyfile(path, presentation / path.name)
            print(f"{name}: PNG and SVG in report/figures and presentation/assets")


if __name__ == "__main__":
    main()
