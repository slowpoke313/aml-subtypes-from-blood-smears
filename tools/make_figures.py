"""Draw the data figures of the paper from the result files.

    python tools/make_figures.py
    python tools/make_figures.py --results . --out my_figures    # your own run

Writes Figures 2 to 6 of the main text and Figures S5 and S6 of Online
Resource 1 to figures/, as PDF and PNG. Figure 1 is a drawing without data.
Figures S1 to S4 show cell images: experiments 23, 24 and 27 write these sheets
to their output folders when they run (see README.txt, section 9).

This script was written for the repository. It shows the same data as the
figures in the paper, but the layout is not identical.
"""
import argparse
import json
import sys
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
from make_tables import (CLASSES, CONDITIONS, ENCODERS, HEADS,  # noqa: E402
                         PRIMARY, Results, arms, condition, lymphocytes)

BLUE, ORANGE, GREEN = "#0072B2", "#D55E00", "#009E73"
YELLOW, SKY, GREY = "#E69F00", "#56B4E9", "#4D4D4D"
COLOURS = {"E7": BLUE, "SCEMILA": ORANGE, "ABMIL": GREEN}
NAMES = {"E7": "Linear rule", "SCEMILA": "Class-wise head", "ABMIL": "ABMIL"}
plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Liberation Sans", "Arial", "DejaVu Sans"],
    "font.size": 7, "axes.titlesize": 8, "axes.labelsize": 7.5,
    "xtick.labelsize": 7, "ytick.labelsize": 7, "legend.fontsize": 7,
    "legend.frameon": False, "axes.spines.top": False,
    "axes.spines.right": False, "axes.linewidth": 0.7,
    "xtick.major.width": 0.7, "ytick.major.width": 0.7,
    "pdf.fonttype": 42, "savefig.bbox": "tight", "savefig.pad_inches": 0.04})


def letter(ax, text, x=-0.02):
    ax.set_title(text, loc="left", fontweight="bold", fontsize=9, x=x)


def bars(ax, y, value, low, high, colour, marker="o", filled=True, size=4.5):
    ax.plot([low, high], [y, y], color=colour, lw=1.1, zorder=2)
    ax.plot(value, y, marker, color=colour, ms=size, zorder=3, mew=1.1,
            mfc=colour if filled else "white")


def stripes(ax, n):
    for y in range(0, n, 2):
        ax.axhspan(y - 0.5, y + 0.5, color="0.95", lw=0, zorder=0)
    ax.set_ylim(n - 0.5, -0.5)
    ax.tick_params(axis="y", length=0)


def figure2(r):
    """Matched benchmark."""
    table = r.csv(22, "method_summary.csv").set_index("method")
    rules = ["E7", "ABMIL", "SCEMILA"]
    values = np.array([[100 * table.f1_macro_mean[f"{e}+{a}"] for a in rules]
                       for e in ENCODERS])
    fig, (a, b) = plt.subplots(1, 2, figsize=(6.6, 2.9),
                               gridspec_kw={"wspace": 0.55})
    a.imshow(values, cmap="Greens", vmin=60, vmax=95, aspect="auto")
    for (i, j), v in np.ndenumerate(values):
        a.text(j, i, f"{v:.1f}", ha="center", va="center",
               color="white" if v > 80 else "black",
               fontweight="bold" if (i, j) == (1, 0) else "normal")
    a.add_patch(plt.Rectangle((-0.5, 0.5), 1, 1, fill=False, ec="black",
                              lw=1.3))
    a.set_xticks(range(3), [NAMES[x] for x in rules])
    a.set_yticks(range(6), [n + ("†" if "Bloom" in n else "")
                            for n in ENCODERS.values()])
    a.tick_params(length=0)
    a.spines[:].set_visible(False)
    a.set_title("Macro-F1 (%)")
    a.set_xlabel("† self-supervised on about 80% of AML-Hehr patients",
                 color=GREY)
    letter(a, "a", -0.6)

    with open(r.path(22, "experiment22_summary.json"), encoding="utf-8") as f:
        published = {x["encoder"]: float(x["published_f1_weighted"].split()[0])
                     for x in json.load(f)[
                         "reproduction_vs_published_dinobloom_abmil"]}
    order = ["DinoBloom_S", "DinoBloom_B", "DinoBloom_L", "DinoBloom_G",
             "DINOv2_Base"]
    for y, e in enumerate(order):
        ours = 100 * table.f1_weighted_mean[f"{e}+ABMIL"]
        b.plot([published[e], ours], [y, y], color="0.85", lw=2.5, zorder=1)
        b.plot(published[e], y, "o", color=YELLOW, ms=5,
               label="" if y else "Published for DinoBloom")
        b.plot(ours, y, "o", color=BLUE, ms=5,
               label="" if y else "This study")
        b.text(max(published[e], ours) + 2, y, va="center", color=GREY,
               s=f"{ours - published[e]:+.1f}".replace("-", "−"))
    b.set_yticks(range(5), [ENCODERS[e].replace(" (generic)", "")
                            for e in order])
    b.set_xlim(40, 106)
    b.set_ylim(4.6, -0.6)
    b.set_xlabel("Weighted F1 of ABMIL (%)")
    b.legend(loc="upper center", bbox_to_anchor=(0.5, -0.15), ncol=2)
    b.set_title("Published and matched evaluation")
    letter(b, "b", -0.3)
    return fig


def figure3(r):
    """Confusion matrices on the confirmation splits."""
    table = r.csv(28, "internal_method_summary.csv").set_index("method")
    stored = ["CBFB_MYH11", "NPM1", "control", "PML_RARA", "RUNX1_RUNX1T1"]
    order = [stored.index(c) for c in CLASSES]
    fig, axes = plt.subplots(1, 2, figsize=(6.4, 2.9), sharey=True,
                             gridspec_kw={"wspace": 0.12})
    for ax, rule, title, mark in zip(
            axes, ("E7", "SCEMILA"),
            ("Linear rule (primary)", "Class-wise head (secondary)"), "ab"):
        m = np.array(json.loads(table.confusion_matrix_summed[
            f"E14_MLL23_Adapted+{rule}"]), float)[np.ix_(order, order)]
        share = 100 * m / m.sum(1, keepdims=True)
        image = ax.imshow(share, cmap="Blues", vmin=0, vmax=100)
        for (i, j), v in np.ndenumerate(share):
            ax.text(j, i, f"{v:.0f}", ha="center", va="center",
                    color="white" if v > 55 else "black")
        ax.set_xticks(range(5), CLASSES.values(), rotation=40, ha="right")
        ax.set_yticks(range(5), [f"{n} (n={int(c / 5)})" for n, c in
                                 zip(CLASSES.values(), m.sum(1))])
        ax.tick_params(length=0)
        ax.spines[:].set_visible(False)
        ax.set_xlabel("Predicted class")
        ax.set_title(title)
        letter(ax, mark, -0.08)
    axes[0].set_ylabel("True class")
    fig.colorbar(image, ax=axes, shrink=0.85, pad=0.02,
                 label="% of patients of the true class")
    return fig


def figure4(r):
    """External validation on Johns Hopkins."""
    scores = r.csv(28, "external_patient_predictions.csv")
    metrics = r.csv(28, "external_metrics.csv")
    fig = plt.figure(figsize=(6.8, 3.0))
    grid = fig.add_gridspec(1, 4, width_ratios=[2.7, 1, 1, 1], wspace=0.16)
    a = fig.add_subplot(grid[0])
    a.plot([0, 1], [0, 1], "--", color="0.8", lw=0.9)
    first = None
    for k, rule in enumerate(HEADS):
        method = f"E14_MLL23_Adapted+{rule}"
        s = scores[scores.method == method]
        y, p = s.apl.to_numpy(), s.p_apl_given_aml.to_numpy()
        row = metrics[(metrics.method == method) & (metrics.subset == "all")]
        auc = row.iloc[0]
        lock = row[row.rule == "locked_youden"].iloc[0]
        cuts = np.r_[np.inf, np.unique(p)[::-1]]
        tpr = [(p[y == 1] >= c).mean() for c in cuts]
        fpr = [(p[y == 0] >= c).mean() for c in cuts]
        a.plot(fpr, tpr, color=COLOURS[rule], lw=1.4,
               label=f"{NAMES[rule]}: {auc.auroc:.3f} "
                     f"[{auc.auroc_ci_low:.3f}, {auc.auroc_ci_high:.3f}]")
        a.plot(1 - lock.specificity, lock.sensitivity, "o", ms=6,
               mfc=COLOURS[rule], mec="black", zorder=5)
        b = fig.add_subplot(grid[k + 1], sharey=first)
        rng = np.random.default_rng(3)
        for group, colour in ((0, "0.5"), (1, ORANGE)):
            v = np.clip(p[y == group], 1e-4, 1)
            b.plot(group + rng.uniform(-0.22, 0.22, len(v)), v, "o", ms=2.6,
                   mew=0, color=colour, alpha=0.8)
        b.axhline(lock.threshold, color="black", lw=1.1)
        b.set_yscale("log")
        b.set_ylim(8e-5, 1.5)
        b.set_xlim(-0.5, 1.5)
        b.set_xticks([0, 1], ["Other\nAML", "APL"])
        b.set_title(f"{NAMES[rule]}\nθ = {lock.threshold:.2f}",
                    color=COLOURS[rule], fontsize=7.5)
        if first is None:
            first = b
            b.set_ylabel("P(APL | AML)")
            letter(b, "b", -0.75)
        else:
            b.tick_params(labelleft=False)
    a.set_xlabel("1 − specificity")
    a.set_ylabel("Sensitivity (APL)")
    a.set_title("106 patients, 34 with APL")
    a.legend(title="AUROC [95% CI]", loc="lower right", fontsize=6.5,
             title_fontsize=6.5)
    letter(a, "a", -0.18)
    first.get_figure().canvas.draw()
    box = first.get_position()
    for ax in fig.axes[1:]:
        p = ax.get_position()
        ax.set_position([p.x0 + 0.05, box.y0, p.width, box.height])
    return fig


def figure5(r):
    """Remove-and-retrain analysis and negative control."""
    shown = [c for c in CONDITIONS if c not in
             ("smear_norm", "context_only", "silhouette_only")]
    fig, (a, b) = plt.subplots(1, 2, figsize=(6.6, 3.6), sharey=True,
                               gridspec_kw={"width_ratios": [1.4, 1],
                                            "wspace": 0.12})
    for y, name in enumerate(shown):
        for k, rule in enumerate(HEADS):
            v = condition(r, name, rule)
            bars(a, y + 0.22 * (k - 1), v.auroc, v.auroc_ci_low,
                 v.auroc_ci_high, COLOURS[rule])
        for k, (subset, colour, marker) in enumerate(
                (("Discovery", GREY, "s"), ("Validation", YELLOW, "o"))):
            v = lymphocytes(r, name, "E7", subset)
            bars(b, y + 0.24 * (k - 0.5), v.auroc, v.auroc_ci_low,
                 v.auroc_ci_high, colour, marker)
    for ax in (a, b):
        stripes(ax, len(shown))
    a.set_yticks(range(len(shown)), [CONDITIONS[c][1].replace(
        "White cell only (morphology-only baseline)",
        "Morphology-only baseline") for c in shown])
    a.set_xlim(0.5, 1.01)
    a.set_xlabel("AUROC, APL versus other AML (n = 106)")
    a.set_title("APL detection")
    b.axvline(0.5, ls="--", color="0.7", lw=0.9)
    b.set_xlabel("AUROC, lymphocytes only")
    b.set_title("Negative control, linear rule")
    a.legend(handles=[plt.Line2D([], [], marker="o", ls="", ms=4.5,
                                 color=COLOURS[h], label=NAMES[h])
                      for h in HEADS],
             loc="upper center", bbox_to_anchor=(0.45, -0.14), ncol=3)
    b.legend(handles=[plt.Line2D([], [], marker="s", ls="", ms=4.5,
                                 color=GREY, label="Discovery (79, 22 APL)"),
                      plt.Line2D([], [], marker="o", ls="", ms=4.5,
                                 color=YELLOW,
                                 label="Validation (24, 12 APL)")],
             loc="upper center", bbox_to_anchor=(0.5, -0.14))
    letter(a, "a", -0.45)
    letter(b, "b")
    return fig


def figure6(r):
    """Comparison with GenBloom."""
    rows = [("E14_MLL23_Adapted+ABMIL", "ABMIL (adapted encoder)", GREEN),
            ("E14_MLL23_Adapted+SCEMILA", "Class-wise head (adapted)", ORANGE),
            (PRIMARY, "Linear rule (adapted)", BLUE),
            ("GenBloom_G+LRpaper [matched]", "GenBloom-G, our features",
             YELLOW),
            ("GenBloom_G+LRpaper [released]", "GenBloom-G, released features",
             YELLOW),
            ("GenBloom_V+LRpaper [matched]", "GenBloom-V, our features", SKY),
            ("GenBloom_V+LRpaper [released]", "GenBloom-V, released features",
             SKY)]
    table = r.csv(29, "external_metrics.csv")
    table = table[table.subset == "all"]
    fig, (a, b) = plt.subplots(1, 2, figsize=(6.4, 2.9), sharey=True,
                               gridspec_kw={"wspace": 0.28})
    for y, (method, _, colour) in enumerate(rows):
        t = table[table.method == method].set_index("rule")
        v = t.loc["argmax"]
        bars(a, y, v.auroc, v.auroc_ci_low, v.auroc_ci_high, colour,
             filled="released" not in method)
        a.text(1.03, y, f"{v.auroc:.3f}", va="center")
        for rule, offset, marker in (("argmax", -0.18, "s"),
                                     ("locked_youden", 0.18, "o")):
            if rule in t.index and not (rule == "locked_youden"
                                        and "released" in method):
                v = t.loc[rule]
                bars(b, y + offset, 100 * v.sensitivity,
                     100 * v.sensitivity_ci_low, 100 * v.sensitivity_ci_high,
                     colour, marker, filled=rule != "argmax")
    for ax in (a, b):
        stripes(ax, len(rows))
    a.set_yticks(range(len(rows)), [x[1] for x in rows])
    a.set_xlim(0.5, 1.0)
    a.set_xlabel("Zero-shot AUROC (n = 106)")
    a.set_title("Discrimination")
    b.set_xlim(0, 100)
    b.set_xlabel("APL sensitivity (%)")
    b.set_title("Sensitivity")
    b.legend(handles=[plt.Line2D([], [], marker="s", ls="", ms=4.5,
                                 color=GREY, mfc="white", label="argmax rule"),
                      plt.Line2D([], [], marker="o", ls="", ms=4.5,
                                 color=GREY, label="locked Youden threshold")],
             loc="upper center", bbox_to_anchor=(0.5, -0.16), ncol=2)
    letter(a, "a", -0.6)
    letter(b, "b")
    return fig


PART = {"pooling": BLUE, "test_cells": BLUE, "train_cells": ORANGE,
        "classifier": ORANGE, "patient_level": ORANGE,
        "train_patients": ORANGE, "encoder_depth": GREEN,
        "encoder_data": GREEN, "encoder_seed": GREEN, "encoder_readout": GREEN}


def figure_s5(r):
    """All ablation variants."""
    table = arms(r).drop(["primary", "enc_blocks_0"])
    reference = arms(r).loc["primary"].ext_auroc
    seeds = table.loc[["enc_seedrep_1", "enc_seedrep_2"]]
    lines, last = [], None
    for arm, v in table.iterrows():
        if v.group != last:
            lines.append((None, v.group_title.split(" (")[0], v.group))
            last = v.group
        lines.append((arm, v.label.replace(" (no validation search)", "")
                      .replace(", re-run with this script", ", re-run"),
                      v.group))
    fig, (a, b) = plt.subplots(1, 2, figsize=(7.0, 8.6), sharey=True,
                               gridspec_kw={"width_ratios": [1.25, 1],
                                            "wspace": 0.07})
    a.axvspan(-seeds.f1_macro_diff_pp.abs().max(),
              seeds.f1_macro_diff_pp.abs().max(), color=YELLOW, alpha=0.18,
              lw=0)
    b.axvspan(-seeds.ext_delta_auroc.abs().max(),
              seeds.ext_delta_auroc.abs().max(), color=YELLOW, alpha=0.18,
              lw=0)
    for y, (arm, _, group) in enumerate(lines):
        if arm is None:
            for ax in (a, b):
                ax.axhspan(y - 0.5, y + 0.5, color="0.92", lw=0)
            continue
        v, colour = table.loc[arm], PART[group]
        if v.f1_macro_diff_pp < -20:
            a.annotate("", (-20.5, y), (-19, y), arrowprops={
                "arrowstyle": "-|>", "color": colour, "lw": 1.1})
            a.text(-18.6, y, f"−{-v.f1_macro_diff_pp:.1f}", color=colour,
                   va="center", fontsize=6.5)
            star = -15.5
        else:
            bars(a, y, v.f1_macro_diff_pp, v.f1_macro_diff_ci_low_pp,
                 v.f1_macro_diff_ci_high_pp, colour, size=3.8)
            star = v.f1_macro_diff_ci_high_pp + 0.4
        if v.f1_macro_holm_p < 0.05:
            a.text(star, y + 0.25, "*", color=colour, va="center")
        if v.ext_draws > 1:
            d = v.ext_auroc - reference
            bars(b, y, d, d - v.ext_auroc_sd_draws, d + v.ext_auroc_sd_draws,
                 colour, filled=False, size=3.8)
        else:
            low = v.ext_delta_ci_low if v.ext_delta_ci_low == \
                v.ext_delta_ci_low else v.ext_delta_auroc
            high = v.ext_delta_ci_high if v.ext_delta_ci_high == \
                v.ext_delta_ci_high else v.ext_delta_auroc
            bars(b, y, v.ext_delta_auroc, low, high, colour, size=3.8)
            if v.ext_p_holm < 0.05:
                b.text(high + 0.005, y + 0.25, "*", color=colour, va="center")
    for ax in (a, b):
        ax.axvline(0, color="black", lw=0.8)
        ax.set_ylim(len(lines) - 0.5, -0.5)
        ax.tick_params(axis="y", length=0)
    a.set_yticks(range(len(lines)), [x[1] for x in lines], fontsize=6.3)
    for label, (arm, _, group) in zip(a.get_yticklabels(), lines):
        if arm is None:
            label.set(color=PART[group], fontweight="bold")
    a.set_xlim(-20.5, 5)
    b.set_xlim(-0.27, 0.075)
    a.set_xlabel("Macro-F1 difference (percentage points)\n"
                 "bars: 95% patient-bootstrap interval")
    b.set_xlabel("JHH AUROC difference\nbars: 95% DeLong interval; "
                 "open symbols: mean and SD of draws")
    letter(a, "a", -0.6)
    letter(b, "b")
    fig.text(0.5, 0.025, "Shaded: largest change from another adaptation "
             "seed.   * Holm-adjusted p < 0.05 within the group",
             ha="center", fontsize=6.8)
    return fig


def figure_s6(r):
    """Amount of data and adaptation."""
    table = arms(r)
    panels = [
        ("Cells per test patient", BLUE,
         [(str(n), f"tc_{n:04d}") for n in
          (1, 2, 5, 10, 20, 40, 80, 160, 320)] + [("all", "primary")]),
        ("Cells per training patient", ORANGE,
         [(str(n), "primary" if n == 80 else f"ktrain_{n:03d}")
          for n in (5, 10, 20, 40, 80, 160, 320)]),
        ("Training patients (%)", ORANGE,
         [(str(n), f"pfrac_{n:03d}") for n in (25, 50, 75)]
         + [("100", "primary")]),
        ("Adapted blocks", GREEN,
         [("0", "enc_generic")] + [(str(n), f"enc_blocks_{n}")
                                   for n in (1, 2, 4, 12)]),
        ("MLL23 images (%)", GREEN,
         [(str(n), f"enc_data_{n:03d}") for n in (10, 25, 50)]
         + [("100", "enc_blocks_2")])]
    fig, axes = plt.subplots(2, 5, figsize=(7.6, 3.3), sharey="row",
                             sharex="col", gridspec_kw={"wspace": 0.2,
                                                        "hspace": 0.12})
    p = table.loc["primary"]
    for k, (title, colour, points) in enumerate(panels):
        top, bottom = axes[:, k]
        v = table.loc[[arm for _, arm in points]]
        x = np.arange(len(points))
        top.errorbar(x, 100 * v.f1_macro_mean, 100 * v.f1_macro_std,
                     color=colour, marker="o", ms=3.5, lw=1.1, elinewidth=0.9)
        draws = v.ext_draws.to_numpy() > 1
        centre = v.ext_auroc.to_numpy()
        low = np.where(draws, v.ext_auroc_sd_draws,
                       centre - v.ext_auroc_ci_low)
        high = np.where(draws, v.ext_auroc_sd_draws,
                        v.ext_auroc_ci_high - centre)
        bottom.errorbar(x, centre, [low, high], color=colour, marker="o",
                        ms=3.5, lw=1.1, elinewidth=0.9)
        top.axhline(100 * p.f1_macro_mean, ls="--", color="0.3", lw=0.8)
        bottom.axhline(p.ext_auroc, ls="--", color="0.3", lw=0.8)
        at = [arm for _, arm in points]
        at = at.index("primary") if "primary" in at \
            else at.index("enc_blocks_2")
        top.plot(at, 100 * p.f1_macro_mean, "o", color="black", ms=5,
                 zorder=5)
        bottom.plot(at, p.ext_auroc, "o", color="black", ms=5, zorder=5)
        if k >= 3:
            for shift, arm in ((-0.14, "enc_seedrep_1"),
                               (0.14, "enc_seedrep_2")):
                s = table.loc[arm]
                for ax, value in ((top, 100 * s.f1_macro_mean),
                                  (bottom, s.ext_auroc)):
                    ax.plot(at + shift, value, "D", color=YELLOW, ms=4,
                            mfc="white", zorder=6)
        names = [n if len(x) < 8 or i in (0, 2, 4, 6, 9) else ""
                 for i, (n, _) in enumerate(points)]
        bottom.set_xticks(x, names, fontsize=6)
        top.set_title(title, fontsize=7)
        top.text(-0.1, 1.14, "abcde"[k], transform=top.transAxes,
                 fontweight="bold", fontsize=9)
    axes[0, 0].set_ylabel("Macro-F1 (%),\nAML-Hehr")
    axes[1, 0].set_ylabel("AUROC, JHH")
    fig.legend(handles=[
        plt.Line2D([], [], marker="o", ls="", color="black", ms=5,
                   label="primary pipeline"),
        plt.Line2D([], [], marker="D", ls="", color=YELLOW, mfc="white", ms=4,
                   label="primary recipe, other adaptation seed"),
        plt.Line2D([], [], ls="--", color="0.3", lw=0.8, label="reference")],
        loc="lower center", ncol=3, bbox_to_anchor=(0.5, -0.07))
    return fig


FIGURES = {"figure2_benchmark": figure2, "figure3_confusion": figure3,
           "figure4_external": figure4, "figure5_remove_and_retrain": figure5,
           "figure6_genbloom": figure6, "figureS5_ablation": figure_s5,
           "figureS6_ablation_curves": figure_s6}


def main():
    parser = argparse.ArgumentParser(
        description=__doc__.splitlines()[0],
        formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    parser.add_argument("--results", type=Path, default=ROOT / "results",
                        help="folder with experimentNN/ or "
                             "experimentNN_output/")
    parser.add_argument("--out", type=Path, default=ROOT / "figures",
                        help="folder for the PDF and PNG files")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    results = Results(args.results)
    for name, draw in FIGURES.items():
        fig = draw(results)
        fig.savefig(args.out / f"{name}.pdf", metadata={"CreationDate": None})
        fig.savefig(args.out / f"{name}.png", dpi=200)
        plt.close(fig)
        print(f"{args.out / name}.pdf and .png")


if __name__ == "__main__":
    main()
