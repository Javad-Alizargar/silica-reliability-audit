"""Figures 4 and 6 from verified Round-2 output tables; no fitting or selection."""
from pathlib import Path
from hashlib import sha256
import argparse
from os.path import relpath
import json

import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.ticker import PercentFormatter, MaxNLocator
from sklearn.metrics import roc_auc_score

from round2_figures import plt, WORK, DEFAULT_OUT, COL, LABEL, RC, RL, grid, save, panel, read

RULES = ["pooled", "label_conditional", "study_max"]
DOMAINS = {"full_range": "baseline", "strict_lt100nm": "nano_context"}
MARK = {"full_range": "o", "strict_lt100nm": "^"}


def one(frame):
    assert len(frame) == 1, len(frame)
    return frame.iloc[0]


def full_learning():
    old = read(WORK.parent / "results/v2/learning_curve.csv")
    additions = json.loads((WORK / "repeat_results.json").read_text())["learning_additional"]
    rows = []
    for row in old.to_dict("records"):
        rows.append({"domain": "full_range", "repeat": int(row["repeat"]),
                     "fitting_sources": int(row["fitting_sources"]), "method": row["method"],
                     "auroc": row["auc"], "brier": row["brier"], "singleton_rate": row["singleton_rate"],
                     "class1_coverage": row["coverage_positive"], "whole_source_coverage": row["whole_coverage"]})
    for entry in additions:
        for method, metrics in entry["calibration"].items():
            rows.append({"domain": "full_range", "repeat": int(entry["repeat"]),
                         "fitting_sources": int(entry["fitting_sources"]), "method": method,
                         "auroc": entry["point"]["auroc"], "brier": entry["point"]["brier"],
                         "singleton_rate": metrics["singleton_rate"], "class1_coverage": metrics["coverage_positive"],
                         "whole_source_coverage": metrics["whole_coverage"]})
    base = [r for r in rows if r["repeat"] == 0 and r["fitting_sources"] == 86]
    for repeat in range(5, 10):
        rows.extend({**r, "repeat": repeat} for r in base)
    frame = pd.DataFrame(rows)
    assert len(frame) == 200 and frame.groupby(["repeat", "fitting_sources", "method"]).size().eq(1).all()
    assert set(frame["repeat"]) == set(range(10))
    return frame


def coverage_figure(out, intervals, partition):
    fig, axes = grid()
    ax = axes.ravel()
    for index, (regime, label) in enumerate([("study", 0), ("study", 1), ("external", 0), ("external", 1)]):
        axis = ax[index]
        for vi, variant in enumerate(COL):
            points, lower, upper = [], [], []
            for rule in RULES:
                r = one(intervals[(intervals.variant == variant) & (intervals.regime == regime)
                                  & (intervals.method == rule) & (intervals.metric == f"class{label}_row_coverage")])
                points.append(r.estimate)
                lower.append(r.estimate - r.ci_lower)
                upper.append(r.ci_upper - r.estimate)
            x = np.arange(3) + (-.12 if vi == 0 else .12)
            axis.errorbar(x, points, yerr=[lower, upper], fmt="o" if vi == 0 else "^",
                          color=COL[variant], ms=4.2, lw=1, capsize=2.8, label=LABEL[variant])
        axis.axhline(.9, color="#717171", ls=":", lw=.8)
        axis.set(xticks=np.arange(3), xticklabels=["Pooled", "Label\nconditional", "Study\nmaximum"],
                 ylabel="True-label coverage", ylim=(.50, 1.035), xlim=(-.45, 2.45))
        axis.yaxis.set_major_formatter(PercentFormatter(1))
        panel(axis, "ABCD"[index], ("Grouped" if regime == "study" else "External")
              + " / " + ("noncytotoxic" if label == 0 else "cytotoxic"))
    ax[0].legend(loc="lower left", frameon=False, fontsize=6.7)
    for domain in DOMAINS:
        for rule in RULES:
            d = partition[(partition.domain == domain) & (partition.method == rule)]
            assert len(d) == 10
            for axis, column in [(ax[4], "whole_source_coverage"), (ax[5], "false_negative_singleton_n")]:
                axis.scatter(d.singleton_rate, d[column], marker=MARK[domain], color=RC[rule],
                             facecolors=RC[rule] if domain == "full_range" else "none",
                             s=26, alpha=.85, linewidths=.85)
                axis.xaxis.set_major_formatter(PercentFormatter(1))
                axis.set(xlabel="Singleton rate", xlim=(-.035, .76))
    ax[4].set(ylabel="Whole-source coverage", ylim=(.2, 1.045))
    ax[4].yaxis.set_major_formatter(PercentFormatter(1))
    ax[5].set(ylabel="False-negative singletons", ylim=(-2, None))
    ax[5].yaxis.set_major_locator(MaxNLocator(integer=True, nbins=5))
    ax[4].legend(handles=[Line2D([], [], marker="o", ls="", color="#555555", label="Full range"),
                          Line2D([], [], marker="^", ls="", color="#555555", markerfacecolor="none", label="Strict <100 nm")],
                 loc="lower left", frameon=False, fontsize=6.3)
    ax[5].legend(handles=[Line2D([], [], marker="o", ls="", color=RC[r], label=RL[r]) for r in RULES],
                 loc="upper left", frameon=False, fontsize=6.2)
    panel(ax[4], "E", "Partition coverage and yield")
    panel(ax[5], "F", "False-negative singletons")
    save(fig, 4, out)


def learning_line(axis, frame, metric, color, linestyle="-", marker="o", label=None, band=True):
    grouped = frame.groupby("fitting_sources")[metric].agg(["min", "median", "max"])
    x = np.arange(len(grouped))
    axis.plot(x, grouped["median"].to_numpy(), color=color, ls=linestyle, marker=marker, ms=3.5, lw=1.2, label=label)
    if band:
        axis.fill_between(x, grouped["min"].to_numpy(), grouped["max"].to_numpy(), color=color, alpha=.10, linewidth=0)
    axis.set(xticks=np.arange(5), xticklabels=["10", "20", "40", "60", "Full"], xlabel="Fitting-source budget")


def matched_comparison():
    revision = read(WORK / "revision_predictions.csv")
    strict = revision[(revision.variant == "nano_context") & (revision.regime == "external")].copy()
    assay_free = revision[(revision.variant == "nano_assay_free") & (revision.regime == "external")].copy()
    pinned = read(WORK.parent / "results/v2/predictions.csv")
    full = pinned[pinned.regime == "external"].set_index("row_id").loc[strict.row_id].reset_index()
    assay_free = assay_free.set_index("row_id").loc[strict.row_id].reset_index()
    assert len(strict) == len(full) == len(assay_free) == 702
    assert (strict.size_nm < 100).all()
    for d in [full, assay_free]:
        assert d.row_id.tolist() == strict.row_id.tolist()
        assert np.array_equal(d.y, strict.y) and np.array_equal(d.study, strict.study)
    rows = []
    for label, data, key in [("Full-range fit", full, "baseline"), ("Strict refit", strict, "nano_context"),
                             ("Strict refit\nwithout assay", assay_free, "nano_assay_free")]:
        rows.append({"model": key, "label": label, "n": len(data), "sources": int(data.study.nunique()),
                     "positive": int(data.y.sum()), "auroc": roc_auc_score(data.y, data.p),
                     "row_ids_sha256": sha256("\n".join(data.row_id).encode()).hexdigest()})
    return rows


def learning_figure(out, learning, partition, matched):
    fig, axes = grid()
    ax = axes.ravel()
    for domain, variant in DOMAINS.items():
        d = learning[learning.domain == domain]
        for axis, metric in [(ax[0], "auroc"), (ax[1], "brier")]:
            learning_line(axis, d[d.method == "pooled"], metric, COL[variant], label=LABEL[variant])
        learning_line(ax[2], d[d.method == "study_max"], "singleton_rate", COL[variant], label=LABEL[variant])
        for rule in RULES:
            learning_line(ax[3], d[d.method == rule], "class1_coverage", RC[rule],
                          linestyle="-" if domain == "full_range" else "--",
                          marker="o" if domain == "full_range" else "^", band=False)
    ax[0].set(ylabel="External AUROC", ylim=(.64, .925)); ax[0].legend(loc="lower right", frameon=False, fontsize=6.5)
    ax[1].set(ylabel="External Brier score", ylim=(.09, .23))
    ax[2].set(ylabel="Study-maximum singleton rate", ylim=(-.025, .46));ax[2].yaxis.set_major_formatter(PercentFormatter(1))
    ax[3].set(ylabel="Cytotoxic-label coverage", ylim=(.35, 1.035)); ax[3].yaxis.set_major_formatter(PercentFormatter(1))
    ax[3].axhline(.9, ls=":", color="#777777", lw=.8)
    ax[3].legend(handles=[Line2D([], [], color=RC[r], lw=1.4, label=RL[r]) for r in RULES],
                 loc="lower right", frameon=False, fontsize=6.2)
    ax[3].text(.02, .03, "Solid: full  /  dashed: strict", transform=ax[3].transAxes, fontsize=6.3, va="bottom")
    for domain, variant in DOMAINS.items():
        d = partition[(partition.domain == domain) & (partition.method == "study_max")].sort_values("repeat")
        ax[4].plot(d["repeat"] + 1, d.whole_source_coverage, marker=MARK[domain], color=COL[variant], lw=1.1, ms=3.5,
                   label=("Full" if domain == "full_range" else "Strict") + ": coverage")
        ax[4].plot(d["repeat"] + 1, d.abstention_rate, marker=MARK[domain], color=COL[variant], lw=1.1, ms=3,
                   ls="--", label=("Full" if domain == "full_range" else "Strict") + ": abstention")
    ax[4].set(xlabel="External partition", ylabel="Study-maximum rate", xticks=[1, 3, 5, 7, 10], ylim=(.78, 1.04))
    ax[4].yaxis.set_major_formatter(PercentFormatter(1))
    ax[4].legend(loc="lower left", frameon=False, fontsize=6.2)
    labels = [r["label"] for r in matched]
    for i, row in enumerate(matched):
        color = COL["baseline"] if i == 0 else COL["nano_context"]
        ax[5].scatter(row["auroc"], i, color=color, marker="D" if i == 2 else "o", s=30)
        ax[5].text(row["auroc"] + .003, i, f"{row['auroc']:.3f}", va="center", fontsize=7)
    ax[5].set(yticks=range(3), yticklabels=labels, xlabel="AUROC on identical <100 nm rows", xlim=(.82, .915), ylim=(2.6, -.6))
    ax[5].tick_params(axis="y", labelsize=6.4)
    ax[5].text(.02, .97, "702 rows / 26 sources", transform=ax[5].transAxes, va="top", fontsize=6.3)
    for axis, letter, title in zip(ax, "ABCDEF", ["Learning: AUROC", "Learning: Brier score", "Learning: singleton yield",
                                                "Learning: class coverage", "Coverage and abstention", "Matched 702-row comparison"]):
        panel(axis, letter, title)
    save(fig, 6, out)


def captions():
    return """# Figure 4

Calibration coverage and single-label yield in both retrospective analysis domains. (A,B) Noncytotoxic and cytotoxic true-label coverage, respectively, in grouped development evaluation. (C,D) Corresponding external-benchmark coverage. Points show full-range and strict primary-size <100 nm results for pooled, label-conditional and study-maximum calibration at alpha 0.10. Error bars are 95% source-bootstrap percentile intervals (2,000 source resamples); the dotted line marks 90% as a reference, not a universal class-conditional or shifted-population guarantee. (E) Whole-source coverage against singleton rate across all ten external fit/calibration partitions for the same three rules. (F) False-negative singleton counts against singleton rate for those partitions. Circles denote full range and open triangles strict <100 nm; rule colors are shared between E and F. Each partition evaluates the same 905 full-range observations (225 cytotoxic) or 702 strict observations (200 cytotoxic), from 26 sources. A false-negative singleton assigns only the noncytotoxic label to a cytotoxic observation; empty sets are not included in that count. The ten partitions are overlapping retrospective sensitivity analyses, not independent validation cohorts.

# Figure 6

Fitting-source learning curves and matched-domain sensitivities. (A,B) External AUROC and Brier score across ten nested source orders, with median lines and minimum–maximum bands. These point-prediction metrics do not depend on the calibration rule. (C) Study-maximum singleton rate across the same orders, with median and minimum–maximum band. (D) Median cytotoxic-label coverage for pooled, label-conditional and study-maximum calibration; solid lines are full range and dashed lines strict <100 nm. For A–D the budgets are 10, 20, 40, 60 and the full available fitting pool: 86 sources for full range and 83 for strict. Calibration and external evaluation remain fixed within each domain; full-source results reuse one fitted model across orders. Bands describe order sensitivity, not confidence intervals. (E) Study-maximum whole-source coverage (solid) and abstention rate (dashed) across ten external partitions, retaining both domains; abstention includes empty and two-label sets. (F) AUROC for the full-range fit, strict refit and assay-free strict refit evaluated on the identical 702 observations with primary size strictly <100 nm (26 sources). No ≤100 nm, 757-observation result is used. The point estimates in F are descriptive, without confidence bars. All additional analyses are retrospective revision-stage investigations.
"""


def main():
    from release_inputs import verify_baseline
    verify_baseline(WORK.parent)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    intervals = read(WORK / "round2_rf_coverage_intervals.csv")
    partition = read(WORK / "round2_variability_external_partitions.csv")
    assert len(partition) == 80
    learning = pd.concat([full_learning(), read(WORK / "round2_variability_strict_learning_curve.csv")], ignore_index=True)
    assert len(learning) == 400
    matched = matched_comparison()
    coverage_figure(args.out, intervals, partition)
    learning_figure(args.out, learning, partition, matched)
    internal = args.out
    internal.mkdir(exist_ok=True)
    (internal / "figures46_captions.md").write_text(captions(), encoding="utf-8")
    learning.to_csv(WORK / "round2_additional_figures_learning_source.csv", index=False)
    manifest = {"script_sha256": sha256(Path(__file__).read_bytes()).hexdigest(),
                "input_sha256": {Path(relpath(p, WORK)).as_posix(): sha256(p.read_bytes()).hexdigest() for p in
                                 [WORK / "round2_rf_coverage_intervals.csv", WORK / "round2_variability_external_partitions.csv",
                                  WORK / "round2_variability_strict_learning_curve.csv", WORK / "repeat_results.json",
                                  WORK.parent / "results/v2/learning_curve.csv", WORK.parent / "results/v2/predictions.csv",
                                  WORK / "revision_predictions.csv"]},
                "matched_702_row_comparison": matched,
                "output_sha256": {p.name: sha256(p.read_bytes()).hexdigest() for n in [4, 6] for p in
                                  [args.out / f"Figure_{n}.png", args.out / f"Figure_{n}.pdf"]},
                "generation": "Matplotlib plots of saved numerical results; no generative image synthesis."}
    (internal / "figures46_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print("Generated Figure_4 and Figure_6, PNG400dpi and PDF", flush=True)


if __name__ == "__main__":
    main()
