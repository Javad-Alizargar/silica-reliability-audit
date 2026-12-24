"""Revision analyses of public v2.0.1 data using fixed archived estimator settings.

Preserve archived role assignments and the original estimator seed when forming
size- or source-restricted primary partitions. No external labels guide model
or score selection. Inputs and outputs belong to the separate working folder.
"""
from pathlib import Path
from hashlib import sha256
import json
import platform
import sys
import numpy as np
import pandas as pd
from scipy import __version__ as scipy_version
import sklearn
from sklearn.metrics import roc_auc_score, average_precision_score
from sklearn.model_selection import GroupShuffleSplit, GroupKFold, StratifiedKFold
from threadpoolctl import threadpool_limits

WORK = Path(__file__).resolve().parent
ARCHIVE = WORK.parent
from release_inputs import verify_baseline
verify_baseline(ARCHIVE)
sys.path.insert(0, str(ARCHIVE / "scripts"))
from analyze import estimator as archived_estimator, split_fit_cal, SEED
from reliability import METHODS, thresholds, sets, summary

TARGET_ALPHA = .10
OUTPUT_SET_COLUMNS = {method: f"set_{method}" for method in METHODS}


def estimator(name, seed, no_assay=False):
    """Preserve archived estimator parameters; run trees serially for portability."""
    model = archived_estimator(name, seed, no_assay=no_assay)
    params = {k: 1 for k in model.get_params() if k.endswith("__n_jobs")}
    return model.set_params(**params)


def decode(value):
    if isinstance(value, dict):
        return {str(k): decode(v) for k, v in value.items()}
    if isinstance(value, (tuple, list)):
        return [decode(x) for x in value]
    if isinstance(value, np.generic):
        return decode(value.item())
    if isinstance(value, float) and not np.isfinite(value):
        return None
    return value


def files():
    canon = pd.read_csv(ARCHIVE / "data/processed/canonical.csv")
    lookup = canon.set_index("row_id", drop=False)
    assignments = pd.read_csv(ARCHIVE / "results/split_membership.csv")
    previous = pd.read_csv(ARCHIVE / "results/predictions.csv")
    return canon, lookup, assignments, previous


def row_counts(frame):
    return {
        "n": len(frame),
        "sources": int(frame.study.nunique()),
        "cytotoxic": int(frame.y.sum()),
        "non_cytotoxic": int((frame.y == 0).sum()),
    }


def select_partitions(member, lookup, variant):
    frames = {}
    for role in ["fit", "calibration", "test"]:
        f = lookup.loc[member.loc[member.role == role, "row_id"]].copy().reset_index(drop=True)
        if variant in {"nano_context", "nano_assay_free"}:
            f = f[f.size_nm < 100]
        elif variant == "exclude_13_84":
            f = f[~((f.cohort == "development") & f.publication_id.isin([13, 84]))]
        frames[role] = f.reset_index(drop=True)
    return frames


def check_partitions(frames, grouped):
    for a, b in [("fit", "calibration"), ("fit", "test"), ("calibration", "test")]:
        assert set(frames[a].row_id).isdisjoint(frames[b].row_id), (a, b)
        if grouped:
            assert set(frames[a].study).isdisjoint(frames[b].study), (a, b)
    assert set(frames["fit"].cohort) == {"development"}
    assert set(frames["calibration"].cohort) == {"development"}
    assert set(frames["fit"].y) == {0, 1}
    return {role: row_counts(frame) for role, frame in frames.items()}


def fit_metrics(frames, model_name, seed, assay_free=False):
    fit, cal, test = [frames[k].copy() for k in ["fit", "calibration", "test"]]
    model = estimator(model_name, seed, no_assay=assay_free)
    with threadpool_limits(limits=4):
        model.fit(fit, fit.y)
        cal["p"] = model.predict_proba(cal)[:, 1]
        test["p"] = model.predict_proba(test)[:, 1]
    for method, field in OUTPUT_SET_COLUMNS.items():
        test[field] = sets(test.p, thresholds(cal, method, TARGET_ALPHA, seed))
    return cal, test


def estimated_scores(test):
    y = test.y.to_numpy()
    p = test.p.to_numpy()
    errors = (y - p) ** 2
    return {
        **row_counts(test),
        "auroc": roc_auc_score(y, p) if len(np.unique(y)) == 2 else None,
        "average_precision": average_precision_score(y, p) if y.sum() else None,
        "brier": np.mean(errors),
        "source_balanced_brier": pd.Series(errors).groupby(test.study.to_numpy()).mean().mean(),
        "sensitivity_at_0_5": ((p >= .5) & (y == 1)).sum() / y.sum() if y.sum() else None,
        "specificity_at_0_5": ((p < .5) & (y == 0)).sum() / (y == 0).sum() if (y == 0).sum() else None,
    }


def set_metrics(test):
    reports = {}
    for method, field in OUTPUT_SET_COLUMNS.items():
        values = summary(test, test[field])
        y, codes = test.y.to_numpy(int), test[field].to_numpy(int)
        covered = (codes & (1 << y)) > 0
        values["covered_positive"] = int((covered & (y == 1)).sum())
        values["covered_negative"] = int((covered & (y == 0)).sum())
        values["whole_sources_covered"] = int(pd.Series(covered).groupby(test.study.to_numpy()).all().sum())
        reports[method] = values
    return reports


def paired_scores(left, right):
    # Left minus right using 2,000 paired study-level percentile resamples.
    left = left.sort_values("row_id").reset_index(drop=True)
    right = right.set_index("row_id").loc[left.row_id].reset_index()
    assert np.array_equal(left.y.to_numpy(), right.y.to_numpy())
    assert np.array_equal(left.study.to_numpy(), right.study.to_numpy())
    y = left.y.to_numpy()
    group, unique = pd.factorize(left.study, sort=True)
    n_group = len(unique)
    rng = np.random.default_rng(SEED)
    draw_indices = rng.integers(n_group, size=(2000, n_group))
    weights = np.stack([np.bincount(row, minlength=n_group) for row in draw_indices])
    group_sizes = np.bincount(group)
    def cluster_auroc(probs):
        ix = np.argsort(probs, kind="stable")
        y_ordered, p_ordered = y[ix], probs[ix]
        starts = np.r_[0, np.flatnonzero(np.diff(p_ordered) != 0) + 1]
        outcomes = []
        for row in np.array_split(weights, 10):
            w = row[:, group[ix]]
            wp = np.add.reduceat(w * y_ordered[None, :], starts, axis=1)
            wn = np.add.reduceat(w * (1 - y_ordered)[None, :], starts, axis=1)
            den = wp.sum(axis=1) * wn.sum(axis=1)
            num = (wp * (np.cumsum(wn, axis=1) - .5 * wn)).sum(axis=1)
            outcomes.extend(np.divide(num, den, out=np.full_like(num, np.nan, dtype=float), where=den != 0))
        return np.asarray(outcomes)
    lv = left.p.to_numpy()
    rv = right.p.to_numpy()
    errors = (lv - y) ** 2 - (rv - y) ** 2
    group_error_difference = np.bincount(group, weights=errors)
    def stats(point, samples):
        return {
            "difference": point,
            "lower": np.nanpercentile(samples, 2.5),
            "upper": np.nanpercentile(samples, 97.5),
            "finite_draws": np.isfinite(samples).sum(),
        }
    return {
        "n": len(left),
        "sources": n_group,
        "resamples": 2000,
        "auroc": stats(roc_auc_score(y, lv) - roc_auc_score(y, rv), cluster_auroc(lv) - cluster_auroc(rv)),
        "brier": stats(np.mean(errors), (weights @ group_error_difference) / (weights @ group_sizes)),
        "source_balanced_brier": stats(np.mean(group_error_difference / group_sizes), np.mean((group_error_difference / group_sizes)[draw_indices], axis=1)),
    }


def archived(original, regime, fold, model, repeat=0):
    m = original[(original.regime == regime) & (original.model == model) & (original["repeat"] == repeat)]
    return m[m.fold == fold].copy()


def folds_from_design(canon):
    dev = canon[canon.cohort == "development"].reset_index(drop=True)
    ext = canon[canon.cohort == "external"].reset_index(drop=True)
    for regime in ("row", "study"):
        grouped = regime == "study"
        for repeat in range(3):
            cv = (GroupKFold(n_splits=5, shuffle=True, random_state=SEED + repeat) if grouped else
                  StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED + repeat))
            for fold, (tr, te) in enumerate(cv.split(dev, dev.y, dev.study if grouped else None)):
                fit, cal = split_fit_cal(dev.iloc[tr], grouped, SEED + repeat * 100 + fold)
                yield regime, repeat, fold, {"fit": fit, "calibration": cal, "test": dev.iloc[te]}
    for repeat in range(5):
        fit, cal = split_fit_cal(dev, True, SEED + repeat)
        yield "external", repeat, 0, {"fit": fit, "calibration": cal, "test": ext}


def validate_archived_splits(canon, lookup, membership):
    n = 0
    for regime, repeat, fold, rebuilt in folds_from_design(canon):
        archived_members = membership[(membership.regime == regime) & (membership["repeat"] == repeat) & (membership.fold == fold)]
        original = select_partitions(archived_members, lookup, "baseline")
        for role in ("fit", "calibration", "test"):
            assert rebuilt[role].row_id.tolist() == original[role].row_id.tolist(), (regime, repeat, fold, role)
        n += 1
    return n


def run_core():
    canon, lookup, membership, previous = files()
    archive_checks = validate_archived_splits(canon, lookup, membership)
    print("Reproduced all original row/study/external split memberships and order:", archive_checks, flush=True)
    saved_q = pd.read_csv(ARCHIVE / "results/calibration_thresholds.csv")
    primary = membership[(membership["repeat"] == 0) & membership.regime.isin(["row", "study", "external"])]
    designs = {
        "baseline": ("random_forest", False, ("row", "study", "external")),
        "baseline_assay_free": ("random_forest", True, ("study", "external")),
        "nano_context": ("random_forest", False, ("study", "external")),
        "nano_assay_free": ("random_forest", True, ("study", "external")),
        "exclude_13_84": ("random_forest", False, ("study", "external")),
        "logistic": ("logistic", False, ("row", "study", "external")),
    }
    cores, recovery, details, all_preds, all_cal = {}, [], [], [], []
    for variant, (model, assay_free, regimes) in designs.items():
        active = primary[primary.regime.isin(regimes)]
        by_regime = {}
        for (regime, fold), member in active.groupby(["regime", "fold"], sort=True):
            frames = select_partitions(member, lookup, variant)
            diagnostics = check_partitions(frames, grouped=regime != "row")
            seed = SEED + fold
            calibration, test = fit_metrics(frames, model, seed, assay_free)
            if variant in {"baseline", "baseline_assay_free", "logistic"}:
                archive_regime = f"{regime}_no_assay" if variant == "baseline_assay_free" else regime
                original = archived(previous, archive_regime, fold, model).set_index("row_id").loc[test.row_id]
                change = np.max(np.abs(original.p.to_numpy() - test.p.to_numpy()))
                original_mismatch = {
                    method: int((test[OUTPUT_SET_COLUMNS[method]].to_numpy() != original[f"set_{method}_0.10"].to_numpy()).sum())
                    for method in ("pooled", "one_per_study", "study_max")
                }
                tie_details = []
                for method, count in original_mismatch.items():
                    if count == 0:
                        continue
                    selection = saved_q[(saved_q.regime == archive_regime) & (saved_q.model == model) & (saved_q["repeat"] == 0) & (saved_q.fold == fold) & (saved_q.method == method) & np.isclose(saved_q.alpha, .10)]
                    assert len(selection) == 1
                    boundary = float(selection.q.iloc[0])
                    bits = test[OUTPUT_SET_COLUMNS[method]].to_numpy(int) ^ original[f"set_{method}_0.10"].to_numpy(int)
                    p = original.p.to_numpy()
                    for b, score in [(1, p), (2, 1 - p)]:
                        changed = (bits & b) > 0
                        for idx in np.flatnonzero(changed):
                            tie_details.append({"method":method, "label":int(b==2), "row_id":test.row_id.iloc[idx],
                                                "score_distance_to_archived_threshold":abs(score[idx]-boundary)})
                recovery.append({"variant": variant, "model": model, "regime": regime, "fold": fold,
                                 "max_abs_probability_difference": change, "set_disagreements": original_mismatch,
                                 "threshold_tie_details": tie_details})
            for target in [test, calibration]:
                target["variant"] = variant
                target["regime"] = regime
                target["fold"] = fold
            details.append({"variant": variant, "regime": regime, "fold": fold, **diagnostics})
            by_regime.setdefault(regime, []).append(test)
            all_preds.append(test[["row_id", "study", "publication_id", "y", "p", "size_nm", "variant", "regime", "fold", *OUTPUT_SET_COLUMNS.values()]])
            all_cal.append(calibration[["row_id", "study", "publication_id", "y", "p", "size_nm", "variant", "regime", "fold"]])
        for regime, frames in by_regime.items():
            test = pd.concat(frames, ignore_index=True)
            assert test.row_id.is_unique
            cores.setdefault(variant, {})[regime] = {"point": estimated_scores(test), "calibration": set_metrics(test)}
        print("Complete",variant, {g: round(v["point"]["auroc"], 4) for g,v in cores[variant].items()},flush=True)
    preds = pd.concat(all_preds, ignore_index=True)
    all_cals = pd.concat(all_cal, ignore_index=True)
    preds.to_csv(WORK/"revision_predictions.csv", index=False)
    all_cals.to_csv(WORK/"revision_calibration_predictions.csv", index=False)
    pairs = {}
    scenarios = [
        ("nano_domain_vs_full_range_on_strict_nano_test", "nano_context", "baseline"),
        ("assay_free_vs_included_full_range", "baseline_assay_free", "baseline"),
        ("assay_free_vs_included_strict_nano", "nano_assay_free", "nano_context"),
        ("exclude_13_84_vs_original", "exclude_13_84", "baseline"),
    ]
    for name, a, b in scenarios:
        for regime in ("study","external"):
            left = preds[(preds.variant == a) & (preds.regime == regime)]
            right = preds[(preds.variant == b) & (preds.regime == regime)]
            right = right[right.row_id.isin(left.row_id)]
            assert len(left) == len(right)
            pairs.setdefault(name,{})[regime] = {"comparator": estimated_scores(right), **paired_scores(left, right)}
    # Verify cross-checks before exposing revision claims.
    baseline_rf = [x for x in recovery if x["variant"] in {"baseline","baseline_assay_free"}]
    baseline_lr = [x for x in recovery if x["variant"] == "logistic"]
    assert max(x["max_abs_probability_difference"] for x in baseline_rf) < 1e-12, baseline_rf
    assert all(tie["score_distance_to_archived_threshold"] < 1e-12 for x in baseline_rf for tie in x["threshold_tie_details"]), baseline_rf
    result = {
        "archive_commit": "ad5068d5391d03af0ee7616bff775555be210584",
        "canonical_sha256": sha256((ARCHIVE/"data/processed/canonical.csv").read_bytes()).hexdigest(),
        "software": {"python": platform.python_version(), "numpy": np.__version__, "pandas": pd.__version__,
                     "scipy": scipy_version, "scikit_learn": sklearn.__version__},
        "study_design": "Primary archive partitions kept fixed. Strict <100 nm analyses restrict fit, calibration, and evaluation to measured primary size <100 nm. Concentration refit removes only development publications 13 and 84, retaining verified publication 87. Random forest and logistic settings are the archive settings. No external-case tuning.",
        "nominal_alpha": TARGET_ALPHA,
        "verified_split_roles": archive_checks,
        "recovered_rf_fits": len(baseline_rf),
        "recovered_logistic_fits": len(baseline_lr),
        "recovery": recovery,
        "numeric_results": cores,
        "partitions": details,
        "paired_source_bootstrap": pairs,
    }
    (WORK/"core_results.json").write_text(json.dumps(decode(result),indent=2),encoding="utf-8")
    rows = []
    for scope, rs in cores.items():
        for regime, x in rs.items():
            for method, summary_data in x["calibration"].items():
                rows.append({"scope":scope,"evaluation":regime,"calibration_rule":method,**x["point"],**summary_data})
    pd.DataFrame(rows).to_csv(WORK/"core_results.csv",index=False)
    print("Reanalysis certified",len(baseline_rf),"RF refits",len(baseline_lr),"LR refits",flush=True)


if __name__ == "__main__":
    run_core()
