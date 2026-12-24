"""Round-2 descriptive and paired metrics from fixed revision-stage predictions.

No model fitting, threshold tuning or external-case selection is performed.
Only round2_* outputs are written. Run --self-test before the full calculation.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import platform
import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd
import scipy
import sklearn
from sklearn.metrics import roc_auc_score, average_precision_score

if not __debug__:
    raise RuntimeError("Validation requires normal Python execution; -O/-OO is not supported.")

SEED = 20261118
ALPHA = 0.10
BOOTSTRAPS = 2000
METHODS = ("pooled", "label_conditional", "study_max", "one_per_study", "group_class_max")
ALPHAS = (0.01, 0.02, 0.05, 0.10, 0.15, 0.20, 0.25, 0.30)
VARIANTS = ("baseline", "nano_context", "logistic")
REGIMES = ("study", "external")


def clean(value):
    if isinstance(value, dict):
        return {str(k): clean(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [clean(v) for v in value]
    if isinstance(value, np.generic):
        return clean(value.item())
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def write_json(path, value):
    path.write_text(json.dumps(clean(value), ensure_ascii=False, indent=2,
                               allow_nan=False) + "\n", encoding="utf-8")


def fingerprint(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def ordered_ids_hash(values):
    return hashlib.sha256(json.dumps(list(values), ensure_ascii=False,
                                     separators=(",", ":")).encode("utf-8")).hexdigest()


def ratio(numerator, denominator):
    return float(numerator / denominator) if denominator else np.nan


def metadata(variant, regime):
    return {"variant": variant, "regime": regime,
            "fit_domain": "strict_lt100nm" if variant == "nano_context" else "full_range",
            "evaluation_domain": "strict_lt100nm" if variant == "nano_context" else "full_range",
            "model": "logistic" if variant == "logistic" else "random_forest"}


def read_csv(path):
    # Preserve exported binary float values and exact threshold ties.
    return pd.read_csv(path, float_precision="round_trip")


def finite_quantile(scores, alpha=ALPHA):
    scores = np.asarray(scores, dtype=float)
    assert np.isfinite(scores).all()
    rank = math.ceil((len(scores) + 1) * (1 - alpha))
    return (float(np.sort(scores)[rank - 1]) if 0 < rank <= len(scores)
            else np.inf), rank


def encode(probability, q0, q1):
    probability = np.asarray(probability, float)
    return ((probability <= q0).astype(np.int8)
            + 2 * ((1 - probability) <= q1).astype(np.int8))


def calibrate(calibration, method, alpha=ALPHA, seed=SEED):
    """Return class thresholds and explicit effective calibration denominators."""
    c = calibration.assign(score=np.where(calibration.y.eq(1),
                                         1 - calibration.p, calibration.p))
    rows = []
    cutoffs = []
    for label in (0, 1):
        if method == "pooled":
            active = c
            scores = active.score.to_numpy()
            unit = "observation"
        elif method == "label_conditional":
            active = c[c.y.eq(label)]
            scores = active.score.to_numpy()
            unit = "class_observation"
        elif method == "study_max":
            active = c
            scores = active.groupby("study", sort=True).score.max().to_numpy()
            unit = "source_maximum"
        elif method == "one_per_study":
            active = c
            rng = np.random.default_rng(seed)
            scores = np.asarray([rng.choice(g.score.to_numpy())
                                 for _, g in active.groupby("study", sort=True)])
            unit = "one_sampled_observation_per_source"
        elif method == "group_class_max":
            active = c[c.y.eq(label)]
            scores = active.groupby("study", sort=True).score.max().to_numpy()
            unit = "class_present_source_maximum"
        else:
            raise ValueError(method)
        q, rank = finite_quantile(scores, alpha)
        cutoffs.append(q)
        rows.append({"class_label": label, "alpha": alpha,
                     "calibration_unit": unit,
                     "calibration_total_rows": len(c),
                     "calibration_total_sources": c.study.nunique(),
                     "calibration_candidate_rows": len(active),
                     "calibration_sources_used": active.study.nunique(),
                     "calibration_scores": len(scores), "quantile_rank": rank,
                     "threshold": q, "threshold_is_infinite": bool(np.isinf(q))})
    return tuple(cutoffs), rows


def source_metrics(frame, codes):
    y = frame.y.to_numpy(int)
    codes = np.asarray(codes, int)
    assert len(codes) == len(y) and np.isin(codes, [0, 1, 2, 3]).all()
    hit = (codes & (1 << y)) != 0
    singleton = np.isin(codes, [1, 2])
    d = pd.DataFrame({"study": frame.study.to_numpy(), "y": y,
                      "hit": hit, "singleton": singleton,
                      "singleton_error": singleton & ~hit,
                      "false_negative": (y == 1) & (codes == 1),
                      "false_positive": (y == 0) & (codes == 2)})
    records = []
    for study, g in d.groupby("study", sort=True):
        row = {"study": study, "n": len(g), "covered_n": int(g.hit.sum()),
               "row_coverage": float(g.hit.mean()),
               "whole_source_covered": bool(g.hit.all()),
               "singleton_n": int(g.singleton.sum()),
               "singleton_errors": int(g.singleton_error.sum()),
               "false_negative_n": int(g.false_negative.sum()),
               "false_positive_n": int(g.false_positive.sum())}
        for label in (0, 1):
            h = g[g.y.eq(label)]
            row.update({f"class{label}_n": len(h),
                        f"class{label}_covered_n": int(h.hit.sum()),
                        f"class{label}_row_coverage": float(h.hit.mean()) if len(h) else np.nan,
                        f"class{label}_whole_source_covered": bool(h.hit.all()) if len(h) else None})
        records.append(row)
    sources = pd.DataFrame(records)
    result = {"n": len(d), "sources": len(sources),
              "covered_n": int(hit.sum()), "row_coverage": float(hit.mean()),
              "source_balanced_coverage": float(sources.row_coverage.mean()),
              "whole_sources_covered": int(sources.whole_source_covered.sum()),
              "whole_source_coverage": float(sources.whole_source_covered.mean()),
              "singleton_n": int(singleton.sum()), "singleton_rate": float(singleton.mean()),
              "singleton_errors": int((singleton & ~hit).sum()),
              "singleton_error_rate": ratio((singleton & ~hit).sum(), singleton.sum()),
              "singleton_contributing_sources": int(d.loc[singleton, "study"].nunique()),
              "false_negative_n": int(d.false_negative.sum()),
              "false_positive_n": int(d.false_positive.sum()),
              "empty_n": int((codes == 0).sum()), "two_label_n": int((codes == 3).sum()),
              "abstention_rate": float((~singleton).mean())}
    for label in (0, 1):
        active = sources[sources[f"class{label}_n"].gt(0)]
        covered = int(d.loc[d.y.eq(label), "hit"].sum())
        count = int(d.y.eq(label).sum())
        whole = int(active[f"class{label}_whole_source_covered"].astype(bool).sum())
        result.update({f"class{label}_n": count,
                       f"class{label}_covered_n": covered,
                       f"class{label}_row_coverage": ratio(covered, count),
                       f"class{label}_sources": len(active),
                       f"class{label}_sources_absent": len(sources) - len(active),
                       f"class{label}_source_balanced_coverage": float(active[f"class{label}_row_coverage"].mean()),
                       f"class{label}_whole_sources_covered": whole,
                       f"class{label}_whole_source_coverage": ratio(whole, len(active))})
    assert result["singleton_n"] + result["empty_n"] + result["two_label_n"] == len(d)
    assert result["singleton_errors"] == result["false_negative_n"] + result["false_positive_n"]
    return result, sources


def singleton_composition(frame, codes):
    y = frame.y.to_numpy(int)
    codes = np.asarray(codes, int)
    single = np.isin(codes, [1, 2])
    hit = (codes & (1 << y)) != 0
    rows = frame.loc[single, ["row_id", "study", "publication_id", "fold", "y", "p"]].copy()
    rows["set_code"] = codes[single]
    rows["predicted_class"] = (codes[single] == 2).astype(int)
    rows["correct"] = hit[single]
    compositions = []
    for label, active in (("all_singletons", single), ("error_free_singletons", single & hit)):
        d = frame.loc[active]
        compositions.append({"selection": label, "singleton_n": int(active.sum()),
                             "contributing_sources": int(d.study.nunique()),
                             "true_class0_n": int(d.y.eq(0).sum()),
                             "true_class1_n": int(d.y.eq(1).sum()),
                             "true_class0_sources": int(d.loc[d.y.eq(0), "study"].nunique()),
                             "true_class1_sources": int(d.loc[d.y.eq(1), "study"].nunique()),
                             "predicted_class0_n": int((codes[active] == 1).sum()),
                             "predicted_class1_n": int((codes[active] == 2).sum()),
                             "error_n": int((~hit[active]).sum())})
    return compositions, rows


def within_source_auc(frame):
    records = []
    for study, g in frame.groupby("study", sort=True):
        eligible = g.y.nunique() == 2
        records.append({"study": study, "n": len(g),
                        "class0_n": int(g.y.eq(0).sum()), "class1_n": int(g.y.eq(1).sum()),
                        "eligible_both_classes": eligible,
                        "auroc": float(roc_auc_score(g.y, g.p)) if eligible else np.nan})
    sources = pd.DataFrame(records)
    valid = sources.loc[sources.eligible_both_classes, "auroc"]
    summary = {"n": len(frame), "sources": len(sources), "eligible_sources": len(valid),
               "single_class_sources_excluded": int((~sources.eligible_both_classes).sum()),
               "eligible_rows": int(sources.loc[sources.eligible_both_classes, "n"].sum()),
               "source_equal_mean_auroc": float(valid.mean()),
               "source_median_auroc": float(valid.median()),
               "source_min_auroc": float(valid.min()), "source_max_auroc": float(valid.max()),
               "pooled_row_auroc": float(roc_auc_score(frame.y, frame.p)),
               "brier": float(np.mean((frame.p - frame.y) ** 2))}
    return summary, sources


def align_predictions(left, right):
    for frame in (left, right):
        if not frame.row_id.is_unique:
            raise ValueError("Duplicate row IDs in a classifier comparison")
    if set(left.row_id) != set(right.row_id):
        raise ValueError("Classifier comparison row sets differ; intersection-only matching is prohibited")
    left = left.sort_values("row_id", kind="stable").reset_index(drop=True)
    right = right.set_index("row_id").loc[left.row_id].reset_index()
    for field in ("y", "study", "fold", "publication_id", "size_nm"):
        np.testing.assert_array_equal(left[field].to_numpy(), right[field].to_numpy(), err_msg=field)
    return left, right


def weighted_auroc_draws(y, p, source_codes, multiplicity, batch=100):
    """Tie-aware weighted Mann–Whitney statistic for duplicated source blocks."""
    order = np.argsort(p, kind="stable")
    yp, pp = y[order], p[order]
    starts = np.r_[0, np.flatnonzero(np.diff(pp) != 0) + 1]
    results = []
    for start in range(0, len(multiplicity), batch):
        w = multiplicity[start:start + batch, source_codes[order]]
        positive = np.add.reduceat(w * yp, starts, axis=1)
        negative = np.add.reduceat(w * (1 - yp), starts, axis=1)
        denominator = positive.sum(axis=1) * negative.sum(axis=1)
        numerator = (positive * (np.cumsum(negative, axis=1) - 0.5 * negative)).sum(axis=1)
        results.append(np.divide(numerator, denominator,
                                 out=np.full(len(w), np.nan), where=denominator > 0))
    return np.concatenate(results)


def weighted_ap_draws(y, p, source_codes, multiplicity, batch=100):
    """Non-interpolated average precision with exact weighted score-tie groups."""
    order = np.argsort(-p, kind="stable")
    yp, pp = y[order], p[order]
    starts = np.r_[0, np.flatnonzero(np.diff(pp) != 0) + 1]
    results = []
    for start in range(0, len(multiplicity), batch):
        w = multiplicity[start:start + batch, source_codes[order]]
        positive = np.add.reduceat(w * yp, starts, axis=1)
        total = np.add.reduceat(w, starts, axis=1)
        cumulative_positive = np.cumsum(positive, axis=1)
        cumulative_total = np.cumsum(total, axis=1)
        precision = np.divide(cumulative_positive, cumulative_total,
                              out=np.zeros_like(cumulative_positive, dtype=float),
                              where=cumulative_total > 0)
        positive_n = positive.sum(axis=1)
        results.append(np.divide((positive * precision).sum(axis=1), positive_n,
                                 out=np.full(len(w), np.nan), where=positive_n > 0))
    return np.concatenate(results)


def source_resamples(frame, draws=BOOTSTRAPS, seed=SEED):
    codes, names = pd.factorize(frame.study, sort=True)
    selections = np.random.default_rng(seed).integers(len(names), size=(draws, len(names)))
    weights = np.asarray([np.bincount(draw, minlength=len(names)) for draw in selections])
    return codes, names, weights


def interval_record(metric, point, values, seed=SEED):
    finite = values[np.isfinite(values)]
    bounds = np.quantile(finite, [0.025, 0.975]) if len(finite) else [np.nan, np.nan]
    return {"metric": metric, "estimate": point, "ci_lower": bounds[0], "ci_upper": bounds[1],
            "confidence_level": 0.95, "bootstrap_draws": len(values),
            "finite_draws": len(finite), "undefined_draws": len(values) - len(finite), "seed": seed}


def point_intervals(frame, draws=BOOTSTRAPS, seed=SEED):
    d = frame.sort_values("row_id", kind="stable").reset_index(drop=True)
    group, names, weights = source_resamples(d, draws, seed)
    y, p = d.y.to_numpy(int), d.p.to_numpy(float)
    sizes = np.bincount(group)
    errors = np.bincount(group, weights=(p - y) ** 2)
    auc = weighted_auroc_draws(y, p, group, weights)
    ap = weighted_ap_draws(y, p, group, weights)
    brier = (weights @ errors) / (weights @ sizes)
    records = []
    for metric, point, values in (("auroc", roc_auc_score(y, p), auc),
                                  ("average_precision", average_precision_score(y, p), ap),
                                  ("brier", np.mean((p - y) ** 2), brier)):
        records.append({"n": len(d), "sources": len(names),
                        "class0_n": int((y == 0).sum()), "class1_n": int((y == 1).sum()),
                        **interval_record(metric, point, values, seed)})
    checks = []
    for i in np.unique(np.linspace(0, draws - 1, min(draws, 20), dtype=int)):
        expanded = np.repeat(np.arange(len(y)), weights[i, group])
        yy, pp = y[expanded], p[expanded]
        expected_auc = roc_auc_score(yy, pp) if np.unique(yy).size == 2 else np.nan
        expected_ap = average_precision_score(yy, pp) if yy.sum() else np.nan
        expected_brier = np.mean((yy - pp) ** 2)
        for metric, actual, expected in (("auroc", auc[i], expected_auc),
                                         ("average_precision", ap[i], expected_ap),
                                         ("brier", brier[i], expected_brier)):
            np.testing.assert_allclose(actual, expected, rtol=0, atol=3e-14, equal_nan=True)
            checks.append({"draw": int(i), "metric": metric, "abs_difference": abs(actual - expected)})
    return records, pd.DataFrame({"draw": np.arange(draws), "auroc": auc,
                                 "average_precision": ap, "brier": brier}), checks


def coverage_intervals(frame, codes, draws=BOOTSTRAPS, seed=SEED):
    point, by = source_metrics(frame, codes)
    _, names, weights = source_resamples(frame, draws, seed)
    by = by.set_index("study").loc[names]
    count = by.n.to_numpy()
    values = {
        "row_coverage": (by.covered_n.to_numpy(), count),
        "source_balanced_coverage": (by.row_coverage.to_numpy(), np.ones(len(by))),
        "whole_source_coverage": (by.whole_source_covered.to_numpy(int), np.ones(len(by))),
        "singleton_rate": (by.singleton_n.to_numpy(), count),
    }
    for label in (0, 1):
        values[f"class{label}_row_coverage"] = (by[f"class{label}_covered_n"].to_numpy(),
                                               by[f"class{label}_n"].to_numpy())
        present = by[f"class{label}_n"].gt(0).to_numpy(int)
        whole = by[f"class{label}_whole_source_covered"].eq(True).to_numpy(int)
        values[f"class{label}_whole_source_coverage"] = (whole, present)
    result = []
    for metric, (numerator, denominator) in values.items():
        top, bottom = weights @ numerator, weights @ denominator
        samples = np.divide(top, bottom, out=np.full(draws, np.nan), where=bottom > 0)
        result.append({"n": len(frame), "sources": len(names),
                       **interval_record(metric, point[metric], samples, seed)})
    return result


def pin_full_range_rf(predictions, calibration, archived_test, archived_calibration, archived_models):
    """Keep the published RF codes/float probabilities; LR stays internally regenerated."""
    predictions, calibration = predictions.copy(), calibration.copy()
    audit = []
    for regime in REGIMES:
        mask = predictions.variant.eq("baseline") & predictions.regime.eq(regime)
        new = predictions.loc[mask].copy()
        old = archived_test[archived_test.regime.eq(regime)].copy()
        a, b = align_predictions(new, old)
        audit.append({"regime": regime, "model": "random_forest",
                      "max_abs_probability_difference_from_pinned": float(np.max(np.abs(a.p - b.p))),
                      "result_probability_source": "pinned_v2_archive"})
        assert audit[-1]["max_abs_probability_difference_from_pinned"] < 1e-12
        old = old.set_index("row_id").loc[new.row_id]
        predictions.loc[mask, "p"] = old.p.to_numpy()
        for method in METHODS:
            if method == "group_class_max":
                continue
            for alpha in ALPHAS:
                column = f"set_{method}_{alpha:.2f}"
                predictions.loc[mask, column] = old[column].to_numpy(int)
            predictions.loc[mask, f"set_{method}"] = old[f"set_{method}_{ALPHA:.2f}"].to_numpy(int)
        cmask = calibration.variant.eq("baseline") & calibration.regime.eq(regime)
        current = calibration.loc[cmask]
        old_cal = archived_calibration[archived_calibration.regime.eq(regime)]
        key = ["fold", "row_id"]
        assert not current.duplicated(key).any() and not old_cal.duplicated(key).any()
        left_keys = pd.MultiIndex.from_frame(current[key])
        right_keys = pd.MultiIndex.from_frame(old_cal[key])
        assert set(left_keys) == set(right_keys)
        old_cal = old_cal.set_index(key).loc[left_keys]
        np.testing.assert_array_equal(current.y, old_cal.y)
        np.testing.assert_array_equal(current.study, old_cal.study)
        for field in ("publication_id", "size_nm"):
            np.testing.assert_array_equal(current[field], old_cal[field])
        cal_difference = float(np.max(np.abs(current.p.to_numpy() - old_cal.p.to_numpy())))
        assert cal_difference < 1e-12, (regime, "RF calibration differs from archive")
        audit[-1]["max_abs_calibration_probability_difference_from_pinned"] = cal_difference
        audit[-1]["calibration_probability_source"] = "pinned_v2_archive"
        calibration.loc[cmask, "p"] = old_cal.p.to_numpy()
        lr = predictions[predictions.variant.eq("logistic") & predictions.regime.eq(regime)]
        lr_old = archived_models[archived_models.model.eq("logistic") & archived_models.regime.eq(regime)
                                 & archived_models["repeat"].eq(0)]
        a, b = align_predictions(lr, lr_old)
        audit.append({"regime": regime, "model": "logistic",
                      "max_abs_probability_difference_from_pinned": float(np.max(np.abs(a.p - b.p))),
                      "result_probability_source": "regenerated_revision_predictions"})
    return predictions, calibration, audit


def paired_bootstrap(left, right, draws=BOOTSTRAPS, seed=SEED):
    """LR minus RF; one shared source resample for each paired statistic."""
    left, right = align_predictions(left, right)
    y = left.y.to_numpy(int)
    lp, rp = left.p.to_numpy(float), right.p.to_numpy(float)
    source_codes, source_names = pd.factorize(left.study, sort=True)
    n_sources = len(source_names)
    selections = np.random.default_rng(seed).integers(n_sources, size=(draws, n_sources))
    weights = np.asarray([np.bincount(draw, minlength=n_sources) for draw in selections])
    left_auc = weighted_auroc_draws(y, lp, source_codes, weights)
    right_auc = weighted_auroc_draws(y, rp, source_codes, weights)
    sizes = np.bincount(source_codes)
    squared_difference = (lp - y) ** 2 - (rp - y) ** 2
    errors = np.bincount(source_codes, weights=squared_difference)
    auc_difference = left_auc - right_auc
    brier_difference = (weights @ errors) / (weights @ sizes)
    checks = []
    # Separate implementation: explicitly duplicate rows and call sklearn.
    for i in np.unique(np.linspace(0, draws - 1, min(draws, 20), dtype=int)):
        repeated = np.repeat(np.arange(len(y)), weights[i, source_codes])
        oracle_auc = (roc_auc_score(y[repeated], lp[repeated]) -
                      roc_auc_score(y[repeated], rp[repeated])) if np.unique(y[repeated]).size == 2 else np.nan
        oracle_brier = float(squared_difference[repeated].mean())
        np.testing.assert_allclose(auc_difference[i], oracle_auc, rtol=0, atol=2e-14, equal_nan=True)
        np.testing.assert_allclose(brier_difference[i], oracle_brier, rtol=0, atol=2e-14)
        checks.append({"draw": int(i), "auroc_abs_difference": abs(auc_difference[i] - oracle_auc),
                       "brier_abs_difference": abs(brier_difference[i] - oracle_brier)})
    rows = []
    for metric, lpnt, rpnt, values in (
        ("auroc", roc_auc_score(y, lp), roc_auc_score(y, rp), auc_difference),
        ("brier", np.mean((lp - y) ** 2), np.mean((rp - y) ** 2), brier_difference),
    ):
        finite = values[np.isfinite(values)]
        lower, upper = np.quantile(finite, [0.025, 0.975]) if len(finite) else (np.nan, np.nan)
        rows.append({"metric": metric, "contrast": "logistic_minus_random_forest",
                     "n": len(left), "sources": n_sources,
                     "logistic_estimate": lpnt, "random_forest_estimate": rpnt,
                     "difference": lpnt - rpnt, "ci_lower": lower, "ci_upper": upper,
                     "confidence_level": 0.95, "bootstrap_draws": draws,
                     "finite_draws": len(finite), "undefined_draws": draws - len(finite),
                     "seed": seed, "inference": "conditional_on_fixed_primary_predictions"})
    samples = pd.DataFrame({"draw": np.arange(draws), "auroc_difference": auc_difference,
                            "brier_difference": brier_difference})
    return rows, samples, checks


def validate_inputs(predictions, calibration, canonical, membership):
    assert canonical.row_id.is_unique
    assert not membership.duplicated(["regime", "repeat", "fold", "role", "row_id"]).any()
    assert membership.row_id.isin(canonical.row_id).all()
    lookup = canonical.set_index("row_id", drop=False)
    np.testing.assert_array_equal(membership.study, lookup.loc[membership.row_id, "study"])
    checks = []
    roles = []
    for variant in VARIANTS:
        for regime in REGIMES:
            test = predictions[predictions.variant.eq(variant) & predictions.regime.eq(regime)].copy()
            cal = calibration[calibration.variant.eq(variant) & calibration.regime.eq(regime)].copy()
            assert len(test) and len(cal), (variant, regime, "missing required cell")
            assert test.row_id.is_unique, (variant, regime, "test duplicate")
            assert not cal.duplicated(["fold", "row_id"]).any(), (variant, regime, "calibration duplicate")
            expected = canonical[canonical.cohort.eq("development" if regime == "study" else "external")]
            if variant == "nano_context":
                expected = expected[expected.size_nm.lt(100)]
            assert set(test.row_id) == set(expected.row_id), (variant, regime, "incomplete roster")
            expected_folds = set(range(5)) if regime == "study" else {0}
            assert set(test.fold) == set(cal.fold) == expected_folds
            for name, frame in (("test", test), ("calibration", cal)):
                assert frame[["row_id", "study", "y", "p", "size_nm", "fold"]].notna().all().all()
                assert frame.y.isin([0, 1]).all() and frame.p.between(0, 1).all()
                target = lookup.loc[frame.row_id]
                for column in ("study", "y", "publication_id", "size_nm"):
                    np.testing.assert_array_equal(frame[column].to_numpy(), target[column].to_numpy())
                if name == "calibration":
                    assert target.cohort.eq("development").all()
                if variant == "nano_context":
                    assert frame.size_nm.lt(100).all()
            for fold in sorted(expected_folds):
                t, c = test[test.fold.eq(fold)], cal[cal.fold.eq(fold)]
                member = membership[membership.regime.eq(regime) & membership["repeat"].eq(0)
                                    & membership.fold.eq(fold)]
                assert set(member.role) == {"fit", "calibration", "test"}
                frames = {}
                for role in ("fit", "calibration", "test"):
                    ids = member.loc[member.role.eq(role), "row_id"]
                    target = lookup.loc[ids]
                    if variant == "nano_context":
                        target = target[target.size_nm.lt(100)]
                    assert len(target) and target.row_id.is_unique
                    expected_cohort = "external" if regime == "external" and role == "test" else "development"
                    assert target.cohort.eq(expected_cohort).all()
                    frames[role] = target
                    if role != "fit":
                        actual = t if role == "test" else c
                        assert actual.row_id.tolist() == target.row_id.tolist(), (variant, regime, fold, role)
                    roles.append({**metadata(variant, regime), "fold": int(fold), "role": role,
                                  "n": len(target), "sources": target.study.nunique(),
                                  "class0_n": int(target.y.eq(0).sum()), "class1_n": int(target.y.eq(1).sum()),
                                  "ordered_row_ids_sha256": ordered_ids_hash(target.row_id),
                                  "sorted_source_ids_sha256": ordered_ids_hash(sorted(target.study.unique())),
                                  "model_seed": SEED + int(fold)})
                assert set(frames["fit"].y) == {0, 1}
                for a, b in (("fit", "calibration"), ("fit", "test"), ("calibration", "test")):
                    assert set(frames[a].row_id).isdisjoint(frames[b].row_id)
                    assert set(frames[a].study).isdisjoint(frames[b].study)
                full_expected = canonical if regime == "external" else canonical[canonical.cohort.eq("development")]
                if variant == "nano_context":
                    full_expected = full_expected[full_expected.size_nm.lt(100)]
                assert set().union(*(set(f.row_id) for f in frames.values())) == set(full_expected.row_id)
            if regime == "study":
                assert test.groupby("study").fold.nunique().eq(1).all()
            checks.append({**metadata(variant, regime), "test_n": len(test),
                           "test_sources": test.study.nunique(), "folds": sorted(expected_folds),
                           "complete_canonical_test_roster": True,
                           "exact_ordered_pinned_fold_test_and_calibration_rosters": True,
                           "fit_calibration_test_eligibility_and_all_pairwise_separations": True})
    return checks, roles


def validate_row_comparator(test, calibration, canonical, membership, points):
    """Validate the deliberately source-overlapping row-wise comparator by ID."""
    lookup = canonical.set_index("row_id", drop=False)
    assert test.row_id.is_unique and set(test.row_id) == set(canonical.loc[canonical.cohort.eq("development"), "row_id"])
    assert set(test.fold) == set(calibration.fold) == set(range(5))
    assert not calibration.duplicated(["fold", "row_id"]).any()
    for frame in (test, calibration):
        assert frame.p.notna().all() and frame.p.between(0, 1).all()
        for field in ("study", "publication_id", "size_nm", "y"):
            np.testing.assert_array_equal(frame[field], lookup.loc[frame.row_id, field])
    assert test.filter(regex="^set_").isin([0, 1, 2, 3]).all().all()
    roles = []
    for fold in range(5):
        member = membership[membership.regime.eq("row") & membership["repeat"].eq(0) & membership.fold.eq(fold)]
        frames = {role: lookup.loc[member.loc[member.role.eq(role), "row_id"]] for role in ("fit", "calibration", "test")}
        for role, frame in frames.items():
            assert frame.row_id.is_unique and frame.cohort.eq("development").all()
            if role != "fit":
                actual = test if role == "test" else calibration
                assert actual.loc[actual.fold.eq(fold), "row_id"].tolist() == frame.row_id.tolist()
            roles.append({**metadata("baseline", "row"), "fold": fold, "role": role,
                          "n": len(frame), "sources": frame.study.nunique(),
                          "class0_n": int(frame.y.eq(0).sum()), "class1_n": int(frame.y.eq(1).sum()),
                          "ordered_row_ids_sha256": ordered_ids_hash(frame.row_id),
                          "sorted_source_ids_sha256": ordered_ids_hash(sorted(frame.study.unique())),
                          "model_seed": SEED + fold})
        for a, b in (("fit", "calibration"), ("fit", "test"), ("calibration", "test")):
            assert set(frames[a].row_id).isdisjoint(frames[b].row_id)
        assert set().union(*(set(f.row_id) for f in frames.values())) == set(test.row_id)
    target = points[points.regime.eq("row")]
    assert len(target) == 1
    for actual, field in ((roc_auc_score(test.y, test.p), "auc"),
                          (np.mean((test.y - test.p) ** 2), "brier")):
        np.testing.assert_allclose(actual, target[field].iloc[0], rtol=0, atol=2e-12)
    return roles


def archive_grid_checks(test, calibration, thresholds):
    """Reconstruct every archived threshold and every saved binary prediction set."""
    rows, differences = [], []
    methods = [m for m in METHODS if m != "group_class_max"]
    expected = {(regime, fold, method, alpha) for regime in ("row", "study", "external")
                for fold in (range(5) if regime != "external" else [0])
                for method in methods for alpha in ALPHAS}
    actual = set(map(tuple, thresholds[["regime", "fold", "method", "alpha"]].to_numpy()))
    assert len(thresholds) == len(expected) and actual == expected
    for regime, fold, method, alpha in sorted(expected):
        t = test[test.regime.eq(regime) & test.fold.eq(fold)]
        c = calibration[calibration.regime.eq(regime) & calibration.fold.eq(fold)]
        (q0, q1), detail = calibrate(c, method, alpha, SEED + int(fold))
        saved = thresholds[thresholds.regime.eq(regime) & thresholds.fold.eq(fold)
                           & thresholds.method.eq(method) & thresholds.alpha.eq(alpha)].iloc[0]
        saved_q = np.asarray([saved.q0, saved.q1], float)
        saved_q[np.isnan(saved_q)] = np.inf
        np.testing.assert_array_equal([q0, q1], saved_q)
        codes = encode(t.p, q0, q1)
        stored = t[f"set_{method}_{alpha:.2f}"].to_numpy(int)
        assert np.isin(stored, [0, 1, 2, 3]).all()
        for pos in np.flatnonzero(codes != stored):
            for label, cutoff in enumerate((q0, q1)):
                if (int(codes[pos]) ^ int(stored[pos])) & (1 << label):
                    score = float(t.p.iloc[pos]) if label == 0 else 1 - float(t.p.iloc[pos])
                    differences.append({"regime": regime, "fold": fold, "method": method, "alpha": alpha,
                                        "row_id": t.row_id.iloc[pos], "class_label": label,
                                        "score": score, "cutoff": cutoff, "stored_code": int(stored[pos]),
                                        "reconstructed_code": int(codes[pos])})
        selected_ids = []
        if method == "one_per_study":
            rng = np.random.default_rng(SEED + int(fold))
            selected_ids = [str(rng.choice(g.row_id.to_numpy())) for _, g in c.groupby("study", sort=True)]
        rows.append({"regime": regime, "fold": fold, "method": method, "alpha": alpha,
                     "thresholds_checked": 2, "thresholds_exact": True, "test_sets_checked": len(t),
                     "set_disagreements": int((codes != stored).sum()),
                     "q0": q0, "q1": q1,
                     "class0_rank": detail[0]["quantile_rank"], "class1_rank": detail[1]["quantile_rank"],
                     "calibration_ordered_row_ids_sha256": ordered_ids_hash(c.row_id),
                     "one_per_study_selected_row_ids_sha256": ordered_ids_hash(selected_ids) if selected_ids else ""})
    assert len(rows) == 352 and sum(r["test_sets_checked"] for r in rows) == 292384
    if differences:
        raise ValueError(f"Archived all-alpha reconstruction has unexplained decisions: {differences}")
    return rows


def upstream_binding(paths, core, roles):
    """Bind current artifacts to checked upstream code, settings and ordered roles.

    This is retrospective provenance, not recovery of serialized fitted objects.
    """
    assert core["canonical_sha256"] == fingerprint(paths["canonical"])
    original = json.loads(paths["archive_execution"].read_text())
    v2 = json.loads(paths["archive_v2_execution"].read_text())
    base_hash = hashlib.sha256(paths["archive_estimator_code"].read_bytes() + paths["canonical"].read_bytes()).hexdigest()
    v2_hash = hashlib.sha256(paths["archive_v2_code"].read_bytes() + paths["archive_calibration_code"].read_bytes()
                             + paths["canonical"].read_bytes()).hexdigest()
    assert base_hash == original["analysis_fingerprint"]
    assert v2_hash == v2["fingerprint"]
    spec = importlib.util.spec_from_file_location("round2_upstream_reanalyse", paths["upstream_fit_code"])
    upstream = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(upstream)
    assert upstream.SEED == SEED
    configs = []
    for variant in VARIANTS:
        model_name = "logistic" if variant == "logistic" else "random_forest"
        for fold in range(5):
            model = upstream.estimator(model_name, SEED + fold)
            configs.append({"variant": variant, "fold": fold, "seed": SEED + fold,
                            "preprocessing_and_estimator": repr(model)})
    for role in roles:
        if role["regime"] == "row":
            continue
        cells = [r for r in core["partitions"] if r["variant"] == role["variant"]
                 and r["regime"] == role["regime"] and r["fold"] == role["fold"]]
        assert len(cells) == 1
        count = cells[0][role["role"]]
        assert (count["n"], count["sources"], count["cytotoxic"], count["non_cytotoxic"]) == (
            role["n"], role["sources"], role["class1_n"], role["class0_n"])
    return {"binding_scope": "Retrospective artifact/code/settings/ordered-role binding; no serialized fitted estimator is available.",
            "upstream_executed_code_attestation": "No execution-time driver hash was emitted by reanalyse.py; current code hash is recorded, not retroactively certified.",
            "original_archive_execution_fingerprint_verified": base_hash,
            "v2_archive_execution_fingerprint_verified": v2_hash,
            "current_inputs_and_code_sha256": {k: fingerprint(p) for k, p in paths.items()},
            "upstream_software_record": core["software"], "estimator_configurations": configs,
            "role_bindings": roles}


def main_table_datasets(point_ci, calibration_summary, coverage_ci):
    point = pd.DataFrame(point_ci)
    rows = []
    for (variant, regime), g in point.groupby(["variant", "regime"], sort=True):
        assert len(g) == 3 and set(g.metric) == {"auroc", "average_precision", "brier"}
        first = g.iloc[0]
        row = {**metadata(variant, regime), "co_primary": regime in REGIMES,
               "n": int(first.n), "sources": int(first.sources),
               "class0_n": int(first.class0_n), "class1_n": int(first.class1_n),
               "confidence_level": 0.95, "bootstrap_draws": BOOTSTRAPS,
               "comparator_note": "Row-wise cross-validation permits shared sources across train/test."
                                  if regime == "row" else "Source-disjoint primary evaluation."}
        for metric, h in g.set_index("metric").iterrows():
            for source, suffix in (("estimate", ""), ("ci_lower", "_ci_lower"),
                                   ("ci_upper", "_ci_upper"), ("finite_draws", "_finite_draws")):
                row[metric + suffix] = h[source]
        rows.append(row)
    table3 = pd.DataFrame(rows)
    assert len(table3) == 5
    table4 = pd.DataFrame(calibration_summary)
    table4 = table4[table4.variant.isin(["baseline", "nano_context"])
                    & table4.method.isin(["pooled", "label_conditional", "study_max"])].copy()
    assert len(table4) == 12 and not table4.duplicated(["variant", "regime", "method"]).any()
    intervals = pd.DataFrame(coverage_ci)
    for row_index, row in table4.iterrows():
        cell = intervals[intervals.variant.eq(row.variant) & intervals.regime.eq(row.regime)
                         & intervals.method.eq(row.method)]
        assert len(cell) == 8 and cell.metric.is_unique
        for metric, h in cell.set_index("metric").iterrows():
            np.testing.assert_allclose(row[metric], h.estimate, rtol=0, atol=1e-15)
            table4.loc[row_index, metric + "_ci_lower"] = h.ci_lower
            table4.loc[row_index, metric + "_ci_upper"] = h.ci_upper
            table4.loc[row_index, metric + "_finite_draws"] = h.finite_draws
    return table3, table4.reset_index(drop=True)


METHODS_TEXT = """# Round-2 metric definitions

These retrospective revision-stage calculations use fixed primary (repeat 0)
predictions; they do not fit models, tune thresholds, select cases using outcomes,
or claim prospective validation. The two RF analyses retain the full-range fit
and the strict primary-size <100 nm refit. Strict restriction applies to fitting,
calibration and evaluation in the upstream script. Full-range LR-versus-RF
contrasts use identical row IDs, labels, sources and folds. No strict-domain LR
refit is available in the upstream design, so no such classifier contrast is made.
Full-range RF probabilities, calibration predictions and all four archived rule
set codes are pinned to the v2 archive. Regenerated RF probabilities are checked
within 1e-12 of those values. LR probabilities and calibration remain internally
regenerated together; their discrepancy from pinned LR predictions is recorded.
Strict RF uses the regenerated strict-fit predictions. This source choice avoids
changing archived baseline decisions at floating-point threshold ties.

## Paired uncertainty

For each grouped-development or external full-range comparison, sample S source
identifiers with replacement from the S observed evaluation sources, retaining
all observations and shared multiplicities for LR and RF. Recalculate pooled-row
AUROC and mean Brier score on each expanded sample and subtract RF from LR.
Use 2,000 draws, NumPy default_rng seed 20261118, and the 2.5th/97.5th percentile
endpoints (linear quantile interpolation). AUROC gives ties half credit; a draw
with only one outcome class has undefined AUROC and is omitted only from that
interval, with its count reported. Brier uses every draw. These intervals condition
on fitted models, the fixed fitting/calibration partition and observed predictions;
they do not incorporate refitting or calibration-partition uncertainty. Sources
are the resampling units; independence/exchangeability of sources is an assumption.
RF point-metric intervals for AUROC, non-interpolated average precision and Brier
score use the same source-block resampling scheme separately in each of
the four full/strict by grouped/external cells and the archived full-range row-wise
comparator. The latter permits source overlap across fitting/evaluation and is not
an unseen-source validation. Average precision is undefined if
a draw contains no positives; with all-positive outcomes it equals one. Coverage
intervals resample source blocks and recalculate the specified ratio, including
each class-specific denominator. They cover row coverage, source-balanced coverage,
whole-source coverage, both class-specific row and whole-source coverages, and
singleton rate. No hypothesis tests or multiplicity-adjusted claims are added.

## Discrimination within sources

Calculate AUROC separately for each source containing both true classes, then
take the unweighted arithmetic mean over those eligible sources. Single-class
sources have undefined AUROC, remain listed, and are excluded from this mean;
eligible/excluded source and observation counts are reported. This quantity differs
from pooled-row AUROC. Per-source values and descriptive median/range are exported.

## Set encoding and calibration

Class 0 is non-cytotoxic and class 1 cytotoxic. Set codes 0/1/2/3 mean empty,
{0}, {1}, and {0,1}. A true label is covered when its corresponding bit is set.
Nonconformity is p for class 0 and 1-p for class 1. At alpha=0.10 use rank
ceil((m+1)*0.90) in m calibration scores; if the rank exceeds m, including m=0,
the threshold is +infinity. Inclusion uses <=, with no numerical tolerance.
Pooled calibration uses all observation scores; label-conditional calibration
uses class-specific observation scores; study-maximum uses the largest score
within each calibration source; one-per-study draws one score per source using
the archive seed 20261118 plus the fold index; group-class-maximum uses the largest score for
each class within each source that contains that class and obtains a separate
threshold for each class. Class-absent sources are not invented as calibration
scores. Threshold ranks, effective denominators and infinity flags are exported.
Stored pooled, label-conditional, study-maximum and one-per-study set codes are
checked against independent reconstruction from round-trip-parsed calibration/test
probabilities. The entire archived eight-alpha grid, including the row-wise
comparator, must reconstruct exactly: 704 class thresholds and 292,384 sets.
Unexplained disagreements stop the calculation. One-per-study sampled-row hashes
record the exact selection and calibration order. Regenerated strict and LR
codes must also reconstruct exactly at the primary alpha.
Group-class-maximum codes are constructed for the same fixed predictions.
RF alpha-grid outputs cover both domains, both regimes and all five rules at
0.01, 0.02, 0.05, 0.10, 0.15, 0.20, 0.25 and 0.30. The existing one-per-study rule
is retained for archival completeness; the requested principal comparisons may
focus on pooled, label-conditional, study-maximum and group-class-maximum.

## Coverage and singleton denominators

Row coverage is the fraction of observations whose true class is included.
Source-balanced coverage is the unweighted mean of each source's row coverage.
Whole-source coverage is the fraction of sources for which every observation is
covered. For class c, class-specific row coverage uses all observations with y=c;
class-specific source-balanced coverage averages class-c coverage over sources
containing c; class-specific whole-source coverage is the fraction of those
class-containing sources for which every class-c observation is covered. A source
without c is excluded only from that class-specific denominator and is counted
explicitly as absent. It remains in all-source results. Per-class 90% coverage
does not imply 90% joint whole-source coverage for both classes simultaneously.

Singletons are exactly codes 1 or 2. Singleton rate has all observations in its
denominator, singleton error rate has all singleton observations, and false-negative
singleton counts count true class 1 assigned {0}. Two-label and empty sets are
separate counts; abstention means any non-singleton. No-singleton error rates are
undefined, not zero. Composition tables separately retain all singletons and the
observed-correct subset, showing true/predicted class counts and unique contributing
sources. Per-observation singleton rows allow the full-range 45 and strict-domain
11 observations, if reproduced, to be checked without conflating their cohorts.
Observed zero errors do not establish zero population error risk.

## Validation and provenance

Required variant/regime/fold rosters are checked against canonical cohort rows;
no intersection-only merge may silently drop classifier predictions. Labels,
source assignments, sizes and fold pairing must match. All fitting, calibration
and evaluation roles have checked eligibility and ordered row hashes; all three
role pairs must have disjoint rows and, for grouped/external analyses, sources.
The row-wise comparator deliberately does not require source separation.
Synthetic tests cover ties, missing
classes, source weighting, empty sets and infinite thresholds. On 20 deterministic
bootstrap draws per real contrast, the vectorized calculation is checked against
explicitly duplicated source rows using sklearn's independent AUROC implementation.
Input and output SHA256 hashes, software versions and scalar cross-checks are in
round2_metrics_manifest.json. CSV blanks/JSON null represent undefined quantities;
threshold infinity is additionally marked with an explicit boolean.
The separate upstream-binding record links current prediction artifacts, code,
preprocessing/estimator settings, seeds, software and ordered role manifests.
Original archive execution fingerprints are verified against their recorded values.
The revision driver did not emit an execution-time code hash or save fitted
estimators; its current code hash is retrospective provenance, not proof of the
identity of a serialized fit. Optimized Python (-O/-OO) is rejected so validation
assertions cannot be silently disabled.
"""


def run(work, out):
    from release_inputs import verify_baseline
    verify_baseline(work.parent)
    paths = {"predictions": work / "revision_predictions.csv",
             "calibration_predictions": work / "revision_calibration_predictions.csv",
             "canonical": work.parent / "data/processed/canonical.csv",
             "core_results": work / "core_results.json",
             "split_membership": work.parent / "results/split_membership.csv",
             "pinned_rf_predictions": work.parent / "results/v2/predictions.csv",
             "pinned_rf_calibration": work.parent / "results/v2/calibration_predictions.csv",
             "pinned_models": work.parent / "results/predictions.csv",
             "pinned_rf_points": work.parent / "results/v2/point_metrics.csv",
             "pinned_rf_calibration_metrics": work.parent / "results/v2/calibration_performance.csv",
             "pinned_rf_thresholds": work.parent / "results/v2/thresholds.csv",
             "upstream_fit_code": work / "reanalyse.py",
             "archive_estimator_code": work.parent / "scripts/analyze.py",
             "archive_v2_code": work.parent / "scripts/analyze_v2.py",
             "archive_calibration_code": work.parent / "scripts/reliability.py",
             "archive_execution": work.parent / "results/execution.json",
             "archive_v2_execution": work.parent / "results/v2/execution.json"}
    for path in paths.values():
        if not path.is_file():
            raise FileNotFoundError(f"Required completed upstream output missing: {path.name}")
    pred, cal, canonical = (read_csv(paths[k]) for k in ("predictions", "calibration_predictions", "canonical"))
    membership = read_csv(paths["split_membership"])
    roster_checks, role_bindings = validate_inputs(pred, cal, canonical, membership)
    archived_test = read_csv(paths["pinned_rf_predictions"])
    archived_cal = read_csv(paths["pinned_rf_calibration"])
    archive_checks = archive_grid_checks(archived_test, archived_cal, read_csv(paths["pinned_rf_thresholds"]))
    pred, cal, prediction_provenance = pin_full_range_rf(
        pred, cal, read_csv(paths["pinned_rf_predictions"]),
        read_csv(paths["pinned_rf_calibration"]), read_csv(paths["pinned_models"]))
    pinned_points = read_csv(paths["pinned_rf_points"])
    pinned_calibration = read_csv(paths["pinned_rf_calibration_metrics"])
    core = json.loads(paths["core_results"].read_text(encoding="utf-8"))
    comparisons, bootstraps, oracle_checks = [], [], []
    calibration_summary, calibration_sources, threshold_rows = [], [], []
    compositions, singleton_rows, auc_summary, auc_sources = [], [], [], []
    scalar_checks = []
    threshold_checks, point_ci, point_draws, point_oracles, coverage_ci, alpha_grid = [], [], [], [], [], []
    for variant in VARIANTS:
        for regime in REGIMES:
            meta = metadata(variant, regime)
            test = pred[pred.variant.eq(variant) & pred.regime.eq(regime)].copy().reset_index(drop=True)
            cals = cal[cal.variant.eq(variant) & cal.regime.eq(regime)]
            summary, per_source = within_source_auc(test)
            auc_summary.append({**meta, **summary})
            auc_sources.append(per_source.assign(**meta))
            if variant == "baseline":
                target = pinned_points[pinned_points.regime.eq(regime)]
                assert len(target) == 1
                expected = {"auroc": target.auc.iloc[0], "brier": target.brier.iloc[0]}
            else:
                expected = core["numeric_results"][variant][regime]["point"]
            for actual, key in ((summary["pooled_row_auroc"], "auroc"), (summary["brier"], "brier")):
                np.testing.assert_allclose(actual, expected[key], rtol=0, atol=2e-12)
                scalar_checks.append({**meta, "check": key, "abs_difference": abs(actual - expected[key])})
            if variant != "logistic":
                ci, draws, checks = point_intervals(test)
                point_ci.extend({**meta, **r} for r in ci)
                point_draws.append(draws.assign(**meta))
                point_oracles.extend({**meta, **r} for r in checks)
            for method in METHODS:
                codes = np.zeros(len(test), dtype=np.int8)
                for fold in sorted(test.fold.unique()):
                    mask = test.fold.eq(fold).to_numpy()
                    cutoffs, details = calibrate(cals[cals.fold.eq(fold)], method, seed=SEED + int(fold))
                    codes[mask] = encode(test.loc[mask, "p"], *cutoffs)
                    threshold_rows.extend({**meta, "method": method, "fold": int(fold), **d} for d in details)
                if method != "group_class_max":
                    stored_codes = test[f"set_{method}"].to_numpy(int)
                    differences = int((codes != stored_codes).sum())
                    threshold_checks.append({**meta, "method": method,
                                             "alpha": ALPHA, "reconstructed_code_disagreements": differences,
                                             "applied_code_source": "pinned_v2_archive" if variant == "baseline" else "revision_predictions"})
                    np.testing.assert_array_equal(codes, stored_codes,
                                                  err_msg=f"Reconstructed set disagreement: {variant}/{regime}/{method}")
                    codes = stored_codes
                metrics, per_source = source_metrics(test, codes)
                calibration_summary.append({**meta, "method": method, "alpha": ALPHA, **metrics})
                calibration_sources.append(per_source.assign(**meta, method=method, alpha=ALPHA))
                if method != "group_class_max":
                    if variant == "baseline":
                        target = pinned_calibration[pinned_calibration.regime.eq(regime)
                                                    & pinned_calibration.method.eq(method)
                                                    & np.isclose(pinned_calibration.alpha, ALPHA)]
                        assert len(target) == 1
                        stored = target.iloc[0].to_dict()
                    else:
                        stored = core["numeric_results"][variant][regime]["calibration"][method]
                    for ours, theirs in (("row_coverage", "row_coverage"),
                                         ("source_balanced_coverage", "study_coverage"),
                                         ("whole_source_coverage", "whole_coverage"),
                                         ("class0_row_coverage", "coverage_negative"),
                                         ("class1_row_coverage", "coverage_positive"),
                                         ("singleton_n", "singleton_n"),
                                         ("singleton_errors", "singleton_errors"),
                                         ("false_negative_n", "false_negative_n")):
                        np.testing.assert_allclose(metrics[ours], stored[theirs], rtol=0, atol=2e-12)
                        scalar_checks.append({**meta, "method": method, "check": ours,
                                              "abs_difference": abs(metrics[ours] - stored[theirs])})
                composition, individuals = singleton_composition(test, codes)
                compositions.extend({**meta, "method": method, **d} for d in composition)
                singleton_rows.append(individuals.assign(**meta, method=method))
                if variant != "logistic":
                    coverage_ci.extend({**meta, "method": method, "alpha": ALPHA, **r}
                                       for r in coverage_intervals(test, codes))
                    for alpha in ALPHAS:
                        if variant == "baseline" and method != "group_class_max":
                            active_codes = test[f"set_{method}_{alpha:.2f}"].to_numpy(int)
                        else:
                            active_codes = np.zeros(len(test), dtype=np.int8)
                            for fold in sorted(test.fold.unique()):
                                mask = test.fold.eq(fold).to_numpy()
                                cutoffs, _ = calibrate(cals[cals.fold.eq(fold)], method, alpha, SEED + int(fold))
                                active_codes[mask] = encode(test.loc[mask, "p"], *cutoffs)
                        values, _ = source_metrics(test, active_codes)
                        alpha_grid.append({**meta, "method": method, "alpha": alpha, **values})
    row_test = archived_test
    row_test = row_test[row_test.regime.eq("row")].copy()
    role_bindings.extend(validate_row_comparator(row_test, archived_cal[archived_cal.regime.eq("row")],
                                                canonical, membership, pinned_points))
    row_meta = metadata("baseline", "row")
    ci, draws, checks = point_intervals(row_test)
    point_ci.extend({**row_meta, **r} for r in ci)
    point_draws.append(draws.assign(**row_meta))
    point_oracles.extend({**row_meta, **r} for r in checks)
    for regime in REGIMES:
        left = pred[pred.variant.eq("logistic") & pred.regime.eq(regime)]
        right = pred[pred.variant.eq("baseline") & pred.regime.eq(regime)]
        rows, samples, oracle = paired_bootstrap(left, right)
        comparisons.extend({"regime": regime, "fit_domain": "full_range", **r} for r in rows)
        bootstraps.append(samples.assign(regime=regime, fit_domain="full_range"))
        oracle_checks.extend({"regime": regime, **r} for r in oracle)
    table3, table4 = main_table_datasets(point_ci, calibration_summary, coverage_ci)
    tables = {
        "round2_model_comparison.csv": pd.DataFrame(comparisons),
        "round2_bootstrap_draws.csv": pd.concat(bootstraps, ignore_index=True),
        "round2_within_source_auroc_summary.csv": pd.DataFrame(auc_summary),
        "round2_within_source_auroc.csv": pd.concat(auc_sources, ignore_index=True),
        "round2_calibration_summary.csv": pd.DataFrame(calibration_summary),
        "round2_calibration_by_source.csv": pd.concat(calibration_sources, ignore_index=True),
        "round2_calibration_thresholds.csv": pd.DataFrame(threshold_rows),
        "round2_singleton_composition.csv": pd.DataFrame(compositions),
        "round2_singleton_rows.csv": pd.concat(singleton_rows, ignore_index=True),
        "round2_rf_point_intervals.csv": pd.DataFrame(point_ci),
        "round2_rf_point_bootstrap_draws.csv": pd.concat(point_draws, ignore_index=True),
        "round2_rf_coverage_intervals.csv": pd.DataFrame(coverage_ci),
        "round2_rf_alpha_grid.csv": pd.DataFrame(alpha_grid),
        "round2_threshold_reconstruction_checks.csv": pd.DataFrame(threshold_checks),
        "round2_archive_grid_reconstruction.csv": pd.DataFrame(archive_checks),
        "round2_role_bindings.csv": pd.DataFrame(role_bindings),
        "round2_main_table3.csv": table3,
        "round2_main_table4.csv": table4,
    }
    out.mkdir(parents=True, exist_ok=True)
    binding = upstream_binding(paths, core, role_bindings)
    write_json(out / "round2_upstream_binding.json", binding)
    for name, table in tables.items():
        table.to_csv(out / name, index=False)
    (out / "round2_methods.md").write_text(METHODS_TEXT, encoding="utf-8")
    manifest = {"analysis": "retrospective round-2 metrics; fixed primary predictions",
                "archive_commit": core["archive_commit"],
                "script_sha256": fingerprint(Path(__file__)),
                "input_sha256": {k: fingerprint(p) for k, p in paths.items()},
                "software": {"python": platform.python_version(), "numpy": np.__version__,
                             "pandas": pd.__version__, "scipy": scipy.__version__,
                             "scikit_learn": sklearn.__version__},
                "alpha": ALPHA, "bootstrap_draws": BOOTSTRAPS, "bootstrap_seed": SEED,
                "required_roster_checks": roster_checks, "scalar_checks": scalar_checks,
                "prediction_provenance": prediction_provenance,
                "upstream_binding_sha256": fingerprint(out / "round2_upstream_binding.json"),
                "archive_grid_thresholds_checked": sum(r["thresholds_checked"] for r in archive_checks),
                "archive_grid_sets_checked": sum(r["test_sets_checked"] for r in archive_checks),
                "archive_grid_set_disagreements": sum(r["set_disagreements"] for r in archive_checks),
                "explicit_row_bootstrap_oracle_checks": oracle_checks,
                "point_metric_explicit_row_oracle_checks": point_oracles,
                "output_rows": {k: len(v) for k, v in tables.items()},
                "output_sha256": {k: fingerprint(out / k) for k in tables},
                "no_model_refitting_or_tuning": True}
    write_json(out / "round2_metrics_manifest.json", manifest)
    print(pd.DataFrame(comparisons)[["regime", "metric", "difference", "ci_lower", "ci_upper", "finite_draws"]].to_string(index=False))
    print("All round-2 metrics completed; paired and coverage cross-checks passed.", flush=True)


def self_test():
    """Numerical tests with independently enumerable expected answers."""
    tests = []
    assert finite_quantile([]) == (np.inf, 1)
    assert finite_quantile(np.linspace(0, 1, 8))[0] == np.inf
    assert finite_quantile(np.linspace(0, 1, 9)) == (1.0, 9)
    np.testing.assert_array_equal(encode([0, 0.5, 1], np.inf, np.inf), [3, 3, 3])
    np.testing.assert_array_equal(encode([0, 0.5, 1], 0.5, 0.5), [1, 3, 2])
    tests.append("finite-sample ranks, infinite and exact-tie thresholds")
    d = pd.DataFrame({"study": ["A", "A", "B", "C"], "y": [0, 1, 0, 1]})
    result, by = source_metrics(d, [1, 1, 1, 0])
    assert result["row_coverage"] == 0.5
    assert result["source_balanced_coverage"] == 0.5
    assert result["whole_source_coverage"] == 1 / 3
    assert result["class0_sources"] == 2 and result["class1_sources"] == 2
    assert result["class0_whole_source_coverage"] == 1 and result["class1_whole_source_coverage"] == 0
    assert result["false_negative_n"] == 1 and result["singleton_errors"] == 1
    assert result["empty_n"] == 1 and result["singleton_n"] == 3
    no_singletons, _ = source_metrics(d, [3, 3, 3, 3])
    assert math.isnan(no_singletons["singleton_error_rate"])
    tests.append("class-present source denominators, empty sets and no-singleton errors")
    unequal = pd.DataFrame({"study": ["A"] * 4 + ["B"], "y": [0] * 5})
    result, _ = source_metrics(unequal, [1, 1, 1, 1, 0])
    assert result["row_coverage"] == 0.8 and result["source_balanced_coverage"] == 0.5
    assert result["class1_sources"] == 0 and math.isnan(result["class1_whole_source_coverage"])
    tests.append("unequal source weights and absent outcome class")
    cal = pd.DataFrame({"study": [f"S{i}" for i in range(9)] * 2,
                        "y": [0] * 9 + [1] * 9,
                        "p": list(np.linspace(0.1, 0.9, 9)) + list(np.linspace(0.2, 0.8, 9))})
    q, detail = calibrate(cal, "group_class_max")
    np.testing.assert_allclose(q, [0.9, 0.8])
    assert [x["calibration_scores"] for x in detail] == [9, 9]
    q, detail = calibrate(cal[cal.y.eq(0)], "group_class_max")
    assert np.isinf(q[1]) and detail[1]["calibration_scores"] == 0
    tests.append("group-class maxima and missing calibration class")
    y = np.array([0, 1, 0, 1, 1, 0, 0, 1])
    left = pd.DataFrame({"row_id": [f"r{i}" for i in range(8)],
                         "study": ["A", "A", "B", "B", "C", "C", "D", "D"],
                         "publication_id": [1, 1, 2, 2, 3, 3, 4, 4],
                         "fold": 0, "size_nm": 20.0, "y": y,
                         "p": [0.2, 0.8, 0.5, 0.5, 0.9, 0.5, 0.4, 0.4]})
    right = left.copy()
    right["p"] = [0.3, 0.6, 0.6, 0.6, 0.5, 0.4, 0.2, 0.8]
    stats, samples, checks = paired_bootstrap(left, right.iloc[::-1], draws=100, seed=17)
    assert len(stats) == 2 and len(samples) == 100 and len(checks) == 20
    point_ci, point_draws, point_checks = point_intervals(left, draws=100, seed=17)
    assert len(point_ci) == 3 and len(point_checks) == 60 and len(point_draws) == 100
    intervals = coverage_intervals(left, [1, 2, 3, 0, 2, 1, 1, 2], draws=100, seed=17)
    assert len(intervals) == 8 and all(x["seed"] == 17 for x in intervals)
    tests.append("RF AUROC/AP/Brier oracle and class-coverage bootstrap intervals")
    # Each sampled source occurrence is an independent block in this oracle.
    # B lacks class 1 and C lacks class 0, causing undefined class-only draws.
    tiny_codes = np.asarray([1, 1, 1, 0])
    intervals = coverage_intervals(d, tiny_codes, draws=100, seed=17)
    tiny = d.assign(hit=(tiny_codes & (1 << d.y.to_numpy())) != 0,
                    singleton=np.isin(tiny_codes, [1, 2]))
    groups = [tiny[tiny.study.eq(name)] for name in ("A", "B", "C")]
    selections = np.random.default_rng(17).integers(3, size=(100, 3))
    expected = {r["metric"]: [] for r in intervals}
    for selected in selections:
        expanded = pd.concat([groups[index].assign(occurrence=k) for k, index in enumerate(selected)])
        expected["row_coverage"].append(expanded.hit.mean())
        expected["source_balanced_coverage"].append(expanded.groupby("occurrence").hit.mean().mean())
        expected["whole_source_coverage"].append(expanded.groupby("occurrence").hit.all().mean())
        expected["singleton_rate"].append(expanded.singleton.mean())
        for label in (0, 1):
            subset = expanded[expanded.y.eq(label)]
            expected[f"class{label}_row_coverage"].append(subset.hit.mean())
            expected[f"class{label}_whole_source_coverage"].append(subset.groupby("occurrence").hit.all().mean())
    for record in intervals:
        values = np.asarray(expected[record["metric"]], float)
        finite = values[np.isfinite(values)]
        np.testing.assert_allclose([record["ci_lower"], record["ci_upper"]],
                                   np.quantile(finite, [0.025, 0.975]), rtol=0, atol=1e-15)
        assert record["finite_draws"] == len(finite)
        assert record["undefined_draws"] == 100 - len(finite)
    assert any(r["undefined_draws"] > 0 for r in intervals)
    tests.append("coverage interval values and undefined draws versus explicit duplicated-source oracle")
    identical, zero, _ = paired_bootstrap(left, left, draws=40, seed=18)
    assert zero[["auroc_difference", "brier_difference"]].eq(0).all().all()
    try:
        align_predictions(left, right.iloc[:-1])
    except ValueError:
        pass
    else:
        raise AssertionError("Missing comparator row was not rejected")
    one_class_sources = left.copy()
    one_class_sources["study"] = np.where(y == 0, "negative", "positive")
    stats, _, _ = paired_bootstrap(one_class_sources, one_class_sources, draws=100, seed=2)
    assert stats[0]["undefined_draws"] > 0 and stats[1]["undefined_draws"] == 0
    tests.append("paired tied-score AUROC, scalar oracle, duplicate blocks, degenerate draws and exact row matching")
    summary, source = within_source_auc(one_class_sources)
    assert summary["eligible_sources"] == 0 and math.isnan(summary["source_equal_mean_auroc"])
    tests.append("within-source AUROC excludes single-class sources")
    return {"passed": True, "test_groups": tests}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work-dir", type=Path, default=Path(__file__).resolve().parent)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--self-test", action="store_true")
    parser.add_argument("--write-methods", action="store_true")
    args = parser.parse_args()
    out = args.output_dir or args.work_dir
    if args.self_test or args.write_methods:
        out.mkdir(parents=True, exist_ok=True)
        if args.self_test:
            result = self_test()
            write_json(out / "round2_self_test.json", result)
            print(json.dumps(result, indent=2))
        if args.write_methods:
            (out / "round2_methods.md").write_text(METHODS_TEXT, encoding="utf-8")
    else:
        run(args.work_dir, out)


if __name__ == "__main__":
    main()
