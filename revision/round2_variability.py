"""Round-2 external partition variability and descriptor availability.

Archived repeats 0--4 supply three common rules; repeat_analysis.py repeats
5--9 supply all four rules, including label-conditional calibration.
Four full-range fits reconstruct unavailable label-conditional calibration
predictions, retaining the pinned evaluation probabilities. Nine strict
<100 nm RF fits extend the saved primary strict fit. All analyses are
retrospective; variation across overlapping partitions is descriptive.
"""
from pathlib import Path
from os.path import relpath
from hashlib import sha256
import argparse
import json
import platform
import sys
import inspect
from importlib.metadata import version

if not __debug__:
    raise RuntimeError("Optimized Python execution is unsupported: integrity assertions must remain enabled.")

import numpy as np
import pandas as pd
import sklearn
from sklearn.metrics import roc_auc_score, average_precision_score
from threadpoolctl import threadpool_limits

from reanalyse import WORK, ARCHIVE, SEED, estimator, split_fit_cal, check_partitions
from reliability import METHODS, thresholds, sets, quantile

PREFIX = "round2_variability"
ALPHA = .10
WORKBOOK_HASH = "cb637a97a24166d13492a22102c913e45a3e868fab52a56f9fb97202552dfd87"
HYDRO = ["Hydrodynamic_size_water_nm", "Hydrodynamic_size_culture_nm", "Hydrodynamic_size_serum_nm"]
COMMON = ["pooled", "one_per_study", "study_max"]
ALLOW_LEGACY_UPGRADE = False


def read_csv(path):
    return pd.read_csv(path, float_precision="round_trip")


def digest(path):
    return sha256(Path(path).read_bytes()).hexdigest()


def require(condition, message):
    if not condition:
        raise ValueError(message)


def json_hash(value):
    return sha256(json.dumps(tidy(value), sort_keys=True, separators=(",", ":"), allow_nan=False).encode()).hexdigest()


def parameter_record(value):
    """Stable configuration serialization, including preprocessing components."""
    if isinstance(value, float) and not np.isfinite(value):
        return {"nonfinite_parameter": "NaN" if np.isnan(value) else "+Infinity" if value > 0 else "-Infinity"}
    if value is None or isinstance(value, (str, bool, int, float)):
        return tidy(value)
    if isinstance(value, np.generic):
        return parameter_record(value.item())
    if isinstance(value, (tuple, list)):
        return [parameter_record(item) for item in value]
    if isinstance(value, dict):
        return {str(k): parameter_record(v) for k, v in value.items()}
    if hasattr(value, "get_params"):
        return {"class": type(value).__module__ + "." + type(value).__qualname__,
                "parameters": parameter_record(value.get_params(deep=False))}
    if callable(value) and hasattr(value, "__name__"):
        return {"callable": getattr(value, "__module__", "numpy") + "." + getattr(value, "__qualname__", value.__name__)}
    raise TypeError(f"Unserializable estimator parameter type: {type(value).__name__}")


def role_record(frames):
    result = {}
    for role, frame in frames.items():
        require(frame.row_id.is_unique, f"Duplicate {role} row IDs")
        columns = ["row_id", "study", "publication_id", "y", "size_nm"]
        result[role] = {"n": len(frame), "sources": int(frame.study.nunique()),
                        "ordered_row_ids_sha256": json_hash(frame.row_id.tolist()),
                        "ordered_metadata_sha256": json_hash(frame[columns].to_dict("records")),
                        "source_ids": sorted(frame.study.unique().tolist())}
    check_partitions(frames, True)
    return result


def cache_binding(frames, seed, purpose, extra_inputs=()):
    code = {"driver": Path(__file__), "reanalyse": Path(inspect.getfile(estimator)),
            "splitter": Path(inspect.getfile(split_fit_cal)),
            "calibration": Path(inspect.getfile(thresholds))}
    inputs = {"canonical": ARCHIVE / "data/processed/canonical.csv"}
    inputs.update(dict(extra_inputs))
    record = {"schema": 2, "purpose": purpose, "alpha": ALPHA, "model_seed": int(seed),
              "code_sha256": {k: digest(p) for k, p in code.items()},
              "inputs_sha256": {k: digest(p) for k, p in inputs.items()},
              "software": {"python": platform.python_version(), **{p: version(p) for p in
                            ["numpy", "pandas", "scipy", "scikit-learn", "joblib", "threadpoolctl"]}},
              "estimator": parameter_record(estimator("random_forest", seed, no_assay=False)),
              "roles": role_record(frames)}
    return {"record": record, "sha256": json_hash(record)}


def validate_prediction_frame(observed, expected, role):
    require(observed.row_id.is_unique, f"Duplicate cached {role} row IDs")
    require(observed.row_id.tolist() == expected.row_id.tolist(), f"Cached {role} ordered IDs changed")
    for field in ["study", "publication_id", "y", "size_nm"]:
        require(np.array_equal(observed[field].to_numpy(), expected[field].to_numpy()),
                f"Cached {role} {field} metadata changed")
    require(np.isfinite(observed.p).all() and observed.p.between(0, 1).all(), f"Invalid {role} probabilities")


def validate_cached_sets(test, cal, frames, seed, methods=METHODS):
    validate_prediction_frame(test, frames["test"], "test")
    validate_prediction_frame(cal, frames["calibration"], "calibration")
    checks = []
    for method in methods:
        q = thresholds(cal, method, ALPHA, seed)
        predicted = sets(test.p, q)
        require(np.array_equal(test[f"set_{method}"].to_numpy(), predicted),
                f"Cached {method} sets do not reconstruct from current calibration rule")
        checks.append({"method": method, "q0": q[0], "q1": q[1], "disagreements": 0})
    return checks


def bind_cache_metadata(meta_path, meta, binding):
    """Upgrade only an explicitly verified legacy run; never silently accept stale caches."""
    if "binding" in meta:
        require(meta["binding"] == binding, f"Cache binding changed: {meta_path.name}; refit is required")
        return
    require(ALLOW_LEGACY_UPGRADE, f"Legacy cache lacks binding: {meta_path.name}; use verified upgrade or refit")
    evidence_path = WORK / f"{PREFIX}_legacy_evidence.json"
    evidence = json.loads(evidence_path.read_text(encoding="utf-8"))
    require(meta == evidence["checkpoints"].get(meta_path.name), "Legacy checkpoint differs from recorded run")
    for name, expected in evidence["inputs_sha256"].items():
        require(digest(WORK / name) == expected, f"Legacy run input changed: {name}")
    require(evidence["software"] == {"python": platform.python_version(), "numpy": np.__version__,
            "pandas": pd.__version__, "sklearn": sklearn.__version__}, "Legacy runtime changed")
    meta["binding"] = binding
    meta["binding_origin"] = "posthoc_validated_legacy_run_not_fit_time_record"
    meta["legacy_evidence_sha256"] = digest(evidence_path)
    meta_path.write_text(json.dumps(tidy(meta), indent=2, allow_nan=False), encoding="utf-8")


def tidy(obj):
    if isinstance(obj, dict):
        return {str(k): tidy(v) for k, v in obj.items()}
    if isinstance(obj, (tuple, list)):
        return [tidy(v) for v in obj]
    if isinstance(obj, np.generic):
        return tidy(obj.item())
    if isinstance(obj, float) and not np.isfinite(obj):
        return None
    return obj


def write_json(name, obj):
    (WORK / f"{PREFIX}_{name}.json").write_text(json.dumps(tidy(obj), indent=2, allow_nan=False), encoding="utf-8")


def write_csv(name, rows):
    frame = rows if isinstance(rows, pd.DataFrame) else pd.DataFrame(rows)
    frame.to_csv(WORK / f"{PREFIX}_{name}.csv", index=False)
    return frame


def set_summary(frame, codes):
    """Keep every denominator explicit; an empty set is abstention, not an FN singleton."""
    y = frame.y.to_numpy(int)
    codes = np.asarray(codes, int)
    assert len(y) and set(np.unique(y)) <= {0, 1}
    assert codes.shape == y.shape and set(np.unique(codes)) <= {0, 1, 2, 3}
    hit = (codes & (1 << y)) != 0
    single = np.isin(codes, [1, 2])
    source = pd.DataFrame({"study": frame.study.to_numpy(), "hit": hit, "y": y})
    group = source.groupby("study", sort=True)
    ns, n = int(single.sum()), len(y)
    n1 = int(y.sum())
    fn = int(((codes == 1) & (y == 1)).sum())
    fp = int(((codes == 2) & (y == 0)).sum())
    result = {
        "n": n, "sources": group.ngroups, "positive": n1, "negative": n - n1,
        "covered_n": int(hit.sum()), "row_coverage": float(hit.mean()),
        "source_balanced_coverage": float(group.hit.mean().mean()),
        "whole_sources_covered": int(group.hit.all().sum()),
        "whole_source_coverage": float(group.hit.all().mean()),
        "singleton_n": ns, "singleton_rate": ns / n,
        "abstention_n": n - ns, "abstention_rate": 1 - ns / n,
        "empty_n": int((codes == 0).sum()), "two_label_n": int((codes == 3).sum()),
        "singleton_errors": fn + fp, "singleton_error_rate": (fn + fp) / ns if ns else None,
        "false_negative_singleton_n": fn, "false_positive_singleton_n": fp,
        "false_negative_rate_among_positive": fn / n1 if n1 else None,
        "false_positive_rate_among_negative": fp / (n - n1) if n > n1 else None,
        "noncytotoxic_singleton_n": int((codes == 1).sum()),
        "cytotoxic_singleton_n": int((codes == 2).sum()),
    }
    for label in (0, 1):
        part = source[source.y == label]
        by_source = part.groupby("study").hit
        result[f"class{label}_n"] = len(part)
        result[f"class{label}_covered_n"] = int(part.hit.sum())
        result[f"class{label}_coverage"] = float(part.hit.mean()) if len(part) else None
        result[f"class{label}_sources"] = by_source.ngroups
        result[f"class{label}_whole_sources_covered"] = int(by_source.all().sum())
        result[f"class{label}_whole_source_coverage"] = float(by_source.all().mean()) if len(part) else None
    assert result["singleton_n"] + result["two_label_n"] + result["empty_n"] == n
    assert result["singleton_errors"] <= ns
    return result


def from_saved_aggregate(s):
    """Map the original repeat script's public aggregate schema without fabricating unavailable cells."""
    n, ns, n1 = int(s["n"]), int(s["singleton_n"]), int(s["positive"])
    empty = int(round(s["empty_rate"] * n))
    fn = int(s["false_negative_n"])
    errors = int(s["singleton_errors"])
    whole = int(s["whole_sources_covered"])
    sources = int(s["studies"])
    n0, fp = n - n1, errors - fn
    c0, c1 = int(s["covered_negative"]), int(s["covered_positive"])
    require(n > 0 and sources > 0 and 0 <= n1 <= n and 0 <= ns <= n, "Invalid aggregate denominators")
    require(0 <= fn <= n1 and 0 <= fp <= n0 and 0 <= errors <= ns, "Invalid singleton error counts")
    require(0 <= whole <= sources and 0 <= empty <= n - ns, "Invalid source/empty counts")
    require(0 <= c0 <= n0 and 0 <= c1 <= n1, "Invalid covered class counts")
    require(c0 + c1 == n - errors - empty, "Covered, singleton-error and empty counts disagree")
    require(n1 - c1 >= fn and n0 - c0 >= fp, "Class coverage is inconsistent with singleton errors")
    expected = {"whole_coverage": whole / sources, "singleton_rate": ns / n,
                "empty_rate": empty / n, "row_coverage": (c0 + c1) / n,
                "coverage_negative": c0 / n0, "coverage_positive": c1 / n1,
                "false_negative_fraction": fn / n1,
                "mean_set_size": (ns + 2 * (n - ns - empty)) / n}
    for key, value in expected.items():
        require(np.isfinite(s[key]) and abs(value - s[key]) < 1e-12, f"Aggregate {key} identity failed")
    require(whole / sources <= s["study_coverage"] <= 1, "Invalid equal-source coverage")
    require((s["singleton_error"] is None and ns == 0) or
            (ns > 0 and abs(s["singleton_error"] - errors / ns) < 1e-12), "Singleton-error denominator failed")
    return {
        "n": n, "sources": sources, "positive": n1, "negative": n - n1,
        "covered_n": int(s["covered_positive"]) + int(s["covered_negative"]),
        "row_coverage": s["row_coverage"], "source_balanced_coverage": s["study_coverage"],
        "whole_sources_covered": whole, "whole_source_coverage": whole / sources,
        "singleton_n": ns, "singleton_rate": ns / n, "abstention_n": n - ns,
        "abstention_rate": 1 - ns / n, "empty_n": empty, "two_label_n": n - ns - empty,
        "singleton_errors": errors, "singleton_error_rate": errors / ns if ns else None,
        "false_negative_singleton_n": fn, "false_positive_singleton_n": errors - fn,
        "false_negative_rate_among_positive": fn / n1 if n1 else None,
        "false_positive_rate_among_negative": (errors - fn) / (n - n1) if n > n1 else None,
        "class0_n": n - n1, "class1_n": n1,
        "class0_covered_n": s["covered_negative"], "class1_covered_n": s["covered_positive"],
        "class0_coverage": s["coverage_negative"], "class1_coverage": s["coverage_positive"],
    }


def range_summary(frame, by, fields):
    rows = []
    for key, group in frame.groupby(by, dropna=False, sort=True):
        key = key if isinstance(key, tuple) else (key,)
        base = dict(zip(by, key))
        for metric in fields:
            values = pd.to_numeric(group[metric], errors="coerce").dropna()
            rows.append({**base, "metric": metric, "n_records": len(group), "n_defined": len(values),
                         "minimum": values.min() if len(values) else None,
                         "q25": values.quantile(.25) if len(values) else None,
                         "median": values.median() if len(values) else None,
                         "q75": values.quantile(.75) if len(values) else None,
                         "maximum": values.max() if len(values) else None})
    return pd.DataFrame(rows)


def missingness(canon):
    workbook = WORK / "nn2c11968_si_003.xlsx"
    assert digest(workbook) == WORKBOOK_HASH
    rows, levels, records = [], [], []
    for cohort, sheet, target in [("development", "Main_Dataset", "Cell_viability"),
                                  ("external", "Independent_Dataset", "Cell_viability.1")]:
        raw = pd.read_excel(workbook, sheet_name=sheet)
        raw.columns = raw.columns.str.strip()
        raw_n = len(raw)
        raw = raw.drop_duplicates(keep="first").copy()
        raw["row_id"] = [f"{cohort}:{i + 2}" for i in raw.index]
        baseline = canon[canon.cohort == cohort].set_index("row_id").loc[raw.row_id]
        assert np.array_equal(raw.Publication_id.to_numpy(int), baseline.publication_id.to_numpy(int))
        assert np.array_equal(raw[target].map({"Non_cytotoxic": 0, "Cytotoxic": 1}), baseline.y)
        for domain, mask in [("full_range", np.ones(len(raw), bool)), ("strict_lt100nm", baseline.size_nm.to_numpy() < 100)]:
            selected = raw.loc[mask]
            for field in HYDRO:
                original = selected[field]
                text = original.fillna("").astype(str).str.strip()
                blank = original.isna() | text.eq("")
                unknown = text.str.casefold().eq("not_determined")
                missing = blank | unknown
                rows.append({"domain": domain, "cohort": cohort, "field": field,
                             "n": len(selected), "blank_n": int(blank.sum()),
                             "not_determined_n": int(unknown.sum()), "missing_n": int(missing.sum()),
                             "missing_fraction": float(missing.mean()), "reported_n": int((~missing).sum()),
                             "raw_sheet_rows": raw_n, "exact_duplicates_removed": raw_n - len(raw)})
                for level, count in text.mask(blank, "<blank>").value_counts(dropna=False).items():
                    levels.append({"domain": domain, "cohort": cohort, "field": field, "level": level, "n": int(count)})
        records.append({"cohort": cohort, "raw_rows": raw_n, "retained_rows": len(raw),
                        "duplicates_removed": raw_n - len(raw)})
    frame = write_csv("hydrodynamic_missingness", rows)
    write_csv("hydrodynamic_levels", levels)
    return {"workbook_sha256": WORKBOOK_HASH, "cohorts": records,
            "definition": "Missing = blank/NaN or case-insensitive not_determined after trimming. Binned reported values remain categories, not reconstructed continuous measurements.",
            "rows": frame.to_dict("records")}


def partition_frames(canon, repeat, strict=False):
    dev = canon[canon.cohort == "development"].reset_index(drop=True)
    ext = canon[canon.cohort == "external"].reset_index(drop=True)
    fit, cal = split_fit_cal(dev, True, SEED + repeat)
    frames = {"fit": fit, "calibration": cal, "test": ext}
    if strict:
        frames = {role: d[d.size_nm < 100].copy().reset_index(drop=True) for role, d in frames.items()}
    return frames


def strict_predictions(canon):
    primary_test = read_csv(WORK / "revision_predictions.csv")
    primary_cal = read_csv(WORK / "revision_calibration_predictions.csv")
    primary_test = primary_test[(primary_test.variant == "nano_context") & (primary_test.regime == "external")].copy()
    primary_cal = primary_cal[(primary_cal.variant == "nano_context") & (primary_cal.regime == "external")].copy()
    assert len(primary_test) == 702 and primary_test.row_id.is_unique
    fingerprint = sha256((ARCHIVE / "data/processed/canonical.csv").read_bytes()
                         + (ARCHIVE / "scripts/analyze.py").read_bytes()
                         + (ARCHIVE / "scripts/reliability.py").read_bytes()
                         + f"strict_lt100_external_rf_v1:{sklearn.__version__}".encode()).hexdigest()
    all_test, all_cal, roles, fitting = [], [], [], []
    for repeat in range(10):
        frames = partition_frames(canon, repeat, strict=True)
        counts = check_partitions(frames, True)
        seed = SEED + 100 * repeat
        binding = cache_binding(frames, seed, "strict_external_partition", [
            ("primary_test", WORK / "revision_predictions.csv"),
            ("primary_calibration", WORK / "revision_calibration_predictions.csv")])
        base = WORK / f"{PREFIX}_strict_checkpoint_{repeat}"
        test_path = base.with_suffix(".test.csv")
        cal_path = base.with_suffix(".calibration.csv")
        meta_path = base.with_suffix(".json")
        if repeat == 0:
            test, cal = primary_test.copy(), primary_cal.copy()
            for role, observed in [("test", test), ("calibration", cal)]:
                assert observed.row_id.tolist() == frames[role].row_id.tolist()
            mode = "reused_primary_revision_predictions"
        elif test_path.exists() and cal_path.exists() and meta_path.exists():
            meta = json.loads(meta_path.read_text())
            assert meta["fingerprint"] == fingerprint and meta["seed"] == seed
            assert meta["test_sha256"] == digest(test_path) and meta["calibration_sha256"] == digest(cal_path)
            test, cal = read_csv(test_path), read_csv(cal_path)
            validate_cached_sets(test, cal, frames, seed)
            bind_cache_metadata(meta_path, meta, binding)
            mode = "reused_round2_checkpoint"
        else:
            model = estimator("random_forest", seed, no_assay=False)
            test, cal = frames["test"].copy(), frames["calibration"].copy()
            with threadpool_limits(limits=4):
                model.fit(frames["fit"], frames["fit"].y)
                cal["p"] = model.predict_proba(cal)[:, 1]
                test["p"] = model.predict_proba(test)[:, 1]
            for method in METHODS:
                test[f"set_{method}"] = sets(test.p, thresholds(cal, method, ALPHA, seed))
            keep = ["row_id", "study", "publication_id", "y", "p", "size_nm"]
            test = test[[*keep, *[f"set_{m}" for m in METHODS]]]
            cal = cal[keep]
            test.to_csv(test_path, index=False)
            cal.to_csv(cal_path, index=False)
            meta_path.write_text(json.dumps({"fingerprint": fingerprint, "seed": seed,
                                             "binding": binding, "binding_origin": "recorded_for_new_fit",
                                             "test_sha256": digest(test_path), "calibration_sha256": digest(cal_path)}, indent=2))
            mode = "new_necessary_strict_refit"
        checks = validate_cached_sets(test, cal, frames, seed)
        for role, d in frames.items():
            roles.append(d[["row_id", "study"]].assign(repeat=repeat, role=role, domain="strict_lt100nm"))
        test = test.assign(repeat=repeat)
        cal = cal.assign(repeat=repeat)
        all_test.append(test)
        all_cal.append(cal)
        fitting.append({"repeat": repeat, "seed": seed, "execution": mode, "partition_counts": counts,
                        "binding": binding, "calibration_reconstruction": checks})
        print(f"Strict external partition {repeat}: {mode}", flush=True)
    write_csv("strict_predictions", pd.concat(all_test, ignore_index=True))
    write_csv("strict_calibration_predictions", pd.concat(all_cal, ignore_index=True))
    write_csv("strict_roles", pd.concat(roles, ignore_index=True))
    write_json("strict_fit_manifest", {"fingerprint": fingerprint, "partitions": fitting,
                                       "design": "Original full-range source roles, then restriction of each role to primary size <100 nm. Existing estimator and original external seeds."})
    return pd.concat(all_test, ignore_index=True)


def external_partitions(canon, strict):
    archive = read_csv(ARCHIVE / "results/predictions.csv")
    archive = archive[(archive.model == "random_forest") & (archive.regime == "external")]
    original_members = read_csv(ARCHIVE / "results/split_membership.csv")
    repeat_data = json.loads((WORK / "repeat_results.json").read_text())
    additional = {int(d["repeat"]): d for d in repeat_data["external_additional"]}
    assert set(additional) == set(range(5, 10))
    inventory, expected_roles = [], []
    for repeat, saved in sorted(additional.items()):
        require(set(saved["calibration"]) == set(METHODS), f"Saved methods incomplete at repeat {repeat}")
        frames = partition_frames(canon, repeat)
        counts = check_partitions(frames, True)
        require(counts == saved["partition_counts"], f"Saved partition counts differ at repeat {repeat}")
        for method in METHODS:
            checked = from_saved_aggregate(saved["calibration"][method])
            require((checked["n"], checked["sources"], checked["positive"]) == (905, 26, 225),
                    f"Unexpected saved external denominator at repeat {repeat}/{method}")
        inventory.append({"repeat": repeat, "methods": sorted(saved["calibration"]),
                          "validated_aggregate_cells": len(METHODS), "partition_counts": counts,
                          "expected_roles": role_record(frames),
                          "split_seed": SEED + repeat, "model_seed": SEED + 100 * repeat,
                          "role_provenance": "reconstructed_from_original_splitter_and_seed; contemporaneous role IDs unavailable"})
        expected_roles.extend(frame[["row_id", "study", "publication_id", "y", "size_nm"]]
                              .assign(repeat=repeat, role=role) for role, frame in frames.items())
    write_csv("full_additional_expected_roles", pd.concat(expected_roles, ignore_index=True))
    write_json("full_additional_inventory", {"saved_result_sha256": digest(WORK / "repeat_results.json"),
                "producer_code_sha256": digest(WORK / "repeat_analysis.py"),
                "splitter_code_sha256": digest(inspect.getfile(split_fit_cal)),
                "canonical_sha256": digest(ARCHIVE / "data/processed/canonical.csv"),
                "partitions": inventory, "validated_aggregate_cells": 20,
                "limitation": "All four saved methods are present for each repeat 5--9. Algebraic counts/rates and expected source-role assignments are verified. Original per-row prediction and contemporaneous role manifests were not saved for these repeats; aggregate identities do not independently prove fitted-model provenance."})
    label_frames = full_label_conditional_reconstruction(canon, archive)
    rows = []
    for repeat in range(10):
        frames = partition_frames(canon, repeat)
        sizes = check_partitions(frames, True)
        if repeat < 5:
            membership = original_members[(original_members.regime == "external") & (original_members["repeat"] == repeat)]
            for role, frame in frames.items():
                assert frame.row_id.tolist() == membership[membership.role == role].row_id.tolist()
            test = archive[archive["repeat"] == repeat]
            assert len(test) == 905 and test.row_id.is_unique
            validate_prediction_frame(test, frames["test"], f"archived_external_repeat{repeat}")
        else:
            assert sizes == additional[repeat]["partition_counts"]
        for method in METHODS:
            metrics = (set_summary(label_frames[repeat], label_frames[repeat].set_label_conditional)
                       if repeat < 5 and method == "label_conditional" else
                       set_summary(test, test[f"set_{method}_0.10"]) if repeat < 5 else
                       from_saved_aggregate(additional[repeat]["calibration"][method]))
            rows.append({"domain": "full_range", "model": "random_forest", "repeat": repeat,
                         "method": method, "alpha": ALPHA, "fitting_n": sizes["fit"]["n"],
                         "fitting_sources": sizes["fit"]["sources"], "calibration_n": sizes["calibration"]["n"],
                         "calibration_sources": sizes["calibration"]["sources"],
                         "evidence": ("reconstructed_calibration_pinned_evaluation"
                                      if method == "label_conditional" and repeat in range(1, 5) else
                                      "archived_row_predictions" if repeat < 5 else "revision_repeat_aggregate"), **metrics})
    for repeat, test in strict.groupby("repeat"):
        sizes = check_partitions(partition_frames(canon, int(repeat), True), True)
        for method in METHODS:
            rows.append({"domain": "strict_lt100nm", "model": "random_forest", "repeat": int(repeat),
                         "method": method, "alpha": ALPHA, "fitting_n": sizes["fit"]["n"],
                         "fitting_sources": sizes["fit"]["sources"], "calibration_n": sizes["calibration"]["n"],
                         "calibration_sources": sizes["calibration"]["sources"],
                         "evidence": "strict_row_predictions", **set_summary(test, test[f"set_{method}"])})
    frame = write_csv("external_partitions", rows)
    for _, group in frame.groupby(["domain", "method"]):
        assert len(group) == 10 and set(group["repeat"]) == set(range(10))
    summary = range_summary(frame, ["domain", "model", "method"],
                            ["whole_sources_covered", "whole_source_coverage", "singleton_n", "singleton_rate",
                             "abstention_rate", "false_negative_singleton_n", "false_negative_rate_among_positive",
                             "class0_coverage", "class1_coverage", "source_balanced_coverage"])
    write_csv("external_ranges", summary)
    return summary.to_dict("records")


def full_label_conditional_reconstruction(canon, archived):
    """Recover only missing calibration probabilities; preserve pinned external probabilities."""
    pinned_primary = read_csv(ARCHIVE / "results/v2/predictions.csv")
    primary = pinned_primary[pinned_primary.regime == "external"].copy()
    primary["set_label_conditional"] = primary["set_label_conditional_0.10"]
    outputs = {0: primary}
    pinned_calibration = read_csv(ARCHIVE / "results/v2/calibration_predictions.csv")
    calibration_outputs = {0: pinned_calibration[pinned_calibration.regime == "external"].copy()}
    reconstruction = []
    fingerprint = sha256((ARCHIVE / "data/processed/canonical.csv").read_bytes()
                         + (ARCHIVE / "scripts/analyze.py").read_bytes()
                         + f"full_label_calibration_v1:{sklearn.__version__}".encode()).hexdigest()
    for repeat in range(1, 5):
        frames = partition_frames(canon, repeat)
        check_partitions(frames, True)
        seed = SEED + 100 * repeat
        binding = cache_binding(frames, seed, "full_label_conditional_reconstruction", [
            ("pinned_evaluation", ARCHIVE / "results/predictions.csv"),
            ("pinned_primary_evaluation", ARCHIVE / "results/v2/predictions.csv"),
            ("pinned_primary_calibration", ARCHIVE / "results/v2/calibration_predictions.csv")])
        base = WORK / f"{PREFIX}_full_label_checkpoint_{repeat}"
        cal_path, test_path, meta_path = base.with_suffix(".calibration.csv"), base.with_suffix(".test.csv"), base.with_suffix(".json")
        pinned = archived[archived["repeat"] == repeat].copy()
        if cal_path.exists() and test_path.exists() and meta_path.exists():
            meta = json.loads(meta_path.read_text())
            assert meta["fingerprint"] == fingerprint and meta["model_seed"] == seed
            assert meta["calibration_sha256"] == digest(cal_path) and meta["test_sha256"] == digest(test_path)
            cal, test = read_csv(cal_path), read_csv(test_path)
            difference = meta["maximum_external_probability_difference"]
            status = "reused_verified_calibration_reconstruction"
        else:
            model = estimator("random_forest", seed, no_assay=False)
            cal = frames["calibration"].copy()
            test = frames["test"].copy()
            with threadpool_limits(limits=4):
                model.fit(frames["fit"], frames["fit"].y)
                cal["p"] = model.predict_proba(cal)[:, 1]
                reconstructed = model.predict_proba(test)[:, 1]
            matched = pinned.set_index("row_id").loc[test.row_id]
            difference = float(np.max(np.abs(reconstructed - matched.p.to_numpy())))
            assert difference < 1e-12, (repeat, difference)
            test["p"] = matched.p.to_numpy()  # authoritative pinned evaluation probabilities
            test["set_label_conditional"] = sets(test.p, thresholds(cal, "label_conditional", ALPHA, seed))
            keep = ["row_id", "study", "publication_id", "y", "p", "size_nm"]
            cal = cal[keep]
            test = test[[*keep, "set_label_conditional"]]
            cal.to_csv(cal_path, index=False)
            test.to_csv(test_path, index=False)
            meta_path.write_text(json.dumps({"fingerprint": fingerprint, "model_seed": seed,
                                             "binding": binding, "binding_origin": "recorded_for_new_fit",
                                             "maximum_external_probability_difference": difference,
                                             "calibration_sha256": digest(cal_path), "test_sha256": digest(test_path)}, indent=2))
            status = "necessary_missing_calibration_reconstruction"
        checks = validate_cached_sets(test, cal, frames, seed, ["label_conditional"])
        require(pinned.row_id.is_unique and set(pinned.row_id) == set(test.row_id), "Pinned evaluation roster changed")
        matched = pinned.set_index("row_id").loc[test.row_id].reset_index()
        validate_prediction_frame(matched, frames["test"], "current_pinned_test")
        current_difference = float(np.max(np.abs(test.p.to_numpy() - matched.p.to_numpy())))
        require(current_difference == 0, "Cached pinned evaluation probabilities changed")
        meta = json.loads(meta_path.read_text())
        bind_cache_metadata(meta_path, meta, binding)
        q = thresholds(cal, "label_conditional", ALPHA, seed)
        lower = sets(test.p, (q[0] - 1e-12, q[1] - 1e-12))
        upper = sets(test.p, (q[0] + 1e-12, q[1] + 1e-12))
        outputs[repeat] = test
        calibration_outputs[repeat] = cal
        reconstruction.append({"repeat": repeat, "model_seed": seed, "status": status,
                               "binding": binding, "calibration_reconstruction": checks,
                               "historical_refitted_vs_pinned_maximum_external_probability_difference": difference,
                               "current_cached_vs_pinned_maximum_external_probability_difference": current_difference,
                               "cutoff_sensitivity_absolute_perturbation": 1e-12,
                               "cutoff_minus_perturbation_changed_rows": int(np.sum(lower != test.set_label_conditional)),
                               "cutoff_plus_perturbation_changed_rows": int(np.sum(upper != test.set_label_conditional)),
                               "minimum_class0_score_cutoff_margin": float(np.min(np.abs(test.p.to_numpy() - q[0]))),
                               "minimum_class1_score_cutoff_margin": float(np.min(np.abs(1 - test.p.to_numpy() - q[1]))),
                               "scope": "Original calibration probabilities for repeats1--4 unavailable; reconstruction is not claimed bit-identical to an unavailable original threshold."})
        print(f"Full-range label-conditional partition {repeat}: {status}", flush=True)
    write_json("full_label_reconstruction", {"fingerprint": fingerprint, "partitions": reconstruction,
                                             "evaluation": "Pinned external probabilities retained; no archived point predictions replaced."})
    columns = ["row_id", "study", "publication_id", "y", "p", "size_nm"]
    write_csv("full_label_predictions", pd.concat([d[[*columns, "set_label_conditional"]].assign(repeat=r)
                                                    for r, d in outputs.items()], ignore_index=True))
    write_csv("full_label_calibration_predictions", pd.concat([d[columns].assign(repeat=r)
                                                                for r, d in calibration_outputs.items()], ignore_index=True))
    return outputs


def calibration_budgets():
    test = read_csv(WORK / "revision_predictions.csv")
    cal = read_csv(WORK / "revision_calibration_predictions.csv")
    rows = []
    for variant, domain in [("baseline", "full_range"), ("nano_context", "strict_lt100nm")]:
        if variant == "baseline":
            pinned_test = read_csv(ARCHIVE / "results/v2/predictions.csv")
            pinned_cal = read_csv(ARCHIVE / "results/v2/calibration_predictions.csv")
            d = pinned_test[pinned_test.regime == "external"].copy()
            c = pinned_cal[pinned_cal.regime == "external"].copy()
            prediction_source = "pinned_v2_primary_probabilities"
        else:
            d = test[(test.variant == variant) & (test.regime == "external")]
            c = cal[(cal.variant == variant) & (cal.regime == "external")].copy()
            prediction_source = "regenerated_strict_primary_probabilities"
        c["score"] = np.where(c.y == 1, 1 - c.p, c.p)
        source_max = c.groupby("study", sort=True).score.max()
        source_ids = source_max.index.to_numpy()
        source_values = source_max.to_numpy()
        n_available = len(source_max)
        budgets = sorted({b for b in [5, 9, 15, 20, n_available] if b <= n_available})
        for repeat in range(100):
            order = np.random.default_rng(SEED + 20000 + repeat).permutation(n_available)
            for budget in budgets:
                selected = order[:budget]
                cutoff = quantile(source_values[selected], ALPHA)
                rows.append({"domain": domain, "repeat": repeat, "calibration_sources": budget,
                             "available_calibration_sources": n_available, "method": "study_max", "alpha": ALPHA,
                             "prediction_source": prediction_source,
                             "finite_sample_rank": int(np.ceil((budget + 1) * (1 - ALPHA))),
                             "threshold": cutoff if np.isfinite(cutoff) else None,
                             "unbounded_threshold": bool(np.isinf(cutoff)),
                             "selected_sources": json.dumps(source_ids[selected].tolist()),
                             **set_summary(d, sets(d.p, (cutoff, cutoff)))})
    frame = write_csv("calibration_budgets", rows)
    summary = range_summary(frame, ["domain", "calibration_sources"],
                            ["whole_sources_covered", "whole_source_coverage", "singleton_n", "singleton_rate",
                             "abstention_rate", "false_negative_singleton_n", "class0_coverage", "class1_coverage"])
    write_csv("calibration_budget_ranges", summary)
    return summary.to_dict("records")


def learning_orders():
    old = read_csv(ARCHIVE / "results/v2/learning_curve.csv")
    expanded = read_csv(WORK / "expanded_learning_curve.csv")
    assert set(old["repeat"]) == set(range(5)) and set(expanded["repeat"]) == set(range(10))
    assert old.groupby(["repeat", "fitting_sources", "method"]).size().eq(1).all()
    assert expanded.groupby(["repeat", "fitting_sources"]).size().eq(1).all()
    pooled = old[old.method == "pooled"]
    match = expanded[expanded["repeat"] < 5].merge(pooled, on=["repeat", "fitting_sources"], validate="one_to_one", suffixes=("_new", "_old"))
    assert len(match) == 25 and (match.fitting_rows_new == match.fitting_rows_old).all()
    assert np.max(np.abs(match.auroc - match.auc)) < 1e-12
    assert len(expanded) == 50
    assert expanded[expanded.fitting_sources == 86].auroc.nunique() == 1
    result = {"archived_learning_orders": 5, "expanded_learning_orders": 10,
              "fitting_source_counts": sorted(expanded.fitting_sources.unique().tolist()),
              "expanded_order_budget_records": len(expanded), "matched_archived_order_budget_records": len(match),
              "maximum_auroc_difference_for_original_five": float(np.max(np.abs(match.auroc - match.auc))),
              "new_reduced_source_fits_in_round1": 20,
              "full_86_source_model": "One existing full-source fit reused across all orders; permutation does not alter the full-source subset.",
              "wording": "The original analysis used five source permutations; the revision expanded the reduced-source analysis to ten permutations, retaining the same 86-source pool and fixed calibration/evaluation sets."}
    write_json("learning_orders", result)
    return result


def strict_learning(canon):
    """Ten nested orders of the same 83 strict-domain fitting sources.

    Calibration/evaluation and RF seed stay fixed. Forty reduced-source fits
    are necessary; the complete 83-source model is the saved primary fit.
    """
    frames = partition_frames(canon, 0, True)
    sizes = check_partitions(frames, True)
    assert [sizes[r]["sources"] for r in ["fit", "calibration", "test"]] == [83, 28, 26]
    assert sizes["test"]["n"] == 702
    fit, fixed_cal, fixed_test = [frames[k] for k in ["fit", "calibration", "test"]]
    original_test = read_csv(WORK / "revision_predictions.csv")
    original_cal = read_csv(WORK / "revision_calibration_predictions.csv")
    original_test = original_test[(original_test.variant == "nano_context") & (original_test.regime == "external")].copy()
    original_cal = original_cal[(original_cal.variant == "nano_context") & (original_cal.regime == "external")].copy()
    assert original_test.row_id.tolist() == fixed_test.row_id.tolist()
    assert original_cal.row_id.tolist() == fixed_cal.row_id.tolist()
    sources = np.array(sorted(fit.study.unique()))
    fingerprint = sha256((ARCHIVE / "data/processed/canonical.csv").read_bytes()
                         + (ARCHIVE / "scripts/analyze.py").read_bytes()
                         + (ARCHIVE / "scripts/reliability.py").read_bytes()
                         + f"strict_learning_v1:{sklearn.__version__}".encode()).hexdigest()
    plan = [{"repeat": repeat, "order_seed": SEED + 1000 + repeat,
             "source_order": np.random.default_rng(SEED + 1000 + repeat).permutation(sources).tolist()}
            for repeat in range(10)]
    write_json("strict_learning_plan", {"fingerprint": fingerprint, "orders": plan,
                                        "source_budgets": [10, 20, 40, 60, 83], "model_seed": SEED,
                                        "status": "retrospective_revision_analysis", "partition_counts": sizes})
    write_csv("strict_learning_fixed_roles", pd.concat([
        d[["row_id", "study", "y", "size_nm"]].assign(role=role)
        for role, d in [("calibration", fixed_cal), ("test", fixed_test)]], ignore_index=True))
    rows, selected = [], []
    combined_test, combined_cal = [], []
    executions = []
    for item in plan:
        repeat = item["repeat"]
        for budget in [10, 20, 40, 60, 83]:
            included = item["source_order"][:budget]
            subset = fit[fit.study.isin(included)]
            assert subset.study.nunique() == budget
            selected_frames = {"fit": subset, "calibration": fixed_cal, "test": fixed_test}
            binding = cache_binding(selected_frames, SEED, "strict_learning", [
                ("primary_test", WORK / "revision_predictions.csv"),
                ("primary_calibration", WORK / "revision_calibration_predictions.csv")])
            selected.extend({"repeat": repeat, "fitting_sources": budget, "rank": i + 1, "study": name}
                            for i, name in enumerate(included))
            base = WORK / f"{PREFIX}_strict_learning_checkpoint_{repeat}_{budget}"
            test_path, cal_path, meta_path = base.with_suffix(".test.csv"), base.with_suffix(".calibration.csv"), base.with_suffix(".json")
            if budget == 83:
                test, cal = original_test.copy(), original_cal.copy()
                mode = "reused_primary_83_source_fit"
            elif test_path.exists() and cal_path.exists() and meta_path.exists():
                meta = json.loads(meta_path.read_text())
                assert meta["fingerprint"] == fingerprint and meta["model_seed"] == SEED
                assert meta["selected_sources"] == included
                assert meta["test_sha256"] == digest(test_path) and meta["calibration_sha256"] == digest(cal_path)
                test, cal = read_csv(test_path), read_csv(cal_path)
                validate_cached_sets(test, cal, selected_frames, SEED)
                bind_cache_metadata(meta_path, meta, binding)
                mode = "reused_round2_learning_checkpoint"
            else:
                model = estimator("random_forest", SEED, no_assay=False)
                test, cal = fixed_test.copy(), fixed_cal.copy()
                with threadpool_limits(limits=4):
                    model.fit(subset, subset.y)
                    cal["p"] = model.predict_proba(cal)[:, 1]
                    test["p"] = model.predict_proba(test)[:, 1]
                for method in METHODS:
                    test[f"set_{method}"] = sets(test.p, thresholds(cal, method, ALPHA, SEED))
                keep = ["row_id", "study", "publication_id", "y", "p", "size_nm"]
                test = test[[*keep, *[f"set_{m}" for m in METHODS]]]
                cal = cal[keep]
                test.to_csv(test_path, index=False)
                cal.to_csv(cal_path, index=False)
                meta_path.write_text(json.dumps({"fingerprint": fingerprint, "model_seed": SEED,
                                                 "binding": binding, "binding_origin": "recorded_for_new_fit",
                                                 "selected_sources": included, "test_sha256": digest(test_path),
                                                 "calibration_sha256": digest(cal_path)}, indent=2))
                mode = "new_necessary_strict_learning_fit"
            checks = validate_cached_sets(test, cal, selected_frames, SEED)
            if budget != 83 or repeat == 0:
                columns = ["row_id", "study", "publication_id", "y", "p", "size_nm"]
                combined_test.append(test[[*columns, *[f"set_{m}" for m in METHODS]]].assign(repeat=repeat, fitting_sources=budget))
                combined_cal.append(cal[columns].assign(repeat=repeat, fitting_sources=budget))
            base_result = {"domain": "strict_lt100nm", "repeat": repeat, "fitting_sources": budget,
                           "fitting_n": len(subset), "observed_assays": int(subset.assay.nunique()),
                           "observed_cells": int(subset.cell.nunique()), "observed_media": int(subset.medium.nunique()),
                           "calibration_n": len(cal), "calibration_sources": int(cal.study.nunique()),
                           "auroc": roc_auc_score(test.y, test.p), "average_precision": average_precision_score(test.y, test.p),
                           "brier": float(np.mean((test.p - test.y) ** 2)),
                           "source_balanced_brier": float(test.assign(sq=(test.p - test.y) ** 2).groupby("study").sq.mean().mean())}
            for method in METHODS:
                qs = thresholds(cal, method, ALPHA, SEED)
                rows.append({**base_result, "method": method, "alpha": ALPHA,
                             "q0": qs[0], "q1": qs[1], **set_summary(test, test[f"set_{method}"])})
            executions.append({"repeat": repeat, "fitting_sources": budget, "execution": mode,
                               "binding": binding, "calibration_reconstruction": checks})
        print(f"Strict learning order {repeat + 1}/10 complete", flush=True)
    frame = write_csv("strict_learning_curve", rows)
    assert len(frame) == 200
    write_csv("strict_learning_selected_sources", selected)
    write_csv("strict_learning_predictions", pd.concat(combined_test, ignore_index=True))
    write_csv("strict_learning_calibration_predictions", pd.concat(combined_cal, ignore_index=True))
    summary = range_summary(frame, ["domain", "fitting_sources", "method"],
                            ["auroc", "brier", "whole_sources_covered", "whole_source_coverage", "singleton_n",
                             "singleton_rate", "abstention_rate", "false_negative_singleton_n", "singleton_errors",
                             "class0_coverage", "class1_coverage", "source_balanced_coverage"])
    write_csv("strict_learning_ranges", summary)
    write_json("strict_learning_manifest", {"fingerprint": fingerprint, "executions": executions,
                                            "necessary_reduced_source_fits": 40,
                                            "full_83_source_fit": "Saved primary fit reused across ten orders.",
                                            "fixed_model_seed": SEED, "fixed_calibration_sources": 28,
                                            "fixed_test_n": 702, "fixed_test_sources": 26})
    return summary.to_dict("records")


def self_test():
    f = pd.DataFrame({"study": ["a", "a", "b", "b"], "y": [0, 1, 0, 1]})
    m = set_summary(f, [1, 1, 3, 0])
    assert m["whole_sources_covered"] == 0 and m["singleton_n"] == 2
    assert m["false_negative_singleton_n"] == 1 and m["empty_n"] == 1
    assert m["class0_whole_sources_covered"] == 2 and m["class1_whole_sources_covered"] == 0
    assert m["abstention_rate"] == .5 and m["false_negative_rate_among_positive"] == .5
    assert np.isinf(quantile(np.arange(5), .1)) and quantile(np.arange(9), .1) == 8
    all_abstain = set_summary(f, [3, 3, 3, 3])
    assert all_abstain["singleton_error_rate"] is None and all_abstain["whole_source_coverage"] == 1
    saved = {"n": 4, "singleton_n": 2, "positive": 2, "empty_rate": .25,
             "false_negative_n": 1, "singleton_errors": 1, "whole_sources_covered": 0,
             "studies": 2, "whole_coverage": 0, "singleton_rate": .5,
             "covered_positive": 0, "covered_negative": 2, "row_coverage": .5,
             "study_coverage": .5, "coverage_negative": 1, "coverage_positive": 0,
             "false_negative_fraction": .5, "mean_set_size": 1, "singleton_error": .5}
    require(from_saved_aggregate(saved)["covered_n"] == 2, "Aggregate synthetic reconstruction failed")
    for key, bad in [("singleton_rate", .75), ("empty_rate", 0), ("covered_positive", 1),
                     ("mean_set_size", 2), ("singleton_error", 0), ("false_negative_fraction", 0)]:
        try:
            from_saved_aggregate({**saved, key: bad})
        except ValueError:
            pass
        else:
            raise ValueError(f"Aggregate corruption not rejected: {key}")


def run(mode):
    self_test()
    canon = read_csv(ARCHIVE / "data/processed/canonical.csv")
    availability = missingness(canon)
    if mode == "missingness":
        write_json("missingness_summary", availability)
        return
    if mode == "learning":
        strict_learning(canon)
        return
    strict = strict_predictions(canon)
    if mode == "strict":
        return
    partitions = external_partitions(canon, strict)
    budgets = calibration_budgets()
    learning = learning_orders()
    strict_learning_summary = strict_learning(canon)
    inputs = [ARCHIVE / "data/processed/canonical.csv", ARCHIVE / "results/predictions.csv",
              ARCHIVE / "results/split_membership.csv", ARCHIVE / "results/v2/learning_curve.csv",
              ARCHIVE / "results/v2/predictions.csv", ARCHIVE / "results/v2/calibration_predictions.csv",
              WORK / "repeat_results.json", WORK / "expanded_learning_curve.csv",
              WORK / "revision_predictions.csv", WORK / "revision_calibration_predictions.csv",
              WORK / "nn2c11968_si_003.xlsx", WORK / "reanalyse.py", WORK / "repeat_analysis.py",
              ARCHIVE / "scripts/analyze.py", ARCHIVE / "scripts/reliability.py"]
    summary = {"status": "complete", "alpha": ALPHA, "seed": SEED,
               "software": {"python": platform.python_version(), "numpy": np.__version__, "pandas": pd.__version__, "sklearn": sklearn.__version__},
               "inputs_sha256": {Path(relpath(p, WORK)).as_posix(): digest(p) for p in inputs},
               "script_sha256": digest(__file__), "missingness": availability,
               "external_partition_ranges": partitions, "calibration_budget_ranges": budgets,
               "learning_orders": learning,
               "strict_learning_ranges": strict_learning_summary,
               "limitations": ["Retrospective partition and calibration sensitivity; overlapping partitions are not independent validation cohorts.",
                               "Full-range three-rule series uses archived repeats 0--4; all four methods are present and algebraically checked in saved aggregates for repeats 5--9. Missing label-conditional calibration predictions for repeats1--4 are reconstructed with original seeds and verified against pinned external probabilities; pinned evaluation probabilities are retained.",
                               "Expected repeat5--9 source-role IDs are reconstructed from the original splitter/seed and agree with saved counts; contemporaneous role and row-prediction exports were not saved, so this does not independently establish fit provenance.",
                               "Full-range repeat 5--9 aggregate inputs do not contain class-specific whole-source or singleton predicted-class composition; corresponding CSV cells are unavailable, not zero.",
                               "Strict cohorts restrict original source-role assignments; source counts can decrease after restriction.",
                               "Calibration-budget draws vary source subsets on one fixed primary fitted model and external cohort, not training-model fits.",
                               "Missingness describes released binned hydrodynamic fields; reported bins do not supply measured effective dose or continuous in-medium physicochemical characterization."]}
    write_json("summary", summary)
    print("Round-2 variability outputs complete", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=["missingness", "strict", "learning", "complete"], default="complete")
    parser.add_argument("--upgrade-legacy-cache", action="store_true",
                        help="One-time explicit migration of caches backed by the preserved completed-run evidence manifest.")
    args = parser.parse_args()
    ALLOW_LEGACY_UPGRADE = args.upgrade_legacy_cache
    run(args.mode)
