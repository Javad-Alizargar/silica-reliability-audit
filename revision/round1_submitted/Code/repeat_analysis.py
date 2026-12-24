"""Extend the fixed v2.0.1 RF partition and fitting-source sensitivity repeats."""
from pathlib import Path
import json

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.model_selection import GroupKFold

from reanalyse import (
    ARCHIVE, WORK, SEED, decode, estimator, files, fit_metrics, check_partitions,
    split_fit_cal, select_partitions, set_metrics, estimated_scores, OUTPUT_SET_COLUMNS, METHODS,
)
from reliability import thresholds, sets
from threadpoolctl import threadpool_limits


def collect(model_seed, fit, cal, test, assay_free=False):
    frames = {"fit": fit,"calibration": cal,"test": test}
    sizes = check_partitions(frames, True)
    c, t = fit_metrics(frames,"random_forest",model_seed,assay_free)
    return {"partition_counts": sizes, "point": estimated_scores(t), "calibration": set_metrics(t)}, t


def _range(entries, location, fields):
    result = {}
    for k in fields:
        a = [e[location][k] for e in entries if e[location][k] is not None]
        result[k] = {"minimum": min(a),"median": np.median(a),"maximum": max(a)} if a else None
    return result


def run():
    canon, lookup, membership, archived_predictions = files()
    dev = canon[canon.cohort == "development"].reset_index(drop=True)
    ext = canon[canon.cohort == "external"].reset_index(drop=True)
    point_fields = ["auroc", "average_precision", "brier", "source_balanced_brier"]
    result = {
        "archive_commit": "ad5068d5391d03af0ee7616bff775555be210584",
        "study_additional": [],
        "external_additional": [],
        "learning_additional": [],
    }
    for repeat in (3,4,5):
        all_rows, counts = [], []
        for fold, (a,b) in enumerate(GroupKFold(5,shuffle=True,random_state=SEED+repeat).split(dev,dev.y,dev.study)):
            fit,cal=split_fit_cal(dev.iloc[a],True,SEED+repeat*100+fold)
            data, test=collect(SEED+repeat*100+fold,fit,cal,dev.iloc[b])
            all_rows.append(test)
            counts.append(data["partition_counts"])
        merged=pd.concat(all_rows,ignore_index=True)
        result["study_additional"].append({"repeat":repeat,"fold_counts":counts,
            "point":estimated_scores(merged),"calibration":set_metrics(merged)})
        print("New grouped repeat",repeat,round(result["study_additional"][-1]["point"]["auroc"],5),flush=True)
    for repeat in (5,6,7,8,9):
        fit,cal=split_fit_cal(dev,True,SEED+repeat)
        data, test=collect(SEED+repeat*100,fit,cal,ext)
        result["external_additional"].append({"repeat":repeat,**data})
        print("New external repeat",repeat,round(data["point"]["auroc"],5),flush=True)
    archived_group=[]
    archived_external=[]
    base=archived_predictions[archived_predictions.model=="random_forest"]
    for regime,archive in (("study",archived_group),("external",archived_external)):
        for repeat,test in base[base.regime==regime].groupby("repeat"):
            archive.append({"repeat":repeat,"point":estimated_scores(test.reset_index(drop=True))})
    result["study_all_repeat_ranges"] = _range(archived_group+result["study_additional"],"point",point_fields)
    result["external_all_repeat_ranges"] = _range(archived_external+result["external_additional"],"point",point_fields)
    (WORK/"repeat_results.json").write_text(json.dumps(decode(result),indent=2),encoding="utf-8")

    original_external=membership[(membership.regime=="external")&(membership["repeat"]==0)]
    original=select_partitions(original_external,lookup,"baseline")
    fit,cal,test=[original[k] for k in ("fit","calibration","test")]
    sources=np.array(sorted(fit.study.unique()))
    original_learning=pd.read_csv(ARCHIVE/"results/v2/learning_curve.csv")
    old_learning = original_learning[original_learning.method == "pooled"]
    diversity=[]
    for repeat in range(10):
        order=np.random.default_rng(SEED+1000+repeat).permutation(sources)
        for n in (10,20,40,60,86):
            subset=fit[fit.study.isin(order[:n])]
            fit_diversity={"fitting_rows":len(subset), "observed_assays":int(subset.assay.nunique()),
                           "observed_cells":int(subset.cell.nunique()),"observed_media":int(subset.medium.nunique())}
            if repeat>=5 and n<86:
                data, _=collect(SEED,subset,cal,test)
                result["learning_additional"].append({"repeat":repeat,"fitting_sources":n,**fit_diversity,**data})
                auc=data["point"]["auroc"]
            elif repeat>=5:
                old=old_learning[(old_learning["repeat"]==0)&(old_learning.fitting_sources==86)]
                auc=float(old.auc.iloc[0])
            else:
                old=old_learning[(old_learning["repeat"]==repeat)&(old_learning.fitting_sources==n)]
                assert len(subset)==int(old.fitting_rows.iloc[0])
                auc=float(old.auc.iloc[0])
            diversity.append({"repeat":repeat,"fitting_sources":n,**fit_diversity,"auroc":auc})
        if repeat>=5: print("New source learning order",repeat+1,"of 10",flush=True)
    tab=pd.DataFrame(diversity)
    tab.to_csv(WORK/"expanded_learning_curve.csv",index=False)
    measures=["fitting_rows","observed_assays","observed_cells","observed_media","auroc"]
    reductions={}
    for n,g in tab.groupby("fitting_sources"):
        reduced={m:{"minimum":g[m].min(),"median":g[m].median(),"maximum":g[m].max()} for m in measures}
        if n<86:
            reduced["descriptive_spearman_with_auroc"]={
                m:float(spearmanr(g[m],g.auroc).statistic) if g[m].nunique()>1 else None 
                for m in measures if m!="auroc"
            }
        reductions[n]=reduced
    result["learning_all_ten_order_summary"]=reductions
    (WORK/"repeat_results.json").write_text(json.dumps(decode(result),indent=2),encoding="utf-8")
    print("Complete repeat and learning evidence",flush=True)


if __name__=="__main__":
    run()
