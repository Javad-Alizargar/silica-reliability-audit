"""Size-descriptor sensitivity using the checksum-verified public workbook."""
from hashlib import sha256
import json
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from threadpoolctl import threadpool_limits
from reanalyse import (
    WORK, SEED, files, decode, select_partitions, estimator, set_metrics, check_partitions,
    estimated_scores, paired_scores, OUTPUT_SET_COLUMNS, TARGET_ALPHA,
)
from reliability import thresholds, sets

WORKBOOK = WORK / "nn2c11968_si_003.xlsx"
EXPECTED = "cb637a97a24166d13492a22102c913e45a3e868fab52a56f9fb97202552dfd87"
DESCRIPTORS = {
    "Surface_area_m2/g": "surface_area_m2_gram",
    "Hydrodynamic_size_water_nm": "hydrodynamic_water_bin",
    "Hydrodynamic_size_culture_nm": "hydrodynamic_culture_bin",
    "Hydrodynamic_size_serum_nm": "hydrodynamic_serum_bin",
}
NUMERIC = "surface_area_m2_gram"


def get_descriptors(canon):
    assert sha256(WORKBOOK.read_bytes()).hexdigest() == EXPECTED
    out=[]
    for cohort,sheet,target in [("development","Main_Dataset","Cell_viability"),
                                ("external","Independent_Dataset","Cell_viability.1")]:
        raw = pd.read_excel(WORKBOOK,sheet)
        raw.columns = raw.columns.str.strip()
        raw = raw.drop_duplicates(keep="first")
        desc = raw[list(DESCRIPTORS)].rename(columns=DESCRIPTORS)
        desc = desc.copy()
        desc["row_id"] = [f"{cohort}:{i+2}" for i in desc.index]
        desc["input_id"] = raw.Publication_id.astype(int)
        desc["input_label"] = raw[target].map({"Non_cytotoxic":0,"Cytotoxic":1})
        for name in DESCRIPTORS.values():
            if name==NUMERIC:
                desc[name]=pd.to_numeric(desc[name],errors="raise")
                assert (desc[name]>0).all()
            else:
                desc[name]=desc[name].fillna("not_determined").astype(str).str.strip()
        out.append(desc)
    lookup=pd.concat(out,ignore_index=True)
    assert set(lookup.row_id)==set(canon.row_id)
    data=canon.merge(lookup,on="row_id",validate="one_to_one",sort=False)
    assert (data.publication_id==data.input_id).all() and (data.y==data.input_label).all()
    return data.drop(columns=["input_id","input_label"])


def fit_extension(fit,cal,test,seed,include_hs):
    model=estimator("random_forest",seed,no_assay=False)
    pre=model.named_steps["columntransformer"]
    new=[]
    for label,transformer,columns in pre.transformers:
        appended=[NUMERIC] if label=="numeric" else list(DESCRIPTORS.values())[1:] if include_hs else []
        new.append((label,transformer,[*columns,*appended]))
    pre.transformers=new
    cal,test=cal.copy(),test.copy()
    with threadpool_limits(limits=4):
        model.fit(fit,fit.y)
        cal["p"]=model.predict_proba(cal)[:,1]
        test["p"]=model.predict_proba(test)[:,1]
    for method,field in OUTPUT_SET_COLUMNS.items():
        test[field]=sets(test.p,thresholds(cal,method,TARGET_ALPHA,seed))
    return test


def run():
    canon,_,membership,previous=files()
    enriched=get_descriptors(canon)
    lookup=enriched.set_index("row_id",drop=False)
    release_metrics={}
    for cohort,frame in enriched.groupby("cohort"):
        availability={}
        for descriptor in list(DESCRIPTORS.values())[1:]:
            levels=frame[descriptor].value_counts(dropna=False)
            availability[descriptor]={"level_counts":{str(k):int(v) for k,v in levels.items()},"nonreported":int(levels.get("not_determined",0))}
        release_metrics[cohort]={"rows":len(frame),"area_available":int(frame[NUMERIC].notna().sum()),
            "spearman_primary_size_surface_area":float(spearmanr(frame.size_nm,frame[NUMERIC]).statistic),
            "area_min":float(frame[NUMERIC].min()),"area_max":float(frame[NUMERIC].max()),"hydrodynamic":availability}
    results={"publisher_workbook_sha256":EXPECTED,"descriptors":release_metrics,
             "design":"Primary archived source-held-out and external roles and estimator seeds. The original features and assay are retained, with positive specific surface area appended as numerical and, in a second sensitivity, three binned hydrodynamic variables one-hot encoded using training levels. No external test scores select the features."}
    primary=membership[(membership["repeat"]==0)&membership.regime.isin(["study","external"])]
    for variant,include_hs in [("surface_area",False),("surface_area_plus_hydrodynamic_bins",True)]:
        by_regime={}
        for (regime,fold),member in primary.groupby(["regime","fold"]):
            frames=select_partitions(member,lookup,"baseline")
            check_partitions(frames,True)
            fit,cal,test=[frames[k] for k in ["fit","calibration","test"]]
            by_regime.setdefault(regime,[]).append(fit_extension(fit,cal,test,SEED+fold,include_hs))
        for regime,tests in by_regime.items():
            test=pd.concat(tests,ignore_index=True)
            original=previous[(previous.regime==regime)&(previous["repeat"]==0)&(previous.model=="random_forest")]
            results.setdefault("results",{}).setdefault(variant,{})[regime]={
                "point":estimated_scores(test),"calibration":set_metrics(test),
                "paired_vs_full_context_baseline":paired_scores(test,original)}
        print("Descriptor refit",variant,{r:round(v["point"]["auroc"],4) for r,v in results["results"][variant].items()},flush=True)
    (WORK/"descriptor_results.json").write_text(json.dumps(decode(results),indent=2),encoding="utf-8")

if __name__=="__main__":
    run()
