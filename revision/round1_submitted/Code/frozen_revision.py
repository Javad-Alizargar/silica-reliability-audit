"""Revision-stage calibration and distance comparisons on pinned v2.0.1 outputs."""
from pathlib import Path
from io import BytesIO
from subprocess import check_output
from math import ceil
import json
import sys
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

REV="ad5068d5391d03af0ee7616bff775555be210584"
ALPHA=.10
SEED=20261118
DRAWS=100
BOOST=2000
NUM=["size_nm","dose_ug_ml","time_h"]
CAT=["serum","surface","shape","synthesis","species","cell","disease","medium","assay"]
MEASURES=["coverage0","coverage1","whole_coverage","single_rate","single_error","false_negative_n"]

def read(repo,path):
    return pd.read_csv(BytesIO(check_output(["git","-C",str(repo),"show",f"{REV}:{path}"])))

def q(scores, alpha=ALPHA):
    arr=np.asarray(scores,dtype=float)
    rank=ceil((len(arr)+1)*(1-alpha))
    return float(np.sort(arr)[rank-1]) if 0 < rank <= len(arr) else np.inf

def scores(frame):
    return frame.assign(score=np.where(frame.y.eq(1), 1-frame.p, frame.p))

def codes(p,q0,q1):
    return (p<=q0).astype(int)+2*((1-p)<=q1).astype(int)

def measures(frame,sets):
    y=frame.y.to_numpy(int); enc=np.asarray(sets,int)
    hit=(enc & (1<<y))!=0
    single=np.isin(enc,[1,2]); wrong=single&~hit
    groups=pd.DataFrame({"study":frame.study.to_numpy(),"hit":hit}).groupby("study").hit
    pos=y==1; neg=~pos
    return {"n":len(y),"positive":int(pos.sum()),"sources":int(groups.ngroups),
            "coverage0":float(hit[neg].mean()),"coverage1":float(hit[pos].mean()),
            "whole_coverage":float(groups.all().mean()),"whole_n":int(groups.all().sum()),
            "single_rate":float(single.mean()),"single_n":int(single.sum()),"single_error_n":int(wrong.sum()),
            "single_error":float(wrong.sum()/single.sum()) if single.any() else np.nan,
            "false_negative_n":int((pos & (enc==1)).sum()),"two_label_n":int((enc==3).sum()),"empty_n":int((enc==0).sum())}

def record_ranges(rows,by):
    f=pd.DataFrame(rows)
    result=[]
    for key,d in f.groupby(by,sort=True):
        values={"group":key,"draws":len(d)}
        for m in MEASURES:
            desc=d[m].agg(["min","median","max","count"]).to_dict()
            values.update({f"{m}_{stat}":v for stat,v in desc.items()})
        result.append(values)
    return result

def distance(fit,test):
    f=np.log1p(fit[NUM].to_numpy(float)); t=np.log1p(test[NUM].to_numpy(float))
    width=np.maximum(np.ptp(f,axis=0),1e-12)
    bounds=np.percentile(f,[5,95],axis=0)
    robust_width=np.maximum(bounds[1]-bounds[0],1e-12)
    fc=[];tc=[]
    for k in CAT:
        index={value:i for i,value in enumerate(sorted(fit[k].astype(str).unique()))}
        fc.append(fit[k].astype(str).map(index).to_numpy(int))
        tc.append(test[k].astype(str).map(index).fillna(-1).to_numpy(int))
    simple=[]; robust=[]
    for start in range(0,len(t),128):
        stop=min(start+128,len(t))
        cat=np.zeros((stop-start,len(f)),float)
        for a,b in zip(fc,tc):
            cat+=(b[start:stop,None]!=a[None,:])
        one=cat.copy(); two=cat.copy()
        for k in range(3):
            a=np.abs(t[start:stop,k,None]-f[None,:,k])
            one+=np.minimum(a/width[k],1)
            two+=np.minimum(a/robust_width[k],1)
        simple.extend(one.min(axis=1)/12)
        robust.extend(two.min(axis=1)/12)
    return np.asarray(simple),np.asarray(robust)

def subgroup_brier(d):
    d=d.assign(sq=(d.p-d.y)**2)
    groups=sorted(d.study.unique())
    draws=np.random.default_rng(SEED+819).integers(0,len(groups),(BOOST,len(groups)))
    result=[]
    for variable,a,b in [("assay","CCK-8/WST-8","MTT"),("serum","10%_FBS","serum_free"),
                         ("serum","0.5%_FBS","serum_free")]:
        region=[]
        for label in (a,b):
            g=d[d[variable].eq(label)]
            a0=g.groupby("study").sq.agg(["size","sum"]).reindex(groups,fill_value=0)
            tots=a0.to_numpy()[draws].sum(axis=1)
            means=np.divide(tots[:,1],tots[:,0],out=np.full(BOOST,np.nan),where=tots[:,0]>0)
            region.append((len(g),g.study.nunique(),float(g.sq.mean()),means))
        x,y=region; boot=x[3]-y[3]
        lo,hi=np.nanpercentile(boot,[2.5,97.5])
        result.append(dict(variable=variable,level_a=a,level_b=b,n_a=x[0],n_b=y[0],
                           sources_a=x[1],sources_b=y[1],brier_a=x[2],brier_b=y[2],
                           a_minus_b=x[2]-y[2],lo=float(lo),hi=float(hi),valid_bootstrap=int(np.isfinite(boot).sum())))
    return result

def tidy(value):
    if isinstance(value,dict):
        return {k:tidy(v) for k,v in value.items()}
    if isinstance(value,list):
        return [tidy(v) for v in value]
    if isinstance(value,(np.integer,np.floating)):
        return tidy(value.item())
    if isinstance(value,float) and not np.isfinite(value):
        return None
    return value

def main(repo,out):
    canonical=read(repo,"data/processed/canonical.csv").set_index("row_id",drop=False)
    member=read(repo,"results/split_membership.csv")
    cal=read(repo,"results/v2/calibration_predictions.csv")
    test=read(repo,"results/v2/predictions.csv")
    published=read(repo,"results/v2/calibration_performance.csv")
    summary={"archive_commit":REV,"repeats":DRAWS,"base_seed":SEED,"bootstraps":BOOST}
    check=[]
    for (reg,method,alpha),rows in published.groupby(["regime","method","alpha"]):
        assert len(rows)==1
        d=test[test.regime.eq(reg)]
        m=measures(d,d[f"set_{method}_{alpha:.2f}"])
        s=rows.iloc[0]
        for a,b in [("n","n"),("positive","positive"),("sources","studies"),("coverage0","coverage_negative"),("coverage1","coverage_positive"),
                    ("whole_coverage","whole_coverage"),("single_n","singleton_n"),
                    ("single_error_n","singleton_errors"),("false_negative_n","false_negative_n")]:
            assert abs(m[a]-s[b])<1e-12,(reg,method,alpha,a,m[a],s[b])
        check.append((reg,method,alpha))
    summary["archive_calibration_cells_verified"]=len(check)
    class_max=[]; robust=[]; seed_cols=[]; budget_cols=[]
    for reg in ("study","external"):
        d=test[test.regime.eq(reg)].reset_index(drop=True)
        c=cal[cal.regime.eq(reg)]
        model_sets=np.zeros(len(d),int)
        raw=np.zeros(len(d)); other=np.zeros(len(d)); fold_rows=[]
        full_single=[np.zeros(len(d),int) for _ in range(DRAWS)]
        for fold in sorted(d.fold.unique()):
            mask=d.fold.eq(fold).to_numpy()
            dt=d.loc[mask]; ct=scores(c[c.fold.eq(fold)])
            ctg=ct.groupby(["study","y"]).score.max().unstack()
            study_count=[int(ctg[label].notna().sum()) for label in (0,1)]
            pp=dt.p.to_numpy()
            active=[q(ctg[label].dropna()) for label in (0,1)]
            model_sets[mask]=codes(pp,*active)
            fold_rows.append(dict(fold=int(fold),source_class0=study_count[0],source_class1=study_count[1],q0=active[0],q1=active[1]))
            matching=member[member.regime.eq(reg)&member.fold.eq(fold)&member.repeat.eq(0)&member.role.eq("fit")]
            fit=canonical.loc[matching.row_id]
            a,b=distance(fit,dt)
            raw[mask]=a; other[mask]=b
            groups=[g.score.to_numpy() for _,g in ct.groupby("study",sort=True)]
            for rep in range(DRAWS):
                rng=np.random.default_rng(SEED+10000+100*rep+int(fold))
                cutoff=q([rng.choice(g) for g in groups])
                full_single[rep][mask]=codes(pp,cutoff,cutoff)
            if reg=="external":
                scores_max=ct.groupby("study",sort=True).score.max().to_numpy()
                for rep in range(DRAWS):
                    perm=np.random.default_rng(SEED+20000+rep).permutation(scores_max)
                    for count in (5,9,15,20,29):
                        cutoff=q(perm[:count])
                        m=measures(dt,codes(pp,cutoff,cutoff))
                        budget_cols.append(dict(n_sources=count,repeat=rep,cutoff=cutoff,**m))
        class_max.append(dict(regime=reg,folds=fold_rows,**measures(d,model_sets)))
        assert np.max(np.abs(raw-d.distance))<2e-12,reg
        err=(d.p.ge(.5)!=d.y).to_numpy()
        robust.append(dict(regime=reg,full_range_ap=average_precision_score(err,raw),q05_q95_ap=average_precision_score(err,other),
                           full_range_auc=roc_auc_score(err,raw),q05_q95_auc=roc_auc_score(err,other),
                           archived_distance_max_abs_difference=float(np.max(np.abs(raw-d.distance)))))
        for rep,v in enumerate(full_single):
            seed_cols.append(dict(regime=reg,repeat=rep,**measures(d,v)))
    summary.update({"class_study_max":class_max,"distance_sensitivity":robust,
                    "one_per_source_seed_summary":record_ranges(seed_cols,"regime"),
                    "external_calibration_budget_summary":record_ranges(budget_cols,"n_sources"),
                    "external_subgroup_brier":subgroup_brier(test[test.regime.eq("external")])})
    (out/"frozen_revision_results.json").write_text(json.dumps(tidy(summary),indent=2,allow_nan=False),encoding="utf-8")
    for name,rows in (("class_source_calibration.csv",[{k:v for k,v in x.items() if k!="folds"} for x in class_max]),
                      ("class_source_thresholds.csv",[dict(regime=r["regime"],**x) for r in class_max for x in r["folds"]]),
                      ("calibration_source_budgets.csv",budget_cols),("one_per_source_seeds.csv",seed_cols),
                      ("distance_sensitivity.csv",robust),("subgroup_brier_intervals.csv",summary["external_subgroup_brier"])):
        pd.DataFrame(rows).replace([np.inf,-np.inf],np.nan).to_csv(out/name,index=False)
    print("verified",len(check),"archived calibration cells")
    print(json.dumps(tidy({"class_study_max":class_max,"distance_sensitivity":robust}),indent=2))

if __name__=="__main__":
    main(Path(sys.argv[1]),Path(sys.argv[2]))
