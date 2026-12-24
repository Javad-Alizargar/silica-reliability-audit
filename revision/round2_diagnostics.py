"""Fit-only descriptor diagnostics for the two retrospective analysis domains."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score, average_precision_score
from reanalyse import ARCHIVE, WORK, SEED, files, select_partitions
from analyze_v2 import domain

def read(path): return pd.read_csv(path,float_precision='round_trip')

def run():
    if not __debug__:raise RuntimeError('Run without -O: integrity assertions are required')
    canon, lookup, membership, _ = files()
    pred=read(WORK/'revision_predictions.csv')
    baseline=read(ARCHIVE/'results/v2/predictions.csv')
    rows=[]
    for variant in ('baseline','nano_context'):
        for (reg,fold),m in membership[(membership['repeat']==0)&membership.regime.isin(['study','external'])].groupby(['regime','fold']):
            frames=select_partitions(m,lookup,variant)
            fit,cal,test=[frames[k].copy() for k in ('fit','calibration','test')]
            dc,dt=domain(fit,cal),domain(fit,test)
            cuts=np.quantile(dc.distance,[.5,.75,.9])
            for k in dt: test[k]=dt[k].to_numpy()
            test['distance_bin']=np.searchsorted(cuts,test.distance,side='left')
            p=baseline[(baseline.regime==reg)&(baseline.fold==fold)] if variant=='baseline' else pred[(pred.variant==variant)&(pred.regime==reg)&(pred.fold==fold)]
            assert p.row_id.is_unique and test.row_id.is_unique
            assert set(p.row_id)==set(test.row_id),(variant,reg,fold,'prediction roster')
            p=p.set_index('row_id').loc[test.row_id]
            for field in ['y','study','publication_id','size_nm']:
                assert (p[field].to_numpy()==test[field].to_numpy()).all(),(variant,reg,fold,field)
            assert np.isfinite(p.p).all() and p.p.between(0,1).all()
            test['p']=p.p.to_numpy()
            for rule in ('pooled','label_conditional','study_max','one_per_study'):
                field=f'set_{rule}_0.10' if variant=='baseline' else f'set_{rule}'
                assert p[field].isin([0,1,2,3]).all()
                test[f'set_{rule}']=p[field].to_numpy(int)
            if variant=='baseline':
                assert np.allclose(test.distance,p.distance,atol=2e-15,rtol=0)
                assert (test.unknown_categories.to_numpy()==p.unknown_categories.to_numpy()).all()
            test['variant']=variant;test['regime']=reg;test['fold']=fold
            test['loss']=(test.p-test.y)**2
            test['wrong']=((test.p>=.5)!=test.y).astype(int)
            rows.append(test)
    allrows=pd.concat(rows,ignore_index=True)
    allrows.to_csv(WORK/'round2_diagnostic_predictions.csv',index=False)
    detectors=[]; bins=[]; strata=[]; unknown=[];sources=[]
    for (variant,reg),d in allrows.groupby(['variant','regime']):
        base={'variant':variant,'regime':reg,'n':len(d),'sources':d.study.nunique()}
        two_classes=d.wrong.nunique()==2
        errors=int(d.wrong.sum())
        detectors.append({**base,'error_n':errors,'error_prevalence':d.wrong.mean(),
            'distance_auc':roc_auc_score(d.wrong,d.distance) if two_classes else np.nan,'uncertainty_auc':roc_auc_score(d.wrong,1-np.maximum(d.p,1-d.p)) if two_classes else np.nan,
            'distance_ap':average_precision_score(d.wrong,d.distance) if errors else np.nan,'uncertainty_ap':average_precision_score(d.wrong,1-np.maximum(d.p,1-d.p)) if errors else np.nan})
        for b,g in d.groupby('distance_bin'):
            bins.append({**base,'bin':b,'bin_n':len(g),'bin_sources':g.study.nunique(),'brier':g.loss.mean()})
        for v in ('assay','serum'):
            for level,g in d.groupby(v):
                strata.append({**base,'variable':v,'level':level,'stratum_n':len(g),'stratum_sources':g.study.nunique(),'brier':g.loss.mean(),'display':len(g)>=30 and g.study.nunique()>=5})
        groups=[]
        for source,g in d.groupby('study',sort=True):
            u=g.unknown_categories>0
            groups.append([int(u.sum()),int((~u).sum()),g.loc[u,'loss'].sum(),g.loc[~u,'loss'].sum()])
            for rule in ('pooled','label_conditional','study_max'):
                hit=(g[f'set_{rule}'].to_numpy(int)&(1<<g.y.to_numpy(int)))>0
                sources.append({**base,'study':source,'source_n':len(g),'source_brier':g.loss.mean(),'method':rule,'source_coverage':hit.mean()})
        a=np.asarray(groups);tot=a.sum(axis=0)
        draws=np.random.default_rng(SEED).integers(0,len(a),(2000,len(a)))
        b=a[draws].sum(axis=1)
        with np.errstate(divide='ignore',invalid='ignore'): diff=b[:,2]/b[:,0]-b[:,3]/b[:,1]
        unknown_mean=tot[2]/tot[0] if tot[0] else np.nan;known_mean=tot[3]/tot[1] if tot[1] else np.nan
        valid=diff[np.isfinite(diff)]
        unknown.append({**base,'unknown_n':int(tot[0]),'known_n':int(tot[1]),'unknown_sources':d[d.unknown_categories>0].study.nunique(),'known_sources':d[d.unknown_categories==0].study.nunique(),
          'unknown_brier':unknown_mean,'known_brier':known_mean,'difference':unknown_mean-known_mean,'lo':np.quantile(valid,.025) if len(valid) else np.nan,'hi':np.quantile(valid,.975) if len(valid) else np.nan,'valid_bootstraps':len(valid),'undefined_bootstraps':2000-len(valid)})
    for name,data in [('error_detection',detectors),('distance_bins',bins),('context_strata',strata),('novelty_contrasts',unknown),('source_diagnostics',sources)]:
        pd.DataFrame(data).to_csv(WORK/f'round2_{name}.csv',index=False)
    print('Verified baseline distances; generated co-primary diagnostics for',len(allrows),'evaluation rows')
if __name__=='__main__':run()
