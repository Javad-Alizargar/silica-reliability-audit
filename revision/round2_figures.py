"""Publication plots from frozen co-primary results; no model selection or fitting."""
from pathlib import Path
import argparse,json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
from sklearn.metrics import precision_recall_curve

WORK=Path(__file__).resolve().parent
DEFAULT_OUT=WORK/'generated_figures'
COL={'baseline':'#176B87','nano_context':'#B04A28'}
LABEL={'baseline':'Full range','nano_context':'Strict <100 nm'}
RC={'pooled':'#176B87','label_conditional':'#A54C88','study_max':'#C36920','one_per_study':'#6C7C36'}
RL={'pooled':'Pooled','label_conditional':'Label conditional','study_max':'Study maximum','one_per_study':'One per source'}
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':8,'axes.labelsize':8,'axes.titlesize':9,'xtick.labelsize':7,'ytick.labelsize':7,'legend.fontsize':7,'axes.spines.top':False,'axes.spines.right':False,'pdf.fonttype':42,'svg.fonttype':'none','figure.dpi':130})
def read(p):return pd.read_csv(p,float_precision='round_trip')
def panel(ax,letter,title):
    ax.set_title(f'{letter}  {title}',loc='left',fontweight='bold',pad=8)
    ax.grid(axis='y',alpha=.15,zorder=0)
def save(fig,n,out):
    fig.savefig(out/f'Figure_{n}.png',dpi=400,bbox_inches='tight',facecolor='white')
    fig.savefig(out/f'Figure_{n}.pdf',bbox_inches='tight',facecolor='white')
    plt.close(fig)
def grid():return plt.subplots(3,2,figsize=(7.05,7.2),layout='constrained')

def workflow(out):
    fig,ax=plt.subplots(figsize=(7.05,3.45));ax.set(xlim=(0,10),ylim=(0,5));ax.axis('off')
    boxes=[(0.1,3.15,3.0,1.55,'Released in-vitro benchmark\nDevelopment: 4,116 rows\n115 sources\nExternal: 905 rows / 26 sources','#E9EFF2'),
      (3.6,3.15,2.75,1.55,'Two retrospective domains\nFull range\nStrict primary size <100 nm','#F3EBDD'),
      (6.85,3.15,3.0,1.55,'Source-disjoint evaluations\nHeld-out development sources\nExternal benchmark\nFit → calibrate → evaluate','#E9EFF2'),
      (0.1,.65,3.0,1.65,'Interpolation comparator\nFull-range random-row design\nSources may overlap\nFixed model specifications','#E9EFF2'),
      (3.6,.65,2.75,1.65,'Calibration units\nRows / rows within class\nOne row per source\nSource maximum\nSource-by-class maximum','#F3EBDD'),
      (6.85,.65,3.0,1.65,'Report together\nDiscrimination / probability error\nClass / whole-source coverage\nSingleton yield and errors\nAbstention','#E9EFF2')]
    for x,y,w,h,t,c in boxes:
        ax.add_patch(plt.Rectangle((x,y),w,h,facecolor=c,edgecolor='#63727B',lw=.8))
        ax.text(x+w/2,y+h/2,t,ha='center',va='center',fontsize=7.2,linespacing=1.4)
    for a,b in [((3.1,3.98),(3.6,3.98)),((6.35,3.98),(6.85,3.98)),((7.0,3.15),(5.9,2.38)),((6.35,1.45),(6.85,1.45))]:
        ax.annotate('',xy=b,xytext=a,arrowprops={'arrowstyle':'->','color':'#63727B'})
    ax.plot([1.6,1.6,8.35],[.65,.42,.42],color='#63727B',lw=1)
    ax.annotate('',xy=(8.35,.65),xytext=(8.35,.42),arrowprops={'arrowstyle':'->','color':'#63727B'})
    ax.text(4.9,.30,'interpolation comparison',ha='center',va='bottom',fontsize=6.5,backgroundcolor='white')
    fig.tight_layout();save(fig,1,out)

def composition(out,canon,diag):
    fig,axes=grid();a=axes.ravel()
    for vi,v in enumerate(COL):
        c=canon if v=='baseline' else canon[canon.size_nm<100]
        for cohort,ls in [('development','-'),('external','--')]:
            g=c[c.cohort==cohort];sizes=np.sort(g.groupby('study').size().to_numpy())[::-1]
            a[0].plot(np.arange(1,len(sizes)+1),sizes,ls,color=COL[v],label=LABEL[v]+' / '+cohort)
        for i,cohort in enumerate(['development','external']):
            g=c[c.cohort==cohort];x=i*3+vi
            a[1].boxplot(g.dose_ug_ml,positions=[x],widths=.6,showfliers=False,patch_artist=True,boxprops={'facecolor':COL[v],'alpha':.6},medianprops={'color':'black'})
            src=g.groupby('study').y.agg(['size','mean'])
            a[2].scatter(np.full(len(src),x)+np.linspace(-.25,.25,len(src)),src['mean'],s=8+np.sqrt(src['size'])*2,color=COL[v],alpha=.5,edgecolors='none')
            a[2].plot([x-.3,x+.3],[src['mean'].mean()]*2,color='black',lw=1.4)
        dev=c[c.cohort=='development'];ext=c[c.cohort=='external']
        cats=['cell','assay','medium','serum','surface','species','shape','synthesis','disease']
        shifts=[]
        for k in cats:
            p=dev[k].value_counts(normalize=True);q=ext[k].value_counts(normalize=True)
            z=pd.concat([p,q],axis=1).fillna(0);shifts.append(abs(z.iloc[:,0]-z.iloc[:,1]).sum()/2)
        a[3].plot(range(len(cats)),shifts,'o-',ms=3,color=COL[v],label=LABEL[v])
        for i,reg in enumerate(['study','external']):
            d=diag[(diag.variant==v)&(diag.regime==reg)]
            a[4].bar(i*3+vi,(d.unknown_categories>0).mean(),color=COL[v],width=.7)
    a[0].set_yscale('log');a[0].set(xlabel='Source rank within cohort',ylabel='Recorded rows');a[0].legend(fontsize=6)
    ticks=[0,1,3,4];labs=['Full\nDev','<100\nDev','Full\nExt','<100\nExt']
    a[1].set(yscale='log',ylabel='Administered dose (µg/mL)',xticks=ticks,xticklabels=labs)
    a[2].set(ylabel='Cytotoxic fraction',xticks=ticks,xticklabels=labs);a[2].yaxis.set_major_formatter(PercentFormatter(1))
    a[3].set(xticks=range(9),xticklabels=cats,ylabel='Total variation');a[3].tick_params(axis='x',rotation=45);a[3].legend(fontsize=6)
    a[4].set(xticks=ticks,xticklabels=['Full\nGrouped','<100\nGrouped','Full\nExternal','<100\nExternal'],ylabel='Rows with unseen category');a[4].yaxis.set_major_formatter(PercentFormatter(1))
    counts=np.array([[86,29,26],[83,28,26]])
    for i,label in enumerate(['Fit','Calibration','External']):a[5].bar(np.arange(2)+i*.23,counts[:,i],width=.23,label=label)
    a[5].set(xticks=np.arange(2)+.23,xticklabels=['Full range','Strict <100 nm'],ylabel='Source groups');a[5].legend(fontsize=6)
    for ax,letter,title in zip(a,'ABCDEF',['Unequal source sizes','Dose distributions','Source class balance','Cohort context shift','Novel categorical levels','Primary external roles']):panel(ax,letter,title)
    save(fig,2,out)

def performance(out,diag):
    fig,axes=grid();a=axes.ravel()
    intervals=read(WORK/'round2_rf_point_intervals.csv')
    for v in COL:
        for i,reg in enumerate(['study','external']):
            d=diag[(diag.variant==v)&(diag.regime==reg)]
            x=i*3+(v=='nano_context')
            from sklearn.metrics import roc_auc_score
            for j,metric in enumerate(['auroc','brier']):
                ci=intervals[(intervals.variant==v)&(intervals.regime==reg)&(intervals.metric==metric)].iloc[0]
                a[j].errorbar(x,ci.estimate,yerr=[[ci.estimate-ci.ci_lower],[ci.ci_upper-ci.estimate]],fmt='o',color=COL[v],capsize=4)
            precision,recall,_=precision_recall_curve(d.y,d.p)
            a[2].plot(recall,precision,'-' if reg=='external' else '--',color=COL[v],lw=1.15,label=LABEL[v]+' / '+('external' if i else 'grouped'))
            bins=pd.cut(d.p,np.linspace(0,1,9),include_lowest=True)
            rel=d.groupby(bins,observed=True).agg(p=('p','mean'),observed=('y','mean'))
            a[3].plot(rel.p,rel.observed,'o-' if i else 'o--',color=COL[v],ms=3)
            sens=(d.loc[d.y==1,'p']>=.5).mean();spec=(d.loc[d.y==0,'p']<.5).mean()
            a[4].plot([x,x],[sens,spec],color=COL[v],alpha=.5)
            a[4].scatter([x],[sens],marker='o',color=COL[v],s=25);a[4].scatter([x],[spec],marker='^',color=COL[v],s=25)
            vals=d.groupby('study').loss.mean().to_numpy()
            a[5].scatter(np.full(len(vals),x)+np.linspace(-.2,.2,len(vals)),vals,s=10,color=COL[v],alpha=.5)
            a[5].plot([x-.3,x+.3],[vals.mean()]*2,color='black',lw=1.4)
    labs=['Full\nGrouped','<100\nGrouped','Full\nExternal','<100\nExternal']
    for i in [0,1,4,5]:a[i].set(xticks=[0,1,3,4],xticklabels=labs)
    a[0].set(ylabel='AUROC',ylim=(.45,1));a[1].set(ylabel='Brier score',ylim=(0,.34))
    a[2].set(xlabel='Recall',ylabel='Precision',xlim=(0,1),ylim=(0,1));a[2].legend(fontsize=6)
    a[3].plot([0,1],[0,1],':',color='gray');a[3].set(xlabel='Mean predicted probability',ylabel='Observed cytotoxic fraction')
    a[4].set(ylabel='Sensitivity ○ / specificity △',ylim=(0,1.05));a[5].set(ylabel='Source-specific Brier score')
    for ax,letter,title in zip(a,'ABCDEF',['Discrimination','Probability error','Precision–recall','Probability calibration','Probability cutoff 0.5','Between-source heterogeneity']):panel(ax,letter,title)
    save(fig,3,out)

def diagnostics(out,diag):
    fig,axes=grid();a=axes.ravel()
    bins=read(WORK/'round2_distance_bins.csv');det=read(WORK/'round2_error_detection.csv');nov=read(WORK/'round2_novelty_contrasts.csv');s=read(WORK/'round2_context_strata.csv');src=read(WORK/'round2_source_diagnostics.csv')
    for v in COL:
        for i,reg in enumerate(['study','external']):
            d=diag[(diag.variant==v)&(diag.regime==reg)];x=i*3+(v=='nano_context');ls='--' if i==0 else '-'
            a[0].boxplot(d.distance,positions=[x],widths=.65,showfliers=False,patch_artist=True,boxprops={'facecolor':COL[v],'alpha':.6},medianprops={'color':'black'})
            g=bins[(bins.variant==v)&(bins.regime==reg)]
            a[1].plot(g['bin'],g.brier,'o'+ls,color=COL[v],ms=4,label=LABEL[v]+' / '+('external' if i else 'grouped'))
            g=det[(det.variant==v)&(det.regime==reg)].iloc[0]
            a[2].plot([x-.16,x+.16],[g.distance_auc,g.uncertainty_auc],color=COL[v]);a[2].scatter([x-.16],[g.distance_auc],color=COL[v],marker='s');a[2].scatter([x+.16],[g.uncertainty_auc],color=COL[v],marker='o')
            g=nov[(nov.variant==v)&(nov.regime==reg)].iloc[0]
            a[5].errorbar(x,g.difference,yerr=[[g.difference-g.lo],[g.hi-g.difference]],fmt='o',color=COL[v],capsize=3)
        g=src[(src.variant==v)&(src.regime=='study')&(src.method=='pooled')]
        a[4].scatter(g.source_n,g.source_coverage,color=COL[v],s=13,alpha=.55,label=LABEL[v])
    eligible=s[(s.regime=='external')&s.display.astype(bool)]
    levels=[('assay','MTT'),('assay','CCK-8/WST-8'),('serum','serum_free'),('serum','10%_FBS')]
    for vi,v in enumerate(COL):
        for j,(var,level) in enumerate(levels):
            g=eligible[(eligible.variant==v)&(eligible.variable==var)&(eligible.level==level)]
            if len(g):a[3].scatter(j+(vi-.5)*.16,g.brier.iloc[0],color=COL[v],s=25)
    a[3].set(xticks=range(len(levels)),xticklabels=['MTT','CCK-8','No serum','10% FBS'],ylabel='External stratum Brier');a[3].tick_params(axis='x',rotation=30)
    labs=['Full\nGrouped','<100\nGrouped','Full\nExternal','<100\nExternal']
    for j in [0,2,5]:a[j].set(xticks=[0,1,3,4],xticklabels=labs)
    a[0].set(ylabel='Nearest fitting distance');a[1].set(xticks=range(4),xlabel='Calibration-defined distance bin',ylabel='Brier score');a[1].legend(fontsize=5.8)
    a[2].axhline(.5,ls=':',color='gray');a[2].set(ylabel='Error-detection AUROC',ylim=(.4,.85));a[2].text(.02,.98,'□ distance    ○ uncertainty',transform=a[2].transAxes,va='top',fontsize=7)
    a[4].set(xscale='log',xlabel='Rows per development source',ylabel='Pooled within-source coverage');a[4].legend(fontsize=6)
    a[5].axhline(0,color='gray',ls=':');a[5].set(ylabel='Brier: unseen minus seen')
    for ax,letter,title in zip(a,'ABCDEF',['Descriptor novelty','Brier score by distance bin','Uncertainty versus distance','Protocol strata','Coverage and source size','Category-novelty contrast']):panel(ax,letter,title)
    save(fig,5,out)

def main():
    from release_inputs import verify_baseline
    verify_baseline(WORK.parent)
    ap=argparse.ArgumentParser();ap.add_argument('--out',type=Path,default=DEFAULT_OUT);args=ap.parse_args();out=args.out;out.mkdir(parents=True,exist_ok=True)
    canon=read(WORK.parent/'data/processed/canonical.csv');diag=read(WORK/'round2_diagnostic_predictions.csv')
    workflow(out);composition(out,canon,diag);performance(out,diag);diagnostics(out,diag)
    print('Generated Figures 1, 2, 3 and 5')
if __name__=='__main__':main()
