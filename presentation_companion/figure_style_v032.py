"""Presentation-only restoration of submitted figure style from release v2.1.0.

Reads frozen measurements/predictions. No fitting, resampling, endpoint changes,
or writes to published analysis/manuscript files. Figure 1 is never generated.
Run with --repo-root pointing to an extracted v2.1.0 repository.
"""
from pathlib import Path
from hashlib import sha256
import argparse
import json
import sys
import textwrap

PARSER = argparse.ArgumentParser(description=__doc__)
PARSER.add_argument('--repo-root', type=Path, required=True,
                    help='Extracted v2.1.0 root containing revision/, data/ and results/.')
PARSER.add_argument('--out', type=Path, default=Path(__file__).resolve().parent / 'generated_figures')
ARGS = PARSER.parse_args()
ROOT = ARGS.repo_root.resolve()
WORK = ROOT / 'revision'
if not (WORK / 'round2_figures.py').is_file() or not (ROOT / 'data/processed/canonical.csv').is_file():
    PARSER.error('--repo-root must contain the complete v2.1.0 repository, not only the revision overlay')
sys.path.insert(0, str(WORK))
import round2_figures as base
import round2_additional_figures as additional
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.patches import FancyBboxPatch
from sklearn.metrics import precision_recall_curve

plt = base.plt
C = ['#0072B2', '#D55E00', '#009E73', '#8C56A0']
COL = {'baseline': C[0], 'nano_context': C[1]}
RC = {'pooled': C[0], 'one_per_study': C[1], 'study_max': C[2], 'label_conditional': C[3]}
LABEL = base.LABEL
REGCOLOR = {'study': C[1], 'external': C[2]}
MARK = {'baseline': 'o', 'nano_context': '^'}
LS = {'baseline': '-', 'nano_context': '--'}
INPUTS = {}
PANEL_DATA = {}


def digest(p):
    return sha256(p.read_bytes()).hexdigest()


def read(p):
    p = Path(p)
    INPUTS[p.relative_to(ROOT).as_posix()] = digest(p)
    return pd.read_csv(p, float_precision='round_trip')


def source(key, frame):
    PANEL_DATA[key] = frame.copy()


def panel(ax, letter, title):
    ax.set_title(letter + '  ' + textwrap.fill(title, 34), loc='left', fontweight='bold', pad=8)
    ax.grid(False)


def grid():
    return plt.subplots(3, 2, figsize=(7.35, 8.25), layout='constrained')


def save(fig, n, out):
    for ax in fig.axes:
        ax.grid(False)
        leg = ax.get_legend()
        if leg is not None:
            leg.set_frame_on(False)
    for ext in ['png', 'pdf', 'svg']:
        fig.savefig(out / f'Figure_{n}.{ext}', dpi=600, facecolor='white')
    plt.close(fig)


def domain_legend(ax, loc='best'):
    ax.legend(handles=[Line2D([], [], color=COL[v], marker=MARK[v], ls=LS[v], label=LABEL[v])
                       for v in COL], frameon=False, loc=loc, fontsize=6.5)


def evaluation_legend(ax, loc='best'):
    ax.legend(handles=[Line2D([], [], color=REGCOLOR[r], marker=MARK[v], ls=LS[v],
                             label=('Full' if v == 'baseline' else '<100 nm') + ' / ' +
                             ('held-out studies' if r == 'study' else 'external'))
                       for r in REGCOLOR for v in COL], loc=loc, frameon=False, fontsize=6.2)


def composition(out, canon, diag, calibration):
    fig, axes = grid(); a = axes.ravel()
    cats = ['cell', 'assay', 'medium', 'serum', 'disease', 'species', 'synthesis', 'surface', 'shape']
    shift_rows, role_rows, unseen_rows, ecdfs = [], [], [], []
    for vi, v in enumerate(COL):
        c = canon if v == 'baseline' else canon[canon.size_nm < 100]
        for ci, cohort in enumerate(['development', 'external']):
            g = c[c.cohort == cohort]
            sizes = np.sort(g.groupby('study').size().to_numpy())[::-1]
            a[0].plot(np.arange(1, len(sizes) + 1), sizes, LS[v], color=C[ci], lw=1.2,
                      label=('Full' if vi == 0 else '<100 nm') + ' / ' + cohort)
            dose = np.sort(g.dose_ug_ml.to_numpy())
            if not np.all(dose > 0):
                raise ValueError('Log-dose ECDF requires all doses positive')
            cumulative = np.arange(1, len(dose) + 1) / len(dose)
            a[1].plot(dose, cumulative, LS[v], color=C[ci], lw=1.2)
            ecdfs.append(pd.DataFrame({'variant': v, 'cohort': cohort, 'dose_ug_ml': dose, 'ecdf': cumulative}))
            x = ci * 3 + vi
            src = g.groupby('study').y.agg(['size', 'mean'])
            a[2].scatter(np.full(len(src), x) + np.linspace(-.25, .25, len(src)), src['mean'],
                         s=8 + np.sqrt(src['size']) * 2, color=C[ci], marker=MARK[v], alpha=.5)
            a[2].plot([x - .3, x + .3], [src['mean'].mean()] * 2, color='black', lw=1.4)
        dev, ext = c[c.cohort == 'development'], c[c.cohort == 'external']
        shifts = []
        for k in cats:
            p, q = dev[k].value_counts(normalize=True), ext[k].value_counts(normalize=True)
            z = pd.concat([p, q], axis=1).fillna(0)
            tv = abs(z.iloc[:, 0] - z.iloc[:, 1]).sum() / 2
            shifts.append(tv); shift_rows.append({'variant': v, 'variable': k, 'total_variation': tv})
        a[3].barh(np.arange(len(cats)) + (vi - .5) * .34, shifts, height=.32,
                  color=COL[v], label=LABEL[v], hatch=None if vi == 0 else '//')
        for ri, reg in enumerate(['study', 'external']):
            d = diag[(diag.variant == v) & (diag.regime == reg)]
            n, unseen = len(d), int((d.unknown_categories > 0).sum())
            x = ri * 3 + vi
            a[4].bar(x, unseen / n, color=COL[v], width=.72, hatch=None if vi == 0 else '//')
            a[4].text(x, unseen / n + .02, f'{unseen:,}/{n:,}', ha='center', fontsize=6)
            unseen_rows.append({'variant': v, 'regime': reg, 'unseen': unseen, 'n': n, 'fraction': unseen / n})
        cal = calibration[(calibration.variant == v) & (calibration.regime == 'external') & (calibration.fold == 0)]
        if cal.row_id.duplicated().any() or not set(cal.row_id).issubset(set(dev.row_id)):
            raise ValueError('Calibration row roster is not unique/subset of development')
        fit = dev[~dev.row_id.isin(cal.row_id)]
        groups = [fit, cal, ext]
        expected = [86, 29, 26] if vi == 0 else [83, 28, 26]
        if [g.study.nunique() for g in groups] != expected:
            raise ValueError('Unexpected external source-role counts')
        if any(set(groups[i].study) & set(groups[j].study) for i in range(3) for j in range(i)):
            raise ValueError('Source overlap in primary external roles')
        role_rows.extend({'variant': v, 'role': role, 'n': len(g), 'sources': int(g.study.nunique())}
                         for role, g in zip(['Fit', 'Calibrate', 'Evaluate'], groups))
    a[0].set(yscale='log', xlabel='Source rank', ylabel='Observations per source'); a[0].legend(fontsize=6.1)
    a[1].set(xscale='log', xlabel='Reported concentration (µg/mL)', ylabel='Cumulative fraction', ylim=(-.02, 1.04))
    a[1].axvline(10000, c='.6', ls=':', lw=1)
    a[2].set(xticks=[0, 1, 3, 4], xticklabels=['Full\nDev', '<100\nDev', 'Full\nExt', '<100\nExt'],
             ylabel='Cytotoxic fraction per source', ylim=(-.04, 1.04))
    a[3].set(yticks=range(len(cats)), yticklabels=cats, xlabel='Total variation between cohorts', xlim=(0, 1))
    a[3].invert_yaxis(); a[3].legend(fontsize=6.2, loc='lower right')
    a[4].set(xticks=[0, 1, 3, 4], xticklabels=['Full\nStudies', '<100\nStudies', 'Full\nExternal', '<100\nExternal'],
             ylabel='Fraction with an unseen category', ylim=(0, .62))
    a[5].set(xlim=(0, 1), ylim=(0, 1)); a[5].axis('off')
    for ri, role in enumerate(['Fit', 'Calibrate', 'Evaluate']):
        y = .72 - ri * .28
        a[5].add_patch(FancyBboxPatch((.025, y), .95, .21, boxstyle='round,pad=.015',
                                    facecolor='#EAF1F4', edgecolor='#819CA8', lw=1))
        rows = [r for r in role_rows if r['role'] == role]
        txt = role + '\n' + '\n'.join(('Full: ' if r['variant'] == 'baseline' else '<100 nm: ') +
                                      f"{r['n']:,} rows / {r['sources']} sources" for r in rows)
        a[5].text(.5, y + .105, txt, ha='center', va='center', fontsize=6.6, linespacing=1.3)
        if ri < 2:
            a[5].annotate('', xy=(.5, y - .065), xytext=(.5, y - .016),
                          arrowprops={'arrowstyle': '->', 'color': '.45', 'lw': 1})
    a[5].text(.5, .015, 'Disjoint sources within each domain', ha='center', fontsize=6.4)
    for ax, letter, title in zip(a, 'ABCDEF', ['Unequal source contributions', 'Exposure distributions', 'Label heterogeneity',
                                             'Categorical context shift', 'Unseen experimental categories', 'Fixed external evaluation split']):
        panel(ax, letter, title)
    source('F2B_dose_ecdf', pd.concat(ecdfs)); source('F2D_context_shift', pd.DataFrame(shift_rows))
    source('F2E_unseen', pd.DataFrame(unseen_rows)); source('F2F_roles', pd.DataFrame(role_rows)); save(fig, 2, out)


def performance(out, diag):
    fig, axes = grid(); a = axes.ravel()
    intervals = read(WORK / 'round2_rf_point_intervals.csv')
    for vi, v in enumerate(COL):
        for ri, reg in enumerate(REGCOLOR):
            d = diag[(diag.variant == v) & (diag.regime == reg)]; x = ri * 3 + vi
            color = REGCOLOR[reg]
            for j, metric in enumerate(['auroc', 'brier']):
                ci = intervals[(intervals.variant == v) & (intervals.regime == reg) & (intervals.metric == metric)].iloc[0]
                a[j].errorbar(ci.estimate, x, xerr=[[ci.estimate - ci.ci_lower], [ci.ci_upper - ci.estimate]],
                              fmt=MARK[v], color=color, capsize=2, ms=4)
            precision, recall, _ = precision_recall_curve(d.y, d.p)
            a[2].plot(recall, precision, LS[v], color=color, lw=1.2)
            bins = pd.cut(d.p, np.linspace(0, 1, 9), include_lowest=True)
            rel = d.groupby(bins, observed=True).agg(p=('p', 'mean'), observed=('y', 'mean'))
            a[3].plot(rel.p, rel.observed, marker=MARK[v], ls=LS[v], color=color, ms=3)
            sens = (d.loc[d.y == 1, 'p'] >= .5).mean(); spec = (d.loc[d.y == 0, 'p'] < .5).mean()
            a[4].plot([0, 1], [sens, spec], marker=MARK[v], ls=LS[v], color=color, ms=4)
            vals = d.groupby('study').loss.mean().to_numpy()
            a[5].scatter(np.full(len(vals), x) + np.linspace(-.2, .2, len(vals)), vals,
                         s=10, color=color, marker=MARK[v], alpha=.5)
            a[5].plot([x - .25, x + .25], [vals.mean()] * 2, color='black', lw=1.4)
    labs = ['Full / studies', '<100 nm / studies', 'Full / external', '<100 nm / external']
    for j in [0, 1]:
        a[j].set(yticks=[0, 1, 3, 4], yticklabels=labs, ylim=(4.7, -.7))
    a[0].set(xlabel='Random-forest AUROC', xlim=(.45, 1)); a[1].set(xlabel='Random-forest Brier score', xlim=(0, .34))
    a[2].set(xlabel='Recall', ylabel='Precision', xlim=(0, 1), ylim=(0, 1)); evaluation_legend(a[2], 'lower center')
    a[3].plot([0, 1], [0, 1], '--', color='.6', lw=1)
    a[3].set(xlabel='Mean predicted probability', ylabel='Observed cytotoxic fraction', xlim=(0, 1), ylim=(0, 1.03))
    a[4].set(xticks=[0, 1], xticklabels=['Sensitivity', 'Specificity'], ylabel='Fraction at probability cutoff 0.5', ylim=(0, 1.05))
    a[5].set(xticks=[0, 1, 3, 4], xticklabels=['Full\nStudies', '<100\nStudies', 'Full\nExternal', '<100\nExternal'],
             ylabel='Source Brier score', ylim=(-.02, 1.03))
    for ax, letter, title in zip(a, 'ABCDEF', ['Discrimination', 'Probability error', 'Random-forest precision–recall',
                                             'Probability reliability', 'Asymmetric classification', 'Error varies between sources']):
        panel(ax, letter, title)
    source('F3AB_point_intervals', intervals); save(fig, 3, out)


def diagnostics(out, diag):
    fig, axes = grid(); a = axes.ravel()
    bins = read(WORK / 'round2_distance_bins.csv'); det = read(WORK / 'round2_error_detection.csv')
    nov = read(WORK / 'round2_novelty_contrasts.csv'); strata = read(WORK / 'round2_context_strata.csv')
    src = read(WORK / 'round2_source_diagnostics.csv'); ecdfs = []
    for vi, v in enumerate(COL):
        for ri, reg in enumerate(REGCOLOR):
            d = diag[(diag.variant == v) & (diag.regime == reg)]; x = ri * 3 + vi; color = REGCOLOR[reg]
            distances = np.sort(d.distance.to_numpy()); cumulative = np.arange(1, len(d) + 1) / len(d)
            a[0].plot(distances, cumulative, LS[v], color=color, lw=1.2)
            ecdfs.append(pd.DataFrame({'variant': v, 'regime': reg, 'distance': distances, 'ecdf': cumulative}))
            g = bins[(bins.variant == v) & (bins.regime == reg)]
            a[1].plot(g['bin'], g.brier, marker=MARK[v], ls=LS[v], color=color, ms=3)
            g = det[(det.variant == v) & (det.regime == reg)].iloc[0]
            a[2].scatter([x - .12], [g.distance_auc], color=C[3], marker=MARK[v], s=20)
            a[2].scatter([x + .12], [g.uncertainty_auc], color=C[0], marker=MARK[v], s=20)
            g = nov[(nov.variant == v) & (nov.regime == reg)].iloc[0]
            a[5].errorbar(g.difference, x, xerr=[[g.difference - g.lo], [g.hi - g.difference]],
                          fmt=MARK[v], color=color, capsize=3, ms=4)
        g = src[(src.variant == v) & (src.regime == 'study') & (src.method == 'pooled')]
        a[4].scatter(g.source_n, g.source_coverage, color=COL[v], marker=MARK[v], s=13, alpha=.55, label=LABEL[v])
    levels = [('assay', 'CCK-8/WST-8'), ('assay', 'MTT'), ('serum', '10%_FBS'), ('serum', 'serum_free')]
    for vi, v in enumerate(COL):
        for j, (var, level) in enumerate(levels):
            g = strata[(strata.regime == 'external') & strata.display.astype(bool) & (strata.variant == v)
                       & (strata.variable == var) & (strata.level == level)]
            if len(g) != 1:
                raise ValueError(f'Missing prespecified eligible stratum: {v} {var} {level}')
            a[3].scatter(g.brier.iloc[0], j + (vi - .5) * .2, color=COL[v], marker=MARK[v], s=20)
    a[0].set(xlabel='Distance to nearest fitting observation', ylabel='Cumulative fraction', ylim=(-.02, 1.03))
    evaluation_legend(a[0], 'lower right')
    a[1].set(xticks=range(4), xticklabels=['≤50th', '50–75th', '75–90th', '>90th'],
             xlabel='Calibration-distance percentile bin', ylabel='Brier score', ylim=(0, .4))
    a[2].axhline(.5, ls='--', color='.6', lw=1)
    a[2].set(xticks=[0, 1, 3, 4], xticklabels=['Full\nStudies', '<100\nStudies', 'Full\nExternal', '<100\nExternal'],
             ylabel='AUROC for detecting prediction errors', ylim=(.4, .9))
    a[2].legend(handles=[Line2D([], [], color=C[3], marker='o', ls='', label='Mixed-feature distance'),
                          Line2D([], [], color=C[0], marker='o', ls='', label='Probability uncertainty')],
                 frameon=False, fontsize=6.4, loc='upper left')
    a[3].set(yticks=range(4), yticklabels=['CCK-8/WST-8', 'MTT', '10% FBS', 'Serum-free'],
             xlabel='External Brier score', ylim=(3.5, -.6))
    a[4].set(xscale='log', xlabel='Observations in held-out source', ylabel='Pooled within-source coverage', ylim=(-.04, 1.04))
    a[4].legend(fontsize=6.4, frameon=False, loc='lower right')
    a[5].axvline(0, color='.6', ls='--', lw=1)
    a[5].set(yticks=[0, 1, 3, 4], yticklabels=['Full / studies', '<100 nm / studies', 'Full / external', '<100 nm / external'],
             xlabel='Brier difference: unseen − known', ylim=(4.7, -.7))
    for ax, letter, title in zip(a, 'ABCDEF', ['Distance from the fitting set', 'Error by distance bin', 'Error-detection diagnostics',
                                             'Assay and serum subgroups', 'Coverage across source sizes', 'Error with unseen categories']):
        panel(ax, letter, title)
    source('F5A_distance_ecdf', pd.concat(ecdfs)); source('F5D_context_strata', strata[strata.regime == 'external'])
    source('F5F_novelty', nov); save(fig, 5, out)


def learning_line(axis, frame, metric, color, linestyle='-', marker='o', label=None, band=True):
    grouped = frame.groupby('fitting_sources')[metric].agg(['min', 'median', 'max'])
    x = np.arange(len(grouped), dtype=float)
    # Small visual offset separates full/strict whiskers at the same budget.
    if band:
        offset = -.045 if color == C[0] else .045
        axis.errorbar(x + offset, grouped['median'], yerr=[grouped['median'] - grouped['min'], grouped['max'] - grouped['median']],
                      color=color, ls=linestyle, marker=marker, ms=3.5, lw=1.2, capsize=2.5, label=label)
    else:
        axis.plot(x, grouped['median'], color=color, ls=linestyle, marker=marker, ms=3.5, lw=1.2, label=label)
    axis.set(xticks=np.arange(5), xticklabels=['10', '20', '40', '60', 'Full'], xlabel='Fitting-source budget')


def main():
    out = ARGS.out.resolve(); out.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 8.5, 'axes.titlesize': 9.5,
                         'axes.labelsize': 8.5, 'legend.fontsize': 7, 'xtick.labelsize': 7.5,
                         'ytick.labelsize': 7.5, 'axes.spines.top': False, 'axes.spines.right': False,
                         'axes.grid': False, 'pdf.fonttype': 42, 'svg.fonttype': 'none'})
    preserved = [WORK / 'round2_figures.py', WORK / 'round2_additional_figures.py',
                 ROOT / 'data/processed/canonical.csv', ROOT / 'results/v2/predictions.csv']
    before = {p.relative_to(ROOT).as_posix(): digest(p) for p in preserved}
    # Reuse frozen scientific plotting calculations without invoking their main/write paths.
    for mod in [base, additional]:
        mod.grid, mod.save, mod.panel, mod.read = grid, save, panel, read
        mod.COL, mod.RC = COL, RC
    additional.learning_line = learning_line
    canon = read(ROOT / 'data/processed/canonical.csv')
    diag = read(WORK / 'round2_diagnostic_predictions.csv')
    calibration = read(WORK / 'revision_calibration_predictions.csv')
    composition(out, canon, diag, calibration); performance(out, diag); diagnostics(out, diag)
    intervals = read(WORK / 'round2_rf_coverage_intervals.csv')
    partition = read(WORK / 'round2_variability_external_partitions.csv')
    if len(partition) != 80:
        raise ValueError('Unexpected partition table size')
    INPUTS['revision/repeat_results.json'] = digest(WORK / 'repeat_results.json')
    learning = pd.concat([additional.full_learning(), read(WORK / 'round2_variability_strict_learning_curve.csv')], ignore_index=True)
    if len(learning) != 400:
        raise ValueError('Unexpected learning table size')
    matched = additional.matched_comparison()
    additional.coverage_figure(out, intervals, partition)
    additional.learning_figure(out, learning, partition, matched)
    source('F4ABCD_coverage_intervals', intervals); source('F4EF_partition', partition)
    source('F6_learning', learning); source('F6F_matched', pd.DataFrame(matched))
    data = out / 'source_data'; data.mkdir(exist_ok=True)
    for name, frame in PANEL_DATA.items():
        frame.to_csv(data / (name + '.csv'), index=False)
    after = {p.relative_to(ROOT).as_posix(): digest(p) for p in preserved}
    if before != after:
        raise RuntimeError('Protected input modified')
    if any(digest(ROOT / name) != value for name, value in INPUTS.items()):
        raise RuntimeError('A numerical input changed during plotting')
    manifest = {'script_sha256': digest(Path(__file__)), 'inputs_sha256': INPUTS, 'protected_files_before_after': before,
                'style': {'canvas_inches': [7.35, 8.25], 'png_dpi': 600, 'font': 'DejaVu Sans', 'palette': C, 'grid': False},
                'matched_702_rows': matched,
                'outputs_sha256': {p.relative_to(out).as_posix(): digest(p) for p in out.rglob('*')
                                  if p.is_file() and (p.name.startswith('Figure_') or p.parent.name == 'source_data')},
                'scope': 'Presentation-only; frozen numerical estimates, no fits or bootstrap reruns; Figure 1 not required or generated.'}
    (out / 'manifest.json').write_text(json.dumps(manifest, indent=2), encoding='utf-8')
    print('Generated Figures 2–6, 600 dpi PNG + vector PDF/SVG; all protected hashes unchanged.')


if __name__ == '__main__':
    main()
