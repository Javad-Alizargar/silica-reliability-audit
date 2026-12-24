# Presentation companion for revision v0.3.2

This small companion restores the submitted styling of Figures 2–6 while retaining the frozen full-range and strict primary-size <100 nm results. It generates six-panel, 600 dpi PNGs and vector PDF/SVG figures, plus plotted source tables and an input/output hash manifest. It performs no model fitting, endpoint selection or bootstrap resampling.

Use the complete `silica-reliability-audit-v2.1.0.zip` from [Zenodo record 25593191](https://doi.org/10.5281/zenodo.25593191), corresponding to repository commit `bbc3c81137c2cbfee5a4ee6c401147d71c3fb1be`. Extract it first. The selected root must contain `revision/`, `data/processed/canonical.csv` and `results/v2/`; an isolated revision overlay is insufficient. Earlier archive files in the record are not this release.

With the release's Python dependencies installed, run:

```console
python figure_style_v032.py --repo-root /path/to/extracted/v2.1.0 --out /path/to/restyled_figures
```

Alternatively, `python -m pip install -r requirements-presentation.txt` installs the four presentation dependencies at the versions used for the verified render (Python 3.12.10).

On Windows, quote paths containing spaces:

```powershell
python .\figure_style_v032.py --repo-root 'C:\work\silica-reliability-audit-v2.1.0' --out 'C:\work\restyled_figures'
```

The helper imports the released `revision/round2_figures.py` and `revision/round2_additional_figures.py` and reads their saved prediction/result CSV and JSON inputs. It writes only to the selected output directory. It does not need the submitted Word manuscript, private audit reports, unpublished datasets, credentials or Figure 1. It does not change the immutable repository or archive. Figure 1 should be retained separately from the submitted manuscript.

Matplotlib, NumPy, pandas and scikit-learn are required. The analysis release's dependency instructions apply. DejaVu Sans is included with Matplotlib. For reproducing the exact rendered pixels, use the package versions recorded in `provenance.json`; other versions can change rendering while retaining identical plotted numbers. The PDF/SVG export embeds fonts or text as configured in the script. PDF metadata includes its generation time, so a file hash need not repeat across runs.

`figure_captions.json` contains matching caption paragraphs. In particular, line styles and marker shapes distinguish analysis domains, while colors sometimes distinguish cohorts, evaluation regimes or calibration rules as stated in each caption. Figure 6 uses median lines and minimum–maximum whiskers, which describe source-order sensitivity rather than confidence intervals.

The numerical source files, original analysis scripts and publication remain unchanged. This companion is an additional presentation source supplied with the review package; it is not described as part of the previously published v2.1.0 archive. `provenance.json` identifies the verified private implementation from which the portable copy was derived and lists the path-only and input-guard adaptations. The inherited MIT notice is included in `LICENSE`.
