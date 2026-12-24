# Final presentation reproduction (v2.1.1)

This complete release combines the unchanged v2.1.0 computational analyses, saved outputs and reproduction instructions with the final presentation source for Figures 2–6. Version DOI: https://doi.org/10.5281/zenodo.25600853.

## Reproduce the final figures from archived results

Use Python 3.12.10 and run from the extracted repository root:

```console
python -m pip install -r presentation_companion/requirements-presentation.txt
python presentation_companion/figure_style_v032.py --repo-root . --out ../restyled_figures
```

The output folder receives 600 dpi PNGs, vector PDF/SVG files, plotted source tables and an input/output hash manifest. No models are fitted, no bootstrap samples are redrawn, and no frozen endpoint or numerical result changes. The input root must be the complete release, not an isolated revision/ folder. Figures are generated locally; rendered publication figures and manuscripts are intentionally not distributed in this code repository.

The six files in presentation_companion/ are identical to the verified supplementary companion. Their v032 filename and provenance describe the unchanged implementation first supplied with revision v0.3.2. The companion README correctly notes that these files were absent from v2.1.0; they are now archived together in v2.1.1. Its recorded v2.1.0 input hashes also apply to the unchanged computational inputs in this release. Matching caption text, dependency versions and the MIT notice are included.

For the numerical calculations, data retrieval/checksums and all earlier revision scripts and outputs, follow revision/README.md and the root README. Start with python revision/release_inputs.py and python revision/verify_release.py. The revision/release_manifest.csv and all computational files are unchanged. The root REVISION_RELEASE_MANIFEST.csv has updated README/CITATION hashes and adds this note and the six presentation files.

The MIT license applies to software and documentation. Original and derived data retain CC BY-NC 4.0 attribution and noncommercial terms; the publisher workbook is retrieved separately. Source documents and rendered Figure 1 are not needed by this helper. This release adds reproducibility materials, not new biological or clinical validation.
