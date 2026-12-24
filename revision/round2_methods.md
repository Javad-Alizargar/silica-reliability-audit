# Round-2 metric definitions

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
