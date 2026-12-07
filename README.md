# hapla (v1.2.0)

[![Tests](https://github.com/Rosemeis/hapla/actions/workflows/ci.yml/badge.svg)](https://github.com/Rosemeis/hapla/actions/workflows/ci.yml)
[![PyPI](https://img.shields.io/pypi/v/hapla.svg)](https://pypi.org/project/hapla/)
[![License](https://img.shields.io/badge/license-GPL--3.0-blue)](https://github.com/Rosemeis/hapla/blob/main/LICENSE)

**hapla** groups phased haplotypes into local clusters and uses those assignments
for population structure, haplotype sharing, global and local ancestry,
ancestry-specific deconvolution, and model evaluation. All commands run on CPU
with native C/Cython kernels and OpenMP parallelism.

| Command | Purpose |
| --- | --- |
| `cluster` | Cluster phased VCF/BCF haplotypes across fixed, physical, custom, or adaptive windows |
| `predict` | Assign new phased VCF/BCF samples to saved cluster medians |
| `struct` | Run matrix-free PCA, projection, GRM, or haplotype sharing (HSM) analyses |
| `admix` | Estimate global ancestry proportions `Q` and cluster frequencies `P` |
| `local` | Infer local ancestry paths and date admixture with a haploid HMM |
| `deconv` | Extract ancestry-specific cluster bundles or masked BCFs from local ancestry paths |
| `eval` | Evaluate `Q` fit via empirical, expected, and corrected residual correlations |

This README describes **1.x**. Files from earlier versions are incompatible
and must be rebuilt from the original genotypes.

## Installation

Pre-built wheels target Linux (glibc 2.28+, x86-64 and ARM64) with Python 3.11+.
NumPy is the only Python runtime dependency. Source builds also require a C
compiler with OpenMP and HTSlib 1.20+ headers and libraries.

Install a released 1.x version from PyPI:

```bash
python -m pip install "hapla>=1.0.0"
```

Install the current GitHub version from source:

```bash
git clone https://github.com/Rosemeis/hapla.git
cd hapla
python -m pip install .
```

With Conda, use the [CPU environment](https://github.com/Rosemeis/hapla/blob/main/environment-cpu.yml) from the cloned
repository:

```bash
conda env create --file environment-cpu.yml
conda activate hapla
HTSLIB_PREFIX="$CONDA_PREFIX" python -m pip install --no-build-isolation .
```

The [release workflow](https://github.com/Rosemeis/hapla/blob/main/.github/workflows/release.yml) bundles HTSlib, libdeflate, and OpenMP
in Linux wheels, requiring only system glibc and zlib (e.g. RHEL/Rocky/AlmaLinux 8+
or Ubuntu 20.04+). Source builds are portable by default; set `HAPLA_NATIVE=1`
when build and compute CPUs match. Use `HTSLIB_PREFIX` (and `LIBOMP_PREFIX` on
macOS) to point to custom installations. Verify with `hapla --version`.

## Quick start

Cluster phased chromosomes with medians saved for out-of-sample prediction:

```bash
hapla cluster --bcf data.chr{1..22}.bcf --size 16 --medians --threads 8 --out chr{1..22}
hapla predict --bcf query.chr1.bcf --ref chr1 --threads 8 --out query.chr1
```

Fit global ancestry proportions and infer local ancestry across all chromosomes:

```bash
hapla admix --clusters chr{1..22} --K 5 --threads 8 --out fit
hapla local --clusters chr{1..22} \
    --pfilelist fit.K5.s42.plist --qfile fit.K5.s42.Q \
    --threads 8 --out lai
```

**Conventions shared across commands:**

- Pass multiple cluster prefixes via shell expansion (`--clusters chr{1..22}`) or
  `--filelist prefixes.txt` in genomic order. Sample IDs and order must match
  across files; `P` lists must follow cluster order and `Q` rows must follow sample order.
- Keep `.bca`, `.ids`, `.win`, and `.ref` together (plus `.bcm`, `.blk`, `.wix`,
  and `.sites` when `--medians` is used).
- Outputs are staged atomically so failed runs preserve previous files. Every
  command writes a `.log` with parameters, diagnostics, and timings.
- Run `hapla COMMAND --help` for the complete option list and defaults.

## `hapla cluster` and `hapla predict`

Genotype inputs (`--vcf` / `--bcf`) must be sorted, diploid, and biallelic with
phased heterozygous calls. Missing alleles exclude the affected haplotype from
that window by default (`--missing window`), or fail immediately with
`--missing error`. Windows never cross chromosome boundaries.

### Windowing modes (`cluster`)

Choose one windowing scheme:

- `--size INT`: fixed variant count per window; add `--step INT` for overlapping
  sliding windows and `--tail include|drop` (default `include`) for trailing
  incomplete windows.
- `--length INT`: fixed physical span in bp.
- `--windows FILE [FILE ...]`: custom window-start files, one per input in matching order.
- `--adaptive`: selects variable-size windows by compression cost; tuned with
  `--min-size` (8), `--max-size` (64), `--max-length` (100000 bp), and optional
  genetic span caps via `--map FILE --max-cm FLOAT` (0.1 cM).

### Clustering options and outputs

- **Granularity**: `--lmbda` sets the Hamming-distance growth fraction (0 allows
  any mismatch); `--min-freq` (0.001) and `--min-mac` (5) prune rare clusters;
  `--max-clusters` caps clusters per window in `1..255` (255; byte 255 encodes
  missing); `--max-iterations` (1000) bounds growth/pruning rounds.
- **Extras & I/O**: `--medians` writes `.bcm`, `.blk`, `.wix`, and `.sites` for `predict`
  and `local --medians`; `--plink` exports binary PLINK (`.bed`/`.bim`/`.fam`,
  with optional `--duplicate-fid`); `--buffer-mb` (256), `--io-threads`, and
  `--batch-windows` (32) tune streaming memory and worker granularity.
- **Multi-file batching**: pass multiple inputs to process chromosomes sequentially
  using all `--threads`. Supply paired `--out` prefixes, one shared `--out`
  (producing `<out>.chr1`, `<out>.chr2`, ...; `--prefix` changes `chr`), or omit
  `--out` to name outputs after each input stem in the current directory (single
  input defaults to `hapla.cluster`). A shared `--map` may cover all chromosomes;
  a failure stops the run while preserving completed files.

### Out-of-sample assignment (`predict`)

`hapla predict --bcf FILE --ref PREFIX` assigns new phased samples to cluster
medians saved by `cluster --medians`. Chromosome, position, REF, ALT, and variant
order must match the reference `.sites` exactly; samples may differ. Supports
`--plink`, `--duplicate-fid`, `--buffer-mb`, `--io-threads`, and `--batch-windows`.

## `hapla struct`

`struct` runs either **PCA / projection / GRM** or **haplotype sharing (HSM)**
analyses (the two families are separate runs).

### PCA, projection, and GRM

```bash
hapla struct --clusters chr{1..22} --pca 20 --loadings --threads 8 --out pca
hapla struct --clusters query.chr{1..22} --projection pca --threads 8 --out query
hapla struct --clusters chr{1..22} --grm --threads 8 --out grm
```

- `--pca INT`: matrix-free randomized SVD (`--power` 11, `--chunk` 4096, `--seed` 42)
  writing `.vec` and `.val`. Add `--raw` to omit FID/IID columns or `--duplicate-fid`
  to copy IID into FID.
- `--loadings` (with `--pca`): saves reference frequencies, loadings, and model
  metadata required by `--projection PREFIX`. Projected queries may have different
  samples, but cluster references and file order must match the fitted model.
- `--grm`: computes a GCTA lower-triangle GRM (`.grm.bin`, `.grm.N.bin`, `.grm.id`)
  with counts of categorical window contrasts. Add `--grm-no-center` to disable
  centering and Gower trace scaling. Can be combined with `--pca`.
- Missing haplotypes are mean-imputed from observed frequencies.

### Haplotype sharing (HSM)

Set-maximal phased cluster sharing across ordered, nonoverlapping windows:

```bash
hapla struct --clusters chr{1..22} --hsm-svd 20 --hsm-groups 5 --threads 8 --out sharing
```

- `--hsm-svd INT`: extracts unit-norm eigenvectors (`.hsm.vec`, `.hsm.val`) from
  sparse sharing profiles without materializing the full kernel. Multiply
  eigenvectors by the square roots of eigenvalues for kernel PCA scores.
- `--hsm-groups INT`: clusters samples in sharing-kernel space (`.hsm.grp`).
  Groups summarize sharing structure and need not represent discrete populations.
- `--hsm`: exports the full centered sharing kernel in GCTA format
  (`.hsm.grm.bin`, `.hsm.grm.id`; quadratic storage).
- **Sharing weights & options**: `--hsm-sqrt` applies a square-root transform to
  sharing profiles before centering; `--map FILE` weights runs in genetic Morgans
  instead of Mb physical distance; `--hsm-matches` (32) caps tied maximal matches;
  `--hsm-gap` (1000000 bp) breaks runs across large genomic gaps. Every HSM run
  writes per-sample sharing coverage to `.hsm.cov`. Matches are not verified IBD.

## `hapla admix`

Estimates global ancestry proportions `Q` and cluster allele frequencies `P` using
categorical SQP with ZAL acceleration and randomized SVD/ALS initialization:

```bash
hapla admix --clusters chr{1..22} --K 5 --threads 8 --out fit
```

- **Modes**:
  - Default: unsupervised joint estimation of `P` and `Q`.
  - `--supervised FILE`: fixes known sample rows in `Q` using labels `1..K` (`0` for unknowns).
  - `--projection FILE`: estimates `Q` at fixed `P` (single `P` file or `.plist`).
  - `--snp-vcf` / `--bcf FILE`: hybrid cluster + per-window weighted SNP fit
    (requires nonoverlapping windows; saves `.snp.P`). Hybrid projection requires
    the same SNP input and the companion `.snp.P` file.
- **Initialization & convergence**: initialized via subsampled SVD/ALS
  (`--subsampling` 4, `--als-iter` 1000, `--als-tole` 1e-4, `--power` 11,
  `--chunk` 4096) followed by float64 mini-batch warm-up (`--batches` 16,
  skipped for `--projection` or small window counts), or `--random-init`.
  Control main optimization with `--iter` (1000), `--tole` (1e-9), and
  `--seed` (42). Compare multiple seeds per `K`; component order can permute.
- **Subsetting & outputs**: `--keep FILE` restricts analysis to listed sample IDs;
  `--no-freqs` skips writing `P`; `--prefix` (`chr`) names per-file `P` outputs.
  Files are named `<out>.K<K>.s<seed>` (or `<out>.proj.K<K>.s<seed>` for projection)
  with `.Q`, `.ids`, `.log`, and fitted `P` files (plus `.plist` for multiple inputs).

## `hapla local`

Infers haplotype-level local ancestry using a linear-time exact haploid HMM from
cluster assignments and matching `P`/`Q` estimates (`--pfile` or `--pfilelist`,
and `--qfile`):

```bash
hapla local --clusters chr{1..22} \
    --pfilelist fit.K5.s42.plist --qfile fit.K5.s42.Q \
    --save-posteriors --threads 8 --out lai
```

### Transition parameterizations

- **Dated admixture time (default)**: fits one admixture time in generations by
  maximum likelihood and writes `.date`. Distances are genetic Morgans with
  `--map FILE`, otherwise physical window midpoints at 1 cM/Mb. With more than
  5,000 samples, the emission weight and the date are fitted on 5,000 spread
  evenly over the input order, and the final refit and decoding use everyone
  (`--date-samples FILE` dates the listed samples instead and fits the weight on
  all; `--date-min` 1, `--date-max` 500, and `--date-jackknife` for
  leave-one-chromosome-out uncertainty).
- **Fixed time (`--time FLOAT`)**: single transition rate per Morgan instead of
  dating.
- **Distance-scaled ensemble**: averages posteriors (or takes Viterbi plurality)
  across log-spaced rates per Morgan when any of `--time-min` (0.01),
  `--time-max` (100) or `--time-num` (5) is given.
- **Constant per-window rates**: `--alpha-ensemble` uses a constant per-window
  multi-alpha grid (`--alpha-min` 4, `--alpha-max` 9, `--alpha-num` 5 for
  `10^-9..10^-4`); `--alpha FLOAT` sets a single per-window rate.

Genetic maps provide chromosome, position in bp, and cumulative cM, and must cover
all cluster windows.

### Model fitting, decoding, and filtering

- **Emission weight**: neighbouring windows share linkage disequilibrium, so the
  HMM would count the same evidence several times. By default (`--emission-weight
  auto`) window emissions are raised to the power `1/beta`, where `beta` is the
  integrated autocorrelation time of the per-window evidence within called
  ancestry tracts (200 evenly spread individuals). Fitting and estimation
  alternate until the weight settles, at a pilot time of 20 generations when
  dating. `--emission-weight FLOAT` in `(0, 1]` fixes the weight; it is 1 with
  `--alpha`, the ensembles or `--medians`.
- **Model updates**: default runs regularized Baum–Welch P/Q refinement with
  Dirichlet priors toward input `P`/`Q` (`--p-prior` 10, `--q-prior` 10;
  `--iter` 10, `--tole` 1e-5); `--no-regularized` drops the priors;
  `--fixed-model` decodes supplied `P`/`Q` without refinement (required when using
  `--medians` soft cluster likelihoods from `.blk`). `--alpha-ensemble` with the
  other defaults is the published model.
- **Decoding & post-processing**: posterior decoding is the default; add
  `--save-posteriors` to write `.prob`, the posterior probability of each decoded
  call (named call support in options such as `deconv --min-call-support`). With
  the default estimated emission weight it was close to calibrated in simulations
  (somewhat overconfident above 0.95); with an emission weight of one or a rate
  ensemble it overstates certainty. `--viterbi` gives Viterbi paths. `--phase-correct [INT]`
  corrects reciprocal phase switches within a window distance (default `0`).
- **Window filtering & memory**: filter windows by physical length with
  `--min-length`, `--max-length`, or `--quantile`; `--buffer-mb` (256) caps HMM
  workspace memory; `--prefix` (`chr`) names multi-file outputs (`.path`, `.P`,
  optional `.prob`, plus `.plist`, `.Q`, `.ids`, `.log`, and optional `.date`).

## `hapla deconv`

Expands local ancestry paths into ancestry-specific pseudo-diploid copies
(`<id>_<k>`) for downstream ancestry-specific PCA, sharing, or association analyses:

```bash
printf '%s\n' lai.chr{1..22}.path > paths.txt
hapla deconv --clusters chr{1..22} --path-filelist paths.txt --K 5 --threads 8 --out deconv/lai
```

- **Output formats**: `--format clusters` (default) writes per-file ancestry-expanded
  cluster bundles (`.bca`, `.ids`, `.win`, `.ref`) and a `.filelist`; `--format bcf`
  writes masked BCFs and `.bcfs` (requires `--bcf-filelist FILE` matching cluster
  order, sample order, and coordinates); `--format both` writes both.
- **Filtering**: `--min-call-support FLOAT` masks calls whose posterior probability
  is below the threshold (requires `--support-filelist FILE`, the `.prob` files from
  `local --save-posteriors`); `--min-tract-windows INT` or `--min-tract-bp INT` masks
  ancestry tracts spanning fewer windows or base pairs; `--homozygous-only` retains a window only when both
  haplotypes share the same ancestry; `--min-fraction` (0.05) drops copies with less
  retained data.
- **Extras**: `--include-original` prepends unmasked original samples before
  ancestry copies; `--save-filtered-paths` writes filtered `.path` files and `.paths`.

## `hapla eval`

Evaluates admixture model fit for a `Q` matrix using empirical, expected, and
bias-corrected residual correlations:

```bash
hapla eval --clusters chr{1..22} --qfile fit.K5.s42.Q --threads 8 --out residuals
```

- Use `--keep FILE` to evaluate a sample subset (IDs listed in `Q` row order).
- Writes `.bhat` (empirical), `.chat` (expected), `.corres` (corrected residual
  correlations), `.ids`, and `.log`. Missing haplotypes use observed-count fitted
  means. Memory and output size scale quadratically with sample count.

## Citation and support

- **hapla cluster**: [Nature Communications](https://doi.org/10.1038/s41467-024-55477-3), [preprint](https://doi.org/10.1101/2024.04.30.24306654)
- **hapla admix**: [HGG Advances](https://doi.org/10.1016/j.xhgg.2026.100561), [preprint](https://doi.org/10.1101/2025.09.02.673718)

Licensed under [GPL v3.0](https://github.com/Rosemeis/hapla/blob/main/LICENSE). Report problems through
[GitHub Issues](https://github.com/Rosemeis/hapla/issues), including the command,
version, and error message.
