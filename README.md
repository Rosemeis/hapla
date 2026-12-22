# hapla (v1.2.1)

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
or Ubuntu 20.04+). Source builds are portable by default. Set `HAPLA_NATIVE=1`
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

- Pass cluster prefixes in genomic order via shell expansion (`--clusters chr{1..29}`)
  or `--filelist prefixes.txt`. Chromosome numbers can exceed 22. Sample IDs and order must match
  across files. `P` lists must follow cluster order and `Q` rows must follow sample order.
- Keep `.bca`, `.ids`, `.win`, and `.ref` together (plus `.bcm`, `.blk`, `.wix`,
  and `.sites` when `--medians` is used).
- Outputs are staged atomically so failed runs preserve previous files. Every
  command writes a `.log` with parameters, diagnostics, and timings.
- Run `hapla COMMAND --help` for the complete option list and defaults.

## `hapla cluster` and `hapla predict`

Genotype inputs (`--vcf` / `--bcf`) must be sorted, diploid, and biallelic with
phased heterozygous calls. Missing alleles exclude the affected haplotype from
that window by default. `cluster` also accepts `--missing error` to fail
immediately. Windows never cross chromosome boundaries.

### Windowing modes (`cluster`)

Choose one windowing scheme:

- `--size INT`: fixed variant count per window. Add `--step INT` for overlapping
  sliding windows and `--tail include|drop` (default `include`) for trailing
  incomplete windows.
- `--length INT`: fixed physical span in bp.
- `--windows FILE [FILE ...]`: custom window-start files, one per input in matching order.
- `--adaptive`: selects window sizes by compression cost. Set
  `--min-size` (8), `--max-size` (64), `--max-length` (100000 bp), and optional
  genetic span caps via `--map FILE --max-cm FLOAT` (0.1 cM). Span limits can
  produce windows below `--min-size`. Check the SNP and cluster counts in `.win`.
  For dense panels with few clusters per window, try `--max-size 16`. For sparse
  panels, try wider span limits. Check both global and local ancestry when tuning.

### Clustering options and outputs

- **Granularity**: `--lmbda` sets the Hamming-distance threshold (0 allows any
  mismatch). `--min-freq` (0.001) and `--min-mac` (5) set minimum cluster support.
  `--max-clusters` (1–255, default 255) caps clusters per window. Label 255
  denotes missing data. `--max-iterations` (1000) limits growth and pruning.
- **Outputs**: `--medians` writes `.bcm`, `.blk`, `.wix`, and `.sites` for `predict`
  and `local --medians`. `--plink` writes `.bed`, `.bim`, and `.fam` with optional
  `--duplicate-fid`.
- **Streaming**: `--buffer-mb` (256), `--io-threads`, and `--batch-windows` (32)
  control input memory, decompression, and batch size.
- **Multiple files**: chromosomes run sequentially using all `--threads`. Supply
  one `--out` per input or a shared prefix for `<out>.chr1`, `<out>.chr2`, etc.
  Use `--prefix` to change `chr`. Without `--out`, outputs use each input stem
  in the current directory (`hapla.cluster` for one input). One `--map` can
  cover all chromosomes. A failure preserves completed files.

### Out-of-sample assignment (`predict`)

`hapla predict --bcf FILE --ref PREFIX` assigns new phased samples to cluster
medians saved by `cluster --medians`. Chromosome, position, REF, ALT, and variant
order must match the reference `.sites` exactly. Samples may differ. Supports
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
  (`.hsm.grm.bin`, `.hsm.grm.id`). Storage is quadratic in sample size.
- **Sharing weights & options**: `--hsm-sqrt` applies a square-root transform to
  sharing profiles before centering. `--map FILE` weights runs in Morgans
  instead of Mb. `--hsm-matches` (32) caps tied maximal matches.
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
    for nonoverlapping windows. Saves `.snp.P`. Hybrid projection requires
    the same SNP input and the companion `.snp.P` file.
- **Initialization & convergence**: initialized via subsampled SVD/ALS
  (`--subsampling` 4, `--als-iter` 1000, `--als-tole` 1e-4, `--power` 11,
  `--chunk` 4096) followed by float64 mini-batch warm-up (`--batches` 16,
  skipped for `--projection`, `--snp-vcf`/`--bcf`, or small window counts), or `--random-init`.
  Control main optimization with `--iter` (1000), `--tole` (1e-9), and
  `--seed` (42). Compare multiple seeds per `K` as component order can vary.
- **Subsetting & outputs**: `--keep FILE` restricts analysis to listed sample IDs.
  `--no-freqs` skips writing `P`. `--prefix` (`chr`) names per-file `P` outputs.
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

- **Admixture dating (`--dating`, default)**: fits a shared rate by maximum
  likelihood and writes `.date`. Under a single pulse the rate estimates generations
  since admixture. With multiple events it summarizes the combined history.
  Above 5,000 samples, the emission weight and date are fitted on 5,000 spread
  evenly over the input order. The final refit and decoding use everyone.
  `--date-samples FILE` overrides the dating subset only. Set bounds with
  `--date-min` (1) and `--date-max` (500).
  `--date-jackknife` estimates uncertainty by leaving out one chromosome at a time.
- **Fixed time (`--time FLOAT`)**: single transition rate per Morgan instead of
  dating.
- **Constant per-window rate (`--alpha FLOAT`)**: single transition rate per
  window without distance scaling.

Use `--map FILE` for a genetic map matching the species and genome assembly.
Supply chromosome, position in bp and cumulative cM covering all windows.
Without a map, dating and fixed time assume 1 cM/Mb between window midpoints.

### Model fitting, decoding, and filtering

- **Emission weight**: `--emission-weight auto` accounts for correlated windows
  by raising emissions to the power `1/tau`. The integrated autocorrelation time
  `tau` is estimated from run-mean-centred log-likelihood ratios within ancestry
  tracts for up to 200 evenly spaced individuals. All chromosomes share one
  weight, starting at 0.5 (6 rounds at most, tolerance 0.005). Dating uses
  20 generations for calibration. The first round uses up to five EM steps.
  If this cap shortens the fit, calibration continues with the full `--iter` budget.
  Without usable runs in the first round, the weight defaults to 1.
  For multiple chromosomes, the log also reports qualifying runs, observed
  haplotype-windows and the diagnostic weight per chromosome at the shared lag.
  `NA` indicates insufficient runs or no variation in the evidence.
  `--emission-weight FLOAT` fixes the weight in `(0, 1]`. The default is 1
  with `--alpha` or `--medians`.
- **Refinement**: Baum–Welch (`--regularized` by default) uses Dirichlet priors toward the input
  `P` and `Q` (`--p-prior` 10, `--q-prior` 10, `--iter` 10, `--tole` 1e-5).
  `--no-regularized` removes the priors. `--fixed-model` skips refinement.
  `--medians` uses soft cluster likelihoods from `.blk`, implies a fixed model,
  and requires `--time` or `--alpha`.
- **Q pooling** applies to regularized fits with `--dating` or `--time`. Final decoding
  moves each individual's `Q` toward the cohort mean over their positive ancestries.
  Pooling decreases with more chromosomes, longer maps and less admixture. It leaves
  fitted `P`, `Q`, dates and matching votes unchanged. `--q-prior 0` disables both
  the Q prior and pooling.
- **Matching** uses haplotypes from other individuals with the same three consecutive
  cluster labels. Their ancestry posteriors contribute 25% of the log emission weight
  during decoding. Fitted `P`, `Q` and dates stay unchanged. Matching skips missing or
  filtered windows and gaps of at least 0.4 cM when using distances. It is on by default
  with `--regularized`. Use `--no-match` to disable it or `--match` with `--fixed-model`
  or `--no-regularized`. Matching requires hard labels and excludes `--medians`.
- **Decoding**: posterior decoding assigns each window to its most probable ancestry.
  `--save-posteriors` writes the probability of each call to `.prob`. In simulations,
  the estimated weight gave slightly overconfident calls above 0.95. A weight of 1
  overstated certainty.
- **Phase switches**: `--phase-correct` compares the likelihood of keeping or swapping
  the two haplotypes after each window. With `--dating`, a strict pass (likelihood ratio
  exceeding 1,000) swaps likely switches on the temporary dating copy and refits the date
  (which then enters subsequent `P`/`Q` refinement). During decoding, within each run
  favoring a swap, the strongest switch is applied if the likelihood ratio exceeds 10.
  Calls and probabilities follow the input haplotype order, and input genotypes stay
  unchanged. Use this for statistically phased data and leave it off for trusted phase.
- **Filtering and memory**: filter by physical window length with `--min-length`,
  `--max-length`, or `--quantile`. `--buffer-mb` (256) budgets HMM batches and
  scratch space. Model parameters and emission tables use additional memory.
  When matching needs multiple passes, it targets 128 MiB per batch.
  Match indices and totals use additional memory and spill to `$TMPDIR` when large.
- **Outputs**: `--prefix` (`chr`) names per-file outputs (`.path`, `.P`, optional
  `.prob`). Other files include `.plist`, `.Q`, `.ids`, `.log`, and optional `.date`.

## `hapla deconv`

Expands local ancestry paths into ancestry-specific pseudo-diploid copies
(`<id>_<k>`) for downstream ancestry-specific PCA, sharing, or association analyses:

```bash
printf '%s\n' lai.chr{1..22}.path > paths.txt
hapla deconv --clusters chr{1..22} --path-filelist paths.txt --K 5 --threads 8 --out deconv/lai
```

- **Output formats**: `--format clusters` (default) writes per-file ancestry-expanded
  cluster bundles (`.bca`, `.ids`, `.win`, `.ref`) and a `.filelist`. `--format bcf`
  writes masked BCFs and `.bcfs` (requires `--bcf-filelist FILE` matching cluster
  order, sample order, and coordinates). `--format both` writes both.
  BCF INFO fields describe the input panel. Recompute allele counts and
  frequencies from the output genotypes before using them for filtering.
- **Filtering**: `--min-call-support FLOAT` masks calls whose posterior probability
  is below the threshold (requires `--support-filelist FILE`, the `.prob` files from
  `local --save-posteriors`). `--min-tract-windows INT` and `--min-tract-bp INT`
  mask tracts shorter than the specified window count or length in bp.
  `--homozygous-only` retains windows where both haplotypes share the same
  ancestry. `--min-fraction` (0.05) drops copies with less retained data.
- **Extras**: `--include-original` prepends the original samples.
  `--save-filtered-paths` writes filtered `.path` files and `.paths`.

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
