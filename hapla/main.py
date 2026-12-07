"""Command options and dispatch for Hapla."""

__author__ = "Jonas Meisner"

import argparse
import sys
from importlib import import_module

from hapla import __version__


### Emission weight as a number or "auto"
def weight(value):
    return value if value == "auto" else float(value)


### Parse command options and dispatch once
def main():
    parser = argparse.ArgumentParser(prog="hapla")
    parser.add_argument("--version", action="version", version=f"v{__version__}")
    subs = parser.add_subparsers(title="hapla commands", dest="_command")

    # Shared options
    cmds = {
        name: subs.add_parser(name)
        for name in ("cluster", "predict", "struct", "admix", "local", "deconv", "eval")
    }
    clu, pre, pca, adm, lai, dec, eva = cmds.values()
    for name, sub in cmds.items():
        sub.add_argument("--version", action="version", version=f"v{__version__}")
        sub.add_argument(
            "-t", "--threads", type=int, default=1, metavar="INT", help="Number of threads (1)"
        )
        sub.add_argument(
            "-o",
            "--out",
            nargs="+" if sub is clu else None,
            default=None if sub is clu else "hapla.pca" if name == "struct" else f"hapla.{name}",
            metavar="OUTPUT",
            help="Output prefix, or one per input" if sub is clu else "Output prefix",
        )
    for sub in (pca, adm, lai, dec, eva):
        sub.add_argument(
            "-f",
            "--filelist",
            metavar="FILE",
            help="File with one cluster prefix per line, in input order",
        )
        sub.add_argument(
            "-z",
            "--clusters",
            nargs="+",
            metavar="PREFIX",
            help="One or more cluster prefixes, in input order (shell expansion allowed)",
        )
    for sub in (clu, pre):
        sub.add_argument(
            "-g",
            "--vcf",
            "--bcf",
            nargs="+" if sub is clu else None,
            metavar="FILE",
            help="Input phased VCF/BCF files, in order"
            if sub is clu
            else "Input phased genotype file in VCF/BCF format",
        )
        sub.add_argument("--plink", action="store_true", help="Generate binary PLINK output")
        sub.add_argument(
            "--buffer-mb",
            type=int,
            default=256,
            metavar="INT",
            help="Input buffer budget in MiB (256). Worker scratch is extra",
        )
        sub.add_argument(
            "--io-threads",
            type=int,
            metavar="INT",
            help="HTSlib decompression threads within the total --threads budget (automatic)",
        )
        sub.add_argument(
            "--batch-windows",
            type=int,
            default=32,
            metavar="INT",
            help="Maximum windows per worker task (32)",
        )
    for sub in (clu, pre, pca):
        sub.add_argument("--duplicate-fid", action="store_true", help="Use sample ID as family ID")
    for sub in (pca, adm):
        sub.add_argument(
            "--chunk",
            type=int,
            default=4096,
            metavar="INT",
            help="Target cluster alleles per calculation block (4096)",
        )
        sub.add_argument(
            "--power",
            type=int,
            default=11,
            metavar="INT",
            help="Number of power iterations to perform (11)",
        )
        sub.add_argument("--seed", type=int, default=42, metavar="INT", help="Random seed (42)")
    adm.add_argument(
        "--snp-vcf",
        "--bcf",
        dest="snp_vcf",
        metavar="FILE",
        help="Append phased biallelic SNPs, weighted to one row per cluster window",
    )
    for sub in (lai, eva):
        sub.add_argument(
            "-q", "--qfile", metavar="FILE", help="Path to file with ancestry proportions"
        )
    for sub in (clu, pca, lai):
        sub.add_argument(
            "--map", metavar="FILE", help="Genetic map with chromosome, bp, cumulative cM"
        )

    # hapla cluster
    clu.add_argument("-f", "--size", type=int, metavar="INT", help="Use fixed sized windows")
    clu.add_argument(
        "-l", "--length", type=int, metavar="INT", help="Use length-based windows (in BP)"
    )
    clu.add_argument(
        "-w",
        "--windows",
        nargs="+",
        metavar="FILE",
        help="One window-start file per genotype input, in the same order",
    )
    clu.add_argument(
        "--adaptive", action="store_true", help="Select variable windows by compression cost"
    )
    clu.add_argument(
        "--min-size",
        type=int,
        metavar="INT",
        help="Minimum adaptive window size, except span limits or tails (8)",
    )
    clu.add_argument(
        "--max-size", type=int, metavar="INT", help="Maximum adaptive window size (64)"
    )
    clu.add_argument(
        "--max-length",
        type=int,
        metavar="INT",
        help="Maximum adaptive physical span in bp (100000)",
    )
    clu.add_argument(
        "--max-cm",
        type=float,
        metavar="FLOAT",
        help="Maximum adaptive genetic span in cM, requires --map (0.1)",
    )
    clu.add_argument(
        "-p",
        "--lmbda",
        type=float,
        default=0,
        metavar="FLOAT",
        help="Hamming-distance growth fraction, 0 allows any mismatch (0)",
    )
    clu.add_argument(
        "-s",
        "--step",
        type=int,
        metavar="INT",
        help="Step-size for sliding window using fixed sized windows",
    )
    clu.add_argument(
        "--min-freq",
        type=float,
        default=0.001,
        metavar="FLOAT",
        help="Minimum cluster frequency, combined with --min-mac (0.001)",
    )
    clu.add_argument(
        "--min-mac",
        type=int,
        default=5,
        metavar="INT",
        help="Minimum cluster count, combined with --min-freq (5)",
    )
    clu.add_argument(
        "--max-clusters",
        type=int,
        default=255,
        metavar="INT",
        help="Maximum biological clusters per window, 1..255 (255). Byte 255 means missing",
    )
    clu.add_argument(
        "--max-iterations",
        type=int,
        default=1000,
        metavar="INT",
        help="Iteration limit per growth or refinement phase (1000)",
    )
    clu.add_argument("--medians", action="store_true", help="Save haplotype cluster medians")
    clu.add_argument(
        "--tail",
        choices=("include", "drop"),
        default="include",
        help="Include or drop a final incomplete fixed-size window on each chromosome (include)",
    )
    clu.add_argument(
        "--missing",
        choices=("window", "error"),
        default="window",
        help="Mark an affected haplotype window missing, or reject missing GT (window)",
    )
    clu.add_argument(
        "--prefix",
        default="chr",
        metavar="OUTPUT",
        help="Prefix for multiple output files when one --out is given (chr)",
    )

    # hapla predict
    pre.add_argument(
        "-r",
        "--ref",
        metavar="FILE",
        help="Input reference prefix of pre-estimated cluster medians",
    )

    # hapla struct
    pca.add_argument(
        "--grm", action="store_true", help="Estimate genome-wide relationship matrix (GRM)"
    )
    pca.add_argument(
        "--projection", metavar="PREFIX", help="Project samples onto existing PC space"
    )
    pca.add_argument(
        "--grm-no-center", action="store_true", help="Disable GRM centering and Gower scaling"
    )
    pca.add_argument("--pca", type=int, metavar="INT", help="Perform PCA and extract eigenvectors")
    pca.add_argument("--loadings", action="store_true", help="Save frequencies and loadings of SVD")
    pca.add_argument(
        "--raw", action="store_true", help="Omit FID/IID columns from eigenvector output"
    )
    pca.add_argument(
        "--hsm", action="store_true", help="Export the full haplotype sharing kernel in GCTA format"
    )
    pca.add_argument(
        "--hsm-svd", type=int, metavar="INT", help="Eigenvectors from haplotype sharing profiles"
    )
    pca.add_argument(
        "--hsm-groups", type=int, metavar="INT", help="Group individuals using the sharing kernel"
    )
    pca.add_argument(
        "--hsm-sqrt", action="store_true", help="Square-root sharing profiles before centering"
    )
    pca.add_argument(
        "--hsm-matches",
        type=int,
        default=32,
        metavar="INT",
        help="Maximum tied haplotypes per maximal sharing match (32)",
    )
    pca.add_argument(
        "--hsm-gap",
        type=int,
        default=1000000,
        metavar="INT",
        help="Break sharing runs across gaps larger than this many bp (1000000)",
    )

    # hapla admix
    adm.add_argument("-k", "--K", type=int, metavar="INT", help="Number of ancestral components")
    adm.add_argument(
        "--keep", metavar="FILE", help="File with sample IDs to include, one ID per line"
    )
    adm.add_argument(
        "--iter", type=int, default=1000, metavar="INT", help="Maximum number of iterations (1000)"
    )
    adm.add_argument(
        "--tole",
        type=float,
        default=1e-9,
        metavar="FLOAT",
        help="Normalized log-likelihood tolerance (1e-9)",
    )
    adm.add_argument(
        "--batches", type=int, default=16, metavar="INT", help="Number of initial mini-batches (16)"
    )
    adm.add_argument("--supervised", metavar="FILE", help="Path to population assignment file")
    adm.add_argument(
        "--projection",
        metavar="FILE",
        help="Path to ancestral haplotype cluster allele frequencies file",
    )
    adm.add_argument(
        "--als-iter",
        metavar="INT",
        type=int,
        default=1000,
        help="Maximum number of iterations in ALS (1000)",
    )
    adm.add_argument(
        "--als-tole",
        metavar="FLOAT",
        type=float,
        default=1e-4,
        help="Tolerance for RMSE of Q between ALS iterations (1e-4)",
    )
    adm.add_argument(
        "--subsampling",
        metavar="INT",
        type=int,
        default=4,
        help="Subsampling factor for ALS/SVD initialization (4)",
    )
    adm.add_argument(
        "--no-freqs", action="store_true", help="Do not save haplotype cluster frequencies"
    )
    adm.add_argument(
        "--random-init", action="store_true", help="Random initialization of parameters"
    )
    adm.add_argument(
        "--prefix",
        default="chr",
        metavar="OUTPUT",
        help="Prefix for multiple haplotype cluster frequency files (chr)",
    )

    # hapla local
    lai.description = (
        "Local ancestry inference. By default, estimates the emission weight, dates one admixture "
        "time and refits P/Q with regularized Baum-Welch before decoding."
    )
    lai.add_argument(
        "-e",
        "--pfilelist",
        metavar="FILE",
        help="File with one P-file path per line, in cluster input order",
    )
    lai.add_argument(
        "-p",
        "--pfile",
        nargs="+",
        metavar="FILE",
        help="One or more P files, in cluster input order (shell expansion allowed)",
    )
    lai.add_argument(
        "--buffer-mb",
        type=int,
        default=256,
        metavar="INT",
        help="HMM workspace budget in MiB (256)",
    )
    lai.add_argument(
        "--min-length",
        type=int,
        metavar="INT",
        help="Minimum window length in BP to include in HMM",
    )
    lai.add_argument(
        "--max-length",
        type=int,
        metavar="INT",
        help="Maximum window length in BP to include in HMM",
    )
    lai.add_argument(
        "--quantile",
        type=float,
        metavar="FLOAT",
        help="Quantile of window lengths to include in HMM",
    )
    lai.add_argument(
        "--alpha",
        type=float,
        metavar="FLOAT",
        help="Single constant transition rate per window (not distance-scaled)",
    )
    lai.add_argument(
        "--alpha-ensemble",
        action="store_true",
        help="Use a constant per-window multi-alpha ensemble instead of distance-scaled rates",
    )
    lai.add_argument(
        "--medians", action="store_true", help="Utilize haplotype cluster probabilities"
    )
    lai.add_argument(
        "--viterbi", action="store_true", help="Perform Viterbi decoding for LAI inference (HMM)"
    )
    lai.add_argument(
        "--save-posteriors",
        action="store_true",
        help="Save the posterior probability of each decoded call (.prob)",
    )
    lai.add_argument(
        "--phase-correct",
        nargs="?",
        const=0,
        type=int,
        metavar="INT",
        help="Correct reciprocal phase switches within a window distance (0)",
    )
    lai.add_argument(
        "--prefix",
        default="chr",
        metavar="OUTPUT",
        help="Prefix for multiple output path, P, and support files (chr)",
    )
    date = lai.add_mutually_exclusive_group()
    date.add_argument(
        "--dating",
        action="store_true",
        default=None,
        help="Fit one admixture time (default without --time, --alpha, ensembles or --medians)",
    )
    date.add_argument(
        "--time",
        type=float,
        metavar="FLOAT",
        help="Fixed admixture time per Morgan instead of dating (--map or 1 cM/Mb physical proxy)",
    )
    lai.add_argument(
        "--time-min",
        type=float,
        metavar="FLOAT",
        help="Minimum rate per Morgan in the distance-scaled ensemble (0.01)",
    )
    lai.add_argument(
        "--time-max",
        type=float,
        metavar="FLOAT",
        help="Maximum rate per Morgan in the distance-scaled ensemble (100)",
    )
    lai.add_argument(
        "--time-num",
        type=int,
        metavar="INT",
        help="Number of log-spaced rates in the distance-scaled ensemble (5)",
    )
    lai.add_argument(
        "--date-samples",
        metavar="FILE",
        help="Sample IDs for dating, one per line (5,000 spread evenly)",
    )
    lai.add_argument(
        "--date-min", type=float, default=1, metavar="FLOAT", help="Minimum date in generations (1)"
    )
    lai.add_argument(
        "--date-max",
        type=float,
        default=500,
        metavar="FLOAT",
        help="Maximum date in generations (500)",
    )
    lai.add_argument(
        "--date-jackknife",
        action="store_true",
        help="Estimate date uncertainty by leaving out each chromosome",
    )
    fit = lai.add_mutually_exclusive_group()
    fit.add_argument(
        "--regularized",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Regularize P/Q updates toward input estimates using --p-prior and --q-prior (on)",
    )
    fit.add_argument(
        "--fixed-model", action="store_true", help="Decode supplied P/Q without fitting"
    )
    lai.add_argument(
        "--iter", type=int, default=10, metavar="INT", help="Maximum HMM fitting iterations (10)"
    )
    lai.add_argument(
        "--tole",
        type=float,
        default=1e-5,
        metavar="FLOAT",
        help="Objective tolerance per observation (1e-5)",
    )
    lai.add_argument(
        "--p-prior",
        type=float,
        default=10,
        metavar="FLOAT",
        help="P pseudocount mass per window and ancestry with --regularized (10)",
    )
    lai.add_argument(
        "--emission-weight",
        type=weight,
        default=None,
        metavar="FLOAT|auto",
        help="Power on window emissions to offset correlated windows (auto; 1 with --alpha, "
        "ensembles or --medians)",
    )
    lai.add_argument(
        "--q-prior",
        type=float,
        default=10,
        metavar="FLOAT",
        help="Q pseudocount mass per individual with --regularized (10)",
    )
    lai.add_argument(
        "--alpha-min",
        type=int,
        metavar="INT",
        help="Lowest negative-log10 alpha exponent in the constant-alpha ensemble (4)",
    )
    lai.add_argument(
        "--alpha-max",
        type=int,
        metavar="INT",
        help="Highest negative-log10 alpha exponent in the constant-alpha ensemble (9)",
    )
    lai.add_argument(
        "--alpha-num",
        type=int,
        metavar="INT",
        help="Number of alpha values in the constant-alpha ensemble (5)",
    )

    # hapla deconv
    dec.add_argument(
        "--path-filelist",
        metavar="FILE",
        help="One local-ancestry path file per cluster input, in input order",
    )
    dec.add_argument(
        "--support-filelist",
        metavar="FILE",
        help="One call posterior-probability (.prob) file per cluster input, in input order",
    )
    dec.add_argument("-k", "--K", type=int, metavar="INT", help="Number of ancestry labels")
    dec.add_argument(
        "--format",
        choices=("clusters", "bcf", "both"),
        default="clusters",
        help="Write ancestry-expanded cluster assignments, masked BCFs, or both (clusters)",
    )
    dec.add_argument(
        "--bcf-filelist",
        metavar="FILE",
        help="One phased VCF/BCF per cluster input, in input order, required for BCF output",
    )
    dec.add_argument(
        "--min-call-support",
        type=float,
        metavar="FLOAT",
        help="Mask decoded calls with a posterior probability below this value",
    )
    dec.add_argument(
        "--min-tract-windows",
        type=int,
        metavar="INT",
        help="Mask retained ancestry tracts shorter than this many windows",
    )
    dec.add_argument(
        "--min-tract-bp",
        type=int,
        metavar="INT",
        help="Mask retained ancestry tracts spanning fewer base pairs (window start to end)",
    )
    dec.add_argument(
        "--homozygous-only",
        action="store_true",
        help="Retain a window only when both haplotypes have the same ancestry call",
    )
    dec.add_argument(
        "--min-fraction",
        type=float,
        default=0.05,
        metavar="FLOAT",
        help="Drop ancestry copies with less retained data (0.05)",
    )
    dec.add_argument(
        "--include-original",
        action="store_true",
        help="Retain the unmasked original samples before ancestry copies",
    )
    dec.add_argument(
        "--save-filtered-paths",
        action="store_true",
        help="Save the filtered ancestry paths used for deconvolution",
    )

    # hapla eval
    eva.add_argument(
        "--keep",
        metavar="FILE",
        help="File with sample IDs to include, one ID per line, in Q row order",
    )

    # Parse once and dispatch through the matching command parser
    argv = list(sys.argv[1:])
    parse_argv = argv[1:] if len(argv) > 1 and argv[0] == "--" and argv[1] in cmds else argv
    args = parser.parse_args(parse_argv)
    cmd = args._command
    if cmd is None:
        parser.print_help()
        return
    del args._command
    sub = cmds[cmd]
    if not parse_argv[parse_argv.index(cmd) + 1 :]:
        sub.print_help()
        return
    run = import_module(f"hapla.{cmd}").main
    args._cmd = ["hapla", *argv]
    try:
        run(args)
    except (ValueError, OSError, RuntimeError) as err:
        sub.error(str(err))


if __name__ == "__main__":
    main()
