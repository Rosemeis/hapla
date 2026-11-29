"""Build portable CPU kernels and the native HTSlib genotype reader."""

__author__ = "Jonas Meisner"

import os
import shlex
import subprocess
import sys
from pathlib import Path

import numpy as np
from Cython.Build import cythonize
from setuptools import Extension, setup


### Locate HTSlib through its prefix, Conda/Python env, pkg-config, or standard paths
def htsFlags():
    system = {"/usr/lib", "/usr/lib64", "/lib", "/lib64"}

    def fromPrefix(prefix):
        if not prefix:
            return None
        root = Path(os.path.abspath(prefix))
        if not (root / "include/htslib/vcf.h").is_file():
            return None
        if root == Path("/usr"):
            return [], ["-lhts"]
        lib = root / "lib"
        lib64 = root / "lib64"
        if not any(lib.glob("libhts*")) and any(lib64.glob("libhts*")):
            lib = lib64
        ld = [f"-L{lib}"]
        if str(lib) not in system:
            ld.append(f"-Wl,-rpath,{lib}")
        ld.append("-lhts")
        return [f"-I{root}/include"], ld

    explicit = os.environ.get("HTSLIB_PREFIX")
    if explicit:
        found = fromPrefix(explicit)
        if found is not None:
            return found
    else:
        for prefix in (os.environ.get("CONDA_PREFIX"), sys.prefix):
            found = fromPrefix(prefix)
            if found is not None:
                return found
        try:
            cflags = subprocess.check_output(["pkg-config", "--cflags", "htslib"], text=True)
            libs = subprocess.check_output(["pkg-config", "--libs", "htslib"], text=True)
        except (FileNotFoundError, subprocess.CalledProcessError):
            pass
        else:
            cc = shlex.split(cflags)
            ld = shlex.split(libs)
            rpaths = [
                f"-Wl,-rpath,{os.path.abspath(v[2:])}"
                for v in ld
                if v.startswith("-L") and v[2:] and os.path.abspath(v[2:]) not in system
            ]
            return cc, ld + rpaths
        for prefix in ("/opt/homebrew", "/usr/local", "/usr"):
            found = fromPrefix(prefix)
            if found is not None:
                return found
    raise RuntimeError(
        "HTSlib headers and library are required. Install htslib (Conda/Homebrew) or "
        "libhts-dev (Linux), or set HTSLIB_PREFIX to its installation prefix."
    )


### Set portable compiler flags and select each kernel's native libraries
def extensions():
    cc = ["-O3", "-fno-math-errno"]
    ld = ["-lm"]

    # Portable by default for heterogeneous HPC nodes. Opt in to local tuning.
    if os.environ.get("HAPLA_NATIVE") == "1":
        cc.append("-march=native")
    if sys.platform == "darwin":
        omp_cc, omp_ld = ["-Xpreprocessor", "-fopenmp"], []
        explicit_omp = os.environ.get("LIBOMP_PREFIX")
        if explicit_omp:
            root = Path(os.path.abspath(explicit_omp))
            if not (root / "include/omp.h").is_file():
                raise RuntimeError(f"LIBOMP_PREFIX does not contain include/omp.h: {explicit_omp}")
            omp_cc.append(f"-I{root}/include")
            omp_ld += [f"-L{root}/lib", f"-Wl,-rpath,{root}/lib", "-lomp"]
        else:
            for prefix in (
                os.environ.get("CONDA_PREFIX"),
                sys.prefix,
                "/opt/homebrew/opt/libomp",
                "/usr/local/opt/libomp",
            ):
                if prefix:
                    root = Path(os.path.abspath(prefix))
                    if (root / "include/omp.h").is_file():
                        omp_cc.append(f"-I{root}/include")
                        omp_ld += [f"-L{root}/lib", f"-Wl,-rpath,{root}/lib"]
                        break
            omp_ld.append("-lomp")
    else:
        omp_cc, omp_ld = ["-fopenmp"], ["-fopenmp"]
    hts_cc, hts_ld = htsFlags()
    out = []
    for name in (
        "admix_cy",
        "local_cy",
        "eval_cy",
        "vcf_cy",
        "packed_cy",
        "struct_cy",
        "sharing_cy",
    ):
        cargs, largs = cc.copy(), ld.copy()
        if name == "vcf_cy":
            cargs += hts_cc
            largs += hts_ld
        elif name != "packed_cy":
            cargs += omp_cc
            largs += omp_ld
        out.append(
            Extension(
                f"hapla.{name}",
                [f"hapla/{name}.pyx"],
                include_dirs=[np.get_include()],
                extra_compile_args=cargs,
                extra_link_args=largs,
                define_macros=[("NPY_NO_DEPRECATED_API", "NPY_1_7_API_VERSION")],
            )
        )
    return out


setup(ext_modules=cythonize(extensions(), language_level=3))
