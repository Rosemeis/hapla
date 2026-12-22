"""Build portable CPU kernels and the native HTSlib genotype reader."""

__author__ = "Jonas Meisner"

import os
import platform
import shlex
import shutil
import subprocess
import sys
import sysconfig
import tempfile
from pathlib import Path

import numpy as np
from Cython.Build import cythonize
from setuptools import Extension, setup
from setuptools.command.build_ext import build_ext


### Join compiler and architecture flags from the build environment
def _envFlags(*keys):
    return " ".join(os.environ.get(k, "") for k in keys)


### Extract macOS target architectures from a command or environment token sequence
def _archTokens(toks):
    return [toks[i + 1] for i in range(len(toks) - 1) if toks[i] == "-arch"]


### Collect link-time environment and macOS arch flags omitted by linker_exe
def _probeLinkFlags(compiler):
    extra = shlex.split(os.environ.get("LDFLAGS", ""))
    if sys.platform != "darwin":
        return extra
    exe = list(getattr(compiler, "linker_exe", ()) or ())
    seen = set(_archTokens(exe)) | set(_archTokens(extra))
    srcs = (
        list(getattr(compiler, "compiler_so", ()) or ()),
        shlex.split(_envFlags("ARCHFLAGS", "CFLAGS", "CPPFLAGS")),
        shlex.split(sysconfig.get_config_var("CFLAGS") or ""),
    )
    out = []
    have_arch = bool(seen)
    have_sysroot = "-isysroot" in exe or "-isysroot" in extra
    have_min = any(t.startswith("-mmacosx-version-min") for t in (*exe, *extra))
    for toks in srcs:
        arch_here = []
        i = 0
        while i < len(toks):
            tok = toks[i]
            if tok == "-arch" and i + 1 < len(toks):
                if not have_arch and toks[i + 1] not in seen:
                    seen.add(toks[i + 1])
                    arch_here.extend(("-arch", toks[i + 1]))
                i += 2
                continue
            if tok == "-isysroot" and i + 1 < len(toks):
                if not have_sysroot:
                    have_sysroot = True
                    out.extend(("-isysroot", toks[i + 1]))
                i += 2
                continue
            if tok.startswith("-mmacosx-version-min"):
                if not have_min:
                    have_min = True
                    out.append(tok)
            i += 1
        if arch_here:
            have_arch = True
            out.extend(arch_here)
        elif "-arch" in toks:
            have_arch = True
    return [*out, *extra]


### Check whether linker flags already carry an equivalent -rpath entry
def _hasRpath(ld_env, lib):
    want = os.path.normpath(str(lib))
    toks = shlex.split(ld_env)
    for i, tok in enumerate(toks):
        if tok == "-rpath" and i + 1 < len(toks) and os.path.normpath(toks[i + 1]) == want:
            return True
        for pfx in ("-Wl,-rpath,", "-Wl,-rpath="):
            if tok.startswith(pfx) and os.path.normpath(tok[len(pfx) :]) == want:
                return True
    return False


### Probe whether the active C toolchain compiles (and optionally links) a test program
def _compilerProbe(compiler, compile_flags, link_flags=None, code="int main(void) { return 0; }\n"):
    with tempfile.TemporaryDirectory(prefix="hapla_probe_") as tmp:
        src = Path(tmp) / "probe.c"
        src.write_text(code, encoding="utf-8")
        try:
            objs = compiler.compile([str(src)], output_dir=tmp, extra_postargs=list(compile_flags))
            if link_flags is not None:
                compiler.link_executable(
                    objs,
                    str(Path(tmp) / "probe"),
                    extra_postargs=[*_probeLinkFlags(compiler), *link_flags],
                )
        except Exception:
            return False
    return True


### Probe whether the active C compiler defines a target preprocessor macro
def _definesMacro(compiler, name):
    return _compilerProbe(
        compiler,
        [],
        code=f"#ifndef {name}\n#error missing\n#endif\nint main(void) {{ return 0; }}\n",
    )


### Detect user-specified architecture flags in environment compiler flags
def _hasArchFlag():
    toks = shlex.split(_envFlags("CFLAGS", "CPPFLAGS", "CXXFLAGS", "ARCHFLAGS"))
    pfxs = ("-march=", "-mcpu=", "-tp=", "-mno-avx2", "-mno-avx512", "-mno-fma")
    return any(tok == "-arch" or tok.startswith(pfxs) for tok in toks)


### Check whether a macOS libomp prefix provides both header and library
def _hasLibomp(inc, lib):
    if not (inc / "omp.h").is_file():
        return False
    return any((lib / f"libomp.{ext}").is_file() for ext in ("dylib", "a", "tbd"))


### Locate HTSlib through its prefix, Conda/Python env, pkg-config, or standard paths
def htsFlags(ld_env=""):
    system = {
        "/usr/lib",
        "/usr/lib64",
        "/lib",
        "/lib64",
        "/usr/lib/x86_64-linux-gnu",
        "/usr/lib/aarch64-linux-gnu",
    }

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
        if any(lib.glob("libhts*")):
            pass
        elif any(lib64.glob("libhts*")):
            lib = lib64
        else:
            return None
        ld = [f"-L{lib}"]
        if str(lib) not in system and not _hasRpath(ld_env, lib):
            ld.append(f"-Wl,-rpath,{lib}")
        ld.append("-lhts")
        return [f"-I{root}/include"], ld

    explicit = os.environ.get("HTSLIB_PREFIX")
    if explicit:
        found = fromPrefix(explicit)
        if found is not None:
            return found
        raise RuntimeError(f"HTSLIB_PREFIX does not provide htslib/vcf.h and libhts: {explicit}")
    else:
        for prefix in dict.fromkeys(
            (os.environ.get("PREFIX"), sys.prefix, sys.base_prefix, os.environ.get("CONDA_PREFIX"))
        ):
            if not prefix or os.path.abspath(prefix) == "/usr":
                continue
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
                if v.startswith("-L")
                and v[2:]
                and os.path.abspath(v[2:]) not in system
                and not _hasRpath(ld_env, os.path.abspath(v[2:]))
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


### Configure compiler-specific SIMD, OpenMP, and library flags at build time
class BuildExt(build_ext):
    # Probe toolchain capabilities for portable builds and opt-in local tuning
    def build_extensions(self):
        cc = ["-O3", "-fno-math-errno"]
        ld = ["-lm"]
        macros = []

        # Portable by default for heterogeneous HPC nodes. Opt in to local tuning.
        if os.environ.get("HAPLA_NATIVE") == "1" and not _hasArchFlag():
            order = (
                ("-mcpu=native", "-march=native")
                if platform.machine().lower() in ("arm64", "aarch64")
                else ("-march=native", "-mcpu=native")
            )
            for flag in order:
                if _compilerProbe(self.compiler, [flag]):
                    cc.append(flag)
                    break

        # Guard AVX-512 dispatch when compiling on older x86 toolchains
        comp_tokens = list(getattr(self.compiler, "compiler_so", ()) or ())
        for var in ("ARCHFLAGS", "CFLAGS", "CPPFLAGS"):
            comp_tokens.extend(shlex.split(os.environ.get(var, "")))
        comp_arches = set(_archTokens(comp_tokens))
        has_x86 = (
            "x86_64" in comp_arches
            or _definesMacro(self.compiler, "__x86_64__")
            or _definesMacro(self.compiler, "__i386__")
        )
        if has_x86:
            avx512_code = (
                "#if defined(__x86_64__) || defined(__i386__)\n"
                "#include <immintrin.h>\n"
                '__attribute__((target("avx512f,avx512bw,avx512dq,avx512vl,avx2,fma"), noinline))\n'
                "static int probe(const void *p) {\n"
                "    __m512i a = _mm512_loadu_si512(p);\n"
                "    __mmask64 m = _mm512_cmpneq_epu8_mask(a, _mm512_set1_epi8(1));\n"
                "    __m512i z = _mm512_maskz_loadu_epi8(m, p);\n"
                "    __m128i z16 = _mm_maskz_loadu_epi8((__mmask16)m, p);\n"
                "    __m512d d = _mm512_loadu_pd((const double *)p);\n"
                "    d = _mm512_mask3_fmadd_pd(d, d, d, (__mmask8)m);\n"
                "    __m256d h = _mm512_extractf64x4_pd(d, 1);\n"
                "    __mmask8 v = _mm256_cmple_epu32_mask(\n"
                "        _mm256_loadu_si256((const __m256i *)p), _mm256_set1_epi32(7));\n"
                "    unsigned rmax = _mm512_reduce_max_epu32(z);\n"
                "    unsigned long long rmin = _mm512_reduce_min_epu64(a);\n"
                "    double dmax = _mm512_reduce_max_pd(d);\n"
                "    return (int)(m & 1U) + (int)v + (int)(rmax & 1U) + (int)(rmin & 1ULL) +\n"
                "        _mm_cvtsi128_si32(z16) + (dmax > 0.0) +\n"
                "        (_mm_cvtsd_f64(_mm256_castpd256_pd128(h)) > 0);\n"
                "}\n"
                "int main(int argc, char **argv) { return probe(argv[0]) + argc; }\n"
                "#else\n"
                "int main(void) { return 0; }\n"
                "#endif\n"
            )
            if not _compilerProbe(self.compiler, cc, code=avx512_code):
                macros.append(("HAPLA_NO_AVX512", "1"))
            else:
                vpop_code = (
                    "#if defined(__x86_64__) || defined(__i386__)\n"
                    "#include <immintrin.h>\n"
                    '__attribute__((target("avx512f,avx512bw,avx512dq,avx512vl,'
                    'avx512vpopcntdq,avx2,fma,popcnt"), noinline))\n'
                    "static int probe(const void *p) {\n"
                    "    __m512i a = _mm512_loadu_si512(p);\n"
                    "    __m512i c = _mm512_popcnt_epi64(a);\n"
                    "    return _mm_cvtsi128_si32(_mm512_castsi512_si128(c));\n"
                    "}\n"
                    "int main(int argc, char **argv) { return probe(argv[0]) + argc; }\n"
                    "#else\n"
                    "int main(void) { return 0; }\n"
                    "#endif\n"
                )
                if not _compilerProbe(self.compiler, cc, code=vpop_code):
                    macros.append(("HAPLA_NO_AVX512_POPCNT", "1"))

        ld_env = " ".join(
            (
                os.environ.get("LDSHARED") or sysconfig.get_config_var("LDSHARED") or "",
                os.environ.get("LDFLAGS") or "",
            )
        )
        if sys.platform == "darwin" and _definesMacro(self.compiler, "__clang__"):
            omp_code = "#include <omp.h>\nint main(void) { return omp_get_max_threads(); }\n"
            apple = _definesMacro(self.compiler, "__apple_build_version__")
            explicit = os.environ.get("LIBOMP_PREFIX")
            if (
                not explicit
                and not apple
                and _compilerProbe(
                    self.compiler, [*cc, "-fopenmp"], [*ld, "-fopenmp"], code=omp_code
                )
            ):
                omp_cc, omp_ld = ["-fopenmp"], ["-fopenmp"]
                lib = None
                exe = list(getattr(self.compiler, "compiler_so", ()) or ())[:1]
                if exe:
                    try:
                        found = subprocess.check_output(
                            [*exe, "-fopenmp", "--print-file-name=libomp.dylib"],
                            text=True,
                            stderr=subprocess.DEVNULL,
                        ).strip()
                    except (FileNotFoundError, subprocess.CalledProcessError, OSError):
                        found = ""
                    if found and Path(found).is_file():
                        lib = Path(os.path.normpath(found)).parent
                    else:
                        bin_path = shutil.which(exe[0]) or exe[0]
                        cand = Path(bin_path).resolve().parent.parent / "lib"
                        if (cand / "libomp.dylib").is_file():
                            lib = cand
                if lib is not None and str(lib) != "/usr/lib" and not _hasRpath(ld_env, lib):
                    omp_ld.append(f"-Wl,-rpath,{lib}")
            else:
                omp_cc, omp_ld = ["-Xpreprocessor", "-fopenmp"], ["-lomp"]

                def tryLibomp(inc, lib):
                    if not _hasLibomp(inc, lib) or not _compilerProbe(
                        self.compiler,
                        [*cc, *omp_cc, f"-I{inc}"],
                        [*ld, *omp_ld, f"-L{lib}"],
                        code=omp_code,
                    ):
                        return False
                    omp_cc.append(f"-I{inc}")
                    omp_ld.append(f"-L{lib}")
                    if not _hasRpath(ld_env, lib):
                        omp_ld.append(f"-Wl,-rpath,{lib}")
                    return True

                if explicit:
                    root = Path(os.path.abspath(explicit))
                    if not tryLibomp(root / "include", root / "lib"):
                        raise RuntimeError(
                            f"LIBOMP_PREFIX does not provide a linkable omp.h and libomp: "
                            f"{explicit}"
                        )
                else:
                    user_env = _envFlags("CFLAGS", "CPPFLAGS", "LDFLAGS")
                    has_user = "-I" in user_env or "-L" in user_env
                    if not (
                        has_user
                        and _compilerProbe(
                            self.compiler, [*cc, *omp_cc], [*ld, *omp_ld], code=omp_code
                        )
                    ):
                        arches = set(
                            _archTokens(shlex.split(_envFlags("ARCHFLAGS", "CFLAGS", "CPPFLAGS")))
                        )
                        if "x86_64" in arches and "arm64" not in arches:
                            target_x86 = True
                        elif "arm64" in arches and "x86_64" not in arches:
                            target_x86 = False
                        else:
                            target_x86 = platform.machine() == "x86_64"
                        brew = (
                            ("/usr/local/opt/libomp", "/opt/homebrew/opt/libomp")
                            if target_x86
                            else ("/opt/homebrew/opt/libomp", "/usr/local/opt/libomp")
                        )
                        prefixes = [
                            os.environ.get("PREFIX"),
                            sys.prefix,
                            sys.base_prefix,
                            os.environ.get("CONDA_PREFIX"),
                            *brew,
                        ]
                        dirs = list(
                            dict.fromkeys(
                                (Path(p) / "include", Path(p) / "lib") for p in prefixes if p
                            )
                        )
                        dirs.append(
                            (Path("/opt/local/include/libomp"), Path("/opt/local/lib/libomp"))
                        )
                        if not any(tryLibomp(inc, lib) for inc, lib in dirs) and (
                            has_user
                            or not _compilerProbe(
                                self.compiler, [*cc, *omp_cc], [*ld, *omp_ld], code=omp_code
                            )
                        ):
                            raise RuntimeError(
                                "OpenMP (libomp) not found. Install libomp (Homebrew/Conda) "
                                "or set LIBOMP_PREFIX to its installation prefix."
                            )
        else:
            omp_cc, omp_ld = ["-fopenmp"], ["-fopenmp"]

        hts_cc, hts_ld = htsFlags(" ".join((ld_env, *omp_ld)))
        for ext in self.extensions:
            name = ext.name.rsplit(".", 1)[-1]
            cargs, largs = cc.copy(), ld.copy()
            if name == "vcf_cy":
                cargs += hts_cc + omp_cc
                largs += hts_ld + omp_ld
            elif name != "packed_cy":
                cargs += omp_cc
                largs += omp_ld
            ext.define_macros = list(ext.define_macros) + macros
            ext.extra_compile_args = cargs
            ext.extra_link_args = largs
        super().build_extensions()


### Declare the native Cython extensions
def extensions():
    return [
        Extension(
            f"hapla.{name}",
            [f"hapla/{name}.pyx"],
            include_dirs=[np.get_include()],
            define_macros=[("NPY_NO_DEPRECATED_API", "NPY_1_7_API_VERSION")],
        )
        for name in (
            "admix_cy",
            "local_cy",
            "eval_cy",
            "vcf_cy",
            "packed_cy",
            "struct_cy",
            "sharing_cy",
        )
    ]


setup(ext_modules=cythonize(extensions(), language_level=3), cmdclass={"build_ext": BuildExt})
