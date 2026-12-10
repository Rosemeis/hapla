"""Hapla 1.x binary boundaries. Analyses from earlier versions must be rerun."""

__author__ = "Jonas Meisner"

import lzma
import warnings
import zlib
from contextlib import nullcontext
from hashlib import sha256
from pathlib import Path

import numpy as np

MAX_CLUSTERS = 255
MAGIC = b"HAPLA\x01\r\n"


### Resolve an ordered path list or read one from a file
def readPaths(pth=None, values=None):
    if (pth is None) == (values is None):
        raise ValueError("Provide exactly one path list or filelist")
    if values is None:
        text = Path(pth).read_text(encoding="utf-8-sig")
        paths = [s.strip() for s in text.splitlines() if s.strip()]
    else:
        paths = [values] if isinstance(values, (str, Path)) else list(values)
    if not paths or any(not str(p).strip() for p in paths):
        raise ValueError(f"Input list is empty: {pth if pth is not None else values}")
    return paths


### Read one sample ID per line, preserving order
def readIds(pth):
    text = Path(pth).read_text(encoding="utf-8-sig")
    ids = text.splitlines()
    if not ids or text.split() != ids:
        raise ValueError("Sample file must contain one nonempty ID per line, without whitespace")
    return np.asarray(ids, dtype=np.str_)


### Read a whitespace-delimited float64 matrix using the native parallel parser
def readMatrix(pth, ndmin=2):
    if ndmin not in (0, 1, 2):
        raise ValueError(f"Illegal value of ndmin keyword: {ndmin}")
    if hasattr(pth, "read") or str(pth).lower().endswith((".gz", ".bz2", ".xz", ".lzma")):
        try:
            with warnings.catch_warnings():
                warnings.filterwarnings("ignore", message="loadtxt: input contained no data")
                return np.loadtxt(pth, dtype=np.float64, ndmin=ndmin, encoding="utf-8-sig")
        except (EOFError, zlib.error, lzma.LZMAError) as err:
            raise OSError(f"Invalid or truncated compressed matrix: {pth}") from err
    from hapla import struct_cy as cy

    try:
        raw = np.fromfile(pth, dtype=np.uint8)
    except OSError:
        with open(pth, "rb") as src:
            raw = np.frombuffer(src.read(), dtype=np.uint8)
    if raw.size >= 3 and raw[0] == 0xEF and raw[1] == 0xBB and raw[2] == 0xBF:
        raw = raw[3:]
    return cy.parseMatrix(raw, ndmin)


### Read and normalize one ancestry simplex per sample
def readQ(pth, N, minimum=1, maximum=255):
    Q = readMatrix(pth, ndmin=2)
    K = Q.shape[1]
    if (
        Q.shape[0] != N
        or K < minimum
        or (maximum is not None and K > maximum)
        or not np.all(np.isfinite(Q))
        or np.any(Q < 0)
    ):
        raise ValueError("Q dimensions or finite nonnegative ancestry proportions do not match")
    sums = Q.sum(axis=1, keepdims=True)
    if not np.allclose(sums, 1, rtol=0, atol=1e-5):
        raise ValueError("Q rows must sum to one")
    Q /= sums
    return Q


### Format numeric matrices in bounded blocks with the existing text precision
def writeMatrix(path, X, fmt="%.10g"):
    X = np.asarray(X)
    if X.ndim == 1:
        X = X[:, None]
    if X.ndim != 2 or np.iscomplexobj(X):
        raise ValueError("Numeric output requires a real vector or matrix")
    if fmt == "%.10g" and np.issubdtype(X.dtype, np.floating) and not hasattr(path, "write"):
        from hapla import struct_cy as cy

        chunk = max(1, 65536 // max(1, X.shape[1]))
        with open(path, "wb", buffering=1024**2) as dst:
            for beg in range(0, len(X), chunk):
                block = np.ascontiguousarray(X[beg : beg + chunk], dtype=np.float64)
                dst.write(cy.formatMatrix(block))
        return
    row = " ".join([fmt] * X.shape[1]) + "\n"
    chunk = max(1, 8192 // max(1, X.shape[1]))
    with nullcontext(path) if hasattr(path, "write") else open(path, "w", encoding="utf-8") as dst:
        for beg in range(0, len(X), chunk):
            block = X[beg : beg + chunk]
            dst.write((row * len(block)) % tuple(block.flat))


### Check the sample sidecar when reading a saved Hapla Q matrix
def checkQIds(pth, ids):
    path = Path(pth)
    side = path.with_suffix(".ids") if path.suffix == ".Q" else None
    if side is None or not side.is_file():
        return None
    if not np.array_equal(readIds(side), ids):
        raise ValueError("Q sample IDs differ from cluster sample order")
    return side


### Read six exact window fields before passing counts to native kernels
def readWindows(pfx):
    rows = []
    with open(f"{pfx}.win", encoding="utf-8-sig") as src:
        for line in src:
            if not line.strip() or line.startswith("#"):
                continue
            fields = line.split()
            if len(fields) != 6:
                raise ValueError("Window metadata requires six fields per row")
            chrom, beg, end, length, size, count = fields[0], *map(int, fields[1:])
            if beg < 1 or end < beg or length != end - beg or size < 1 or not 0 <= count <= 255:
                raise ValueError(
                    "Invalid window coordinates, size, or cluster count (expected 0..255)"
                )
            rows.append((chrom, beg, end, length, size, count))
    if not rows:
        raise ValueError("Window metadata is empty")
    return rows


### Resolve sample subsets in Q order for evaluation and input order for fitting
def sampleIndices(ids, pth, *, ordered=False):
    keep = readIds(pth)
    index = {s: i for i, s in enumerate(ids)}
    if len(set(keep.tolist())) != len(keep):
        raise ValueError("Sample list contains duplicate IDs")
    if any(s not in index for s in keep):
        raise ValueError("Sample list contains IDs absent from the input")
    idx = np.array([index[s] for s in keep], dtype=np.uint32)
    return idx if ordered else np.sort(idx)


### Collect chromosome metadata without repeatedly growing NumPy arrays
def readMetadata(pfx, files=None, *, likes=False, meta=None):
    paths = readPaths(files, pfx)
    ids, ids_bytes, counts = None, None, []
    for pth in paths:
        for sfx in (".bca", ".ids", ".win") + ((".blk",) if likes else ()):
            if not Path(f"{pth}{sfx}").is_file():
                raise ValueError(f"{sfx[1:]} file doesn't exist: {pth}{sfx}")
        raw_ids = Path(f"{pth}.ids").read_bytes()
        if ids is None:
            ids = readIds(f"{pth}.ids")
            if len(set(ids.tolist())) != len(ids):
                raise ValueError("Sample IDs must be nonempty and unique")
            ids_bytes = raw_ids
        elif raw_ids != ids_bytes:
            cur = readIds(f"{pth}.ids")
            if len(set(cur.tolist())) != len(cur):
                raise ValueError("Sample IDs must be nonempty and unique")
            if not np.array_equal(ids, cur):
                raise ValueError("Samples do not match across files!")
        rows = readWindows(pth)
        counts.append(np.array([r[5] for r in rows], dtype=np.uint32))
        if meta is not None:
            meta.append(rows)
    return paths, ids, np.concatenate(counts), np.array([len(k) for k in counts], np.uint32)


### Reject incompatible binary headers before reading payloads
def readHeader(handle):
    if handle.read(len(MAGIC)) != MAGIC:
        raise ValueError(
            f"Not a Hapla 1.x file: {handle.name}. Analyses from versions before 1.0.0 "
            "are incompatible. Rerun clustering and downstream analyses with Hapla 1.0.0+."
        )


### Map assignments after checking their header and exact payload dimensions
def mapLabels(pfx, W, N):
    W, N = int(W), int(N)
    pth = Path(f"{pfx}.bca")
    with pth.open("rb") as src:
        readHeader(src)
    if W < 1 or N < 1 or pth.stat().st_size != len(MAGIC) + W * 2 * N:
        raise ValueError("Assignment payload does not match the window and sample metadata")
    return np.memmap(pth, mode="r", dtype=np.uint8, offset=len(MAGIC), shape=(W, 2 * N))


### Map reference medians for each prediction kernel to validate its slice
def readMedians(prefix, K, sizes):
    counts = np.asarray(K, dtype=np.int64).reshape(-1)
    widths = np.asarray(sizes, dtype=np.int64).reshape(-1)
    path = Path(f"{prefix}.bcm")
    with path.open("rb") as handle:
        readHeader(handle)
    if counts.shape != widths.shape or np.any(widths < 1) or np.any(counts < 0):
        raise ValueError("Invalid median metadata")
    if np.any(counts > MAX_CLUSTERS):
        raise ValueError("Cluster count exceeds the median format's limit")
    size = sum(int(k) * int(b) for k, b in zip(counts, widths))
    if path.stat().st_size != len(MAGIC) + size:
        raise ValueError("Invalid binary median payload dimensions")
    return (
        np.memmap(path, mode="r", dtype=np.uint8, offset=len(MAGIC), shape=(size,))
        if size
        else np.empty(0, np.uint8)
    )


### Declare the cluster or prediction output set
def outputSuffixes(medians, plink):
    out = [".bca", ".ids", ".win", ".ref", ".log"]
    if medians:
        out += [".bcm", ".blk", ".wix", ".sites"]
    if plink:
        out += [".bed", ".bim", ".fam"]
    return out


### Accumulate SHA-256 digests on write without rereading outputs from disk
class HashingWriter:
    ### Wrap an open binary stream with a running SHA-256 digest
    def __init__(self, handle):
        self._handle = handle
        self._hash = sha256()

    ### Hash and forward one byte or UTF-8 chunk to the underlying handle
    def write(self, data):
        if isinstance(data, str):
            data = data.encode("utf-8")
        self._hash.update(data)
        return self._handle.write(data)

    ### Return the raw SHA-256 digest of all written bytes
    def digest(self):
        return self._hash.digest()

    ### Return the hexadecimal SHA-256 digest of all written bytes
    def hexdigest(self):
        return self._hash.hexdigest()


### Open buffered outputs and write shared sample metadata and headers
def openOutputs(stack, out, ids, dup=False, *, hashes=None):
    ids_bytes = "".join(f"{s}\n" for s in ids).encode("utf-8")
    out[".ids"].write_bytes(ids_bytes)
    if hashes is not None:
        hashes[".ids"] = sha256(ids_bytes).hexdigest()
    if ".fam" in out:
        out[".fam"].write_text(
            "".join(f"{s if dup else '0'}\t{s}\t0\t0\t0\t-9\n" for s in ids), encoding="utf-8"
        )
    hashed = {".bca", ".win", ".bcm", ".wix", ".sites"} if hashes is not None else ()
    files = {}
    for s, p in out.items():
        if s in (".ids", ".fam", ".log", ".ref"):
            continue
        binary = s in (".bca", ".bcm", ".blk", ".bed", ".sites") or s in hashed
        handle = stack.enter_context(
            p.open("wb", buffering=1024**2)
            if binary
            else p.open("w", buffering=1024**2, encoding="utf-8")
        )
        if s in hashed:
            handle = HashingWriter(handle)
            hashes[s] = handle
        files[s] = handle
    for s in (".bca", ".bcm", ".blk", ".sites"):
        if s in files:
            files[s].write(MAGIC)
    if ".bed" in files:
        files[".bed"].write(bytes((108, 27, 1)))
    files[".win"].write("#CHROM\tSTART\tEND\tLENGTH\tSIZE\tK\n")
    return files


### Write one window and optional PLINK cluster dosages
def writeWindow(files, meta, z, K, w, bed=None):
    _, chrom, beg, end, B = meta
    files[".bca"].write(z)
    files[".win"].write(f"{chrom}\t{beg}\t{end}\t{end - beg}\t{B}\t{K}\n")
    if ".bed" in files:
        if bed is None:
            from hapla import packed_cy

            bed = packed_cy.plinkWindow(z, K)
        files[".bed"].write(bed)
        if K:
            pre = f"{chrom}\t{chrom}_W{w}_K"
            suf = f"_B{B}\t0\t{beg}\tK\t0\n"
            files[".bim"].write("".join([f"{pre}{k}{suf}" for k in range(1, K + 1)]))
