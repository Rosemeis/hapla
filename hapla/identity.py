"""Bind assignment bundles and projection models to ordered cluster definitions."""

__author__ = "Jonas Meisner"

from concurrent.futures import ThreadPoolExecutor
from hashlib import file_digest, sha256
from pathlib import Path
from threading import Lock


### Hash multiple files within the thread budget (main thread shares the work)
def _hashMany(paths, threads=1):
    n = len(paths)
    workers = min(n, max(1, int(threads)))
    if workers <= 1:
        return [fileHash(p) for p in paths]

    def _size(i):
        try:
            return Path(paths[i]).stat().st_size
        except OSError:
            return 0

    order = sorted(range(n), key=_size, reverse=True)
    out = [None] * n
    pos, stop = 0, False
    lock = Lock()

    def _worker():
        nonlocal pos, stop
        while True:
            with lock:
                if stop or pos >= n:
                    return
                idx = order[pos]
                pos += 1
            try:
                out[idx] = fileHash(paths[idx])
            except BaseException:
                with lock:
                    stop = True
                raise

    with ThreadPoolExecutor(max_workers=workers - 1) as pool:
        futs = [pool.submit(_worker) for _ in range(workers - 1)]
        try:
            _worker()
            for fut in futs:
                fut.result()
            return out
        except BaseException:
            with lock:
                stop = True
            for fut in futs:
                fut.cancel()
            raise


### Hash files in bounded blocks without expanding genotype or loading arrays
def fileHash(pth):
    with Path(pth).open("rb") as src:
        return file_digest(src, "sha256").hexdigest()


### Read a versioned table of identity fields and file hashes
def readRecord(pth, kind):
    if not Path(pth).is_file():
        raise ValueError(f"Missing identity metadata: {pth}. Regenerate clusters or the PCA model")
    rows = Path(pth).read_text(encoding="utf-8").splitlines()
    if not rows or rows[0] != f"#HAPLA {kind} 1":
        raise ValueError(f"Invalid identity metadata: {pth}")
    obj = {}
    for line in rows[1:]:
        row = line.split()
        if len(row) != 2 or row[0] in obj:
            raise ValueError(f"Invalid identity metadata: {pth}")
        obj[row[0]] = row[1]
    return obj


### Write compact identity metadata without paths or sample-dependent feature keys
def writeRecord(pth, kind, obj):
    Path(pth).write_text(
        f"#HAPLA {kind} 1\n" + "".join(f"{k}\t{v}\n" for k, v in obj.items()), encoding="utf-8"
    )


### Check each file against its recorded hash
def checkFiles(
    pfx,
    obj,
    sfxs,
    hint="Generate the reference with --medians or regenerate the bundle",
    *,
    threads=1,
):
    sfxs = tuple(sfxs)
    paths = []
    for s in sfxs:
        pth = Path(f"{pfx}{s}")
        if s not in obj:
            raise ValueError(f"Identity metadata is missing {s} for {pfx}. {hint}")
        if not pth.is_file():
            raise ValueError(f"Missing required file for identity metadata: {pth}")
        paths.append(pth)
    for s, pth, digest in zip(sfxs, paths, _hashMany(paths, threads), strict=True):
        if obj[s] != digest:
            raise ValueError(f"File does not match its identity metadata: {pth}")


### Preserve reference identity while binding each query's own assignments and IDs
def writeIdentity(out, ref, windows, K, hashes=None):
    obj = dict(reference=ref, windows=int(windows), clusters=int(K))
    for s in (".bca", ".ids", ".win", ".bcm", ".wix", ".sites"):
        if s in out:
            v = hashes[s] if hashes is not None and s in hashes else fileHash(out[s])
            obj[s] = v if isinstance(v, str) else v.hexdigest()
    writeRecord(out[".ref"], "REF", obj)


### Validate reference dimensions and assignment files
def readIdentity(pfx, sfxs, *, threads=1):
    obj = readRecord(f"{pfx}.ref", "REF")
    try:
        ref = obj["reference"]
        obj["windows"], obj["clusters"] = int(obj["windows"]), int(obj["clusters"])
        if (
            len(ref) != 64
            or any(c not in "0123456789abcdef" for c in ref)
            or obj["windows"] < 1
            or obj["clusters"] < 0
        ):
            raise ValueError
    except (KeyError, ValueError) as exc:
        raise ValueError("Invalid cluster reference identity") from exc
    checkFiles(pfx, obj, sfxs, threads=threads)
    return obj


### Compare references in file order, independently of the query sample set
def featureKeys(paths, counts, sizes, *, threads=1):
    import numpy as np

    sfxs = (".bca", ".ids", ".win")
    objs, files, check_meta = [], [], []
    for pfx in paths:
        obj = readRecord(f"{pfx}.ref", "REF")
        try:
            ref = obj["reference"]
            obj["windows"], obj["clusters"] = int(obj["windows"]), int(obj["clusters"])
            if (
                len(ref) != 64
                or any(c not in "0123456789abcdef" for c in ref)
                or obj["windows"] < 1
                or obj["clusters"] < 0
            ):
                raise ValueError
        except (KeyError, ValueError) as exc:
            raise ValueError("Invalid cluster reference identity") from exc
        for s in sfxs:
            pth = Path(f"{pfx}{s}")
            if s not in obj:
                raise ValueError(
                    f"Identity metadata is missing {s} for {pfx}. "
                    "Generate the reference with --medians or regenerate the bundle"
                )
            if not pth.is_file():
                raise ValueError(f"Missing required file for identity metadata: {pth}")
            files.append(pth)
            check_meta.append((obj[s], pth))
        objs.append(obj)
    for (want, pth), got in zip(check_meta, _hashMany(files, threads)):
        if want != got:
            raise ValueError(f"File does not match its identity metadata: {pth}")
    keys, start = [], 0
    for obj, size in zip(objs, sizes, strict=True):
        end = start + int(size)
        if obj["windows"] != int(size) or obj["clusters"] != int(
            counts[start:end].sum(dtype=np.uint64)
        ):
            raise ValueError("Cluster identity dimensions do not match the window metadata")
        keys.append(f"{obj['reference']} {obj['windows']} {obj['clusters']} {obj['.win']}")
        start = end
    return keys


### All projection parameters belong to one published model generation
def writeModel(out, keys, hashes=None):
    obj = dict(features=sha256("\n".join(keys).encode()).hexdigest())
    for s in (".freq", ".load", ".val"):
        v = hashes[s] if hashes is not None and s in hashes else fileHash(out[s])
        obj[s] = v if isinstance(v, str) else v.hexdigest()
    writeRecord(out[".pca"], "PCA", obj)


### Match the ordered references and saved projection parameters
def checkModel(pfx, keys, *, threads=1):
    obj = readRecord(f"{pfx}.pca", "PCA")
    if obj.get("features") != sha256("\n".join(keys).encode()).hexdigest():
        raise ValueError("Ordered cluster references do not match the PCA model")
    checkFiles(
        pfx,
        obj,
        (".freq", ".load", ".val"),
        hint="Regenerate the PCA model with --loadings",
        threads=threads,
    )
