r"""Compress, verify, and restore lossless NumPy archives of experiment folders.

Run from the repository root. With no arguments, compress both configured Rowan
folders and verify the archives. Restore extracts into a sibling restored folder.

    py patcherbot\utils\npz_archive.py
    py patcherbot\utils\npz_archive.py restore
    py patcherbot\utils\npz_archive.py verify

You can also select individual inputs:
    py patcherbot\utils\npz_archive.py compress "H:\path\to\experiment"
    py patcherbot\utils\npz_archive.py restore "H:\path\to\experiment.npz"
    py patcherbot\utils\npz_archive.py verify "H:\path\to\experiment"
"""

import ast
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
import hashlib
import json
import os
from pathlib import Path, PureWindowsPath
import re
import stat
import struct
import sys
import tempfile
import zipfile


BACKUP = Path(r"H:\EphysDataBackup")
EXPERIMENTS = (BACKUP / "Rowan_APP_TAU_exp", BACKUP / "Rowan_GFP_TAU_exp")
CHUNK_SIZE = 1024 * 1024
PROGRESS_INTERVAL = 1024**3
MANIFEST = "__manifest__.npy"


@contextmanager
def open_payload(zf, member_name, size=None):
    """Open a 1-D uint8 NPY member, leaving the stream at its data bytes."""
    info = zf.getinfo(member_name)
    with zf.open(info) as stream:
        magic = stream.read(8)
        if magic not in (b"\x93NUMPY\x01\x00", b"\x93NUMPY\x02\x00"):
            raise ValueError(f"Unsupported NPY header in {member_name}")
        width = 2 if magic[6] == 1 else 4
        length_bytes = stream.read(width)
        length = int.from_bytes(length_bytes, "little")
        if len(length_bytes) != width or not 0 < length <= 10000:
            raise ValueError(f"Invalid NPY header length in {member_name}")
        raw_header = stream.read(length)
        if len(raw_header) != length or not raw_header.endswith(b"\n"):
            raise ValueError(f"Incomplete NPY header in {member_name}")
        header = ast.literal_eval(raw_header.decode("ascii").strip())
        if not isinstance(header, dict) or set(header) != {"descr", "shape", "fortran_order"}:
            raise ValueError(f"Invalid NPY fields in {member_name}")
        shape = header["shape"]
        if (header["descr"] != "|u1" or header["fortran_order"] is not False
                or not isinstance(shape, tuple) or len(shape) != 1
                or type(shape[0]) is not int or shape[0] < 0):
            raise ValueError(f"Expected a one-dimensional byte array in {member_name}")
        if info.file_size != 8 + width + length + shape[0] or (size is not None and size != shape[0]):
            raise ValueError(f"Incorrect payload length in {member_name}")
        yield stream


def _check_path(path):
    if not isinstance(path, str):
        raise ValueError("Expected a relative path string")
    for part in path.split("/"):
        if (not part or part in {".", ".."} or part.endswith((".", " "))
                or re.search(r'[\x00-\x1f<>:"\\|?*]', part) or PureWindowsPath(part).is_reserved()):
            raise ValueError(f"Unsafe or invalid archive path: {path!r}")


def read_manifest(zf):
    """Check the archive inventory and return its manifest."""
    with open_payload(zf, MANIFEST) as stream:
        manifest = json.loads(stream.read().decode("utf-8"))
    if not isinstance(manifest, dict) or type(manifest.get("version")) is not int or manifest["version"] != 1:
        raise ValueError("Unsupported archive manifest version")
    root = manifest.get("root")
    _check_path(root)
    if "/" in root:
        raise ValueError("Expected one experiment root name")
    dirs, files = manifest.get("directories"), manifest.get("files")
    if not isinstance(dirs, list) or not isinstance(files, list):
        raise ValueError("Missing directory or file inventory")
    paths = list(dirs)
    members = {MANIFEST}
    for record in files:
        if (not isinstance(record, dict) or type(record.get("size")) is not int
                or record["size"] < 0 or not isinstance(record.get("sha256"), str)
                or not re.fullmatch(r"[0-9a-f]{64}", record["sha256"])):
            raise ValueError("Invalid file record in manifest")
        path = record.get("path")
        _check_path(path)
        paths.append(path)
        members.add(f"files/{path}.npy")
    seen = set()
    for path in paths:
        _check_path(path)
        key = path.casefold()
        if key in seen:
            raise ValueError(f"Duplicate path in manifest: {path!r}")
        seen.add(key)
    directories = set(dirs)
    for path in paths:
        parent = path.rpartition("/")[0]
        if parent and parent not in directories:
            raise ValueError(f"Missing parent directory for {path!r}")
    names = zf.namelist()
    if len(names) != len(members) or set(names) != members:
        raise ValueError("Archive entries differ from the manifest")
    return manifest


def restore_archive(archive: Path, destination: Path):
    """Restore to a new directory, publishing it after every file passes SHA-256."""
    destination = Path(destination).absolute()
    if os.path.lexists(destination):
        raise FileExistsError(destination)
    with zipfile.ZipFile(archive) as zf:
        manifest = read_manifest(zf)
        destination.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(prefix=".npz-restore-", dir=destination.parent) as work:
            staging = Path(work) / "restored"
            staging.mkdir()
            for directory in manifest["directories"]:
                (staging / directory).mkdir(parents=True, exist_ok=True)
            for record in manifest["files"]:
                path = record["path"]
                digest = hashlib.sha256()
                with open_payload(zf, f"files/{path}.npy", record["size"]) as source:
                    with (staging / path).open("xb") as target:
                        while chunk := source.read(CHUNK_SIZE):
                            target.write(chunk)
                            digest.update(chunk)
                if digest.hexdigest() != record["sha256"]:
                    raise ValueError(f"SHA-256 mismatch for {path!r}")
            if os.path.lexists(destination):
                raise FileExistsError(destination)
            staging.rename(destination)


def _stamp(info):
    return info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns


def _inventory(root):
    """Take an ordered snapshot and surface inaccessible or unsupported entries."""
    directories = []
    files = {}

    def walk(folder):
        for path in sorted(folder.iterdir()):
            info = path.lstat()
            relative = path.relative_to(root).as_posix()
            if stat.S_ISLNK(info.st_mode) or getattr(info, "st_file_attributes", 0) & 0x400:
                raise ValueError(f"Linked or reparse-point entry: {path}")
            if stat.S_ISDIR(info.st_mode):
                directories.append(relative)
                walk(path)
            elif stat.S_ISREG(info.st_mode):
                files[relative] = _stamp(info)
            else:
                raise ValueError(f"Unsupported file type: {path}")

    walk(root)
    return directories, files


def _npy_header(size):
    # NPY 1.0 uses a 10-byte prefix, a padded ASCII dictionary and a final LF.
    header = f"{{'descr': '|u1', 'fortran_order': False, 'shape': ({size},), }}".encode("ascii")
    header += b" " * (-(10 + len(header) + 1) % 64) + b"\n"
    return b"\x93NUMPY\x01\x00" + struct.pack("<H", len(header)) + header


def _transfer(stream, output=None):
    digest = hashlib.sha256()
    count = 0
    while block := stream.read(CHUNK_SIZE):
        if output is not None:
            output.write(block)
        digest.update(block)
        count += len(block)
    return count, digest.hexdigest()


def _read_source(path, stamp, output=None):
    with path.open("rb") as source:
        if _stamp(os.fstat(source.fileno())) != stamp:
            raise OSError(f"File changed before reading: {path}")
        size, digest = _transfer(source, output)
        if size != stamp[2] or _stamp(os.fstat(source.fileno())) != stamp:
            raise OSError(f"File changed while reading: {path}")
    return digest


def _progress(operation, name, previous, done, total):
    if previous // PROGRESS_INTERVAL < done // PROGRESS_INTERVAL or done == total:
        print(f"{operation} {name}: {done / 1024**3:.2f}/{total / 1024**3:.2f} GiB", flush=True)


def write_archive(source, archive):
    """Create a new ZIP64 NPZ file. Publish it only after every input was read."""
    source = Path(source).resolve(strict=True)
    archive = Path(archive).resolve()
    if archive == source or source in archive.parents:
        raise ValueError("Place the archive outside the source tree")
    if archive.exists():
        raise FileExistsError(archive)
    directories, files = _inventory(source)
    total = sum(stamp[2] for stamp in files.values())
    manifest = {"version": 1, "root": source.name, "directories": directories, "files": []}
    archive.parent.mkdir(parents=True, exist_ok=True)
    handle = tempfile.NamedTemporaryFile(
        dir=archive.parent, prefix=archive.name + ".", suffix=".partial", delete=False
    )
    partial = Path(handle.name)
    try:
        with handle:
            with zipfile.ZipFile(handle, "w", zipfile.ZIP_DEFLATED, compresslevel=1) as bundle:
                done = 0
                for name, stamp in files.items():
                    with bundle.open(f"files/{name}.npy", "w", force_zip64=True) as output:
                        output.write(_npy_header(stamp[2]))
                        digest = _read_source(source / name, stamp, output)
                    manifest["files"].append({"path": name, "size": stamp[2], "sha256": digest})
                    _progress("Compressed", source.name, done, done + stamp[2], total)
                    done += stamp[2]
                contents = json.dumps(manifest, separators=(",", ":")).encode("utf-8")
                bundle.writestr("__manifest__.npy", _npy_header(len(contents)) + contents)
            handle.flush()
            os.fsync(handle.fileno())
        if _inventory(source) != (directories, files):
            raise OSError(f"Source tree changed while archiving: {source}")
        if os.name == "nt":
            os.rename(partial, archive)  # Windows refuses an existing destination.
        else:
            os.link(partial, archive)  # Atomic creation without replacing another archive.
    finally:
        partial.unlink(missing_ok=True)


def verify_archive(source, archive):
    """Compare path sets, file sizes and SHA-256 of source and archived bytes."""
    source = Path(source).resolve(strict=True)
    directories, files = _inventory(source)
    total = sum(stamp[2] for stamp in files.values())
    with zipfile.ZipFile(archive) as bundle:
        manifest = read_manifest(bundle)
        records = {record["path"]: record for record in manifest["files"]}
        if (source.name != manifest["root"] or set(manifest["directories"]) != set(directories)
                or records.keys() != files.keys()):
            raise ValueError(f"Archive paths differ from source tree: {source}")
        done = 0
        for name, stamp in files.items():
            record = records[name]
            if record["size"] != stamp[2]:
                raise ValueError(f"File size mismatch: {name}")
            with open_payload(bundle, f"files/{name}.npy", stamp[2]) as payload:
                size, digest = _transfer(payload)
            if (size != stamp[2] or digest != record["sha256"]
                    or digest != _read_source(source / name, stamp)):
                raise ValueError(f"File contents differ: {name}")
            _progress("Verified", source.name, done, done + size, total)
            done += size
    if _inventory(source) != (directories, files):
        raise OSError(f"Source tree changed while verifying: {source}")


def process_path(path, mode):
    if mode == "restore":
        with zipfile.ZipFile(path) as bundle:
            root = read_manifest(bundle)["root"]
        target = path.parent / "restored" / root
        print(f"Restoring {path} to {target}", flush=True)
        restore_archive(path, target)
        print(f"Restored {target}", flush=True)
        return

    archive = path.parent / (path.name + ".npz")
    if mode == "compress":
        if archive.exists():
            print(f"Archive already exists: {archive}. Use verify to check it.", flush=True)
            return
        print(f"Compressing {path}", flush=True)
        write_archive(path, archive)
    print(f"Verifying {archive} against {path}", flush=True)
    verify_archive(path, archive)
    print(f"Verified {archive} ({archive.stat().st_size:,} bytes)", flush=True)


def main(arguments):
    mode, *inputs = arguments or ["compress"]
    if mode in ("-h", "--help"):
        print(__doc__)
        return
    if mode == "decompress":
        mode = "restore"
    if mode not in ("compress", "verify", "restore"):
        raise SystemExit(__doc__)
    if inputs:
        paths = [Path(value) for value in inputs]
    elif mode == "restore":
        paths = [path.with_name(path.name + ".npz") for path in EXPERIMENTS]
    else:
        paths = EXPERIMENTS
    with ThreadPoolExecutor(max_workers=2) as workers:
        jobs = [workers.submit(process_path, path, mode) for path in paths]
        for job in jobs:
            job.result()


if __name__ == "__main__":
    main(sys.argv[1:])
