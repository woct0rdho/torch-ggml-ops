"""Unified content-addressed builder for HIP (MMQ + MMB) and GGTensile kernels.

Build targets:
- `--target public`: build/reuse the public wheel bundle, sync
  `torch_ggml_ops/kernels/gfx1151/`, and emit `csrc/generated/bundle_table.cuh`
  and `torch_ggml_ops/_deployment_records.py`.
- `--target all`: build/reuse every catalogued kernel (support + all HIP MMQ/MMB
  + all GGTensile MMQ) into `build/kernels/gfx1151/`, then sync public bundle
  and generated files.

All compilation caches and staging live under `build/`. `torch_ggml_ops/kernels/`
only receives atomically synced final `.hsaco` artifacts.
"""

import argparse
import concurrent.futures
import hashlib
import json
import os
import shutil
import subprocess
import tempfile
from pathlib import Path

from tools.bundle_codegen import (
    GENERATED_HEADER_PATH,
    GENERATED_PYTHON_PATH,
    BundleArtifact,
    all_catalog_artifacts,
    public_bundle_artifacts,
    render_bundle_header,
    render_python_records,
)
from tools.ggtensile.family_registry import emission_plan_for_instance
from tools.ggtensile.toolchain import Toolchain
from tools.hip_runtime import ARCH, build_kernel_dir, package_kernel_dir
from tools.hip_wrapper_codegen import (
    ForwardConfig,
    ForwardKind,
    MmbConfig,
    render_wrapper,
)

ROOT = Path(__file__).resolve().parents[1]
CSRC = ROOT / "csrc"
BUILD_ROOT = ROOT / "build"
CACHE_DIR = build_kernel_dir()
SOURCE_DIR = BUILD_ROOT / "kernel_sources" / ARCH
STAGING_PARENT = BUILD_ROOT / ".staging"

HIPCC_FLAGS = (
    "--genco",
    "--no-gpu-bundle-output",
    "-c",
    "-O3",
    "-std=c++17",
    "-fuse-cuid=none",
    "-mcode-object-version=5",
    "-mno-wavefrontsize64",
    f"--offload-arch={ARCH}",
)


def _discover_hipcc(explicit: Path | None) -> Path:
    selected = explicit or Path(shutil.which("hipcc") or "")
    selected = selected.resolve()
    if not selected.is_file():
        raise FileNotFoundError("hipcc is required to build HIP kernels")
    return selected


_HEADER_FAMILIES: dict[str, tuple[str, ...]] = {
    "common": ("common/",),
    "mmq": ("common/", "mmq/"),
    "mmb": ("common/", "mmb/"),
}


def _artifact_header_family(artifact: BundleArtifact) -> str:
    assert artifact.hip_spec is not None
    config = artifact.hip_spec.config
    if isinstance(config, MmbConfig):
        return "mmb"
    if isinstance(config, ForwardConfig) and config.kind == ForwardKind.ROW_TASK_SETUP:
        return "common"
    return "mmq"


def _csrc_headers_digest(prefixes: tuple[str, ...]) -> str:
    hasher = hashlib.sha256()
    headers = sorted(
        path
        for pattern in ("*.h", "*.cuh")
        for path in CSRC.rglob(pattern)
        if path.relative_to(CSRC).as_posix().startswith(prefixes)
    )
    for path in headers:
        hasher.update(path.relative_to(ROOT).as_posix().encode())
        hasher.update(b"\0")
        hasher.update(path.read_bytes())
        hasher.update(b"\0")
    return hasher.hexdigest()


def _tool_version(tool: Path) -> bytes:
    return subprocess.run(
        [str(tool), "--version"], check=True, capture_output=True
    ).stdout


def verify_code_object(path: Path, symbol: str, readelf: Path) -> bytes:
    """Strictly verify ELF header, target architecture flags, and single global symbol."""

    data = path.read_bytes()
    if not data.startswith(b"\x7fELF"):
        raise RuntimeError(f"invalid ELF code object {path}")
    output = subprocess.run(
        [str(readelf), "--file-header", "--symbols", "--wide", str(path)],
        check=True,
        capture_output=True,
        text=True,
    ).stdout
    flags = next(
        (line for line in output.splitlines() if line.lstrip().startswith("Flags:")),
        "",
    )
    if ARCH not in flags:
        raise RuntimeError(f"code object is not {ARCH}: {path}")
    exported = {
        line.split()[-1]
        for line in output.splitlines()
        if " FUNC " in line and " GLOBAL " in line
    }
    if exported != {symbol}:
        raise RuntimeError(f"{path} exports {sorted(exported)}, expected {symbol}")
    return data


def _meta_path(cache_dir: Path, symbol: str) -> Path:
    return cache_dir / f"{symbol}.meta.json"


def _cache_key_hip(
    symbol: str, source_text: str, hipcc_version: bytes, headers_digest: str
) -> str:
    hasher = hashlib.sha256()
    hasher.update(b"hip\0")
    hasher.update(symbol.encode())
    hasher.update(b"\0")
    hasher.update(hipcc_version)
    hasher.update(b"\0")
    hasher.update(" ".join(HIPCC_FLAGS).encode())
    hasher.update(b"\0")
    hasher.update(headers_digest.encode())
    hasher.update(b"\0")
    hasher.update(source_text.encode())
    return hasher.hexdigest()


def _cache_key_ggtensile(symbol: str, asm_text: str, asm_version: bytes) -> str:
    hasher = hashlib.sha256()
    hasher.update(b"ggtensile\0")
    hasher.update(symbol.encode())
    hasher.update(b"\0")
    hasher.update(asm_version)
    hasher.update(b"\0")
    hasher.update(asm_text.encode())
    return hasher.hexdigest()


def _is_cached(cache_dir: Path, symbol: str, key: str) -> bool:
    artifact_path = cache_dir / f"{symbol}.hsaco"
    meta_path = _meta_path(cache_dir, symbol)
    if not artifact_path.is_file() or not meta_path.is_file():
        return False
    try:
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return False
    return meta.get("key") == key and meta.get("symbol") == symbol


def _compile_artifact(
    artifact: BundleArtifact,
    source_path: Path,
    dest_dir: Path,
    *,
    hipcc: Path,
    toolchain: Toolchain,
    cache_key: str,
) -> bytes:
    destination = dest_dir / artifact.filename
    with tempfile.TemporaryDirectory(prefix=f"{artifact.symbol}-", dir=dest_dir) as tmp:
        tmp_dir = Path(tmp)
        tmp_hsaco = tmp_dir / artifact.filename
        if artifact.hip_spec is not None:
            command = [
                str(hipcc),
                *HIPCC_FLAGS,
                f"-I{CSRC}",
                str(source_path),
                "-o",
                str(tmp_hsaco),
            ]
            subprocess.run(command, check=True)
        else:
            tmp_obj = tmp_dir / f"{artifact.symbol}.o"
            toolchain.assemble(source_path, tmp_obj)
            toolchain.link(tmp_obj, tmp_hsaco)
        image = verify_code_object(tmp_hsaco, artifact.symbol, toolchain.readelf)
        tmp_hsaco.replace(destination)
        tmp_meta = tmp_dir / f"{artifact.symbol}.meta.json"
        tmp_meta.write_text(
            json.dumps({"symbol": artifact.symbol, "key": cache_key}) + "\n",
            encoding="utf-8",
        )
        tmp_meta.replace(_meta_path(dest_dir, artifact.symbol))
        return image


def _prepare_tasks(
    artifacts: tuple[BundleArtifact, ...],
    *,
    hipcc_version: bytes,
    asm_version: bytes,
    header_digests: dict[str, str],
    toolchain: Toolchain,
    write_sources: bool = True,
) -> list[tuple[BundleArtifact, Path | None, str]]:
    if write_sources:
        SOURCE_DIR.mkdir(parents=True, exist_ok=True)
    tasks: list[tuple[BundleArtifact, Path | None, str]] = []
    for artifact in artifacts:
        if artifact.hip_spec is not None:
            source_text = render_wrapper(artifact.symbol, artifact.hip_spec.config)
            source_path: Path | None = None
            if write_sources:
                source_path = SOURCE_DIR / f"{artifact.symbol}.cu"
                if (
                    not source_path.is_file()
                    or source_path.read_text(encoding="utf-8") != source_text
                ):
                    source_path.write_text(source_text, encoding="utf-8")
            family = _artifact_header_family(artifact)
            key = _cache_key_hip(
                artifact.symbol, source_text, hipcc_version, header_digests[family]
            )
        else:
            asm_text = emission_plan_for_instance(artifact.ggtensile_instance).render()
            source_path = None
            if write_sources:
                source_path = SOURCE_DIR / f"{artifact.symbol}.s"
                if (
                    not source_path.is_file()
                    or source_path.read_text(encoding="utf-8") != asm_text
                ):
                    source_path.write_text(asm_text, encoding="utf-8")
            key = _cache_key_ggtensile(artifact.symbol, asm_text, asm_version)
        tasks.append((artifact, source_path, key))
    return tasks


def _sync_public_package(
    public_artifacts: tuple[BundleArtifact, ...],
    cache_dir: Path,
    *,
    readelf: Path,
) -> None:
    pkg_dir = package_kernel_dir()
    pkg_dir.mkdir(parents=True, exist_ok=True)
    # Clean any stale staging directories left in torch_ggml_ops/kernels/.
    for stray in pkg_dir.parent.iterdir():
        if stray.is_dir() and stray.name.startswith(".mmq-"):
            shutil.rmtree(stray, ignore_errors=True)

    expected = {artifact.filename for artifact in public_artifacts}
    for existing in list(pkg_dir.iterdir()):
        if existing.is_file() and existing.name not in expected:
            existing.unlink()
        elif existing.is_dir():
            shutil.rmtree(existing, ignore_errors=True)

    for artifact in public_artifacts:
        src = cache_dir / artifact.filename
        dst = pkg_dir / artifact.filename
        src_bytes = src.read_bytes()
        if not dst.is_file() or dst.read_bytes() != src_bytes:
            tmp = pkg_dir / f".{artifact.filename}.tmp"
            tmp.write_bytes(src_bytes)
            verify_code_object(tmp, artifact.symbol, readelf)
            tmp.replace(dst)

    GENERATED_HEADER_PATH.parent.mkdir(parents=True, exist_ok=True)
    header = render_bundle_header(public_artifacts)
    if (
        not GENERATED_HEADER_PATH.is_file()
        or GENERATED_HEADER_PATH.read_text(encoding="utf-8") != header
    ):
        GENERATED_HEADER_PATH.write_text(header, encoding="utf-8")

    py_records = render_python_records(public_artifacts)
    if (
        not GENERATED_PYTHON_PATH.is_file()
        or GENERATED_PYTHON_PATH.read_text(encoding="utf-8") != py_records
    ):
        GENERATED_PYTHON_PATH.write_text(py_records, encoding="utf-8")


def _check(
    artifacts: tuple[BundleArtifact, ...],
    public_artifacts: tuple[BundleArtifact, ...],
    tasks: list[tuple[BundleArtifact, Path | None, str]],
    *,
    target: str,
    readelf: Path,
) -> None:
    problems: list[str] = []
    header = render_bundle_header(public_artifacts)
    if (
        not GENERATED_HEADER_PATH.is_file()
        or GENERATED_HEADER_PATH.read_text(encoding="utf-8") != header
    ):
        problems.append(f"{GENERATED_HEADER_PATH.relative_to(ROOT)} is stale")

    py_records = render_python_records(public_artifacts)
    if (
        not GENERATED_PYTHON_PATH.is_file()
        or GENERATED_PYTHON_PATH.read_text(encoding="utf-8") != py_records
    ):
        problems.append(f"{GENERATED_PYTHON_PATH.relative_to(ROOT)} is stale")

    pkg_dir = package_kernel_dir()
    expected_pkg = {a.filename for a in public_artifacts}
    actual_pkg = (
        {p.name for p in pkg_dir.glob("*.hsaco")} if pkg_dir.is_dir() else set()
    )
    if actual_pkg != expected_pkg:
        problems.append(
            f"{pkg_dir.relative_to(ROOT)} files differ: "
            f"missing={sorted(expected_pkg - actual_pkg)[:5]}, "
            f"extra={sorted(actual_pkg - expected_pkg)[:5]}"
        )

    public_symbols = {artifact.symbol for artifact in public_artifacts}
    for artifact, _, key in tasks:
        if not _is_cached(CACHE_DIR, artifact.symbol, key):
            problems.append(f"cache stale or missing for {artifact.symbol}")
        if artifact.symbol in public_symbols:
            pkg_path = pkg_dir / artifact.filename
            cache_path = CACHE_DIR / artifact.filename
            if not pkg_path.is_file():
                problems.append(f"missing public artifact {artifact.filename}")
            else:
                pkg_bytes = verify_code_object(pkg_path, artifact.symbol, readelf)
                if cache_path.is_file() and pkg_bytes != cache_path.read_bytes():
                    problems.append(
                        f"public artifact {artifact.filename} differs from cache"
                    )

    if problems:
        raise SystemExit("kernel bundle check failed:\n  " + "\n  ".join(problems))
    print(f"kernel bundle ({target}) is current ({len(artifacts)} kernels)")


def build_kernels(
    *,
    target: str = "public",
    jobs: int = 0,
    hipcc: Path | None = None,
    force: bool = False,
    check: bool = False,
    verify_reproducible: bool = False,
    extra_specs_path: Path | None = None,
) -> None:
    worker_count = jobs or (os.cpu_count() or 1)
    hipcc_path = _discover_hipcc(hipcc)
    toolchain = Toolchain.discover()
    public_artifacts = public_bundle_artifacts()
    artifacts = (
        all_catalog_artifacts(extra_specs_path=extra_specs_path)
        if target == "all"
        else public_artifacts
    )

    hipcc_version = _tool_version(hipcc_path)
    asm_version = _tool_version(toolchain.assembler)
    header_digests = {
        family: _csrc_headers_digest(prefixes)
        for family, prefixes in _HEADER_FAMILIES.items()
    }
    tasks = _prepare_tasks(
        artifacts,
        hipcc_version=hipcc_version,
        asm_version=asm_version,
        header_digests=header_digests,
        toolchain=toolchain,
        write_sources=not check,
    )

    if check:
        _check(
            artifacts,
            public_artifacts,
            tasks,
            target=target,
            readelf=toolchain.readelf,
        )
        return

    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    to_build: list[tuple[BundleArtifact, Path, str]] = []
    for artifact, source_path, key in tasks:
        if (
            force
            or verify_reproducible
            or not _is_cached(CACHE_DIR, artifact.symbol, key)
        ):
            assert source_path is not None
            to_build.append((artifact, source_path, key))
    reused = len(tasks) - len(to_build)

    built_images: dict[str, bytes] = {}
    if to_build:
        with concurrent.futures.ThreadPoolExecutor(max_workers=worker_count) as pool:
            futures = {
                pool.submit(
                    _compile_artifact,
                    artifact,
                    source_path,
                    CACHE_DIR,
                    hipcc=hipcc_path,
                    toolchain=toolchain,
                    cache_key=key,
                ): artifact.symbol
                for artifact, source_path, key in to_build
            }
            for future in concurrent.futures.as_completed(futures):
                symbol = futures[future]
                built_images[symbol] = future.result()
                print(f"built {symbol}", flush=True)

    if verify_reproducible and to_build:
        STAGING_PARENT.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(
            prefix="repro-", dir=STAGING_PARENT
        ) as repro_tmp:
            repro_dir = Path(repro_tmp)
            with concurrent.futures.ThreadPoolExecutor(
                max_workers=worker_count
            ) as pool:
                futures = {
                    pool.submit(
                        _compile_artifact,
                        artifact,
                        source_path,
                        repro_dir,
                        hipcc=hipcc_path,
                        toolchain=toolchain,
                        cache_key=key,
                    ): artifact.symbol
                    for artifact, source_path, key in to_build
                }
                for future in concurrent.futures.as_completed(futures):
                    symbol = futures[future]
                    if future.result() != built_images[symbol]:
                        raise RuntimeError(f"non-reproducible build for {symbol}")

    # Prune stale cache entries only when building `all` without extra specs.
    if target == "all" and extra_specs_path is None:
        valid_hsaco = {a.filename for a in artifacts}
        valid_meta = {f"{a.symbol}.meta.json" for a in artifacts}
        for existing in list(CACHE_DIR.iterdir()):
            if existing.is_file() and existing.name not in (valid_hsaco | valid_meta):
                existing.unlink()

    _sync_public_package(public_artifacts, CACHE_DIR, readelf=toolchain.readelf)
    print(
        f"target={target}: built={len(to_build)} reused={reused} "
        f"public={len(public_artifacts)} cache={CACHE_DIR}"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--target",
        choices=("public", "all"),
        default="public",
        help="build public wheel kernels or all catalog kernels",
    )
    parser.add_argument("--hipcc", type=Path)
    parser.add_argument(
        "--jobs",
        type=int,
        default=0,
        help="parallel compiler workers (default: all CPU cores)",
    )
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--check", action="store_true")
    parser.add_argument("--verify-reproducible", action="store_true")
    parser.add_argument("--extra-specs", type=Path)
    args = parser.parse_args()
    if args.jobs < 0:
        parser.error("--jobs must be non-negative")
    build_kernels(
        target=args.target,
        jobs=args.jobs,
        hipcc=args.hipcc,
        force=args.force,
        check=args.check,
        verify_reproducible=args.verify_reproducible,
        extra_specs_path=args.extra_specs,
    )


if __name__ == "__main__":
    main()
