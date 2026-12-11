"""Build the HIP kernel set the deployment table selects from.

A kernel in this set is not a comparison artifact: the public launch selects it
for every key the GGTensile catalogs do not carry, and the bundle builder copies
the selected files into the package. The set is built here so the direct-launch
harnesses and the tests can time and check every kernel, including the ones that
serve non-public keys.
"""

import argparse
import concurrent.futures
import os
import shutil
import subprocess
import tempfile
from pathlib import Path

from tools.ggtensile.digest import sha256_hex
from tools.ggtensile.toolchain import Toolchain
from tools.mmq_hip_kernel_spec import (
    HIPKernelSpec,
    hip_kernel_specs,
    kernel_filename,
    mmb_kernel_specs,
    render_kernel,
)

ROOT = Path(__file__).resolve().parents[1]
ARCH = "gfx1151"
OUTPUT_DIR = ROOT / "build/mmq_hip_kernels/gfx1151"
SOURCE_DIR = ROOT / "build/mmq_hip_kernel_sources/gfx1151"
STAMP = ".mmq-hip-kernels-build-input"


def _hipcc(value: Path | None) -> Path:
    selected = value or Path(shutil.which("hipcc") or "")
    selected = selected.resolve()
    if not selected.is_file():
        raise FileNotFoundError("hipcc is required to build HIP kernels")
    return selected


def _build_input_digest(
    specs: tuple[HIPKernelSpec, ...], hipcc: Path, toolchain: Toolchain
) -> str:
    payload = bytearray()
    payload += str(hipcc).encode()
    payload += subprocess.run(
        [str(hipcc), "--version"], check=True, capture_output=True
    ).stdout
    payload += str(toolchain.assembler).encode()
    payload += subprocess.run(
        [str(toolchain.assembler), "--version"], check=True, capture_output=True
    ).stdout
    for path in (
        Path(__file__),
        *sorted((ROOT / "csrc/ck").rglob("*.cuh")),
        *sorted((ROOT / "csrc/mmb").rglob("*.cuh")),
        ROOT / "csrc/mmq_core.cuh",
        *sorted((ROOT / "csrc/vendor/llama_cpp").rglob("*.cuh")),
        ROOT / "tools/configs/hip_deployment.json",
        ROOT / "tools/configs/hip_kernel_catalog.json",
        ROOT / "tools/configs/mmb_catalog.json",
        ROOT / "tools/mmb_kernels.py",
        ROOT / "tools/mmq_bundle_wrapper_source.py",
        ROOT / "tools/mmq_hip_kernel_spec.py",
        ROOT / "torch_ggml_ops/mmb_prepack.py",
    ):
        payload += path.relative_to(ROOT).as_posix().encode()
        payload += path.read_bytes()
    for spec in specs:
        payload += spec.symbol.encode()
        payload += render_kernel(spec).encode()
    return sha256_hex(bytes(payload))


def _verify(path: Path, symbol: str, readelf: Path) -> bytes:
    data = path.read_bytes()
    if not data.startswith(b"\x7fELF") or ARCH.encode() not in data:
        raise RuntimeError(f"invalid gfx1151 HIP kernel {path}")
    output = subprocess.run(
        [str(readelf), "--symbols", "--wide", str(path)],
        check=True,
        capture_output=True,
        text=True,
    ).stdout
    exported = {
        line.split()[-1]
        for line in output.splitlines()
        if " FUNC " in line and " GLOBAL " in line
    }
    if exported != {symbol}:
        raise RuntimeError(f"{path} exports {sorted(exported)}, expected {symbol}")
    return data


def _compile(
    spec: HIPKernelSpec,
    staging: Path,
    hipcc: Path,
    readelf: Path,
) -> tuple[str, bytes]:
    source_text = render_kernel(spec)
    source = SOURCE_DIR / f"{spec.symbol}.cu"
    source.parent.mkdir(parents=True, exist_ok=True)
    source.write_text(source_text, encoding="utf-8")
    destination = staging / kernel_filename(spec.symbol)
    command = [
        str(hipcc),
        "--genco",
        "--no-gpu-bundle-output",
        "-c",
        "-O3",
        "-std=c++17",
        "-fuse-cuid=none",
        "-mcode-object-version=5",
        f"--offload-arch={ARCH}",
        f"-I{ROOT / 'csrc'}",
        str(source),
        "-o",
        str(destination),
    ]
    subprocess.run(command, check=True)
    return spec.symbol, _verify(destination, spec.symbol, readelf)


def _current(specs: tuple[HIPKernelSpec, ...], build_input_digest: str) -> bool:
    expected = {kernel_filename(spec.symbol) for spec in specs}
    actual = {path.name for path in OUTPUT_DIR.glob("*.hsaco")}
    return (
        OUTPUT_DIR.is_dir()
        and actual == expected
        and (OUTPUT_DIR / STAMP).is_file()
        and (OUTPUT_DIR / STAMP).read_text(encoding="utf-8")
        == build_input_digest + "\n"
    )


def _build(
    specs: tuple[HIPKernelSpec, ...], hipcc: Path, readelf: Path, jobs: int
) -> tuple[Path, list[bytes]]:
    OUTPUT_DIR.parent.mkdir(parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(prefix=".mmq-hip-kernels-", dir=OUTPUT_DIR.parent))
    keep_staging = False
    try:
        images: dict[str, bytes] = {}
        with concurrent.futures.ThreadPoolExecutor(max_workers=jobs) as executor:
            futures = {
                executor.submit(_compile, spec, staging, hipcc, readelf): spec
                for spec in specs
            }
            for future in concurrent.futures.as_completed(futures):
                symbol, image = future.result()
                images[symbol] = image
                print(f"built {symbol}", flush=True)
        keep_staging = True
        return staging, [images[spec.symbol] for spec in specs]
    finally:
        if not keep_staging:
            shutil.rmtree(staging, ignore_errors=True)


def _install(staging: Path, build_input_digest: str) -> None:
    (staging / STAMP).write_text(build_input_digest + "\n", encoding="utf-8")
    old = OUTPUT_DIR.with_name(OUTPUT_DIR.name + ".old")
    shutil.rmtree(old, ignore_errors=True)
    if OUTPUT_DIR.exists():
        OUTPUT_DIR.rename(old)
    staging.rename(OUTPUT_DIR)
    shutil.rmtree(old, ignore_errors=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--hipcc", type=Path)
    parser.add_argument("--jobs", type=int, default=os.cpu_count() or 1)
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--check", action="store_true")
    parser.add_argument("--verify-reproducible", action="store_true")
    args = parser.parse_args()
    if args.jobs < 1:
        parser.error("--jobs must be positive")
    hipcc = _hipcc(args.hipcc)
    toolchain = Toolchain.discover()
    specs = hip_kernel_specs() + mmb_kernel_specs()
    build_input_digest = _build_input_digest(specs, hipcc, toolchain)
    if args.check:
        if not _current(specs, build_input_digest):
            raise SystemExit("HIP kernel bundle is stale")
        print(f"HIP kernel bundle is current ({len(specs)} kernels)")
        return
    if (
        not args.force
        and not args.verify_reproducible
        and _current(specs, build_input_digest)
    ):
        return
    first, images = _build(specs, hipcc, toolchain.readelf, args.jobs)
    if args.verify_reproducible:
        second, second_images = _build(specs, hipcc, toolchain.readelf, args.jobs)
        shutil.rmtree(second, ignore_errors=True)
        if images != second_images:
            shutil.rmtree(first, ignore_errors=True)
            raise RuntimeError("non-reproducible HIP kernel bundle")
    _install(first, build_input_digest)
    print(f"installed {len(specs)} HIP kernels in {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
