import argparse
import json
import shutil
import tempfile
from collections.abc import Mapping, Sequence
from pathlib import Path

from .family_registry import (
    emission_plan_for_instance,
    instance_hash,
    instance_name,
    mapping_for_instance,
    parse_instance,
)
from .identity import sha256_hex
from .inspection import inspect_artifact
from .model import KernelInstance
from .schema import strict_mapping, string
from .toolchain import Toolchain


class ManifestError(ValueError):
    """A phase manifest is missing, inconsistent, or no longer immutable."""


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Generate, build, and inspect exact gfx1151 GGTensile kernels"
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    generate = subparsers.add_parser("generate")
    generate.add_argument("--kernel-spec-key", type=Path, required=True)
    generate.add_argument("--output-dir", type=Path, required=True)

    build = subparsers.add_parser("build")
    build.add_argument("--generate-manifest", type=Path, required=True)
    build.add_argument("--output-dir", type=Path)

    inspect = subparsers.add_parser("inspect")
    inspect.add_argument("--build-manifest", type=Path, required=True)
    inspect.add_argument("--output", type=Path)
    return parser


def _file_digest(path: Path) -> str:
    return sha256_hex(path.read_bytes())


def _write_json_exclusive(path: Path, value: Mapping[str, object]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8") as handle:
        json.dump(value, handle, indent=2, allow_nan=False)
        handle.write("\n")


def _copy_exclusive(source: Path, destination: Path) -> None:
    with (
        source.open("rb") as source_handle,
        destination.open("xb") as destination_handle,
    ):
        shutil.copyfileobj(source_handle, destination_handle)


def _accepted_manifest(
    path: Path,
    *,
    phase: str,
    keys: frozenset[str],
) -> Mapping[str, object]:
    raw = json.loads(path.read_text(encoding="utf-8"))
    manifest = strict_mapping(raw, f"{phase} manifest", keys, error_type=ManifestError)
    if manifest["Phase"] != phase or manifest["Status"] != "Accepted":
        raise ManifestError(f"{phase} manifest is not accepted")
    return manifest


def _manifest_str(value: Mapping[str, object], name: str) -> str:
    try:
        return string(value, name)
    except ValueError as exc:
        raise ManifestError(str(exc)) from exc


def _load_instance(path: Path) -> KernelInstance:
    return parse_instance(json.loads(path.read_text(encoding="utf-8")))


def _generate(kernel_spec_key_path: Path, output_dir: Path) -> int:
    manifest_path = output_dir / "generate.json"
    if manifest_path.exists():
        raise ManifestError(f"refusing to overwrite {manifest_path}")
    output_dir.mkdir(parents=True, exist_ok=True)
    instance = _load_instance(kernel_spec_key_path)

    kernel_spec_output = (output_dir / "kernel-spec.json").resolve()
    assembly = (output_dir / "kernel.s").resolve()
    if kernel_spec_output.exists() or assembly.exists():
        raise ManifestError("refusing to overwrite generated KernelSpec or assembly")
    source = emission_plan_for_instance(instance).render()
    mapping = mapping_for_instance(instance)
    kernel_hash = instance_hash(instance)
    kernel_name = instance_name(instance)
    _write_json_exclusive(kernel_spec_output, mapping)
    assembly.parent.mkdir(parents=True, exist_ok=True)
    with assembly.open("x", encoding="utf-8") as handle:
        handle.write(source)
    _write_json_exclusive(
        manifest_path,
        {
            "Phase": "Generate",
            "Status": "Accepted",
            "KernelSpecKey": mapping,
            "KernelSpecHash": kernel_hash,
            "KernelName": kernel_name,
            "Artifact": {
                "KernelSpecPath": str(kernel_spec_output),
                "AssemblyPath": str(assembly),
                "AssemblyDigest": _file_digest(assembly),
            },
        },
    )
    return 0


_GENERATE_KEYS = frozenset(
    {
        "Phase",
        "Status",
        "KernelSpecKey",
        "KernelSpecHash",
        "KernelName",
        "Artifact",
    }
)


def _instance_from_manifest(manifest: Mapping[str, object]) -> KernelInstance:
    instance = parse_instance(manifest["KernelSpecKey"])
    if manifest.get("KernelSpecHash") != instance_hash(instance):
        raise ManifestError("manifest KernelSpecHash does not match KernelSpecKey")
    if manifest.get("KernelName") != instance_name(instance):
        raise ManifestError("manifest KernelName does not match KernelSpecKey")
    return instance


def _build(generate_manifest: Path, output_dir: Path | None) -> int:
    manifest = _accepted_manifest(
        generate_manifest,
        phase="Generate",
        keys=_GENERATE_KEYS,
    )
    instance = _instance_from_manifest(manifest)
    artifact = strict_mapping(
        manifest["Artifact"],
        "Generate manifest Artifact",
        frozenset({"KernelSpecPath", "AssemblyPath", "AssemblyDigest"}),
        error_type=ManifestError,
    )
    assembly = Path(_manifest_str(artifact, "AssemblyPath"))
    expected_assembly_digest = _manifest_str(artifact, "AssemblyDigest")
    destination = output_dir or generate_manifest.parent
    destination.mkdir(parents=True, exist_ok=True)
    build_manifest = destination / "build.json"
    object_path = (destination / "kernel.o").resolve()
    code_object = (destination / "kernel.hsaco").resolve()
    for path in (build_manifest, object_path, code_object):
        if path.exists():
            raise ManifestError(f"refusing to overwrite {path}")
    if _file_digest(assembly) != expected_assembly_digest:
        raise ManifestError("assembly digest does not match Generate manifest")

    toolchain = Toolchain.discover()
    with tempfile.TemporaryDirectory(prefix="ggtensile-build-") as temporary:
        temporary_path = Path(temporary)
        temporary_object = temporary_path / "kernel.o"
        temporary_code_object = temporary_path / "kernel.hsaco"
        toolchain.assemble(assembly, temporary_object)
        toolchain.link(temporary_object, temporary_code_object)
        _copy_exclusive(temporary_object, object_path)
        _copy_exclusive(temporary_code_object, code_object)

    _write_json_exclusive(
        build_manifest,
        {
            "Phase": "Build",
            "Status": "Accepted",
            "KernelSpecKey": mapping_for_instance(instance),
            "KernelSpecHash": instance_hash(instance),
            "KernelName": instance_name(instance),
            "GenerateManifestPath": str(generate_manifest.resolve()),
            "Artifact": {
                "AssemblyPath": str(assembly.resolve()),
                "AssemblyDigest": expected_assembly_digest,
                "ObjectPath": str(object_path),
                "CodeObjectPath": str(code_object),
            },
        },
    )
    return 0


_BUILD_KEYS = frozenset(
    {
        "Phase",
        "Status",
        "KernelSpecKey",
        "KernelSpecHash",
        "KernelName",
        "GenerateManifestPath",
        "Artifact",
    }
)


def _inspect(build_manifest: Path, output: Path | None) -> int:
    manifest = _accepted_manifest(
        build_manifest,
        phase="Build",
        keys=_BUILD_KEYS,
    )
    instance = _instance_from_manifest(manifest)
    artifact = strict_mapping(
        manifest["Artifact"],
        "Build manifest Artifact",
        frozenset({"AssemblyPath", "AssemblyDigest", "ObjectPath", "CodeObjectPath"}),
        error_type=ManifestError,
    )
    code_object = Path(_manifest_str(artifact, "CodeObjectPath"))
    inspection_manifest = output or build_manifest.with_name("inspect.json")
    if inspection_manifest.exists():
        raise ManifestError(f"refusing to overwrite {inspection_manifest}")

    inspection = inspect_artifact(instance, code_object, Toolchain.discover())
    _write_json_exclusive(
        inspection_manifest,
        {
            "Phase": "Inspect",
            "Status": "Accepted",
            "BuildManifestPath": str(build_manifest.resolve()),
            "Inspection": inspection.to_mapping(),
        },
    )
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    arguments = _parser().parse_args(argv)
    if arguments.command == "generate":
        return _generate(arguments.kernel_spec_key, arguments.output_dir)
    if arguments.command == "build":
        return _build(arguments.generate_manifest, arguments.output_dir)
    if arguments.command == "inspect":
        return _inspect(arguments.build_manifest, arguments.output)
    raise ValueError(f"unhandled command {arguments.command!r}")


if __name__ == "__main__":
    raise SystemExit(main())
