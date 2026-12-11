"""SSOT catalog integrity, generated bundle freshness, and packaging boundaries."""

import ast
import subprocess
import sys
from pathlib import Path

from tools.build_kernels import SOURCE_DIR, build_kernels
from tools.bundle_codegen import (
    GENERATED_HEADER_PATH,
    GENERATED_PYTHON_PATH,
    public_bundle_artifacts,
    render_bundle_header,
    render_python_records,
)
from tools.catalogs import (
    CONFIG_DIR,
    catalog_referenced_hip_symbols,
    hip_kernel_inventory,
    mmb_hip_catalog,
    mmq_ggtensile_catalog,
    mmq_hip_all_keys,
    public_mmq_deployments,
    select_mmb_hip_entry,
)
from tools.hip_wrapper_codegen import render_wrapper
from tools.schema import MMQ_GGTENSILE, MMQ_HIP, Operation

ROOT = Path(__file__).resolve().parents[1]


def _imported_top_packages(path: Path) -> set[str]:
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    pkgs: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                pkgs.add(alias.name.split(".", 1)[0])
        elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
            pkgs.add(node.module.split(".", 1)[0])
    return pkgs


def test_hip_kernel_specs_match_catalog_references_exactly() -> None:
    inventory = set(hip_kernel_inventory().keys())
    referenced = set(catalog_referenced_hip_symbols())
    assert inventory == referenced, (
        f"orphan={sorted(inventory - referenced)} missing={sorted(referenced - inventory)}"
    )


def test_config_directory_contains_only_normalized_ssot_configs() -> None:
    json_files = {p.name for p in CONFIG_DIR.glob("*.json")}
    assert json_files == {
        "workloads.json",
        "hip_kernels.json",
        "catalog_mmq_hip.json",
        "catalog_mmb_hip.json",
    }


def test_public_mmq_policy_prefers_ggtensile_over_hip() -> None:
    gt_keys = set(mmq_ggtensile_catalog().keys())
    hip_keys = set(mmq_hip_all_keys())
    public = {item.key: item for item in public_mmq_deployments()}
    assert set(public.keys()) == gt_keys | hip_keys
    for key, item in public.items():
        if key in gt_keys:
            assert item.category == MMQ_GGTENSILE, key
        else:
            assert item.category == MMQ_HIP, key


def test_mmb_catalog_splits_batch_ranges_and_renders_all_layout_knobs() -> None:
    for op, quant_type, n, k, small_m, large_m, small_row_tile in (
        (Operation.GROUPED_FWD, "IQ2_S", 2048, 512, 16384, 262144, 64),
        (Operation.GROUPED_BWD, "IQ2_S", 2048, 512, 16384, 65536, 64),
        (Operation.GROUPED_PAIR_FWD, "IQ2_S", 512, 2048, 16384, 262144, 64),
        (Operation.GROUPED_PAIR_FWD, "IQ2_XXS", 512, 2048, 16384, 262144, 64),
        (Operation.GROUPED_PAIR_FWD, "IQ2_XS", 512, 2048, 16384, 262144, 64),
        (Operation.GROUPED_PAIR_BWD, "IQ2_S", 512, 2048, 16384, 262144, 128),
    ):
        small = select_mmb_hip_entry(op, quant_type, n, k, small_m)
        large = select_mmb_hip_entry(op, quant_type, n, k, large_m)
        wide = select_mmb_hip_entry(op, quant_type, n, k)
        assert small.config.row_tile == small_row_tile
        assert small.config.m_tiles_per_wave == 1
        assert large.symbol == wide.symbol
        assert wide.shape_wide
        assert not small.serves(large_m)

    # Every layout knob in MmbConfig must reach the rendered HIP wrapper.
    entry = select_mmb_hip_entry(Operation.GROUPED_BWD, "IQ2_S", 2048, 512)
    rendered = render_wrapper(entry.symbol, entry.config)
    args = rendered.split(entry.config.body_name + "<", 1)[1].split(">", 1)[0]
    values = [v.strip() for v in args.split(",") if v.strip()]
    assert (
        values[0] == f"torch_ggml_ops::common::GGML_TYPE_{entry.config.quant_type.name}"
    )
    assert [int(v) for v in values[1:-1]] == [
        entry.config.out_features,
        entry.config.in_features,
        entry.config.stages,
        entry.config.k_stage,
        entry.config.n_tiles,
        entry.config.threads,
        entry.config.padding,
        entry.config.m_tiles_per_wave,
        entry.config.swizzle,
        entry.config.grain,
    ]
    assert values[-1] == ("true" if entry.config.a_all_k else "false")
    assert len(mmb_hip_catalog()) == 23


def test_generated_bundle_files_are_up_to_date() -> None:
    artifacts = public_bundle_artifacts()
    assert GENERATED_HEADER_PATH.read_text(encoding="utf-8") == render_bundle_header(
        artifacts
    )
    assert GENERATED_PYTHON_PATH.read_text(encoding="utf-8") == render_python_records(
        artifacts
    )
    proc = subprocess.run(
        [
            sys.executable,
            "-m",
            "ruff",
            "format",
            "--check",
            str(GENERATED_PYTHON_PATH),
        ],
        check=False,
        capture_output=True,
        text=True,
    )
    assert proc.returncode == 0, proc.stderr or proc.stdout


def test_built_and_public_hsaco_artifacts_pass_check() -> None:
    before = (
        {p.name: p.stat().st_mtime_ns for p in SOURCE_DIR.iterdir()}
        if SOURCE_DIR.is_dir()
        else None
    )
    build_kernels(target="all", check=True)
    after = (
        {p.name: p.stat().st_mtime_ns for p in SOURCE_DIR.iterdir()}
        if SOURCE_DIR.is_dir()
        else None
    )
    assert after == before


def test_package_and_directory_import_boundaries() -> None:
    for path in (ROOT / "torch_ggml_ops").rglob("*.py"):
        imports = _imported_top_packages(path)
        assert not (imports & {"tools", "bench", "tests"}), (path, imports)
    for path in (ROOT / "bench").rglob("*.py"):
        imports = _imported_top_packages(path)
        assert "tests" not in imports, (path, imports)
    for path in (ROOT / "tests").rglob("*.py"):
        imports = _imported_top_packages(path)
        assert "bench" not in imports, (path, imports)


def test_setup_py_keeps_wheel_package_isolated_and_editable_pth_compatible() -> None:
    source = (ROOT / "setup.py").read_text(encoding="utf-8")
    tree = ast.parse(source, filename="setup.py")
    setup_call = next(
        node
        for node in ast.walk(tree)
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Name)
        and node.func.id == "setup"
    )
    kwargs = {
        kw.arg: ast.literal_eval(kw.value)
        for kw in setup_call.keywords
        if kw.arg in {"packages", "package_dir"}
    }
    assert kwargs["packages"] == ["torch_ggml_ops"]
    assert kwargs["package_dir"] == {"": "."}
