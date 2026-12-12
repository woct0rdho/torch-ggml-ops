"""Architectural boundary invariants for the GGTensile codegen backend."""

import ast
from pathlib import Path

from tests.ggtensile.support import (
    BWD_IMPLEMENTATION_SOURCE_PATHS,
    EMISSION_SOURCE_PATH,
    FWD_LOWERING_SOURCE_PATHS,
    FWD_PHYSICAL_SOURCE_PATH,
    WRITER_SOURCE_PATHS,
)

_ROOT = Path(__file__).resolve().parents[2]
_TOOLS = _ROOT / "tools/ggtensile"
_SHARED = _ROOT / "tools"
_VALIDATION = _TOOLS / "validation.py"
_INSPECTION = _TOOLS / "inspection.py"
_KERNEL_ABI = _SHARED / "abi.py"
_SHARED_RUNTIME_MODULES = (
    _SHARED / "direct_launcher.py",
    _SHARED / "hip_runtime.py",
)
_ALL_GGTENSILE_MODULES = tuple(sorted(_TOOLS.glob("*.py")))
_ALL_LOWERING_MODULES = tuple(sorted(_TOOLS.glob("*lowering*.py")))
_ALL_PHYSICAL_MODULES = tuple(sorted(_TOOLS.glob("*physical*.py")))


def _source(path: Path) -> str:
    return path.read_text(encoding="utf-8")


def _imported_modules(path: Path) -> set[str]:
    modules: set[str] = set()
    for node in ast.walk(ast.parse(_source(path), filename=str(path))):
        if isinstance(node, ast.Import):
            modules.update(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module is not None:
            modules.add(node.module)
    return modules


def test_ggtensile_has_no_rocisa_dependency() -> None:
    for path in _ALL_GGTENSILE_MODULES:
        assert not {
            module for module in _imported_modules(path) if "rocisa" in module
        }, path


def test_writer_source_discovery_tracks_directional_modules() -> None:
    expected = {
        EMISSION_SOURCE_PATH,
        FWD_PHYSICAL_SOURCE_PATH,
        *FWD_LOWERING_SOURCE_PATHS,
        *BWD_IMPLEMENTATION_SOURCE_PATHS,
    }
    assert expected <= set(WRITER_SOURCE_PATHS)


def test_backward_capability_has_no_exact_shape_instruction_gate() -> None:
    sources = (_source(_VALIDATION),) + tuple(
        _source(path) for path in BWD_IMPLEMENTATION_SOURCE_PATHS
    )
    forbidden = (
        "problem_size.n.production",
        "allowed_geometries",
        "allowed_n",
        "problem_size.m ==",
        "problem_size.n ==",
        "problem_size.k ==",
        "size.m ==",
        "size.n ==",
        "size.k ==",
    )
    assert not {
        marker for source in sources for marker in forbidden if marker in source
    }


def test_capability_validation_has_no_numeric_geometry_table() -> None:
    tree = ast.parse(_source(_VALIDATION), filename=str(_VALIDATION))
    numeric_geometry_tables = {
        node.lineno
        for node in ast.walk(tree)
        if isinstance(node, (ast.Tuple, ast.List, ast.Set))
        and node.elts
        and all(
            isinstance(item, (ast.Tuple, ast.List))
            and item.elts
            and all(
                isinstance(value, ast.Constant) and type(value.value) is int
                for value in item.elts
            )
            for item in node.elts
        )
    }
    assert numeric_geometry_tables == set()


def test_known_writer_text_rewrite_debt_does_not_grow() -> None:
    offenders = {
        path.name
        for path in WRITER_SOURCE_PATHS
        if "re.fullmatch(" in _source(path)
        or "re.match(" in _source(path)
        or '.replace("v_' in _source(path)
    }
    assert offenders == set()


def test_planners_and_lowerers_preserve_import_boundaries() -> None:
    forbidden_lowerer_modules = (
        "benchmark",
        "campaign",
        "catalog",
        "cli",
        "inspection",
        "runtime",
        "toolchain",
    )
    for path in _ALL_LOWERING_MODULES:
        assert not {
            module
            for module in _imported_modules(path)
            if any(name in module for name in forbidden_lowerer_modules)
        }, path

    forbidden_planner_modules = (
        "rocisa",
        "inspection",
        "toolchain",
        "lowering",
        "emission",
        "benchmark",
        "campaign",
        "catalog",
        "cli",
        "runtime",
        "validation",
    )
    for path in _ALL_PHYSICAL_MODULES:
        source = _source(path)
        assert not {
            module
            for module in _imported_modules(path)
            if any(name in module for name in forbidden_planner_modules)
        }, path
        assert "Assembly(" not in source


def test_kernel_abi_definitions_and_runtime_packing_have_one_owner() -> None:
    for directory in (_TOOLS, _SHARED):
        for path in directory.glob("*.py"):
            if path != _KERNEL_ABI:
                assert "KernelAbi(" not in _source(path), path
    for path in _SHARED_RUNTIME_MODULES:
        source = _source(path)
        assert "ctypes.byref(argument)" not in source, path
        assert "ctypes.c_void_p * len(arguments)" not in source, path
    assert "_EXPECTED_" not in _source(_INSPECTION)


def test_lowerers_do_not_use_untyped_cross_lowerer_borrowing() -> None:
    for path in _ALL_LOWERING_MODULES:
        source = _source(path)
        assert "cast(Any" not in source, path
        assert "getattr(" not in source, path


def test_inspection_consumes_backward_physical_resources_without_replay() -> None:
    source = _source(_INSPECTION)
    assert "derive_backward_physical_plan" in source
    assert "def allocate(cursor: int, count: int, alignment: int = 1)" not in source


def test_forward_authority_consumers_do_not_repeat_weight_staging_sets() -> None:
    weight_staging_values = {
        "Q6StructuredDecoded",
        "Q3FullWeightTiledLds",
        "Q8HipTiledLds",
        "Q8SmallMTiledLds",
        "DecodedWeightLdsBatch8",
    }
    for path in (EMISSION_SOURCE_PATH, FWD_PHYSICAL_SOURCE_PATH, _INSPECTION):
        values = {
            node.value
            for node in ast.walk(ast.parse(_source(path), filename=str(path)))
            if isinstance(node, ast.Constant) and isinstance(node.value, str)
        }
        assert not weight_staging_values & values, path
