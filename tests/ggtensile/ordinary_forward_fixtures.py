from collections.abc import Callable
from dataclasses import replace
from functools import cache
from pathlib import Path
from typing import cast

from tools.ggtensile.campaign import load_catalog, unique_kernel_specs
from tools.ggtensile.mmq_fwd_spec import (
    EpiloguePipelineSpec,
    ForwardKernelSpec,
    LdsSpec,
)

_CONFIG = Path(__file__).resolve().parents[2] / "tools/ggtensile/configs"


@cache
def _catalog_specs(quant_type: str) -> tuple[ForwardKernelSpec, ...]:
    catalog = load_catalog(_CONFIG / f"mmq_fwd_{quant_type.lower()}_catalog.json")
    specs = unique_kernel_specs(catalog)
    assert all(isinstance(spec, ForwardKernelSpec) for spec in specs)
    return tuple(cast(ForwardKernelSpec, spec) for spec in specs)


def _find_spec(
    quant_type: str, predicate: Callable[[ForwardKernelSpec], bool]
) -> ForwardKernelSpec:
    for spec in _catalog_specs(quant_type):
        if predicate(spec):
            return spec
    raise AssertionError(f"no {quant_type} catalog specification matched")


def q3_full_weight_tiled_lds_kernel_spec() -> ForwardKernelSpec:
    return _find_spec(
        "Q3_K",
        lambda spec: spec.global_memory.weight_staging == "Q3FullWeightTiledLds",
    )


def _decoded_weight_spec(
    quant_type: str,
    *,
    epilogue_tiles_ahead: int,
    epilogue_dependency_width: int,
    epilogue_priority: int,
    accumulator_initialization: str,
) -> ForwardKernelSpec:
    base = _find_spec(
        quant_type,
        lambda spec: spec.global_memory.weight_staging == "DecodedWeightLdsBatch8",
    )
    for spec in _catalog_specs(quant_type):
        pipeline = spec.epilogue.pipeline
        if (
            pipeline is not None
            and pipeline.tiles_ahead == epilogue_tiles_ahead
            and pipeline.dependency_width == epilogue_dependency_width
            and pipeline.priority == epilogue_priority
            and spec.instruction_policy.accumulator_initialization
            == accumulator_initialization
        ):
            return spec
    return replace(
        base,
        epilogue=replace(
            base.epilogue,
            pipeline=EpiloguePipelineSpec(
                epilogue_tiles_ahead,
                epilogue_dependency_width,
                epilogue_priority,
                None,
            ),
        ),
        instruction_policy=replace(
            base.instruction_policy,
            accumulator_initialization=accumulator_initialization,
        ),
    )


def q4_decoded_weight_lds_kernel_spec(
    *,
    epilogue_tiles_ahead: int,
    epilogue_dependency_width: int,
    epilogue_priority: int,
) -> ForwardKernelSpec:
    return _decoded_weight_spec(
        "Q4_K",
        epilogue_tiles_ahead=epilogue_tiles_ahead,
        epilogue_dependency_width=epilogue_dependency_width,
        epilogue_priority=epilogue_priority,
        accumulator_initialization="ScalarCopy",
    )


def q5_decoded_weight_lds_kernel_spec(
    *,
    epilogue_tiles_ahead: int,
    epilogue_dependency_width: int,
    epilogue_priority: int,
    accumulator_initialization: str = "ScalarCopy",
) -> ForwardKernelSpec:
    return _decoded_weight_spec(
        "Q5_K",
        epilogue_tiles_ahead=epilogue_tiles_ahead,
        epilogue_dependency_width=epilogue_dependency_width,
        epilogue_priority=epilogue_priority,
        accumulator_initialization=accumulator_initialization,
    )


def q6_structured_kernel_spec(macro_tile0: int) -> ForwardKernelSpec:
    assert macro_tile0 in (64, 128)
    return _find_spec("Q6_K", lambda spec: spec.macro_tile == (macro_tile0, 64))


def q8_hip_tiled_lds_kernel_spec(depth_u: int = 32) -> ForwardKernelSpec:
    base = _find_spec(
        "Q8_0",
        lambda spec: (
            spec.global_memory.weight_staging == "Q8HipTiledLds"
            and spec.lds.address_hoist == "HipTile"
        ),
    )
    assert depth_u in (32, 64)
    return replace(base, geometry=replace(base.geometry, depth_u=depth_u))


def q8_small_m_tiled_lds_kernel_spec(macro_tile0: int) -> ForwardKernelSpec:
    assert macro_tile0 in (32, 64)
    return _find_spec(
        "Q8_0",
        lambda spec: (
            spec.macro_tile == (macro_tile0, 64)
            and spec.lds.address_hoist == "SmallMTile"
        ),
    )


def q8_compact_depth32_tiled_lds_kernel_spec(
    macro_tile0: int = 128,
) -> ForwardKernelSpec:
    if macro_tile0 == 128:
        return _find_spec(
            "Q8_0",
            lambda spec: spec.lds.address_hoist == "CompactDepth32WeightRows",
        )
    base = q8_small_m_tiled_lds_kernel_spec(macro_tile0)
    return replace(base, lds=LdsSpec("CompactDepth32WeightRows"))
