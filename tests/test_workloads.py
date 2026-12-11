"""Workload case enumeration, family/prior resolution, and benchmark input invariants."""

import contextlib
import gc

import gguf
import pytest
import torch

from tools.case_data import (
    prepare_benchmark_input,
    prepare_correctness_case,
    synthetic_packed,
    synthetic_packed_and_logical,
)
from tools.cases import (
    MODEL_FAMILIES,
    all_cases,
    case_for_key,
    cases_for_category,
    resolve_prior,
    select_cases,
)
from tools.direct_launcher import (
    allocate_outputs,
    build_direct_launcher,
    quantize_activations,
)
from tools.gguf_dequant_compat import dequantize_logical
from tools.quant_formats import ALL_QUANT_FORMATS
from tools.schema import (
    ALL_CATEGORIES,
    MMB_HIP,
    MMQ_GGTENSILE,
    MMQ_HIP,
    Operation,
    ProblemKey,
)
from tools.workload_prior import LEARNED_PRIOR_FOR_FAMILY


def test_all_cases_cover_every_operation_and_category() -> None:
    cases = all_cases()
    assert cases
    assert {case.operation for case in cases} == set(Operation)
    for case in cases:
        assert case.families
        assert set(case.families) <= set(MODEL_FAMILIES)
        assert case.rows > 0 and case.out_features > 0 and case.in_features > 0
        assert case.groups >= 1
    for category in ALL_CATEGORIES:
        assert cases_for_category(category)


def test_select_cases_filters_by_category_and_rejects_ambiguous_selectors() -> None:
    mmb_cases = select_cases(Operation.GROUPED_FWD, "qwen", categories=(MMB_HIP,))
    assert mmb_cases
    assert all(case.quant_type in {"IQ2_S", "IQ2_XS", "IQ3_XXS"} for case in mmb_cases)

    hip_batched = select_cases(
        Operation.BATCHED_BWD, "deepseek", categories=(MMQ_HIP, MMQ_GGTENSILE)
    )
    assert len(hip_batched) == 3
    assert all(case.groups == 8 for case in hip_batched)

    with pytest.raises(ValueError, match="matched 0"):
        select_cases(Operation.DENSE_FWD, "qwen", ("nonexistent_selector",))


def test_resolve_prior_enforces_family_agreement() -> None:
    routed = select_cases(Operation.GROUPED_FWD, "qwen")[0]
    family, prior = resolve_prior(routed, "qwen", None)
    assert family == "qwen"
    assert prior == LEARNED_PRIOR_FOR_FAMILY["qwen"]

    with pytest.raises(ValueError, match="not asked by workload family"):
        resolve_prior(routed, "qwen", "deepseek-learned")

    with pytest.raises(ValueError, match="law of"):
        resolve_prior(routed, "qwen", "qwen4-35b-learned")


def test_prepare_benchmark_input_always_sets_resolved_family() -> None:
    dense = select_cases(Operation.DENSE_FWD, "qwen")[0]
    dense_inp = prepare_benchmark_input(dense, expert_prior=None, family="qwen", seed=0)
    assert dense_inp.prepared.family == "qwen"
    assert dense_inp.prepared.logical_weights_are_active_subset is False

    routed = select_cases(Operation.GROUPED_FWD, "qwen")[0]
    routed_inp = prepare_benchmark_input(
        routed, expert_prior=None, family="qwen", seed=0, route_vectors=2
    )
    assert routed_inp.prepared.family == "qwen"
    assert routed_inp.route_bank is not None and len(routed_inp.route_bank) == 2


def test_gpu_tiled_synthetic_weights_match_full_dequantize_bitwise() -> None:
    device = torch.device("cuda")
    for quant_type in sorted(ALL_QUANT_FORMATS):
        packed_fast, logical_fast = synthetic_packed_and_logical(
            quant_type, 33, 256, planes=3, seed=7, device=device, decode=True
        )
        packed_ref = torch.from_numpy(
            synthetic_packed(quant_type, 33, 256, planes=3, seed=7)
        ).to(device)
        logical_ref = dequantize_logical(
            packed_ref,
            gguf.GGMLQuantizationType[quant_type],
            (3, 33, 256),
            device=device,
        )
        assert torch.equal(packed_fast, packed_ref), quant_type
        assert logical_fast is not None and torch.equal(logical_fast, logical_ref), (
            quant_type
        )


@pytest.mark.parametrize(
    ("key", "category"),
    (
        (ProblemKey(Operation.DENSE_FWD, "Q4_K", 2048, 512, 2048), MMQ_GGTENSILE),
        (ProblemKey(Operation.DENSE_BWD, "Q5_K", 64, 248320, 2048), MMQ_HIP),
        (ProblemKey(Operation.GROUPED_BWD, "Q4_K", 16384, 2048, 512), MMQ_GGTENSILE),
        (ProblemKey(Operation.GROUPED_PAIR_FWD, "IQ2_XXS", 16384, 512, 2048), MMB_HIP),
    ),
    ids=("dense_fwd", "dense_bwd_split_k", "grouped_bwd_row_task", "mmb_row_task"),
)
def test_direct_launcher_bind_matches_call_bitwise(key: ProblemKey, category) -> None:
    case = case_for_key(key)
    prepared = prepare_correctness_case(
        case, device=torch.device("cuda"), family=case.families[0]
    )
    with contextlib.ExitStack() as stack:
        workspace = (
            quantize_activations(case.key, prepared.input, stack=stack)
            if category != MMB_HIP
            and case.operation.is_forward
            and prepared.input is not None
            else None
        )
        route = prepared.route if case.operation.is_routed else None
        launcher = build_direct_launcher(
            case.key,
            category,
            packed_weights=prepared.packed_weights,
            input_tensor=prepared.input,
            grad_outputs=prepared.grad_outputs,
            workspace=workspace,
            route_entries=int(route.expert_indices.numel())
            if route is not None
            else None,
            stack=stack,
        )
        prepared_launch = launcher.prepare_route(route, stack)
        out_call = allocate_outputs(case.key, launcher.device)
        out_bind = allocate_outputs(case.key, launcher.device)
        prepared_launch.call(out_call)
        bound = prepared_launch.bind(out_bind)
        # Drop launcher and prepared_launch and churn the caching allocator so
        # any unretained row-task / split-K / output buffer would be clobbered.
        del prepared_launch, launcher
        gc.collect()
        clobber = torch.full((4 * 1024 * 1024,), 0x7F, dtype=torch.uint8, device="cuda")
        bound()
        torch.cuda.synchronize()
        del clobber
        for left, right in zip(out_call, out_bind, strict=True):
            assert torch.equal(left, right)
