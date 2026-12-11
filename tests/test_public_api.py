"""Public PyTorch API contracts: determinism, autograd, torch.compile, and C++ validation."""

import pytest
import torch

import torch_ggml_ops
from tools.case_data import PreparedCase, prepare_correctness_case
from tools.cases import case_for_key
from tools.correctness import assert_external_reference, external_reference
from tools.public_runner import run_public
from tools.schema import Algorithm, Operation, ProblemKey
from torch_ggml_ops._contract import quant_workspace_elements

_DETERMINISM_SPECS = (
    (ProblemKey(Operation.DENSE_FWD, "Q4_K", 2048, 512, 2048), Algorithm.MMQ),
    (ProblemKey(Operation.DENSE_BWD, "Q4_K", 2048, 512, 2048), Algorithm.MMQ),
    (
        ProblemKey(Operation.BATCHED_FWD, "Q8_0", 2048, 1024, 4096, groups=8),
        Algorithm.MMQ,
    ),
    (
        ProblemKey(Operation.BATCHED_BWD, "Q8_0", 2048, 1024, 4096, groups=8),
        Algorithm.MMQ,
    ),
    (ProblemKey(Operation.GROUPED_FWD, "Q4_K", 16384, 2048, 512), Algorithm.MMQ),
    (ProblemKey(Operation.GROUPED_PAIR_FWD, "Q3_K", 16384, 512, 2048), Algorithm.MMQ),
    (ProblemKey(Operation.GROUPED_FWD, "IQ2_S", 16384, 2048, 512), Algorithm.MMB),
    (
        ProblemKey(Operation.GROUPED_PAIR_FWD, "IQ2_XXS", 16384, 512, 2048),
        Algorithm.MMB,
    ),
)


def _flat(value: torch.Tensor | tuple[torch.Tensor, ...]) -> tuple[torch.Tensor, ...]:
    return value if isinstance(value, tuple) else (value,)


@pytest.fixture(
    scope="module",
    params=_DETERMINISM_SPECS,
    ids=lambda spec: f"{spec[1].value}-{spec[0].operation.value}-{spec[0].quant_type}",
)
def prepared_spec(
    request: pytest.FixtureRequest,
) -> tuple[PreparedCase, Algorithm, tuple[torch.Tensor, ...] | None]:
    key, algorithm = request.param
    case = case_for_key(key)
    prepared = prepare_correctness_case(
        case, device=torch.device("cuda"), family=case.families[0]
    )
    prepacked = None
    if algorithm is Algorithm.MMB:
        quant = int(prepared.tensor_types[0])
        prepacked = tuple(
            torch_ggml_ops.prepack_mmb_weight(w, quant) for w in prepared.packed_weights
        )
    return prepared, algorithm, prepacked


def test_repeated_public_call_is_bitwise_identical(
    prepared_spec: tuple[PreparedCase, Algorithm, tuple[torch.Tensor, ...] | None],
) -> None:
    prepared, algorithm, prepacked = prepared_spec
    first = _flat(
        run_public(prepared.case, prepared, algorithm, prepacked_weights=prepacked)
    )
    second = _flat(
        run_public(prepared.case, prepared, algorithm, prepacked_weights=prepacked)
    )
    for left, right in zip(first, second, strict=True):
        assert torch.equal(left, right)


def test_output_depends_on_input_operand(
    prepared_spec: tuple[PreparedCase, Algorithm, tuple[torch.Tensor, ...] | None],
) -> None:
    prepared, algorithm, prepacked = prepared_spec
    baseline = _flat(
        run_public(prepared.case, prepared, algorithm, prepacked_weights=prepacked)
    )
    if prepared.input is not None:
        saved = prepared.input
        prepared.input = saved.clone()
        prepared.input[0].neg_()
        mutated = _flat(
            run_public(prepared.case, prepared, algorithm, prepacked_weights=prepacked)
        )
        prepared.input = saved
    else:
        saved_grads = prepared.grad_outputs
        changed = list(saved_grads)
        changed[0] = changed[0].clone()
        changed[0][0].neg_()
        prepared.grad_outputs = tuple(changed)
        mutated = _flat(
            run_public(prepared.case, prepared, algorithm, prepacked_weights=prepacked)
        )
        prepared.grad_outputs = saved_grads
    for before, after in zip(baseline, mutated, strict=True):
        assert int(torch.count_nonzero(before != after)) > 0


def test_inplace_dense_apis_match_functional_and_split_k() -> None:
    # Standard forward + backward
    fwd_case = case_for_key(ProblemKey(Operation.DENSE_FWD, "Q4_K", 2048, 512, 2048))
    prepared = prepare_correctness_case(fwd_case, device=torch.device("cuda"))
    assert prepared.input is not None
    quant = int(prepared.tensor_types[0])
    functional = torch_ggml_ops.mmq(
        prepared.input, prepared.packed_weights[0], quant, fwd_case.out_features
    )
    output = torch.empty_like(functional)
    workspace = torch.empty(
        quant_workspace_elements(prepared.input.numel()),
        dtype=torch.uint8,
        device=prepared.input.device,
    )
    torch_ggml_ops.mmq_inplace(
        prepared.input,
        prepared.packed_weights[0],
        quant,
        fwd_case.out_features,
        output,
        workspace,
    )
    assert torch.equal(output, functional)

    # Non-split-K backward in-place
    bwd_case = case_for_key(ProblemKey(Operation.DENSE_BWD, "Q4_K", 2048, 512, 2048))
    bwd_prepared = prepare_correctness_case(bwd_case, device=torch.device("cuda"))
    expected_bwd = run_public(bwd_case, bwd_prepared, Algorithm.MMQ)
    grad_input = torch.empty(
        bwd_case.rows, bwd_case.in_features, dtype=torch.bfloat16, device="cuda"
    )
    torch_ggml_ops.mmq_grad_input_inplace(
        bwd_prepared.grad_outputs[0],
        bwd_prepared.packed_weights[0],
        int(bwd_prepared.tensor_types[0]),
        bwd_case.in_features,
        grad_input,
    )
    assert torch.equal(grad_input, expected_bwd)

    # Split-K backward in-place
    split_case = case_for_key(ProblemKey(Operation.DENSE_BWD, "Q5_K", 64, 248320, 2048))
    split_prepared = prepare_correctness_case(split_case, device=torch.device("cuda"))
    split_ref = external_reference(split_prepared)
    assert isinstance(split_ref, torch.Tensor)
    split_grad_input = torch.empty(
        split_case.rows, split_case.in_features, dtype=torch.bfloat16, device="cuda"
    )
    torch_ggml_ops.mmq_grad_input_inplace(
        split_prepared.grad_outputs[0],
        split_prepared.packed_weights[0],
        int(split_prepared.tensor_types[0]),
        split_case.in_features,
        split_grad_input,
    )
    assert_external_reference(split_grad_input, split_ref, "split_k_inplace")


@pytest.mark.parametrize(
    ("key", "algorithm"),
    (
        (
            ProblemKey(Operation.GROUPED_PAIR_FWD, "Q3_K", 16384, 512, 2048),
            Algorithm.MMQ,
        ),
        (
            ProblemKey(Operation.GROUPED_PAIR_FWD, "IQ2_XXS", 16384, 512, 2048),
            Algorithm.MMB,
        ),
    ),
    ids=("mmq_pair", "mmb_pair"),
)
def test_pair_autograd_supports_single_missing_cotangent(
    key: ProblemKey, algorithm: Algorithm
) -> None:
    case = case_for_key(key)
    prepared = prepare_correctness_case(
        case, device=torch.device("cuda"), family=case.families[0]
    )
    assert prepared.input is not None and prepared.route is not None
    quant = int(prepared.tensor_types[0])
    weights = (
        tuple(
            torch_ggml_ops.prepack_mmb_weight(w, quant) for w in prepared.packed_weights
        )
        if algorithm is Algorithm.MMB
        else prepared.packed_weights
    )
    grad_out = torch.randn(
        case.rows, case.out_features, device="cuda", dtype=torch.bfloat16
    )

    for active_branch in (0, 1):
        inp = prepared.input.detach().clone().requires_grad_(True)
        if algorithm is Algorithm.MMB:
            outs = torch_ggml_ops.grouped_mmb_prepacked_pair(
                inp,
                weights[0],
                weights[1],
                prepared.route.expert_indices,
                prepared.route.expert_offsets,
                quant,
                case.out_features,
            )
        else:
            outs = torch_ggml_ops.grouped_mmq_pair(
                inp,
                weights[0],
                weights[1],
                prepared.route.expert_indices,
                prepared.route.expert_offsets,
                quant,
                case.out_features,
            )
        (grad_in,) = torch.autograd.grad(outs[active_branch], inp, grad_out)
        # Compare against passing explicit zeros on the inactive branch.
        inp2 = prepared.input.detach().clone().requires_grad_(True)
        outs2 = (
            torch_ggml_ops.grouped_mmb_prepacked_pair(
                inp2,
                weights[0],
                weights[1],
                prepared.route.expert_indices,
                prepared.route.expert_offsets,
                quant,
                case.out_features,
            )
            if algorithm is Algorithm.MMB
            else torch_ggml_ops.grouped_mmq_pair(
                inp2,
                weights[0],
                weights[1],
                prepared.route.expert_indices,
                prepared.route.expert_offsets,
                quant,
                case.out_features,
            )
        )
        zeros = torch.zeros_like(grad_out)
        grads = (grad_out, zeros) if active_branch == 0 else (zeros, grad_out)
        (expected,) = torch.autograd.grad(outs2, inp2, grads)
        assert torch.equal(grad_in, expected)


def test_public_mmq_and_mmb_ops_compile_fullgraph() -> None:
    dense_case = case_for_key(ProblemKey(Operation.DENSE_FWD, "Q4_K", 2048, 512, 2048))
    dense = prepare_correctness_case(dense_case, device=torch.device("cuda"))
    assert dense.input is not None
    q_dense = int(dense.tensor_types[0])

    @torch.compile(fullgraph=True)
    def compiled_mmq(x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
        return torch_ggml_ops.mmq(x, w, q_dense, dense_case.out_features)

    assert torch.equal(
        compiled_mmq(dense.input, dense.packed_weights[0]),
        torch_ggml_ops.mmq(
            dense.input, dense.packed_weights[0], q_dense, dense_case.out_features
        ),
    )

    batched_case = case_for_key(
        ProblemKey(Operation.BATCHED_FWD, "Q8_0", 2048, 1024, 4096, groups=8)
    )
    batched = prepare_correctness_case(batched_case, device=torch.device("cuda"))
    assert batched.input is not None
    q_batched = int(batched.tensor_types[0])

    @torch.compile(fullgraph=True)
    def compiled_batched(x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
        return torch_ggml_ops.batched_mmq(x, w, q_batched, batched_case.out_features)

    assert torch.equal(
        compiled_batched(batched.input, batched.packed_weights[0]),
        torch_ggml_ops.batched_mmq(
            batched.input,
            batched.packed_weights[0],
            q_batched,
            batched_case.out_features,
        ),
    )

    mmb_case = case_for_key(
        ProblemKey(Operation.GROUPED_PAIR_FWD, "IQ2_XXS", 16384, 512, 2048)
    )
    mmb = prepare_correctness_case(
        mmb_case, device=torch.device("cuda"), family=mmb_case.families[0]
    )
    assert mmb.input is not None and mmb.route is not None
    q_mmb = int(mmb.tensor_types[0])
    w0 = torch_ggml_ops.prepack_mmb_weight(mmb.packed_weights[0], q_mmb)
    w1 = torch_ggml_ops.prepack_mmb_weight(mmb.packed_weights[1], q_mmb)

    @torch.compile(fullgraph=True)
    def compiled_mmb(
        x: torch.Tensor,
        a: torch.Tensor,
        b: torch.Tensor,
        idx: torch.Tensor,
        off: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        return torch_ggml_ops.grouped_mmb_prepacked_pair(
            x, a, b, idx, off, q_mmb, mmb_case.out_features
        )

    eager = torch_ggml_ops.grouped_mmb_prepacked_pair(
        mmb.input,
        w0,
        w1,
        mmb.route.expert_indices,
        mmb.route.expert_offsets,
        q_mmb,
        mmb_case.out_features,
    )
    traced = compiled_mmb(
        mmb.input, w0, w1, mmb.route.expert_indices, mmb.route.expert_offsets
    )
    assert torch.equal(traced[0], eager[0])
    assert torch.equal(traced[1], eager[1])


def test_cpp_validation_rejects_malformed_inputs_and_keys() -> None:
    dense_case = case_for_key(ProblemKey(Operation.DENSE_FWD, "Q4_K", 2048, 512, 2048))
    dense = prepare_correctness_case(dense_case, device=torch.device("cuda"))
    assert dense.input is not None
    q_dense = int(dense.tensor_types[0])

    # Unsupported exact MMQ key
    with pytest.raises(RuntimeError, match="unsupported exact MMQ deployment key"):
        torch_ggml_ops.mmq(
            dense.input[:129], dense.packed_weights[0], q_dense, dense_case.out_features
        )

    # Wrong workspace size on mmq_inplace
    with pytest.raises(RuntimeError, match="invalid element count"):
        torch_ggml_ops.mmq_inplace(
            dense.input,
            dense.packed_weights[0],
            q_dense,
            dense_case.out_features,
            torch.empty(
                dense_case.rows,
                dense_case.out_features,
                dtype=torch.bfloat16,
                device="cuda",
            ),
            torch.empty(16, dtype=torch.uint8, device="cuda"),
        )

    # 1-D input on batched_mmq fails closed in C++
    batched_case = case_for_key(
        ProblemKey(Operation.BATCHED_FWD, "Q8_0", 2048, 1024, 4096, groups=8)
    )
    batched = prepare_correctness_case(batched_case, device=torch.device("cuda"))
    with pytest.raises(RuntimeError, match="at least two dimensions"):
        torch_ggml_ops.batched_mmq(
            torch.zeros(4096, dtype=torch.bfloat16, device="cuda"),
            batched.packed_weights[0],
            int(batched.tensor_types[0]),
            batched_case.out_features,
        )

    # Grouped MMB validation boundaries (1-D input, dtype, contiguity, rank, bad second bank, bad key)
    mmb_case = case_for_key(
        ProblemKey(Operation.GROUPED_PAIR_FWD, "IQ2_XXS", 16384, 512, 2048)
    )
    mmb = prepare_correctness_case(
        mmb_case, device=torch.device("cuda"), family=mmb_case.families[0]
    )
    assert mmb.input is not None and mmb.route is not None
    q_mmb = int(mmb.tensor_types[0])
    w0 = torch_ggml_ops.prepack_mmb_weight(mmb.packed_weights[0], q_mmb)
    w1 = torch_ggml_ops.prepack_mmb_weight(mmb.packed_weights[1], q_mmb)
    idx, off = mmb.route.expert_indices, mmb.route.expert_offsets

    # 1-D input must not IndexError in Python. C++ checks dim() == 2 first.
    with pytest.raises(RuntimeError, match="shape \\[rows, in_features\\]"):
        torch_ggml_ops.grouped_mmb_prepacked_pair(
            mmb.input[0], w0, w1, idx, off, q_mmb, mmb_case.out_features
        )
    with pytest.raises(RuntimeError, match="unsupported prepacked MMB deployment key"):
        torch_ggml_ops.grouped_mmb_prepacked_pair(
            mmb.input, w0, w1, idx, off, q_mmb, 1024
        )
    with pytest.raises(RuntimeError, match="invalid dtype"):
        torch_ggml_ops.grouped_mmb_prepacked_pair(
            mmb.input.float(), w0, w1, idx, off, q_mmb, mmb_case.out_features
        )
    with pytest.raises(RuntimeError, match="must be contiguous"):
        torch_ggml_ops.grouped_mmb_prepacked_pair(
            mmb.input.repeat(2, 1)[::2],
            w0,
            w1,
            idx,
            off,
            q_mmb,
            mmb_case.out_features,
        )
    with pytest.raises(RuntimeError, match="prepack_mmb_weight"):
        torch_ggml_ops.grouped_mmb_prepacked_pair(
            mmb.input,
            mmb.packed_weights[0],
            w1,
            idx,
            off,
            q_mmb,
            mmb_case.out_features,
        )
    with pytest.raises(RuntimeError, match="second_prepacked_weight"):
        torch_ggml_ops.grouped_mmb_prepacked_pair(
            mmb.input,
            w0,
            w1[:, :-16].contiguous(),
            idx,
            off,
            q_mmb,
            mmb_case.out_features,
        )
    with pytest.raises(RuntimeError, match="must be 1-D"):
        torch_ggml_ops.grouped_mmb_prepacked_pair(
            mmb.input,
            w0,
            w1,
            idx.reshape(1, -1),
            off,
            q_mmb,
            mmb_case.out_features,
        )


def test_mmb_handles_non_tile_aligned_row_count() -> None:
    # Regression guard for ceiling division in row_task_capacity on arbitrary R.
    mmb_case = case_for_key(
        ProblemKey(Operation.GROUPED_FWD, "IQ2_S", 16384, 2048, 512)
    )
    prepared = prepare_correctness_case(
        mmb_case, device=torch.device("cuda"), family=mmb_case.families[0]
    )
    quant = int(prepared.tensor_types[0])
    prepacked = torch_ggml_ops.prepack_mmb_weight(prepared.packed_weights[0], quant)
    rows = 100
    x = torch.randn(rows, 512, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    idx = torch.tensor([0, 2, 5, 7], device="cuda", dtype=torch.int64)
    off = torch.tensor([25, 50, 75, 100], device="cuda", dtype=torch.int32)
    out = torch_ggml_ops.grouped_mmb_prepacked(x, prepacked, idx, off, quant, 2048)
    assert tuple(out.shape) == (rows, 2048)
    assert torch.isfinite(out).all()
    (grad_x,) = torch.autograd.grad(out, x, torch.ones_like(out))
    assert tuple(grad_x.shape) == (rows, 512)
    assert torch.isfinite(grad_x).all()


def test_mmb_handles_sparse_routes_with_fewer_rows_than_groups() -> None:
    # Exercises wave32-shuffle row_task_setup with >256 groups and empty entries
    # (`rows < num_groups`) plus the exact `min(rows, num_groups)` capacity bound.
    from torch_ggml_ops._contract import row_task_capacity

    assert row_task_capacity(10, 300, 128) == 10
    assert row_task_capacity(100, 4, 128) == 4
    assert row_task_capacity(129, 1, 128) == 2
    assert row_task_capacity(256, 2, 128) == 3

    mmb_case = case_for_key(
        ProblemKey(Operation.GROUPED_FWD, "IQ2_S", 16384, 2048, 512)
    )
    prepared = prepare_correctness_case(
        mmb_case, device=torch.device("cuda"), family=mmb_case.families[0]
    )
    quant = int(prepared.tensor_types[0])
    prepacked = torch_ggml_ops.prepack_mmb_weight(prepared.packed_weights[0], quant)

    # 300 route entries (> 256 so row_task_setup executes multiple 256-group chunks),
    # only 3 non-empty entries totaling 10 rows.
    num_groups = 300
    if prepacked.shape[0] < num_groups:
        repeats = (num_groups + prepacked.shape[0] - 1) // prepacked.shape[0]
        prepacked = prepacked.repeat(repeats, 1)[:num_groups].contiguous()
    rows = 10
    idx = torch.arange(num_groups, device="cuda", dtype=torch.int64)
    counts = torch.zeros(num_groups, device="cuda", dtype=torch.int32)
    counts[0] = 3
    counts[150] = 2
    counts[299] = 5
    off = torch.cumsum(counts, dim=0, dtype=torch.int32)

    x = torch.randn(rows, 512, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    out = torch_ggml_ops.grouped_mmb_prepacked(x, prepacked, idx, off, quant, 2048)
    (grad_x,) = torch.autograd.grad(out, x, torch.ones_like(out))

    # Compare against the same 3 active groups compacted without empty entries.
    compact_idx = torch.tensor([0, 150, 299], device="cuda", dtype=torch.int64)
    compact_off = torch.tensor([3, 5, 10], device="cuda", dtype=torch.int32)
    x_ref = x.detach().clone().requires_grad_(True)
    out_ref = torch_ggml_ops.grouped_mmb_prepacked(
        x_ref, prepacked, compact_idx, compact_off, quant, 2048
    )
    (grad_ref,) = torch.autograd.grad(out_ref, x_ref, torch.ones_like(out_ref))
    assert torch.equal(out, out_ref)
    assert torch.equal(grad_x, grad_ref)
