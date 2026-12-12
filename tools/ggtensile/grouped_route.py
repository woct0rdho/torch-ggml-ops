"""Unified routed & device row-task ABI prologues for grouped forward/backward/MMB kernels."""

from dataclasses import dataclass
from typing import Protocol

from tools.abi import (
    GROUPED_FWD_ABI,
    GROUPED_PAIR_FWD_ABI,
    GROUPED_PAIR_FWD_ROW_TASK_ABI,
    KernelAbi,
)

from .grouped_mmq_fwd_pair_physical import (
    GroupedPairRowTaskScalarRegisterPlan,
    GroupedPairScalarRegisterPlan,
    GroupedPairSerialScalarRegisterPlan,
)
from .grouped_mmq_fwd_pair_spec import GroupedForwardPairRouteState
from .grouped_mmq_fwd_spec import GroupedRouteState
from .kernel_writer_assembly import (
    Assembly,
    RegisterAssignment,
    emit_pointer_kernarg_loads,
    emit_scale_sgpr_u32,
    emit_u64_stride_pointer_rebase,
)
from .schema import require


class _GroupedBaseRouteScalarRegisters(Protocol):
    @property
    def kernarg(self) -> RegisterAssignment: ...

    @property
    def gemm_index(self) -> RegisterAssignment: ...

    @property
    def activations(self) -> RegisterAssignment: ...

    @property
    def nrows_activation(self) -> RegisterAssignment: ...

    @property
    def bytes_per_expert(self) -> RegisterAssignment: ...

    @property
    def row_begin(self) -> RegisterAssignment: ...

    @property
    def row_end(self) -> RegisterAssignment: ...

    @property
    def expert(self) -> RegisterAssignment: ...

    @property
    def route_offset(self) -> RegisterAssignment: ...

    @property
    def pointer_offset(self) -> RegisterAssignment: ...


class _GroupedSerialRouteScalarRegisters(_GroupedBaseRouteScalarRegisters, Protocol):
    @property
    def num_experts(self) -> RegisterAssignment: ...

    @property
    def nrows_weight(self) -> RegisterAssignment: ...

    @property
    def blocks_per_weight_row(self) -> RegisterAssignment: ...


class GroupedRouteScalarRegisters(_GroupedSerialRouteScalarRegisters, Protocol):
    @property
    def weights(self) -> RegisterAssignment: ...

    @property
    def output(self) -> RegisterAssignment: ...

    @property
    def expert_indices(self) -> RegisterAssignment: ...

    @property
    def expert_offsets(self) -> RegisterAssignment: ...


def emit_kernarg_pointer_loads(
    asm: Assembly,
    kernarg_ptr: int,
    abi: KernelAbi,
    pointer_args: tuple[tuple[int, str], ...],
    *,
    comment: str | None = None,
) -> None:
    """Emit 64-bit scalar loads for named pointer arguments from the kernarg segment."""
    if comment is not None:
        asm.comment(comment)
    for register, argument_name in pointer_args:
        asm.inst(
            f"s_load_dwordx2 s[{register}:{register + 1}], "
            f"s[{kernarg_ptr}:{kernarg_ptr + 1}], 0x{abi.offset(argument_name):x}"
        )


def emit_exact_shape_guard(
    asm: Assembly,
    checks: tuple[tuple[int, int], ...],
    exit_label: str,
    comment: str,
) -> None:
    """Reject launch arguments outside this exact compiled kernel key."""
    asm.comment(comment)
    for register, expected in checks:
        asm.inst(f"s_cmp_lg_u32 s{register}, {expected}")
        asm.inst(f"s_cbranch_scc1 {exit_label}")


def emit_serial_route_load_and_guard(
    asm: Assembly,
    *,
    gemm_index: int,
    offset_reg: int,
    expert_indices: int,
    expert_offsets: int,
    expert: int,
    row_begin: int,
    row_end: int,
    num_experts: int,
    rows_reg: int,
    label_prefix: str,
    exit_label: str,
    load_comment: str,
    guard_comment: str | None = None,
    route_rows: int | None = None,
    route_output_bytes: int | None = None,
    row_stride_bytes: int | None = None,
) -> None:
    """Load one cumulative route entry and guard invalid experts or empty/OOB ranges."""
    first_label = f"{label_prefix}FirstRoute"
    loaded_label = f"{label_prefix}RouteLoaded"
    asm.comment(load_comment)
    asm.inst(f"s_lshl_b32 s{offset_reg}, s{gemm_index}, 2")
    asm.inst(
        f"s_load_dword s{row_end}, s[{expert_offsets}:{expert_offsets + 1}], "
        f"s{offset_reg}"
    )
    asm.inst(f"s_lshl_b32 s{offset_reg}, s{gemm_index}, 3")
    asm.inst(
        f"s_load_dwordx2 s[{expert}:{expert + 1}], "
        f"s[{expert_indices}:{expert_indices + 1}], s{offset_reg}"
    )
    asm.inst(f"s_cmp_eq_u32 s{gemm_index}, 0")
    asm.inst(f"s_cbranch_scc1 {first_label}")
    asm.inst(f"s_lshl_b32 s{offset_reg}, s{gemm_index}, 2")
    asm.inst(f"s_sub_u32 s{offset_reg}, s{offset_reg}, 4")
    asm.inst(
        f"s_load_dword s{row_begin}, s[{expert_offsets}:{expert_offsets + 1}], "
        f"s{offset_reg}"
    )
    asm.inst(f"s_branch {loaded_label}")
    asm.label(first_label)
    asm.inst(f"s_mov_b32 s{row_begin}, 0")
    asm.label(loaded_label)
    asm.inst("s_waitcnt lgkmcnt(0)")
    if guard_comment is not None:
        asm.comment(guard_comment)
    for instruction in (
        f"s_cmp_lg_u32 s{expert + 1}, 0",
        f"s_cmp_ge_u32 s{expert}, s{num_experts}",
        f"s_cmp_lt_i32 s{row_begin}, 0",
        f"s_cmp_le_i32 s{row_end}, s{row_begin}",
        f"s_cmp_gt_u32 s{row_end}, s{rows_reg}",
    ):
        asm.inst(instruction)
        asm.inst(f"s_cbranch_scc1 {exit_label}")
    if route_rows is not None:
        asm.inst(f"s_sub_u32 s{route_rows}, s{row_end}, s{row_begin}")
        if route_output_bytes is not None and row_stride_bytes is not None:
            emit_scale_sgpr_u32(asm, route_output_bytes, row_stride_bytes, route_rows)


def emit_row_task_load_and_guard(
    asm: Assembly,
    *,
    task_index: int,
    offset_reg: int,
    task_count: int,
    task_experts: int,
    task_row_starts: int,
    task_row_ends: int,
    expert: int,
    row_begin: int,
    row_end: int,
    exit_label: str,
    load_comment: str,
    guard_comment: str | None = None,
    num_experts: int | None = None,
    rows_reg: int | None = None,
    expected_rows: int | None = None,
    route_rows: int | None = None,
    route_output_bytes: int | None = None,
    row_stride_bytes: int | None = None,
) -> None:
    """Load one device-built row task and guard inactive or out-of-range entries."""
    asm.comment(load_comment)
    asm.inst(f"s_load_dword s{offset_reg}, s[{task_count}:{task_count + 1}], 0x0")
    asm.inst("s_waitcnt lgkmcnt(0)")
    asm.inst(f"s_cmp_le_i32 s{offset_reg}, 0")
    asm.inst(f"s_cbranch_scc1 {exit_label}")
    asm.inst(f"s_cmp_ge_u32 s{task_index}, s{offset_reg}")
    asm.inst(f"s_cbranch_scc1 {exit_label}")
    asm.inst(f"s_lshl_b32 s{offset_reg}, s{task_index}, 2")
    for destination, pointer in (
        (expert, task_experts),
        (row_begin, task_row_starts),
        (row_end, task_row_ends),
    ):
        asm.inst(
            f"s_load_dword s{destination}, s[{pointer}:{pointer + 1}], s{offset_reg}"
        )
    asm.inst("s_waitcnt lgkmcnt(0)")
    if guard_comment is not None:
        asm.comment(guard_comment)
    guards = [f"s_cmp_lt_i32 s{expert}, 0"]
    if num_experts is not None and num_experts >= 0:
        guards.append(f"s_cmp_ge_u32 s{expert}, s{num_experts}")
    rows_bound = (
        f"s{rows_reg}" if rows_reg is not None and rows_reg >= 0 else str(expected_rows)
    )
    guards.extend(
        [
            f"s_cmp_lt_i32 s{row_begin}, 0",
            f"s_cmp_le_i32 s{row_end}, s{row_begin}",
            f"s_cmp_gt_u32 s{row_end}, {rows_bound}",
        ]
    )
    for instruction in guards:
        asm.inst(instruction)
        asm.inst(f"s_cbranch_scc1 {exit_label}")
    if route_rows is not None:
        asm.inst(f"s_sub_u32 s{route_rows}, s{row_end}, s{row_begin}")
        if route_output_bytes is not None and row_stride_bytes is not None:
            emit_scale_sgpr_u32(asm, route_output_bytes, row_stride_bytes, route_rows)


def emit_grouped_pointer_rebase(
    asm: Assembly,
    *,
    expert: int,
    bytes_per_expert: int,
    temporary_lo: int,
    temporary_hi: int,
    weight_pointers: tuple[int, ...],
    weight_comment: str,
    row_begin: int | None = None,
    row_rebased_groups: tuple[tuple[int, tuple[int, ...]], ...] = (),
    row_comment: str | None = None,
) -> None:
    """Rebase packed expert weight banks (with bytes_per_expert.hi == 0) and row pointers."""
    asm.comment(weight_comment)
    emit_u64_stride_pointer_rebase(
        asm,
        index_sgpr=expert,
        stride_sgpr=bytes_per_expert,
        temporary_lo=temporary_lo,
        temporary_hi=temporary_hi,
        pointers=weight_pointers,
        stride_hi_is_zero=True,
    )
    if row_comment is not None:
        asm.comment(row_comment)
    if row_rebased_groups:
        require(row_begin is not None, "failed requirement: row_begin is not None")
        for stride, pointers in row_rebased_groups:
            asm.inst(f"s_mul_i32 s{temporary_lo}, s{row_begin}, {stride}")
            asm.inst(f"s_mul_hi_u32 s{temporary_hi}, s{row_begin}, {stride}")
            for pointer in pointers:
                asm.inst(f"s_add_u32 s{pointer}, s{pointer}, s{temporary_lo}")
                asm.inst(f"s_addc_u32 s{pointer + 1}, s{pointer + 1}, s{temporary_hi}")


def _emit_forward_serial_kernarg_loads(
    asm: Assembly,
    scalar: _GroupedSerialRouteScalarRegisters,
    abi: KernelAbi,
    pointer_args: tuple[tuple[RegisterAssignment, str], ...],
    comment: str,
) -> None:
    kernarg = scalar.kernarg.first_register
    emit_kernarg_pointer_loads(
        asm,
        kernarg,
        abi,
        tuple((ptr.first_register, name) for ptr, name in pointer_args),
        comment=comment,
    )
    asm.inst(
        f"s_load_dwordx2 s[{scalar.num_experts.first_register}:"
        f"{scalar.nrows_weight.first_register}], "
        f"s[{kernarg}:{kernarg + 1}], "
        f"0x{abi.offset('num_experts'):x}"
    )
    asm.inst(
        f"s_load_dwordx2 s[{scalar.nrows_activation.first_register}:"
        f"{scalar.blocks_per_weight_row.first_register}], "
        f"s[{kernarg}:{kernarg + 1}], "
        f"0x{abi.offset('nrows_activation'):x}"
    )
    asm.inst(
        f"s_load_dwordx2 s[{scalar.bytes_per_expert.first_register}:"
        f"{scalar.bytes_per_expert.first_register + 1}], "
        f"s[{kernarg}:{kernarg + 1}], "
        f"0x{abi.offset('bytes_per_expert'):x}"
    )
    asm.inst("s_waitcnt lgkmcnt(0)")


@dataclass(frozen=True)
class GroupedRouteEmitter:
    """Single-projection routed ABI prologue for grouped forward kernels."""

    registers: GroupedRouteScalarRegisters
    state: GroupedRouteState

    def emit(self, asm: Assembly) -> None:
        scalar = self.registers
        abi = GROUPED_FWD_ABI
        _emit_forward_serial_kernarg_loads(
            asm,
            scalar,
            abi,
            (
                (scalar.weights, "weights"),
                (scalar.activations, "activations"),
                (scalar.output, "dst"),
                (scalar.expert_indices, "expert_indices"),
                (scalar.expert_offsets, "expert_offsets"),
            ),
            f"Load the routed {abi.segment_size}-byte grouped forward ABI.",
        )
        emit_exact_shape_guard(
            asm,
            (
                (scalar.nrows_weight.first_register, self.state.out_features),
                (scalar.nrows_activation.first_register, self.state.aggregate_rows),
                (
                    scalar.blocks_per_weight_row.first_register,
                    self.state.blocks_per_weight_row,
                ),
                (scalar.bytes_per_expert.first_register, self.state.bytes_per_expert),
                (scalar.bytes_per_expert.first_register + 1, 0),
            ),
            ".LGroupedQ4KExit",
            "Reject launch arguments outside this exact grouped key.",
        )
        emit_serial_route_load_and_guard(
            asm,
            gemm_index=scalar.gemm_index.first_register,
            offset_reg=scalar.route_offset.first_register,
            expert_indices=scalar.expert_indices.first_register,
            expert_offsets=scalar.expert_offsets.first_register,
            expert=scalar.expert.first_register,
            row_begin=scalar.row_begin.first_register,
            row_end=scalar.row_end.first_register,
            num_experts=scalar.num_experts.first_register,
            rows_reg=scalar.nrows_activation.first_register,
            label_prefix=".LGroupedQ4K",
            exit_label=".LGroupedQ4KExit",
            load_comment="Load cumulative row bounds and the selected physical expert.",
            guard_comment="Invalid experts and cumulative ranges are inert.",
        )
        emit_grouped_pointer_rebase(
            asm,
            expert=scalar.expert.first_register,
            bytes_per_expert=scalar.bytes_per_expert.first_register,
            temporary_lo=scalar.route_offset.first_register,
            temporary_hi=scalar.pointer_offset.first_register,
            weight_pointers=(scalar.weights.first_register,),
            weight_comment="Rebase the shared packed bank with the full u64 expert stride.",
        )


@dataclass(frozen=True)
class GroupedPairRouteEmitter:
    """Paired-projection routed or row-task ABI prologue for grouped forward."""

    registers: GroupedPairScalarRegisterPlan
    state: GroupedForwardPairRouteState
    quant_type: str = "IQ2_S"
    label_token: str = "IQ2S"

    @property
    def exit_label(self) -> str:
        return f".LGroupedPair{self.label_token}Exit"

    def emit(self, asm: Assembly) -> None:
        scalar = self.registers
        if isinstance(scalar, GroupedPairRowTaskScalarRegisterPlan):
            self._emit_row_task(asm, scalar)
        else:
            if not isinstance(scalar, GroupedPairSerialScalarRegisterPlan):
                raise TypeError(
                    "expected GroupedPairSerialScalarRegisterPlan for serial route"
                )
            self._emit_serial(asm, scalar)

    def _emit_serial(
        self,
        asm: Assembly,
        scalar: GroupedPairSerialScalarRegisterPlan,
    ) -> None:
        abi = GROUPED_PAIR_FWD_ABI
        _emit_forward_serial_kernarg_loads(
            asm,
            scalar,
            abi,
            (
                (scalar.weights_first, "weights_first"),
                (scalar.weights_second, "weights_second"),
                (scalar.activations, "activations"),
                (scalar.output_first, "dst_first"),
                (scalar.output_second, "dst_second"),
                (scalar.expert_indices, "expert_indices"),
                (scalar.expert_offsets, "expert_offsets"),
            ),
            f"Load the paired {abi.segment_size}-byte grouped {self.quant_type} ABI.",
        )
        emit_exact_shape_guard(
            asm,
            (
                (scalar.nrows_weight.first_register, self.state.out_features),
                (scalar.nrows_activation.first_register, self.state.aggregate_rows),
                (
                    scalar.blocks_per_weight_row.first_register,
                    self.state.blocks_per_weight_row,
                ),
                (scalar.bytes_per_expert.first_register, self.state.bytes_per_expert),
                (scalar.bytes_per_expert.first_register + 1, 0),
            ),
            self.exit_label,
            "Reject paired launch arguments outside the exact shape key.",
        )
        emit_serial_route_load_and_guard(
            asm,
            gemm_index=scalar.gemm_index.first_register,
            offset_reg=scalar.route_offset.first_register,
            expert_indices=scalar.expert_indices.first_register,
            expert_offsets=scalar.expert_offsets.first_register,
            expert=scalar.expert.first_register,
            row_begin=scalar.row_begin.first_register,
            row_end=scalar.row_end.first_register,
            num_experts=scalar.num_experts.first_register,
            rows_reg=scalar.nrows_activation.first_register,
            label_prefix=f".LGroupedPair{self.label_token}",
            exit_label=self.exit_label,
            load_comment="Load one shared route entry and its cumulative row bounds.",
            guard_comment="Invalid paired experts and cumulative ranges are inert.",
        )
        emit_grouped_pointer_rebase(
            asm,
            expert=scalar.expert.first_register,
            bytes_per_expert=scalar.bytes_per_expert.first_register,
            temporary_lo=scalar.route_offset.first_register,
            temporary_hi=scalar.pointer_offset.first_register,
            weight_pointers=(
                scalar.weights_first.first_register,
                scalar.weights_second.first_register,
            ),
            weight_comment="Rebase both packed banks with one shared u64 expert offset.",
        )

    def _emit_row_task(
        self,
        asm: Assembly,
        scalar: GroupedPairRowTaskScalarRegisterPlan,
    ) -> None:
        abi = GROUPED_PAIR_FWD_ROW_TASK_ABI
        kernarg = scalar.kernarg.first_register
        emit_kernarg_pointer_loads(
            asm,
            kernarg,
            abi,
            (
                (scalar.weights_first.first_register, "weights_first"),
                (scalar.weights_second.first_register, "weights_second"),
                (scalar.activations.first_register, "activations"),
                (scalar.output_first.first_register, "dst_first"),
                (scalar.output_second.first_register, "dst_second"),
                (scalar.task_count.first_register, "task_count"),
                (scalar.task_experts.first_register, "task_experts"),
                (scalar.task_row_starts.first_register, "task_row_starts"),
                (scalar.task_row_ends.first_register, "task_row_ends"),
            ),
            comment=(
                f"Load the paired {abi.segment_size}-byte grouped {self.quant_type} "
                "row-task ABI."
            ),
        )
        asm.inst(
            f"s_load_dword s{scalar.nrows_activation.first_register}, "
            f"s[{kernarg}:{kernarg + 1}], 0x{abi.offset('nrows_activation'):x}"
        )
        asm.inst(
            f"s_load_dwordx2 s[{scalar.bytes_per_expert.first_register}:"
            f"{scalar.bytes_per_expert.first_register + 1}], "
            f"s[{kernarg}:{kernarg + 1}], 0x{abi.offset('bytes_per_expert'):x}"
        )
        asm.inst("s_waitcnt lgkmcnt(0)")
        emit_exact_shape_guard(
            asm,
            (
                (scalar.nrows_activation.first_register, self.state.aggregate_rows),
                (scalar.bytes_per_expert.first_register, self.state.bytes_per_expert),
                (scalar.bytes_per_expert.first_register + 1, 0),
            ),
            self.exit_label,
            "Reject paired row-task arguments outside the exact shape key.",
        )
        emit_row_task_load_and_guard(
            asm,
            task_index=scalar.gemm_index.first_register,
            offset_reg=scalar.route_offset.first_register,
            task_count=scalar.task_count.first_register,
            task_experts=scalar.task_experts.first_register,
            task_row_starts=scalar.task_row_starts.first_register,
            task_row_ends=scalar.task_row_ends.first_register,
            expert=scalar.expert.first_register,
            row_begin=scalar.row_begin.first_register,
            row_end=scalar.row_end.first_register,
            rows_reg=scalar.nrows_activation.first_register,
            exit_label=self.exit_label,
            load_comment=(
                f"Load one bounded device-built {self.state.row_task_rows}-row task."
            ),
            guard_comment="Invalid paired row tasks are inert.",
        )
        emit_grouped_pointer_rebase(
            asm,
            expert=scalar.expert.first_register,
            bytes_per_expert=scalar.bytes_per_expert.first_register,
            temporary_lo=scalar.route_offset.first_register,
            temporary_hi=scalar.pointer_offset.first_register,
            weight_pointers=(
                scalar.weights_first.first_register,
                scalar.weights_second.first_register,
            ),
            weight_comment="Rebase both packed banks with the task's shared expert.",
        )


def emit_grouped_backward_kernarg_loads(
    asm: Assembly,
    *,
    abi: KernelAbi,
    comment: str,
    pointer_pairs: tuple[tuple[int, str], ...],
    scalar_dwords: tuple[tuple[int | None, str], ...],
    bytes_per_expert: int,
    base_kernarg: int | None = None,
) -> None:
    """Load routed or device row-task grouped backward kernargs with one lgkm wait."""
    asm.comment(comment)
    if base_kernarg is not None:
        emit_pointer_kernarg_loads(asm, base_kernarg, abi, wait=False)
    emit_kernarg_pointer_loads(asm, 0, abi, pointer_pairs)
    for register, name in scalar_dwords:
        if register is not None and register >= 0:
            asm.inst(f"s_load_dword s{register}, s[0:1], 0x{abi.offset(name):x}")
    asm.inst(
        f"s_load_dwordx2 s[{bytes_per_expert}:{bytes_per_expert + 1}], s[0:1], "
        f"0x{abi.offset('bytes_per_expert'):x}"
    )
    asm.inst("s_waitcnt lgkmcnt(0)")
