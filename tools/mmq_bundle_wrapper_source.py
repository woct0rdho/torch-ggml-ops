"""Render the concrete C++ entry points compiled into the gfx1151 MMQ bundle."""

from dataclasses import dataclass
from enum import Enum, IntEnum


class QuantType(IntEnum):
    Q4_0 = 2
    Q5_0 = 6
    IQ4_NL = 20
    IQ4_XS = 23
    Q2_0 = 42
    Q8_0 = 8
    Q2_K = 10
    Q3_K = 11
    Q4_K = 12
    Q5_K = 13
    Q6_K = 14
    IQ2_XXS = 16
    IQ2_S = 22


class ForwardKind(str, Enum):
    QUANTIZE = "quantize"
    DENSE = "dense"
    GROUPED_SERIAL = "grouped_serial"
    GROUPED_ROW_TASK = "grouped_row_task"
    FIXED_GROUPED = "fixed_grouped"
    ROW_TASK_SETUP = "row_task_setup"


class GroupedBackwardKind(str, Enum):
    GENERIC_SINGLE = "generic_single"
    GENERIC_PAIR = "generic_pair"
    Q4_SINGLE_M64 = "q4_single_m64"
    Q4_SINGLE_M128 = "q4_single_m128"
    Q3_PAIR_M64 = "q3_pair_m64"
    Q3_PAIR_M128 = "q3_pair_m128"
    Q5_SINGLE_M64 = "q5_single_m64"
    IQ2_S_SINGLE_M64 = "iq2_s_single_m64"
    IQ2_S_SINGLE_M128 = "iq2_s_single_m128"
    IQ2_S_PAIR_M64 = "iq2_s_pair_m64"
    IQ2_S_PAIR_M128 = "iq2_s_pair_m128"
    Q4_ROW_TASK = "q4_row_task"
    Q5_ROW_TASK = "q5_row_task"
    IQ2_S_ROW_TASK = "iq2_s_row_task"
    Q4_ROW_TASK_N64_S3 = "q4_row_task_n64_s3"
    Q5_ROW_TASK_N64_S2 = "q5_row_task_n64_s2"
    IQ2_S_ROW_TASK_N64_S2 = "iq2_s_row_task_n64_s2"
    Q2_K_ROW_TASK_N64_S3 = "q2_k_row_task_n64_s3"
    Q2_0_ROW_TASK_N64_S3 = "q2_0_row_task_n64_s3"
    Q2_K_ROW_TASK_G4 = "q2_k_row_task_g4"
    Q2_0_ROW_TASK_N64_S3_SW8_G4 = "q2_0_row_task_n64_s3_sw8_g4"
    Q2_0_ROW_TASK_N64_S2 = "q2_0_row_task_n64_s2"
    Q2_0_ROW_TASK_N64_S3_NOSKIP = "q2_0_row_task_n64_s3_noskip"
    Q2_0_ROW_TASK_N64_S3_SW8 = "q2_0_row_task_n64_s3_sw8"
    Q2_0_ROW_TASK_N64_S3_SW4 = "q2_0_row_task_n64_s3_sw4"
    FIXED_Q8_0_GENERIC = "fixed_q8_0_generic"
    Q2_K_SINGLE_M64_U1 = "q2_k_single_m64_u1"
    Q2_K_SINGLE_M128_U1 = "q2_k_single_m128_u1"
    IQ2_XXS_PAIR_M64 = "iq2_xxs_pair_m64"
    Q2_K_SINGLE_M128_U2 = "q2_k_single_m128_u2"
    FIXED_Q8_0_M256 = "fixed_q8_0_m256"
    TUNED_DEEPSEEK_PAIR = "tuned_deepseek_pair"
    Q3_PAIR_STAGED_M128 = "q3_pair_staged_m128"
    IQ2_S_PAIR_STAGED_M128 = "iq2_s_pair_staged_m128"
    IQ2_S_PAIR_STAGED_M256 = "iq2_s_pair_staged_m256"
    IQ2_XXS_PAIR_STAGED_M128 = "iq2_xxs_pair_staged_m128"
    IQ2_XXS_PAIR_STAGED_M128_SKIP = "iq2_xxs_pair_staged_m128_skip"
    Q3_PAIR_TASK = "q3_pair_task"
    IQ2_S_PAIR_TASK = "iq2_s_pair_task"
    IQ2_XXS_PAIR_TASK = "iq2_xxs_pair_task"
    Q2_0_PAIR_TASK = "q2_0_pair_task"
    Q2_0_PAIR_TASK_G4_MB3 = "q2_0_pair_task_g4_mb3"
    Q2_0_ROW_TASK_ABAR = "q2_0_row_task_abar"
    Q2_0_ROW_TASK_M256_K64 = "q2_0_row_task_m256_k64"
    IQ2_S_ROW_TASK_ABAR = "iq2_s_row_task_abar"
    Q2_0_PAIR_TASK_ABAR = "q2_0_pair_task_abar"
    Q2_0_PAIR_TASK_M256_K64 = "q2_0_pair_task_m256_k64"
    Q5_ROW_TASK_M256 = "q5_row_task_m256"
    IQ2_S_ROW_TASK_M256 = "iq2_s_row_task_m256"
    IQ2_S_PAIR_TASK_M256 = "iq2_s_pair_task_m256"
    Q3_PAIR_TASK_M256 = "q3_pair_task_m256"
    Q2_K_ROW_TASK_M256_K64 = "q2_k_row_task_m256_k64"
    IQ2_S_PAIR_TASK_ABAR = "iq2_s_pair_task_abar"
    Q5_ROW_TASK_ABAR = "q5_row_task_abar"
    Q2_K_ROW_TASK_ABAR = "q2_k_row_task_abar"
    IQ2_XXS_PAIR_TASK_ABAR = "iq2_xxs_pair_task_abar"
    IQ2_XXS_PAIR_TASK_M256 = "iq2_xxs_pair_task_m256"
    IQ2_XXS_PAIR_TASK_QWEN4 = "iq2_xxs_pair_task_qwen4"
    IQ2_XXS_PAIR_TASK_G4_QWEN4 = "iq2_xxs_pair_task_g4_qwen4"
    IQ2_XXS_PAIR_TASK_ABAR_QWEN4 = "iq2_xxs_pair_task_abar_qwen4"
    IQ2_XXS_PAIR_TASK_M256_G4_QWEN4 = "iq2_xxs_pair_task_m256_g4_qwen4"
    Q3_PAIR_TASK_ABAR = "q3_pair_task_abar"
    IQ2_S_PAIR_TASK_G4 = "iq2_s_pair_task_g4"
    IQ2_XXS_PAIR_TASK_G4 = "iq2_xxs_pair_task_g4"
    Q2_0_PAIR_TASK_G4 = "q2_0_pair_task_g4"

    TUNED_FIXED_Q8_0 = "tuned_fixed_q8_0"
    # A body whose skeleton is rendered from the config fields instead of a
    # baked enum member: the decoder, the stage depth, the contraction stage,
    # the LDS padding and the fragment hoist are data, so a screen adds a
    # catalog record rather than an enum member per combination.
    GENERIC_ROW_TASK = "generic_row_task"
    GENERIC_PAIR_TASK = "generic_pair_task"


@dataclass(frozen=True)
class ForwardConfig:
    kind: ForwardKind
    quant_type: QuantType | None = None
    j: int = 0
    nrows_weight: int = 0
    blocks_per_weight_row: int = 0
    groups: int = 0
    bounded_tokens: bool = False
    rolled_q2: bool = False
    mixed_j32_tails: bool = False
    mixed_j16_tails: bool = False
    # Row threshold of the single J32 tail: a tail tile of up to this many rows
    # runs as one J32 tile instead of a masked J64 one. The tail runs exactly one
    # tile, so the threshold cannot exceed `MMQ_J_TINY` (32).
    mixed_j32_limit: int = 32
    # Walk the tail in J32 tiles (plus a final J16 one where the type qualifies)
    # so a tail longer than the threshold does not run as a masked J64 tile.
    mixed_j32_loop: bool = False
    mixed_q2_k: bool = False
    mixed_j32_rows: tuple[int, int] = (0, 0)
    full_i: bool = False
    full_j: bool = False
    prefetch_activation: bool = False
    compact_tile: bool = False
    hoisted_epilogue: bool = False
    staged_epilogue: bool = False
    half_stage: bool = False
    fragment_activation: bool = False
    wide_tile: bool = False
    pipeline_depth: int = 0
    tail_values: int = 0
    table_decode: bool = False
    # Ints of padding added to the decoded-weight SRAM stride, which moves the
    # tile's bank phase without changing its shape.
    sram_pad: int = 0
    grouped_producer: bool = False
    # J tiles one workgroup serves from a single decoded weight stage. Only the
    # exact one-stage dense body can do it: the whole contraction is one stage,
    # so the tile is decoded once and every tile repeats the activation load,
    # the dots and the write-back.
    j_tiles: int = 1
    # A paired grouped-forward body takes both packed banks and both outputs in
    # one launch and splits the grid over `blockIdx.z`, one bank per plane.
    pair_bank: bool = False
    # A pair body that folds the bank into the fastest grid axis, so the two
    # banks are co-scheduled instead of one plane finishing before the other.
    pair_bank_fast_x: bool = False

    def __post_init__(self) -> None:
        rows_a, rows_b = self.mixed_j32_rows
        if self.pair_bank_fast_x and not self.pair_bank:
            raise ValueError("a fast-axis bank needs the paired bank body")
        if self.pair_bank and self.kind not in {
            ForwardKind.GROUPED_SERIAL,
            ForwardKind.GROUPED_ROW_TASK,
        }:
            raise ValueError(
                "a paired bank body only exists for the routed grouped shapes"
            )
        if self.mixed_j16_tails and not self.mixed_j32_tails:
            raise ValueError("a J16 tail needs the J32 tail it hangs off")
        if self.mixed_j16_tails and self.quant_type not in (
            QuantType.Q2_0,
            QuantType.IQ2_S,
            QuantType.Q4_K,
            QuantType.Q5_K,
        ):
            raise ValueError("the J16 tail needs a qualified routed K/IQ shape")
        if self.mixed_j32_limit < 16 or self.mixed_j32_limit > 32:
            raise ValueError(
                "the single J32 tail cannot exceed its own 32-row height. A "
                "longer tail needs the J32 loop"
            )
        if self.mixed_j32_loop and not self.mixed_j32_tails:
            raise ValueError("a J32 tail loop needs the mixed J32 tails")
        if self.mixed_j32_tails:
            if self.kind != ForwardKind.GROUPED_SERIAL or self.j != 64:
                raise ValueError("mixed J32 tails require the grouped J64 shape")
            qualified_shapes = {
                QuantType.IQ2_S: ((2048, 2),),
                QuantType.Q2_0: ((2560, 3), (640, 10)),
                QuantType.Q4_K: ((2048, 2),),
                QuantType.Q5_K: ((2048, 2),),
            }
            if (
                self.quant_type not in qualified_shapes
                or (self.nrows_weight, self.blocks_per_weight_row)
                not in qualified_shapes[self.quant_type]
            ):
                raise ValueError("mixed J32 tails require a qualified grouped shape")
            if (rows_a == 0) != (rows_b == 0):
                raise ValueError("mixed J32 row bounds must both be zero or positive")
            if rows_a < 0 or rows_b < 0 or (rows_a > 0 and rows_a >= rows_b):
                raise ValueError("mixed J32 row bounds must be ordered distinct values")
            if self.quant_type != QuantType.Q4_K and self.mixed_j32_rows != (0, 0):
                raise ValueError(
                    "this type's mixed J32 tails do not accept aggregate bounds"
                )
        elif self.mixed_j32_rows != (0, 0):
            raise ValueError("mixed J32 row bounds require mixed J32 tails")
        if self.sram_pad and self.kind != ForwardKind.DENSE:
            # The pad moves the decoded tile's row stride, and only the dense
            # loader and fragment reader both price it. A routed body decodes
            # against the unpadded stride and the two disagree, which the
            # screened body showed as an error of 0.3 against the reference.
            raise ValueError(
                "an SRAM stride pad is only wired for the dense forward body"
            )
        if self.pipeline_depth < 0 or self.pipeline_depth > 8:
            raise ValueError(
                "a weight pipeline of more than eight stages is not staged"
            )
        if self.table_decode and (
            self.kind not in (ForwardKind.DENSE, ForwardKind.GROUPED_SERIAL)
            or self.quant_type not in {QuantType.Q2_0, QuantType.Q5_0}
        ):
            raise ValueError("the level table is a Q2_0 or Q5_0 mechanism")
        if (
            self.table_decode
            and self.kind == ForwardKind.GROUPED_SERIAL
            and (self.quant_type != QuantType.Q2_0)
        ):
            raise ValueError("the grouped level table serves the routed Q2_0 shape")
        if self.tail_values:
            if self.kind not in (ForwardKind.DENSE, ForwardKind.GROUPED_SERIAL):
                raise ValueError(
                    "a tail stage requires the dense or routed serial shape"
                )
            if self.tail_values != 128:
                raise ValueError("a tail stage holds one 128-value vector dot call")
            if self.quant_type not in {
                QuantType.IQ4_NL,
                QuantType.Q2_0,
                QuantType.Q4_0,
                QuantType.Q5_0,
                QuantType.Q5_0,
                QuantType.Q8_0,
            }:
                raise ValueError(
                    "a tail stage needs a loader that can address a half stage"
                )
        # The hoisted targets for the sixteen-value layouts read the activation
        # metadata straight out of the packed row. A fragment-activation
        # workspace keeps only the four scales of each token on the LDS strip,
        # so the hoisted form would decode the wrong scales. It is confined to
        # the layouts whose hoisted target takes the metadata strip explicitly.
        if (
            self.hoisted_epilogue
            and self.fragment_activation
            and self.quant_type
            in (
                QuantType.Q3_K,
                QuantType.Q6_K,
                QuantType.IQ2_S,
                QuantType.IQ2_XXS,
            )
        ):
            raise ValueError(
                "a hoisted dot target cannot read a fragment-activation workspace"
            )
        if self.j_tiles < 1:
            raise ValueError("a body needs at least one J tile")
        # The multi-J loop decodes one weight stage and runs `j_tiles` row tiles
        # against it. The dense family needs the exact one-stage body because a
        # tailed or half stage addresses the weight row differently per stage.
        # A routed serial body has no such restriction, since the loop reprograms
        # `tile_j_index` per tile and the epilogue writes inside the loop.
        if self.j_tiles > 1 and (
            self.wide_tile
            or self.half_stage
            or (
                self.kind == ForwardKind.DENSE
                and (
                    self.blocks_per_weight_row != 1
                    or not (self.full_i and self.full_j)
                    or self.table_decode
                    or self.tail_values
                    or self.fragment_activation
                )
            )
        ):
            raise ValueError("multi-J weight reuse is not expressible in this body")
        if self.wide_tile:
            if self.kind == ForwardKind.DENSE:
                if self.j != 128 or not (self.full_i and self.full_j):
                    raise ValueError("a wide dense tile requires the exact J128 shape")
            else:
                if self.kind != ForwardKind.GROUPED_SERIAL or self.j % 8:
                    raise ValueError(
                        "a wide tile requires the grouped shape with J a multiple of 8"
                    )
                if self.nrows_weight % 128 != 0:
                    raise ValueError("a wide tile requires whole 128-row weight groups")


_PIPELINED_QUANT_TYPES = (
    QuantType.Q2_0,
    QuantType.Q4_0,
    QuantType.Q5_0,
    QuantType.IQ4_NL,
    QuantType.IQ4_XS,
    QuantType.Q8_0,
    QuantType.Q3_K,
    QuantType.Q4_K,
    QuantType.Q5_K,
    QuantType.Q6_K,
)


@dataclass(frozen=True)
class DenseBackwardConfig:
    """Deployed dense-backward tile.

    `n_tiles` and `k_iteration` follow the matrix instruction's letters: a
    backward body writes the input gradient, so its `N` is `in_features` and
    its `K` steps the contraction over `out_features`. `exact_out_features` and
    `exact_in_features` keep the problem's letters: the first bounds the
    contraction and the second the width the body writes.
    """

    quant_type: QuantType
    # `n_tiles` counts the sixteen-column tiles of the dimension the kernel
    # writes and `k_iteration` is the contraction stage it walks. Those are the
    # matrix-instruction letters (`D[M,N] = A[M,K] * B[K,N]`), so for a backward
    # input gradient the written dimension is `in_features` and the contraction
    # `out_features` - the transpose of the problem's `N` and `K`, which are the
    # weight's `out_features` and `in_features`. The kernel symbol spells them
    # `nt<16 * n_tiles>` and `ki<k_iteration>` for that reason.
    n_tiles: int
    k_iteration: int
    group_m: int
    m_tiles_per_wave: int
    decoder_width: int
    prefetch_local: bool
    full_tiles: bool
    prefetch_packed: bool
    lds_padding: int
    vector_local_load: bool
    lds_swizzle_chunk: int
    pack_q5_quant_bytes: bool
    pack_q6_quant_bytes: bool
    exact_out_features: int = 0
    exact_in_features: int = 0
    active_waves: int = 4
    split_k: int = 0
    pipeline_tiles: bool = False
    # Number of shared tiles the pipelined body rotates through. Two hides one
    # decode behind one stage of matrix work. A deeper rotation gives the
    # decode more stages of slack at eight KiB per step.
    pipeline_depth: int = 2
    prefetch_a_fragments: bool = False
    # Second `__launch_bounds__` argument: the minimum number of waves per
    # execution unit the compiler must leave resident. It caps the VGPR budget
    # at `512 / min_waves` per lane, so a body can trade registers for
    # residency.
    min_waves: int = 2


@dataclass(frozen=True)
class GroupedBackwardConfig:
    """Deployed grouped-backward tile.

    As in `DenseBackwardConfig`, `n_tiles` follows the matrix instruction's `N`,
    which a backward body uses for the width it writes (`in_features`), while
    `m_tiles_per_wave` spans the rows.
    """

    kind: GroupedBackwardKind
    quant_type: QuantType | None = None
    # `n_tiles` counts the sixteen-column tiles of the written dimension, the
    # instruction's `N`, which a backward family writes as `in_features`, see
    # `DenseBackwardConfig`.
    n_tiles: int = 0
    m_tiles_per_wave: int = 0
    reduction_unroll: int = 0
    # Second `__launch_bounds__` argument: the resident workgroups per compute
    # unit the compiler must leave registers for. Two is the deployed value.
    # Raising it forces the VGPR count down so more workgroups fit.
    min_blocks: int = 2
    # Workgroup width in threads. Zero keeps the four-wave default. A wider
    # workgroup tiles more rows per task descriptor, which amortises the weight
    # decode over more rows and halves the barrier count for the same work.
    threads: int = 0
    # Fields of the generic row-task and pair-task kinds. `decoder` names the
    # decoder struct after the family prefix, so `q4_k_g4` selects
    # `grouped_backward_row_task_decoder_q4_k_g4` in the single family and
    # `grouped_backward_pair_decoder_q4_k_g4` in the pair family.
    decoder: str = ""
    stages: int = 0
    k_stage: int = 0
    m_tiles: int = 0
    skip_inactive: bool = False
    a_before_barrier: bool = False
    lds_padding: int = 0
    # Each wave decodes its own stage, so the stage handoff is the wave's own
    # LDS completion instead of a workgroup barrier.
    private_tiles: bool = False
    # The column-private alternative: each wave owns sixteen output columns of
    # the whole task row range instead of a row band of the shared column tile.
    # The work is unchanged and the barrier disappears.
    column_private: bool = False

    def __post_init__(self) -> None:
        tuned_kinds = {
            GroupedBackwardKind.TUNED_DEEPSEEK_PAIR,
            GroupedBackwardKind.TUNED_FIXED_Q8_0,
        }
        if self.kind in (
            GroupedBackwardKind.GENERIC_ROW_TASK,
            GroupedBackwardKind.GENERIC_PAIR_TASK,
        ):
            if not self.decoder or self.stages <= 0 or self.k_stage <= 0:
                raise ValueError(
                    "a generic grouped backward body needs a decoder, stages "
                    "and a contraction stage"
                )
            if self.n_tiles <= 0 or self.threads <= 0:
                raise ValueError(
                    "a generic grouped backward body needs n_tiles and threads"
                )
            if self.lds_padding < 0 or self.lds_padding % 8:
                raise ValueError("LDS padding is a non-negative multiple of eight")
            if self.kind is GroupedBackwardKind.GENERIC_PAIR_TASK and self.m_tiles <= 0:
                raise ValueError("a generic pair body needs m_tiles")
            if self.private_tiles:
                if self.kind is not GroupedBackwardKind.GENERIC_ROW_TASK:
                    raise ValueError("wave-private stages exist for the single body")
                if self.a_before_barrier:
                    raise ValueError("a private stage has no barrier to hoist past")
                if self.threads % 32:
                    raise ValueError("a private stage needs whole waves")
                if self.stages > 2:
                    raise ValueError("a private stage is screened at two buffers")
            if self.column_private:
                if self.kind is not GroupedBackwardKind.GENERIC_ROW_TASK:
                    raise ValueError("the column-private body is a single body")
                if self.private_tiles:
                    raise ValueError("the column-private body is already wave-private")
                if self.threads != 128 or self.m_tiles != 8:
                    raise ValueError(
                        "the column-private body serves 128 rows of 64 columns per "
                        "workgroup: four waves, eight row tiles each"
                    )
                if self.a_before_barrier:
                    raise ValueError("the column-private body has no barrier")
            return
        geometry = (self.n_tiles, self.m_tiles_per_wave, self.reduction_unroll)
        if self.kind not in tuned_kinds:
            if geometry != (0, 0, 0):
                raise ValueError("grouped backward geometry requires a tuned kind")
            return
        if self.kind == GroupedBackwardKind.TUNED_DEEPSEEK_PAIR:
            if self.quant_type != QuantType.IQ2_XXS or geometry != (4, 2, 1):
                raise ValueError("qualified DeepSeek pair geometry is IQ2_XXS N4 M2 U1")
        elif self.quant_type is not None or geometry != (4, 3, 1):
            raise ValueError("qualified fixed Q8_0 geometry is N4 M3 U1")


@dataclass(frozen=True)
class SplitKReduceConfig:
    """Deterministic reduction over split-contraction partial tiles."""


@dataclass(frozen=True)
class MmbConfig:
    """One MMB prepacked kernel: a body name and its task geometry.

    It renders through this module only because the source generator and the
    build tooling are shared. `tools/mmb_kernels.py` owns the category.
    """

    body: str
    out_features: int
    in_features: int
    threads: int = 128
    # The paired operations fuse two banks: the forward puts the bank in the
    # fastest grid axis and writes two outputs, the backward accumulates both
    # into one.
    pair: bool = False
    # The direction, from the catalog row's operation. `GroupedForwardPair` ends
    # with "Pair", so it cannot be read off the symbol.
    forward: bool = True
    # Written-axis columns one workgroup owns, in sixteen-column tiles.
    n_tiles: int = 4
    # Contraction values decoded per barrier, and the shared stages that rotate.
    k_stage: int = 32
    stages: int = 2
    # Rows of the written axis one wave owns, in sixteen-row tiles.
    m_tiles_per_wave: int = 2
    # Shared-tile layout: the swizzle chunk in values, its row hash width, and
    # the unused values at the end of each tile row.
    swizzle: int = 4
    grain: int = 0
    padding: int = 0
    # Hold every k-tile's A fragments, or one at a time.
    a_all_k: bool = True
    # HIP's second `__launch_bounds__` argument: the minimum waves per SIMD the
    # register allocator has to leave room for.
    waves_per_eu: int = 2


KernelConfig = (
    ForwardConfig
    | DenseBackwardConfig
    | GroupedBackwardConfig
    | SplitKReduceConfig
    | MmbConfig
)


_PREAMBLE = """// Generated by tools/mmq_deployment_bundle.py. Do not edit directly.
#ifdef __HIP_NO_HALF_OPERATORS__
#undef __HIP_NO_HALF_OPERATORS__
#endif
#ifdef __HIP_NO_HALF_CONVERSIONS__
#undef __HIP_NO_HALF_CONVERSIONS__
#endif

"""


def _cpp_bool(value: bool) -> str:
    return "true" if value else "false"


def _cpp_quant(quant_type: QuantType | None) -> str:
    if quant_type is None:
        raise ValueError("this kernel kind requires a quant type")
    return f"GGML_TYPE_{quant_type.name}"


single_signature = (
    "        const char * __restrict__ weights,\n"
    "        const int * __restrict__ activations,\n"
    "        __hip_bfloat16 * __restrict__ dst,"
)
pair_signature = (
    "        const char * __restrict__ weights_first,\n"
    "        const char * __restrict__ weights_second,\n"
    "        const int * __restrict__ activations,\n"
    "        __hip_bfloat16 * __restrict__ dst_first,\n"
    "        __hip_bfloat16 * __restrict__ dst_second,"
)


def _pair_fast_x_argument(config: ForwardConfig) -> str:
    """Render the trailing bank-axis template argument when it applies."""

    return ", true" if config.pair_bank_fast_x else ""


def _render_forward(symbol: str, config: ForwardConfig) -> str:
    prefix = _PREAMBLE + '#include "mmq_core.cuh"\n\n'
    if config.hoisted_epilogue:
        prefix = prefix.replace(
            '#include "mmq_core.cuh"',
            '#define MMQ_EPILOGUE_HOISTED 1\n#include "mmq_core.cuh"',
            1,
        )
    if config.staged_epilogue:
        prefix = prefix.replace(
            '#include "mmq_core.cuh"',
            '#define MMQ_EPILOGUE_STAGED 1\n#include "mmq_core.cuh"',
            1,
        )
    if config.half_stage:
        prefix = prefix.replace(
            '#include "mmq_core.cuh"',
            '#define MMQ_HALF_STAGE 1\n#include "mmq_core.cuh"',
            1,
        )
    if config.fragment_activation:
        prefix = prefix.replace(
            '#include "mmq_core.cuh"',
            '#define MMQ_FRAGMENT_ACT 1\n#include "mmq_core.cuh"',
            1,
        )
    if config.sram_pad:
        if config.half_stage or config.compact_tile:
            raise ValueError(
                "a stride pad applies to the default dense-forward layouts"
            )
        prefix = prefix.replace(
            '#include "mmq_core.cuh"',
            f'#define MMQ_SRAM_PAD {config.sram_pad}\n#include "mmq_core.cuh"',
            1,
        )
    # The routed serial body always takes both mixed J32 row bounds, so its
    # argument list spells them out even when they are zero.
    grouped_j32_rows = "".join(f",\n        {rows}" for rows in config.mixed_j32_rows)
    if config.kind == ForwardKind.QUANTIZE:
        quant_type = _cpp_quant(config.quant_type)
        body = (
            "quantize_bf16_mmq_q8_1_grouped_body"
            if config.grouped_producer
            else "quantize_bf16_mmq_q8_1_body"
        )
        return (
            prefix
            + f"""extern "C" __launch_bounds__(512, 1) __global__
void {symbol}(
        const __hip_bfloat16 * __restrict__ input,
        block_q8_1_mmq * __restrict__ output,
        int64_t rows,
        int64_t rows_padded,
        int64_t k) {{
    {body}<{quant_type}>(
        input, output, rows, rows_padded, k);
}}
"""
        )

    if config.kind == ForwardKind.DENSE:
        quant_type = _cpp_quant(config.quant_type)
        if config.wide_tile:
            prefix = prefix.replace(
                '#include "mmq_core.cuh"',
                '#define MMQ_I 128\n#define MMQ_NTHREADS 256\n#include "mmq_core.cuh"',
                1,
            )
        return (
            prefix
            + f"""extern "C" __launch_bounds__(MMQ_NTHREADS, 2) __global__
void {symbol}(
        const char * __restrict__ weights,
        const int * __restrict__ activations,
        __hip_bfloat16 * __restrict__ dst,
        int nrows_weight,
        int nrows_activation,
        int nrows_activation_padded,
        int blocks_per_weight_row) {{
    dense_mmq_bf16_body<
        {quant_type},
        {config.j},
        {config.blocks_per_weight_row},
        {_cpp_bool(config.full_i)},
        {_cpp_bool(config.full_j)},
        {config.tail_values},
        {_cpp_bool(config.table_decode)},
        {config.j_tiles}>(
        weights,
        activations,
        dst,
        nrows_weight,
        nrows_activation,
        nrows_activation_padded,
        blocks_per_weight_row);
}}
"""
        )

    if config.kind == ForwardKind.GROUPED_SERIAL:
        quant_type = _cpp_quant(config.quant_type)
        if config.compact_tile:
            prefix = prefix.replace(
                '#include "mmq_core.cuh"',
                '#define MMQ_COMPACT_TILE 1\n#include "mmq_core.cuh"',
                1,
            )
        if config.prefetch_activation:
            prefix = prefix.replace(
                '#include "mmq_core.cuh"',
                '#define MMQ_PREFETCH_ACT 1\n#include "mmq_core.cuh"',
                1,
            )
        if config.wide_tile:
            prefix = prefix.replace(
                '#include "mmq_core.cuh"',
                '#define MMQ_I 128\n#define MMQ_NTHREADS 256\n#include "mmq_core.cuh"',
                1,
            )
        if config.pipeline_depth:
            prefix = prefix.replace(
                '#include "mmq_core.cuh"',
                f'#define MMQ_WEIGHT_PIPELINE {config.pipeline_depth}\n#include "mmq_core.cuh"',
                1,
            )
        min_blocks = 1 if config.wide_tile else 2
        grouped_signature = pair_signature if config.pair_bank else single_signature
        grouped_body = (
            "grouped_mmq_pair_bank_bf16_body"
            if config.pair_bank
            else "grouped_mmq_bf16_body"
        )
        grouped_arguments = (
            "weights_first,\n            weights_second,\n            activations,\n"
            "            dst_first,\n            dst_second,"
            if config.pair_bank
            else "weights,\n            activations,\n            dst,"
        )
        return (
            prefix
            + f"""extern "C" __launch_bounds__(MMQ_NTHREADS, {min_blocks}) __global__
void {symbol}(
{grouped_signature}
        const int64_t * __restrict__ expert_indices,
        const int32_t * __restrict__ expert_offsets,
        int num_experts,
        int nrows_weight,
        int nrows_activation,
        int blocks_per_weight_row,
        int64_t bytes_per_expert) {{
    {grouped_body}<
        {quant_type},
        {config.j},
        {config.nrows_weight},
        {config.blocks_per_weight_row},
        {_cpp_bool(config.mixed_j32_tails)},
        {_cpp_bool(config.mixed_q2_k)},
        {_cpp_bool(config.rolled_q2)}{grouped_j32_rows},
        {config.tail_values},
        {_cpp_bool(config.mixed_j16_tails)},
        {_cpp_bool(config.table_decode)},
        {config.mixed_j32_limit},
        {_cpp_bool(config.mixed_j32_loop)}{_pair_fast_x_argument(config)}>(
            {grouped_arguments}
            expert_indices,
            expert_offsets,
            num_experts,
            nrows_weight,
            nrows_activation,
            blocks_per_weight_row,
            bytes_per_expert);
}}
"""
        )

    if config.kind == ForwardKind.GROUPED_ROW_TASK:
        quant_type = _cpp_quant(config.quant_type)
        grouped_signature = pair_signature if config.pair_bank else single_signature
        grouped_body = (
            "grouped_mmq_pair_bank_row_task_body"
            if config.pair_bank
            else "grouped_mmq_row_task_body"
        )
        grouped_arguments = (
            "weights_first,\n            weights_second,\n            activations,\n"
            "            dst_first,\n            dst_second,"
            if config.pair_bank
            else "weights,\n            activations,\n            dst,"
        )
        return (
            prefix
            + f"""extern "C" __launch_bounds__(MMQ_NTHREADS, 2) __global__
void {symbol}(
{grouped_signature}
        const int32_t * __restrict__ task_count,
        const int32_t * __restrict__ task_experts,
        const int32_t * __restrict__ task_row_starts,
        const int32_t * __restrict__ task_row_ends,
        int nrows_activation,
        int64_t bytes_per_expert) {{
    {grouped_body}<
        {quant_type},
        {config.j},
        {config.nrows_weight},
        {config.blocks_per_weight_row}{_pair_fast_x_argument(config)}>(
            {grouped_arguments}
            task_count,
            task_experts,
            task_row_starts,
            task_row_ends,
            nrows_activation,
            bytes_per_expert);
}}
"""
        )

    if config.kind == ForwardKind.FIXED_GROUPED:
        return (
            prefix
            + f"""extern "C" __launch_bounds__(MMQ_NTHREADS, 2) __global__
void {symbol}(
        const char * __restrict__ weights,
        const int * __restrict__ activations,
        __hip_bfloat16 * __restrict__ dst,
        int tokens,
        int nrows_weight,
        int64_t bytes_per_group) {{
    fixed_grouped_q8_0_mmq_bf16_body<
        {config.j},
        {config.groups},
        {config.blocks_per_weight_row},
        {_cpp_bool(config.bounded_tokens)}>(
            weights,
            activations,
            dst,
            tokens,
            nrows_weight,
            bytes_per_group);
}}
"""
        )

    if config.kind == ForwardKind.ROW_TASK_SETUP:
        return (
            prefix
            + f"""extern "C" __launch_bounds__(256, 1) __global__
void {symbol}(
        const int64_t * __restrict__ expert_indices,
        const int32_t * __restrict__ expert_offsets,
        int32_t * __restrict__ task_count,
        int32_t * __restrict__ task_experts,
        int32_t * __restrict__ task_row_starts,
        int32_t * __restrict__ task_row_ends,
        int num_experts,
        int num_groups,
        int nrows_activation,
        int row_tile) {{
    grouped_mmq_build_row_tasks_body(
        expert_indices,
        expert_offsets,
        task_count,
        task_experts,
        task_row_starts,
        task_row_ends,
        num_experts,
        num_groups,
        nrows_activation,
        row_tile);
}}
"""
        )

    raise ValueError(f"unsupported forward kind {config.kind}")


def _render_split_k_reduce(symbol: str) -> str:
    return (
        _PREAMBLE
        + f"""#include "ck/mmq_backward_split_k.cuh"

extern "C" __launch_bounds__(256, 4) __global__
void {symbol}(
        const float * __restrict__ partials,
        __hip_bfloat16 * __restrict__ grad_input,
        int rows,
        int in_features,
        int splits) {{
    torch_ggml_ops::ck::dense_mmq_grad_input_splitk_reduce_body(
        partials, grad_input, rows, in_features, splits);
}}
"""
    )


def _render_dense_backward(symbol: str, config: DenseBackwardConfig) -> str:
    if config.split_k and config.pipeline_tiles:
        return (
            _PREAMBLE
            + f"""#include "ck/mmq_backward_pipelined.cuh"

extern "C" __launch_bounds__(torch_ggml_ops::ck::BACKWARD_THREADS, {config.min_waves}) __global__
void {symbol}(
        const __hip_bfloat16 * __restrict__ grad_output,
        const char * __restrict__ packed_weight,
        float * __restrict__ partials,
        int rows,
        int out_features,
        int in_features,
        int blocks_per_weight_row,
        int split_chunk) {{
    torch_ggml_ops::ck::dense_mmq_pipelined_splitk_body<
        {_cpp_quant(config.quant_type)},
        {config.exact_out_features},
        {config.exact_in_features},
        {config.n_tiles},
        {config.k_iteration},
        {config.m_tiles_per_wave},
        {config.active_waves},
        {config.decoder_width},
        {config.lds_swizzle_chunk},
        {_cpp_bool(config.prefetch_local)},
        {_cpp_bool(config.vector_local_load)},
        {_cpp_bool(config.prefetch_packed)},
        {_cpp_bool(config.pack_q5_quant_bytes)},
        {_cpp_bool(config.pack_q6_quant_bytes)}>(
            grad_output,
            packed_weight,
            partials,
            rows,
            out_features,
            in_features,
            blocks_per_weight_row,
            split_chunk);
}}
"""
        )
    if config.pipeline_tiles:
        if config.quant_type not in _PIPELINED_QUANT_TYPES:
            raise ValueError(
                "the pipelined backward tile decodes "
                + ", ".join(sorted(t.name for t in _PIPELINED_QUANT_TYPES))
                + " only"
            )
        if config.pack_q5_quant_bytes and not config.prefetch_packed:
            raise ValueError("packed Q5 bytes need the prefetched decode")
        if config.pack_q6_quant_bytes and not config.prefetch_packed:
            raise ValueError("packed Q6 bytes need the prefetched decode")
        if config.prefetch_a_fragments and not config.prefetch_local:
            raise ValueError("activation prefetch needs the local prefetch schedule")
        if not config.full_tiles:
            raise ValueError("the pipelined backward tile stages whole tiles only")
        if config.split_k:
            raise ValueError("the dense pipelined tile takes no slice count")
        if config.split_k and not config.exact_out_features:
            raise ValueError(
                "the pipelined split-contraction tile needs the exact "
                "contraction bound to size its slices"
            )
        return (
            _PREAMBLE
            + f"""#include "ck/mmq_backward_pipelined.cuh"

extern "C" __launch_bounds__(torch_ggml_ops::ck::BACKWARD_THREADS, {config.min_waves}) __global__
void {symbol}(
        const __hip_bfloat16 * __restrict__ grad_output,
        const char * __restrict__ packed_weight,
        __hip_bfloat16 * __restrict__ grad_input,
        int rows,
        int out_features,
        int in_features,
        int blocks_per_weight_row) {{
    torch_ggml_ops::ck::dense_mmq_pipelined_grad_input_body<
        {_cpp_quant(config.quant_type)},
        {config.exact_out_features},
        {config.exact_in_features},
        {config.n_tiles},
        {config.k_iteration},
        {config.group_m},
        {config.m_tiles_per_wave},
        {config.active_waves},
        {config.lds_padding},
        {config.lds_swizzle_chunk},
        {_cpp_bool(config.full_tiles)},
        {_cpp_bool(config.prefetch_local)},
        {_cpp_bool(config.vector_local_load)},
        {config.decoder_width},
        {_cpp_bool(config.prefetch_a_fragments)},
        {config.pipeline_depth if config.pipeline_tiles else 0},
        {_cpp_bool(config.prefetch_packed)},
        {_cpp_bool(config.pack_q5_quant_bytes)},
        {_cpp_bool(config.pack_q6_quant_bytes)},
        false>(
            grad_output,
            packed_weight,
            grad_input,
            nullptr,
            rows,
            out_features,
            in_features,
            blocks_per_weight_row,
            0,
            0);
}}
"""
        )
    if config.split_k:
        return (
            _PREAMBLE
            + f"""#include "ck/mmq_backward_split_k.cuh"

extern "C" __launch_bounds__(torch_ggml_ops::ck::BACKWARD_THREADS, {config.min_waves}) __global__
void {symbol}(
        const __hip_bfloat16 * __restrict__ grad_output,
        const char * __restrict__ packed_weight,
        float * __restrict__ partials,
        int rows,
        int out_features,
        int in_features,
        int blocks_per_weight_row,
        int split_chunk) {{
    torch_ggml_ops::ck::dense_mmq_grad_input_splitk_body<
        {_cpp_quant(config.quant_type)},
        {config.exact_out_features},
        {config.exact_in_features},
        {config.n_tiles},
        {config.k_iteration},
        {config.m_tiles_per_wave},
        {config.active_waves},
        {config.decoder_width},
        {config.lds_swizzle_chunk},
        {_cpp_bool(config.full_tiles)},
        {_cpp_bool(config.prefetch_local)},
        {_cpp_bool(config.vector_local_load)},
        {_cpp_bool(config.pack_q6_quant_bytes)}>(
            grad_output,
            packed_weight,
            partials,
            rows,
            out_features,
            in_features,
            blocks_per_weight_row,
            split_chunk);
}}
"""
        )
    return (
        _PREAMBLE
        + f"""#include "ck/mmq_backward.cuh"

extern "C" __launch_bounds__(torch_ggml_ops::ck::BACKWARD_THREADS, {config.min_waves}) __global__
void {symbol}(
        const __hip_bfloat16 * __restrict__ grad_output,
        const char * __restrict__ packed_weight,
        __hip_bfloat16 * __restrict__ grad_input,
        int rows,
        int out_features,
        int in_features,
        int blocks_per_weight_row) {{
    torch_ggml_ops::ck::dense_mmq_grad_input_body<
        {_cpp_quant(config.quant_type)},
        {config.exact_out_features},
        {config.exact_in_features},
        {config.n_tiles},
        {config.k_iteration},
        {config.group_m},
        {config.m_tiles_per_wave},
        {config.active_waves},
        {config.decoder_width},
        {_cpp_bool(config.prefetch_local)},
        {_cpp_bool(config.full_tiles)},
        {_cpp_bool(config.prefetch_packed)},
        {config.lds_padding},
        {_cpp_bool(config.vector_local_load)},
        {config.lds_swizzle_chunk},
        {_cpp_bool(config.pack_q5_quant_bytes)},
        {_cpp_bool(config.pack_q6_quant_bytes)}>(
            grad_output,
            packed_weight,
            grad_input,
            rows,
            out_features,
            in_features,
            blocks_per_weight_row);
}}
"""
    )


_SINGLE_ARGUMENTS = """        const __hip_bfloat16 * __restrict__ grad_output,
        const char * __restrict__ packed_weight,
        __hip_bfloat16 * __restrict__ grad_input,
        const int64_t * __restrict__ expert_indices,
        const int32_t * __restrict__ expert_offsets,
        int num_experts,
        int rows,
        int64_t bytes_per_expert"""

_SINGLE_VALUES = """        grad_output,
        packed_weight,
        grad_input,
        expert_indices,
        expert_offsets,
        num_experts,
        rows,
        bytes_per_expert"""

_PAIR_ARGUMENTS = """        const __hip_bfloat16 * __restrict__ first_grad_output,
        const __hip_bfloat16 * __restrict__ second_grad_output,
        const char * __restrict__ first_packed_weight,
        const char * __restrict__ second_packed_weight,
        __hip_bfloat16 * __restrict__ grad_input,
        const int64_t * __restrict__ expert_indices,
        const int32_t * __restrict__ expert_offsets,
        int num_experts,
        int rows,
        int64_t bytes_per_expert"""

_PAIR_VALUES = """        first_grad_output,
        second_grad_output,
        first_packed_weight,
        second_packed_weight,
        grad_input,
        expert_indices,
        expert_offsets,
        num_experts,
        rows,
        bytes_per_expert"""

_PAIR_ROW_TASK_ARGUMENTS = """        const __hip_bfloat16 * __restrict__ first_grad_output,
        const __hip_bfloat16 * __restrict__ second_grad_output,
        const char * __restrict__ first_packed_weight,
        const char * __restrict__ second_packed_weight,
        __hip_bfloat16 * __restrict__ grad_input,
        const int32_t * __restrict__ task_count,
        const int32_t * __restrict__ task_experts,
        const int32_t * __restrict__ task_row_starts,
        const int32_t * __restrict__ task_row_ends,
        int num_experts,
        int rows,
        int64_t bytes_per_expert"""

_PAIR_ROW_TASK_VALUES = """        first_grad_output,
        second_grad_output,
        first_packed_weight,
        second_packed_weight,
        grad_input,
        task_count,
        task_experts,
        task_row_starts,
        task_row_ends,
        num_experts,
        rows,
        bytes_per_expert"""

_ROW_TASK_ARGUMENTS = """        const __hip_bfloat16 * __restrict__ grad_output,
        const char * __restrict__ packed_weight,
        __hip_bfloat16 * __restrict__ grad_input,
        const int32_t * __restrict__ task_count,
        const int32_t * __restrict__ task_experts,
        const int32_t * __restrict__ task_row_starts,
        const int32_t * __restrict__ task_row_ends,
        int64_t bytes_per_expert"""

_ROW_TASK_VALUES = """        grad_output,
        packed_weight,
        grad_input,
        task_count,
        task_experts,
        task_row_starts,
        task_row_ends,
        bytes_per_expert"""

_FIXED_ARGUMENTS = """        const __hip_bfloat16 * __restrict__ grad_output,
        const char * __restrict__ packed_weight,
        __hip_bfloat16 * __restrict__ grad_input,
        int tokens,
        int out_features,
        int64_t bytes_per_group"""


_SPECIAL_GROUPED_CALLS = {
    GroupedBackwardKind.Q4_SINGLE_M64: "torch_ggml_ops::ck::grouped_mmq_grad_input_q4_small_body",
    GroupedBackwardKind.Q4_SINGLE_M128: "torch_ggml_ops::ck::grouped_mmq_grad_input_q4_small_s2_body",
    GroupedBackwardKind.Q3_PAIR_M64: "torch_ggml_ops::ck::grouped_mmq_pair_grad_input_q3_small_body",
    GroupedBackwardKind.Q3_PAIR_M128: "torch_ggml_ops::ck::grouped_mmq_pair_grad_input_q3_n64_large_body",
    GroupedBackwardKind.Q5_SINGLE_M64: "torch_ggml_ops::ck::grouped_mmq_grad_input_q5_small_body",
    GroupedBackwardKind.IQ2_S_SINGLE_M64: "torch_ggml_ops::ck::grouped_mmq_grad_input_iq2_tiled_body<true>",
    GroupedBackwardKind.IQ2_S_SINGLE_M128: "torch_ggml_ops::ck::grouped_mmq_grad_input_iq2_s2_body",
    GroupedBackwardKind.IQ2_S_PAIR_M64: "torch_ggml_ops::ck::grouped_mmq_pair_grad_input_iq2_tiled_body<true>",
    GroupedBackwardKind.IQ2_S_PAIR_M128: "torch_ggml_ops::ck::grouped_mmq_pair_grad_input_iq2_n64_large_body",
    GroupedBackwardKind.Q4_ROW_TASK: "torch_ggml_ops::ck::grouped_mmq_grad_input_q4_row_task_body",
    GroupedBackwardKind.Q5_ROW_TASK: "torch_ggml_ops::ck::grouped_mmq_grad_input_q5_row_task_body",
    GroupedBackwardKind.IQ2_S_ROW_TASK: "torch_ggml_ops::ck::grouped_mmq_grad_input_iq2_row_task_body",
    GroupedBackwardKind.Q4_ROW_TASK_N64_S3: "torch_ggml_ops::ck::"
    "grouped_mmq_grad_input_row_task_staged_body<torch_ggml_ops::ck::"
    "grouped_backward_row_task_decoder_q4_k, 3, false>",
    GroupedBackwardKind.Q5_ROW_TASK_N64_S2: "torch_ggml_ops::ck::"
    "grouped_mmq_grad_input_row_task_staged_body<torch_ggml_ops::ck::"
    "grouped_backward_row_task_decoder_q5_k, 2, false>",
    GroupedBackwardKind.IQ2_S_ROW_TASK_N64_S2: "torch_ggml_ops::ck::"
    "grouped_mmq_grad_input_row_task_staged_body<torch_ggml_ops::ck::"
    "grouped_backward_row_task_decoder_iq2_s, 2, true>",
    GroupedBackwardKind.Q2_K_ROW_TASK_N64_S3: "torch_ggml_ops::ck::"
    "grouped_mmq_grad_input_row_task_staged_body<torch_ggml_ops::ck::"
    "grouped_backward_row_task_decoder_q2_k, 3, true>",
    GroupedBackwardKind.Q2_0_ROW_TASK_N64_S3: "torch_ggml_ops::ck::"
    "grouped_mmq_grad_input_row_task_staged_body<torch_ggml_ops::ck::"
    "grouped_backward_row_task_decoder_q2_0, 3, true>",
    GroupedBackwardKind.Q2_K_ROW_TASK_G4: "torch_ggml_ops::ck::"
    "grouped_mmq_grad_input_row_task_staged_body<torch_ggml_ops::ck::"
    "grouped_backward_row_task_decoder_q2_k_g4, 3, true>",
    GroupedBackwardKind.Q2_0_ROW_TASK_N64_S3_SW8_G4: "torch_ggml_ops::ck::"
    "grouped_mmq_grad_input_row_task_staged_body<torch_ggml_ops::ck::"
    "grouped_backward_row_task_decoder_q2_0_sw8_g4, 3, true>",
    GroupedBackwardKind.Q2_0_ROW_TASK_N64_S2: "torch_ggml_ops::ck::"
    "grouped_mmq_grad_input_row_task_staged_body<torch_ggml_ops::ck::"
    "grouped_backward_row_task_decoder_q2_0, 2, true>",
    GroupedBackwardKind.Q2_0_ROW_TASK_N64_S3_NOSKIP: "torch_ggml_ops::ck::"
    "grouped_mmq_grad_input_row_task_staged_body<torch_ggml_ops::ck::"
    "grouped_backward_row_task_decoder_q2_0, 3, false>",
    GroupedBackwardKind.Q2_0_ROW_TASK_N64_S3_SW8: "torch_ggml_ops::ck::"
    "grouped_mmq_grad_input_row_task_staged_body<torch_ggml_ops::ck::"
    "grouped_backward_row_task_decoder_q2_0_sw8, 3, true>",
    GroupedBackwardKind.Q2_0_ROW_TASK_N64_S3_SW4: "torch_ggml_ops::ck::"
    "grouped_mmq_grad_input_row_task_staged_body<torch_ggml_ops::ck::"
    "grouped_backward_row_task_decoder_q2_0_sw4, 3, true>",
    GroupedBackwardKind.Q3_PAIR_STAGED_M128: "torch_ggml_ops::ck::"
    "grouped_mmq_pair_grad_input_staged_body<torch_ggml_ops::ck::"
    "grouped_backward_pair_decoder_q3_k, 2, 2, true>",
    GroupedBackwardKind.IQ2_S_PAIR_STAGED_M128: "torch_ggml_ops::ck::"
    "grouped_mmq_pair_grad_input_staged_body<torch_ggml_ops::ck::"
    "grouped_backward_pair_decoder_iq2_s, 2, 2, false>",
    GroupedBackwardKind.IQ2_S_PAIR_STAGED_M256: "torch_ggml_ops::ck::"
    "grouped_mmq_pair_grad_input_staged_body<torch_ggml_ops::ck::"
    "grouped_backward_pair_decoder_iq2_s, 4, 3, true>",
    GroupedBackwardKind.IQ2_XXS_PAIR_STAGED_M128: "torch_ggml_ops::ck::"
    "grouped_mmq_pair_grad_input_staged_body<torch_ggml_ops::ck::"
    "grouped_backward_pair_decoder_iq2_xxs, 2, 2, false>",
    GroupedBackwardKind.IQ2_XXS_PAIR_STAGED_M128_SKIP: "torch_ggml_ops::ck::"
    "grouped_mmq_pair_grad_input_staged_body<torch_ggml_ops::ck::"
    "grouped_backward_pair_decoder_iq2_xxs, 2, 2, true>",
    GroupedBackwardKind.Q3_PAIR_TASK: "torch_ggml_ops::ck::"
    "grouped_mmq_pair_grad_input_task_body<torch_ggml_ops::ck::"
    "grouped_backward_pair_decoder_q3_k, 2, 2, true>",
    GroupedBackwardKind.IQ2_S_PAIR_TASK: "torch_ggml_ops::ck::"
    "grouped_mmq_pair_grad_input_task_body<torch_ggml_ops::ck::"
    "grouped_backward_pair_decoder_iq2_s, 2, 2, true>",
    GroupedBackwardKind.IQ2_XXS_PAIR_TASK: "torch_ggml_ops::ck::"
    "grouped_mmq_pair_grad_input_task_body<torch_ggml_ops::ck::"
    "grouped_backward_pair_decoder_iq2_xxs, 2, 2, true>",
    GroupedBackwardKind.Q2_0_PAIR_TASK: "torch_ggml_ops::ck::"
    "grouped_mmq_pair_grad_input_task_body<torch_ggml_ops::ck::"
    "grouped_backward_pair_decoder_q2_0_sw4, 2, 2, true>",
    GroupedBackwardKind.IQ2_S_PAIR_TASK_G4: "torch_ggml_ops::ck::"
    "grouped_mmq_pair_grad_input_task_body<torch_ggml_ops::ck::"
    "grouped_backward_pair_decoder_iq2_s_g4, 2, 2, true>",
    GroupedBackwardKind.IQ2_XXS_PAIR_TASK_G4: "torch_ggml_ops::ck::"
    "grouped_mmq_pair_grad_input_task_body<torch_ggml_ops::ck::"
    "grouped_backward_pair_decoder_iq2_xxs_g4, 2, 2, true>",
    GroupedBackwardKind.Q2_K_SINGLE_M64_U1: "torch_ggml_ops::ck::grouped_mmq_grad_input_deepseek_body<"
    "GGML_TYPE_Q2_K, 4096, 2048, 8, 1, 1, true>",
    GroupedBackwardKind.Q2_K_SINGLE_M128_U1: "torch_ggml_ops::ck::grouped_mmq_grad_input_deepseek_body<"
    "GGML_TYPE_Q2_K, 4096, 2048, 8, 2, 1, true>",
    GroupedBackwardKind.IQ2_XXS_PAIR_M64: "torch_ggml_ops::ck::grouped_mmq_pair_grad_input_deepseek_body<"
    "GGML_TYPE_IQ2_XXS, 2048, 4096, 16, 1, true>",
    GroupedBackwardKind.Q2_K_SINGLE_M128_U2: "torch_ggml_ops::ck::grouped_mmq_grad_input_deepseek_body<"
    "GGML_TYPE_Q2_K, 4096, 2048, 8, 2, 2, true>",
    GroupedBackwardKind.Q2_0_PAIR_TASK_G4: "torch_ggml_ops::ck::grouped_mmq_pair_grad_input_task_body<torch_ggml_ops::ck::grouped_backward_pair_decoder_q2_0_sw4_g4, 2, 2, true>",
    GroupedBackwardKind.Q2_0_PAIR_TASK_G4_MB3: "torch_ggml_ops::ck::grouped_mmq_pair_grad_input_task_body<torch_ggml_ops::ck::grouped_backward_pair_decoder_q2_0_sw4_g4, 2, 2, true>",
    GroupedBackwardKind.Q2_0_ROW_TASK_ABAR: "torch_ggml_ops::ck::grouped_mmq_grad_input_row_task_staged_body<torch_ggml_ops::ck::grouped_backward_row_task_decoder_q2_0_sw8_g4, 3, true, 32, 4, true>",
    GroupedBackwardKind.IQ2_S_ROW_TASK_ABAR: "torch_ggml_ops::ck::grouped_mmq_grad_input_row_task_staged_body<torch_ggml_ops::ck::grouped_backward_row_task_decoder_iq2_s, 2, true, 32, 4, true>",
    GroupedBackwardKind.Q2_0_PAIR_TASK_ABAR: "torch_ggml_ops::ck::grouped_mmq_pair_grad_input_task_body<torch_ggml_ops::ck::grouped_backward_pair_decoder_q2_0_sw4_g4, 2, 2, true, 32, 4, false, true>",
    GroupedBackwardKind.Q2_0_ROW_TASK_M256_K64: "torch_ggml_ops::ck::grouped_mmq_grad_input_row_task_staged_body<torch_ggml_ops::ck::grouped_backward_row_task_decoder_q2_0_sw8_g4, 3, true, 64, 4, true, 256>",
    GroupedBackwardKind.Q2_K_ROW_TASK_M256_K64: "torch_ggml_ops::ck::grouped_mmq_grad_input_row_task_staged_body<torch_ggml_ops::ck::grouped_backward_row_task_decoder_q2_k_g4, 3, true, 64, 4, true, 256>",
    GroupedBackwardKind.Q2_0_PAIR_TASK_M256_K64: "torch_ggml_ops::ck::grouped_mmq_pair_grad_input_task_body<torch_ggml_ops::ck::grouped_backward_pair_decoder_q2_0_sw4_g4, 2, 2, true, 64, 4, false, true, false, 256>",
    GroupedBackwardKind.Q5_ROW_TASK_M256: "torch_ggml_ops::ck::grouped_mmq_grad_input_row_task_staged_body<torch_ggml_ops::ck::grouped_backward_row_task_decoder_q5_k, 2, false, 32, 4, true, 256>",
    GroupedBackwardKind.IQ2_S_ROW_TASK_M256: "torch_ggml_ops::ck::grouped_mmq_grad_input_row_task_staged_body<torch_ggml_ops::ck::grouped_backward_row_task_decoder_iq2_s, 2, true, 32, 4, true, 256>",
    GroupedBackwardKind.IQ2_S_PAIR_TASK_M256: "torch_ggml_ops::ck::grouped_mmq_pair_grad_input_task_body<torch_ggml_ops::ck::grouped_backward_pair_decoder_iq2_s_g4, 2, 2, true, 32, 4, false, true, false, 256>",
    GroupedBackwardKind.IQ2_XXS_PAIR_TASK_M256: "torch_ggml_ops::ck::grouped_mmq_pair_grad_input_task_body<torch_ggml_ops::ck::grouped_backward_pair_decoder_iq2_xxs_g4, 2, 2, true, 32, 4, false, true, false, 256>",
    GroupedBackwardKind.IQ2_XXS_PAIR_TASK_QWEN4: "torch_ggml_ops::ck::grouped_mmq_pair_grad_input_task_body<torch_ggml_ops::ck::grouped_backward_pair_decoder_iq2_xxs, 2, 2, true, 32, 4, false, false, false, 128, false, -1, 512, 2048, 256>",
    GroupedBackwardKind.IQ2_XXS_PAIR_TASK_G4_QWEN4: "torch_ggml_ops::ck::grouped_mmq_pair_grad_input_task_body<torch_ggml_ops::ck::grouped_backward_pair_decoder_iq2_xxs_g4, 2, 2, true, 32, 4, false, false, false, 128, false, -1, 512, 2048, 256>",
    GroupedBackwardKind.IQ2_XXS_PAIR_TASK_ABAR_QWEN4: "torch_ggml_ops::ck::grouped_mmq_pair_grad_input_task_body<torch_ggml_ops::ck::grouped_backward_pair_decoder_iq2_xxs_g4, 2, 2, true, 32, 4, false, true, false, 128, false, -1, 512, 2048, 256>",
    GroupedBackwardKind.IQ2_XXS_PAIR_TASK_M256_G4_QWEN4: "torch_ggml_ops::ck::grouped_mmq_pair_grad_input_task_body<torch_ggml_ops::ck::grouped_backward_pair_decoder_iq2_xxs_g4, 2, 2, true, 32, 4, false, true, false, 256, false, -1, 512, 2048, 256>",
    GroupedBackwardKind.Q3_PAIR_TASK_M256: "torch_ggml_ops::ck::grouped_mmq_pair_grad_input_task_body<torch_ggml_ops::ck::grouped_backward_pair_decoder_q3_k, 2, 2, true, 32, 4, false, true, false, 256>",
    GroupedBackwardKind.IQ2_S_PAIR_TASK_ABAR: "torch_ggml_ops::ck::grouped_mmq_pair_grad_input_task_body<torch_ggml_ops::ck::grouped_backward_pair_decoder_iq2_s_g4, 2, 2, true, 32, 4, false, true>",
    GroupedBackwardKind.Q5_ROW_TASK_ABAR: "torch_ggml_ops::ck::grouped_mmq_grad_input_row_task_staged_body<torch_ggml_ops::ck::grouped_backward_row_task_decoder_q5_k, 2, false, 32, 4, true>",
    GroupedBackwardKind.Q2_K_ROW_TASK_ABAR: "torch_ggml_ops::ck::grouped_mmq_grad_input_row_task_staged_body<torch_ggml_ops::ck::grouped_backward_row_task_decoder_q2_k_g4, 3, true, 32, 4, true>",
    GroupedBackwardKind.IQ2_XXS_PAIR_TASK_ABAR: "torch_ggml_ops::ck::grouped_mmq_pair_grad_input_task_body<torch_ggml_ops::ck::grouped_backward_pair_decoder_iq2_xxs_g4, 2, 2, true, 32, 4, false, true>",
    GroupedBackwardKind.Q3_PAIR_TASK_ABAR: "torch_ggml_ops::ck::grouped_mmq_pair_grad_input_task_body<torch_ggml_ops::ck::grouped_backward_pair_decoder_q3_k, 2, 2, true, 32, 4, false, true>",
}

_PAIR_KINDS = {
    GroupedBackwardKind.Q3_PAIR_M64,
    GroupedBackwardKind.Q3_PAIR_M128,
    GroupedBackwardKind.IQ2_S_PAIR_M64,
    GroupedBackwardKind.IQ2_S_PAIR_M128,
    GroupedBackwardKind.IQ2_XXS_PAIR_M64,
    GroupedBackwardKind.Q3_PAIR_STAGED_M128,
    GroupedBackwardKind.IQ2_S_PAIR_STAGED_M128,
    GroupedBackwardKind.IQ2_S_PAIR_STAGED_M256,
    GroupedBackwardKind.IQ2_XXS_PAIR_STAGED_M128,
    GroupedBackwardKind.IQ2_XXS_PAIR_STAGED_M128_SKIP,
}

_PAIR_ROW_TASK_KINDS = {
    GroupedBackwardKind.Q3_PAIR_TASK,
    GroupedBackwardKind.IQ2_S_PAIR_TASK,
    GroupedBackwardKind.IQ2_XXS_PAIR_TASK,
    GroupedBackwardKind.Q2_0_PAIR_TASK,
    GroupedBackwardKind.Q2_0_PAIR_TASK_G4,
    GroupedBackwardKind.IQ2_S_PAIR_TASK_G4,
    GroupedBackwardKind.IQ2_XXS_PAIR_TASK_G4,
    GroupedBackwardKind.Q2_0_PAIR_TASK_G4_MB3,
    GroupedBackwardKind.Q2_0_PAIR_TASK_ABAR,
    GroupedBackwardKind.Q2_0_PAIR_TASK_M256_K64,
    GroupedBackwardKind.IQ2_S_PAIR_TASK_M256,
    GroupedBackwardKind.IQ2_XXS_PAIR_TASK_M256,
    GroupedBackwardKind.IQ2_XXS_PAIR_TASK_QWEN4,
    GroupedBackwardKind.IQ2_XXS_PAIR_TASK_G4_QWEN4,
    GroupedBackwardKind.IQ2_XXS_PAIR_TASK_ABAR_QWEN4,
    GroupedBackwardKind.IQ2_XXS_PAIR_TASK_M256_G4_QWEN4,
    GroupedBackwardKind.Q3_PAIR_TASK_M256,
    GroupedBackwardKind.IQ2_S_PAIR_TASK_ABAR,
    GroupedBackwardKind.IQ2_XXS_PAIR_TASK_ABAR,
    GroupedBackwardKind.Q3_PAIR_TASK_ABAR,
}

_ROW_TASK_KINDS = {
    GroupedBackwardKind.Q2_K_ROW_TASK_G4,
    GroupedBackwardKind.Q2_0_ROW_TASK_N64_S3_SW8_G4,
    GroupedBackwardKind.Q4_ROW_TASK,
    GroupedBackwardKind.Q5_ROW_TASK,
    GroupedBackwardKind.IQ2_S_ROW_TASK,
    GroupedBackwardKind.Q4_ROW_TASK_N64_S3,
    GroupedBackwardKind.Q5_ROW_TASK_N64_S2,
    GroupedBackwardKind.IQ2_S_ROW_TASK_N64_S2,
    GroupedBackwardKind.Q2_K_ROW_TASK_N64_S3,
    GroupedBackwardKind.Q2_0_ROW_TASK_N64_S3,
    GroupedBackwardKind.Q2_0_ROW_TASK_N64_S2,
    GroupedBackwardKind.Q2_0_ROW_TASK_N64_S3_NOSKIP,
    GroupedBackwardKind.Q2_0_ROW_TASK_N64_S3_SW8,
    GroupedBackwardKind.Q2_0_ROW_TASK_N64_S3_SW4,
    GroupedBackwardKind.Q2_0_ROW_TASK_ABAR,
    GroupedBackwardKind.Q2_K_ROW_TASK_M256_K64,
    GroupedBackwardKind.Q2_0_ROW_TASK_M256_K64,
    GroupedBackwardKind.Q5_ROW_TASK_M256,
    GroupedBackwardKind.IQ2_S_ROW_TASK_M256,
    GroupedBackwardKind.IQ2_S_ROW_TASK_ABAR,
    GroupedBackwardKind.Q5_ROW_TASK_ABAR,
    GroupedBackwardKind.Q2_K_ROW_TASK_ABAR,
}


# The kernel that wraps a body includes only the header that defines it, so the
# generated translation units stay independent of each other.
_GROUPED_HEADERS = {
    GroupedBackwardKind.GENERIC_ROW_TASK: (
        "ck/grouped_mmq_backward_tiled_row_task_staged.cuh"
    ),
    GroupedBackwardKind.GENERIC_PAIR_TASK: ("ck/grouped_mmq_backward_pair_staged.cuh"),
    GroupedBackwardKind.GENERIC_SINGLE: "ck/grouped_mmq_backward.cuh",
    GroupedBackwardKind.GENERIC_PAIR: "ck/grouped_mmq_backward.cuh",
    GroupedBackwardKind.FIXED_Q8_0_GENERIC: "ck/grouped_mmq_backward.cuh",
    GroupedBackwardKind.Q4_SINGLE_M64: "ck/grouped_mmq_backward_tiled_q4.cuh",
    GroupedBackwardKind.Q4_SINGLE_M128: "ck/grouped_mmq_backward_tiled_q4.cuh",
    GroupedBackwardKind.Q4_ROW_TASK: "ck/grouped_mmq_backward_tiled_q4.cuh",
    GroupedBackwardKind.Q3_PAIR_M64: "ck/grouped_mmq_backward_tiled_q3.cuh",
    GroupedBackwardKind.Q3_PAIR_M128: "ck/grouped_mmq_backward_tiled_q3.cuh",
    GroupedBackwardKind.Q5_SINGLE_M64: "ck/grouped_mmq_backward_tiled_q5.cuh",
    GroupedBackwardKind.Q5_ROW_TASK: "ck/grouped_mmq_backward_tiled_q5.cuh",
    GroupedBackwardKind.IQ2_S_SINGLE_M64: "ck/grouped_mmq_backward_tiled_iq2.cuh",
    GroupedBackwardKind.IQ2_S_SINGLE_M128: "ck/grouped_mmq_backward_tiled_iq2.cuh",
    GroupedBackwardKind.IQ2_S_PAIR_M64: "ck/grouped_mmq_backward_tiled_iq2.cuh",
    GroupedBackwardKind.IQ2_S_PAIR_M128: "ck/grouped_mmq_backward_tiled_iq2.cuh",
    GroupedBackwardKind.IQ2_S_ROW_TASK: "ck/grouped_mmq_backward_tiled_iq2.cuh",
    GroupedBackwardKind.FIXED_Q8_0_M256: "ck/grouped_mmq_backward_tiled_fixed.cuh",
    GroupedBackwardKind.TUNED_FIXED_Q8_0: "ck/grouped_mmq_backward_tiled_fixed.cuh",
    GroupedBackwardKind.TUNED_DEEPSEEK_PAIR: "ck/grouped_mmq_backward_tiled_deepseek.cuh",
    GroupedBackwardKind.Q2_K_SINGLE_M64_U1: "ck/grouped_mmq_backward_tiled_deepseek.cuh",
    GroupedBackwardKind.Q2_K_SINGLE_M128_U1: "ck/grouped_mmq_backward_tiled_deepseek.cuh",
    GroupedBackwardKind.Q2_K_SINGLE_M128_U2: "ck/grouped_mmq_backward_tiled_deepseek.cuh",
    GroupedBackwardKind.IQ2_XXS_PAIR_M64: "ck/grouped_mmq_backward_tiled_deepseek.cuh",
    GroupedBackwardKind.Q4_ROW_TASK_N64_S3: (
        "ck/grouped_mmq_backward_tiled_row_task_staged.cuh"
    ),
    GroupedBackwardKind.Q5_ROW_TASK_N64_S2: (
        "ck/grouped_mmq_backward_tiled_row_task_staged.cuh"
    ),
    GroupedBackwardKind.IQ2_S_ROW_TASK_N64_S2: (
        "ck/grouped_mmq_backward_tiled_row_task_staged.cuh"
    ),
    GroupedBackwardKind.Q2_K_ROW_TASK_N64_S3: (
        "ck/grouped_mmq_backward_tiled_row_task_staged.cuh"
    ),
    GroupedBackwardKind.Q2_0_ROW_TASK_N64_S3: (
        "ck/grouped_mmq_backward_tiled_row_task_staged.cuh"
    ),
    GroupedBackwardKind.Q2_K_ROW_TASK_G4: (
        "ck/grouped_mmq_backward_tiled_row_task_staged.cuh"
    ),
    GroupedBackwardKind.Q2_0_ROW_TASK_N64_S3_SW8_G4: (
        "ck/grouped_mmq_backward_tiled_row_task_staged.cuh"
    ),
    GroupedBackwardKind.Q2_0_ROW_TASK_N64_S2: (
        "ck/grouped_mmq_backward_tiled_row_task_staged.cuh"
    ),
    GroupedBackwardKind.Q2_0_ROW_TASK_N64_S3_NOSKIP: (
        "ck/grouped_mmq_backward_tiled_row_task_staged.cuh"
    ),
    GroupedBackwardKind.Q2_0_ROW_TASK_N64_S3_SW8: (
        "ck/grouped_mmq_backward_tiled_row_task_staged.cuh"
    ),
    GroupedBackwardKind.Q2_0_ROW_TASK_N64_S3_SW4: (
        "ck/grouped_mmq_backward_tiled_row_task_staged.cuh"
    ),
    GroupedBackwardKind.Q3_PAIR_STAGED_M128: "ck/grouped_mmq_backward_pair_staged.cuh",
    GroupedBackwardKind.IQ2_S_PAIR_STAGED_M128: "ck/grouped_mmq_backward_pair_staged.cuh",
    GroupedBackwardKind.IQ2_S_PAIR_STAGED_M256: "ck/grouped_mmq_backward_pair_staged.cuh",
    GroupedBackwardKind.IQ2_XXS_PAIR_STAGED_M128: (
        "ck/grouped_mmq_backward_pair_staged.cuh"
    ),
    GroupedBackwardKind.IQ2_XXS_PAIR_STAGED_M128_SKIP: (
        "ck/grouped_mmq_backward_pair_staged.cuh"
    ),
    GroupedBackwardKind.Q3_PAIR_TASK: "ck/grouped_mmq_backward_pair_staged.cuh",
    GroupedBackwardKind.IQ2_S_PAIR_TASK: "ck/grouped_mmq_backward_pair_staged.cuh",
    GroupedBackwardKind.IQ2_XXS_PAIR_TASK: ("ck/grouped_mmq_backward_pair_staged.cuh"),
    GroupedBackwardKind.Q2_0_PAIR_TASK: "ck/grouped_mmq_backward_pair_staged.cuh",
    GroupedBackwardKind.Q2_0_ROW_TASK_ABAR: (
        "ck/grouped_mmq_backward_tiled_row_task_staged.cuh"
    ),
    GroupedBackwardKind.IQ2_S_ROW_TASK_ABAR: (
        "ck/grouped_mmq_backward_tiled_row_task_staged.cuh"
    ),
    GroupedBackwardKind.Q5_ROW_TASK_ABAR: (
        "ck/grouped_mmq_backward_tiled_row_task_staged.cuh"
    ),
    GroupedBackwardKind.Q2_K_ROW_TASK_ABAR: (
        "ck/grouped_mmq_backward_tiled_row_task_staged.cuh"
    ),
    GroupedBackwardKind.IQ2_XXS_PAIR_TASK_ABAR: "ck/grouped_mmq_backward_pair_staged.cuh",
    GroupedBackwardKind.Q3_PAIR_TASK_ABAR: "ck/grouped_mmq_backward_pair_staged.cuh",
    GroupedBackwardKind.Q2_0_PAIR_TASK_ABAR: "ck/grouped_mmq_backward_pair_staged.cuh",
    GroupedBackwardKind.Q2_0_PAIR_TASK_M256_K64: "ck/grouped_mmq_backward_pair_staged.cuh",
    GroupedBackwardKind.Q2_K_ROW_TASK_M256_K64: (
        "ck/grouped_mmq_backward_tiled_row_task_staged.cuh"
    ),
    GroupedBackwardKind.Q2_0_ROW_TASK_M256_K64: (
        "ck/grouped_mmq_backward_tiled_row_task_staged.cuh"
    ),
    GroupedBackwardKind.Q5_ROW_TASK_M256: (
        "ck/grouped_mmq_backward_tiled_row_task_staged.cuh"
    ),
    GroupedBackwardKind.IQ2_S_ROW_TASK_M256: (
        "ck/grouped_mmq_backward_tiled_row_task_staged.cuh"
    ),
    GroupedBackwardKind.IQ2_S_PAIR_TASK_M256: "ck/grouped_mmq_backward_pair_staged.cuh",
    GroupedBackwardKind.IQ2_XXS_PAIR_TASK_M256: "ck/grouped_mmq_backward_pair_staged.cuh",
    GroupedBackwardKind.IQ2_XXS_PAIR_TASK_QWEN4: "ck/grouped_mmq_backward_pair_staged.cuh",
    GroupedBackwardKind.IQ2_XXS_PAIR_TASK_G4_QWEN4: "ck/grouped_mmq_backward_pair_staged.cuh",
    GroupedBackwardKind.IQ2_XXS_PAIR_TASK_ABAR_QWEN4: "ck/grouped_mmq_backward_pair_staged.cuh",
    GroupedBackwardKind.IQ2_XXS_PAIR_TASK_M256_G4_QWEN4: (
        "ck/grouped_mmq_backward_pair_staged.cuh"
    ),
    GroupedBackwardKind.Q3_PAIR_TASK_M256: "ck/grouped_mmq_backward_pair_staged.cuh",
    GroupedBackwardKind.IQ2_S_PAIR_TASK_ABAR: "ck/grouped_mmq_backward_pair_staged.cuh",
    GroupedBackwardKind.IQ2_S_PAIR_TASK_G4: "ck/grouped_mmq_backward_pair_staged.cuh",
    GroupedBackwardKind.IQ2_XXS_PAIR_TASK_G4: "ck/grouped_mmq_backward_pair_staged.cuh",
    GroupedBackwardKind.Q2_0_PAIR_TASK_G4: "ck/grouped_mmq_backward_pair_staged.cuh",
    GroupedBackwardKind.Q2_0_PAIR_TASK_G4_MB3: "ck/grouped_mmq_backward_pair_staged.cuh",
}


def _grouped_header(kind: GroupedBackwardKind) -> str:
    header = _GROUPED_HEADERS.get(kind)
    if header is None:
        raise ValueError(f"grouped backward kind {kind} has no header")
    return header


def _grouped_entry(
    symbol: str,
    arguments: str,
    values: str,
    call: str,
    min_blocks: int = 2,
    threads: int = 0,
) -> str:
    width = threads or "torch_ggml_ops::ck::BACKWARD_THREADS"
    return f"""extern "C" __launch_bounds__({width}, {min_blocks}) __global__
void {symbol}(
{arguments}) {{
    {call}(
{values});
}}
"""


def _render_grouped_backward(symbol: str, config: GroupedBackwardConfig) -> str:
    kind = config.kind
    prefix = _PREAMBLE + f'#include "{_grouped_header(kind)}"\n\n'
    if kind == GroupedBackwardKind.GENERIC_SINGLE:
        quant_type = _cpp_quant(config.quant_type)
        return (
            prefix
            + f"""extern "C" __launch_bounds__(torch_ggml_ops::ck::GROUPED_BACKWARD_THREADS, 1) __global__
void {symbol}(
        const __hip_bfloat16 * __restrict__ grad_output,
        const char * __restrict__ packed_weight,
        __hip_bfloat16 * __restrict__ grad_input,
        const int64_t * __restrict__ expert_indices,
        const int32_t * __restrict__ expert_offsets,
        int num_experts,
        int rows,
        int out_features,
        int in_features,
        int blocks_per_weight_row,
        int64_t bytes_per_expert) {{
    torch_ggml_ops::ck::grouped_mmq_grad_input_body<{quant_type}>(
        grad_output,
        packed_weight,
        grad_input,
        expert_indices,
        expert_offsets,
        num_experts,
        rows,
        out_features,
        in_features,
        blocks_per_weight_row,
        bytes_per_expert);
}}
"""
        )

    if kind == GroupedBackwardKind.GENERIC_PAIR:
        quant_type = _cpp_quant(config.quant_type)
        return (
            prefix
            + f"""extern "C" __launch_bounds__(torch_ggml_ops::ck::GROUPED_BACKWARD_THREADS, 1) __global__
void {symbol}(
        const __hip_bfloat16 * __restrict__ first_grad_output,
        const __hip_bfloat16 * __restrict__ second_grad_output,
        const char * __restrict__ first_packed_weight,
        const char * __restrict__ second_packed_weight,
        __hip_bfloat16 * __restrict__ grad_input,
        const int64_t * __restrict__ expert_indices,
        const int32_t * __restrict__ expert_offsets,
        int num_experts,
        int rows,
        int out_features,
        int in_features,
        int blocks_per_weight_row,
        int64_t bytes_per_expert) {{
    torch_ggml_ops::ck::grouped_mmq_pair_grad_input_body<{quant_type}>(
        first_grad_output,
        second_grad_output,
        first_packed_weight,
        second_packed_weight,
        grad_input,
        expert_indices,
        expert_offsets,
        num_experts,
        rows,
        out_features,
        in_features,
        blocks_per_weight_row,
        bytes_per_expert);
}}
"""
        )

    if kind == GroupedBackwardKind.FIXED_Q8_0_GENERIC:
        return (
            prefix
            + f"""extern "C" __launch_bounds__(torch_ggml_ops::ck::GROUPED_BACKWARD_THREADS, 1) __global__
void {symbol}(
{_FIXED_ARGUMENTS}) {{
    torch_ggml_ops::ck::fixed_grouped_q8_0_grad_input_body(
        grad_output,
        packed_weight,
        grad_input,
        tokens,
        out_features,
        bytes_per_group);
}}
"""
        )

    if kind == GroupedBackwardKind.FIXED_Q8_0_M256:
        return (
            prefix
            + f"""extern "C" __launch_bounds__(torch_ggml_ops::ck::BACKWARD_THREADS, 1) __global__
void {symbol}(
{_FIXED_ARGUMENTS}) {{
    torch_ggml_ops::ck::fixed_grouped_q8_0_grad_input_tiled_body<4, 16, 0>(
        grad_output,
        packed_weight,
        grad_input,
        tokens,
        bytes_per_group);
}}
"""
        )

    if kind == GroupedBackwardKind.TUNED_FIXED_Q8_0:
        return (
            prefix
            + f"""extern "C" __launch_bounds__(torch_ggml_ops::ck::BACKWARD_THREADS, 2) __global__
void {symbol}(
{_FIXED_ARGUMENTS}) {{
    torch_ggml_ops::ck::fixed_grouped_q8_0_grad_input_tiled_body<
        {config.m_tiles_per_wave}, 16, 0>(
        grad_output,
        packed_weight,
        grad_input,
        tokens,
        bytes_per_group);
}}
"""
        )

    if kind == GroupedBackwardKind.TUNED_DEEPSEEK_PAIR:
        return prefix + _grouped_entry(
            symbol,
            _PAIR_ARGUMENTS,
            _PAIR_VALUES,
            "torch_ggml_ops::ck::grouped_mmq_pair_grad_input_deepseek_body<"
            f"GGML_TYPE_IQ2_XXS, 2048, 4096, 16, {config.m_tiles_per_wave}, true>",
        )

    if kind is GroupedBackwardKind.GENERIC_ROW_TASK:
        if config.column_private:
            call = (
                "torch_ggml_ops::ck::grouped_mmq_grad_input_row_task_column_body<"
                "torch_ggml_ops::ck::grouped_backward_row_task_decoder_"
                f"{config.decoder}, {config.stages}, "
                f"{_cpp_bool(config.skip_inactive)}, {config.k_stage}, "
                f"{config.m_tiles}, {config.lds_padding}, {config.threads}>"
            )
            return prefix + _grouped_entry(
                symbol,
                _ROW_TASK_ARGUMENTS,
                _ROW_TASK_VALUES,
                call,
                config.min_blocks,
                config.threads,
            )
        call = (
            "torch_ggml_ops::ck::grouped_mmq_grad_input_row_task_staged_body<"
            "torch_ggml_ops::ck::grouped_backward_row_task_decoder_"
            f"{config.decoder}, {config.stages}, "
            f"{_cpp_bool(config.skip_inactive)}, {config.k_stage}, "
            f"{config.n_tiles}, {_cpp_bool(config.a_before_barrier)}, "
            f"{config.threads}, {config.lds_padding}, "
            f"{config.m_tiles or 2}, {_cpp_bool(config.private_tiles)}>"
        )
        return prefix + _grouped_entry(
            symbol,
            _ROW_TASK_ARGUMENTS,
            _ROW_TASK_VALUES,
            call,
            config.min_blocks,
            config.threads,
        )
    if kind is GroupedBackwardKind.GENERIC_PAIR_TASK:
        call = (
            "torch_ggml_ops::ck::grouped_mmq_pair_grad_input_task_body<"
            "torch_ggml_ops::ck::grouped_backward_pair_decoder_"
            f"{config.decoder}, {config.m_tiles}, {config.stages}, "
            f"{_cpp_bool(config.skip_inactive)}, {config.k_stage}, "
            f"{config.n_tiles}, false, {_cpp_bool(config.a_before_barrier)}, "
            f"false, {config.threads}, false, {config.lds_padding}>"
        )
        return prefix + _grouped_entry(
            symbol,
            _PAIR_ROW_TASK_ARGUMENTS,
            _PAIR_ROW_TASK_VALUES,
            call,
            config.min_blocks,
            config.threads,
        )

    call = _SPECIAL_GROUPED_CALLS.get(kind)
    if call is None:
        raise ValueError(f"unsupported grouped backward kind {kind}")
    if kind in _PAIR_ROW_TASK_KINDS:
        return prefix + _grouped_entry(
            symbol,
            _PAIR_ROW_TASK_ARGUMENTS,
            _PAIR_ROW_TASK_VALUES,
            call,
            config.min_blocks,
            config.threads,
        )
    if kind in _PAIR_KINDS:
        return prefix + _grouped_entry(
            symbol, _PAIR_ARGUMENTS, _PAIR_VALUES, call, config.min_blocks
        )
    if kind in _ROW_TASK_KINDS:
        return prefix + _grouped_entry(
            symbol,
            _ROW_TASK_ARGUMENTS,
            _ROW_TASK_VALUES,
            call,
            config.min_blocks,
            config.threads,
        )
    return prefix + _grouped_entry(
        symbol, _SINGLE_ARGUMENTS, _SINGLE_VALUES, call, config.min_blocks
    )


def _render_mmb(symbol: str, config: MmbConfig) -> str:
    """Return the source of one MMB prepacked kernel."""

    if config.out_features % 16 or config.in_features % 32:
        raise ValueError(
            f"{symbol}: the prepack tiles sixteen weight rows by thirty-two "
            f"weight columns"
        )
    # The written axis is the weight row for the forward and its column for the
    # backward, whichever direction and whichever number of banks.
    written = config.out_features if config.forward else config.in_features
    column_tile = config.n_tiles * 16
    if written % column_tile:
        raise ValueError(
            f"{symbol}: the written axis {written} does not divide the "
            f"{column_tile}-column tile"
        )
    parameters = f"""{config.out_features},
        {config.in_features},
        {config.stages},
        {config.k_stage},
        {config.n_tiles},
        {config.threads},
        {config.padding},
        {config.m_tiles_per_wave},
        {config.swizzle},
        {config.grain},
        {_cpp_bool(config.a_all_k)}"""
    task_arguments = """        const int32_t * __restrict__ task_count,
        const int32_t * __restrict__ task_experts,
        const int32_t * __restrict__ task_row_starts,
        const int32_t * __restrict__ task_row_ends,
        int64_t bytes_per_expert"""
    task_values = """            task_count,
            task_experts,
            task_row_starts,
            task_row_ends,
            bytes_per_expert);"""
    # The catalog names the body. The direction and the bank count only decide
    # the argument list, and the name must agree with them: a row whose body and
    # direction disagree would render a kernel that reads its arguments in the
    # wrong order and produce a plausible but wrong result.
    body = config.body
    prefix = f"grouped_mmb_{'pair_' if config.pair else ''}" + (
        "forward" if config.forward else "backward"
    )
    if not body.startswith(prefix):
        raise ValueError(f"{symbol}: body {body!r} is not a {prefix} body")
    if config.pair and config.forward:
        signature = f"""        const char * __restrict__ first_prepacked,
        const char * __restrict__ second_prepacked,
        const __hip_bfloat16 * __restrict__ activations,
        __hip_bfloat16 * __restrict__ first_output,
        __hip_bfloat16 * __restrict__ second_output,
{task_arguments}"""
        values = f"""            first_prepacked,
            second_prepacked,
            activations,
            first_output,
            second_output,
{task_values}"""
    elif config.pair:
        signature = f"""        const __hip_bfloat16 * __restrict__ first_grad_output,
        const __hip_bfloat16 * __restrict__ second_grad_output,
        const char * __restrict__ first_prepacked,
        const char * __restrict__ second_prepacked,
        __hip_bfloat16 * __restrict__ output,
{task_arguments}"""
        values = f"""            first_grad_output,
            second_grad_output,
            first_prepacked,
            second_prepacked,
            output,
{task_values}"""
    else:
        signature = f"""        const __hip_bfloat16 * __restrict__ activations,
        const char * __restrict__ prepacked,
        __hip_bfloat16 * __restrict__ output,
{task_arguments}"""
        values = f"""            activations,
            prepacked,
            output,
{task_values}"""
    return f"""{_PREAMBLE}
#include "mmb/grouped_mmb.cuh"

extern "C" __launch_bounds__({config.threads}, {config.waves_per_eu})
__global__ void {symbol}(
{signature}) {{
    torch_ggml_ops::mmb::{body}<
        {parameters}>(
{values}
}}
"""


def render_wrapper(symbol: str, config: KernelConfig) -> str:
    """Return one concrete source file with no build-selector macros."""
    if isinstance(config, MmbConfig):
        return _render_mmb(symbol, config)
    if isinstance(config, ForwardConfig):
        return _render_forward(symbol, config)
    if isinstance(config, SplitKReduceConfig):
        return _render_split_k_reduce(symbol)
    if isinstance(config, DenseBackwardConfig):
        return _render_dense_backward(symbol, config)
    if isinstance(config, GroupedBackwardConfig):
        return _render_grouped_backward(symbol, config)
    raise TypeError(f"unsupported MMQ kernel config {type(config).__name__}")
