"""Pure physical derivation for MMQ backward assembly kernels."""

from dataclasses import dataclass

from .codebooks import IQ2_S_GRID_BYTES, IQ2_XXS_PERM_GRID_BYTES
from .kernel_writer_assembly import (
    DeterministicRegisterPlan,
    RegisterLifetime,
    RegisterRole,
)
from .mmq_bwd_spec import BackwardPairing, DerivedBackwardState, LdsBuffering
from .physical_resources import GFX1151_RESOURCE_CAPACITY, PhysicalResourceUsage


@dataclass(frozen=True)
class BackwardRegisterPlan:
    accum: int
    valu_a: int
    valu_b: int
    global_read_b: int
    quant_dm: int
    quant_scale: int
    lds_address: int
    address: int
    temporary: int
    serial: int
    total_vgprs: int
    kernarg: int
    loop_counter: int
    block_offset: int
    input_half: int
    scalar_temporary: int
    codebook_base: int
    lds_buffer_delta: int | None
    total_sgprs: int


@dataclass(frozen=True)
class BackwardDecoderPlan:
    threads: int
    rows: int
    payload_register_count: int
    packed_load_count: int
    full_instruction_pairing: bool


@dataclass(frozen=True)
class BackwardDependencyDecodePlan:
    dependency_width: int
    value_registers: tuple[int, ...]
    rounding_registers: tuple[int, ...]


@dataclass(frozen=True)
class BackwardAddressPlan:
    uses_extended_a_pointer_state: bool
    register_count: int
    a_row_base: int
    lds: int
    pipeline_read_lds: int | None
    pipeline_read_addrs: tuple[int, ...]
    quant_shift: int
    low_bitfield_shift: int


@dataclass(frozen=True)
class BackwardLdsPlan:
    num_bytes: int
    row_stride_bytes: int
    swizzle_chunk: int
    base_offset: int = 0
    codebook_offset: int | None = None
    codebook_in_lds: bool = True

    @property
    def effective_codebook_offset(self) -> int:
        return self.num_bytes if self.codebook_offset is None else self.codebook_offset

    def decoded_store_location(
        self,
        registers: BackwardRegisterPlan,
        address: BackwardAddressPlan,
        element: int,
        row: int,
        k_span: int,
    ) -> tuple[int, int]:
        lds_offset = (
            self.base_offset + self.row_stride_bytes * element + 2 * k_span * row
        )
        if not self.swizzle_chunk:
            return address.lds, lds_offset

        residues = 32 // self.swizzle_chunk
        logical_k = row * k_span
        half_flip = residues // 2 if logical_k % 32 else 0
        residue = ((element >> 1) ^ half_flip) % residues
        lds_offset = (
            self.base_offset + self.row_stride_bytes * element + 64 * (logical_k // 32)
        )
        return registers.lds_address + residue, lds_offset


@dataclass(frozen=True)
class BackwardPhysicalPlan:
    registers: BackwardRegisterPlan
    decoder: BackwardDecoderPlan
    dependency_decode: BackwardDependencyDecodePlan
    address: BackwardAddressPlan
    lds: BackwardLdsPlan
    resources: PhysicalResourceUsage


def _derive_decoder(state: DerivedBackwardState) -> BackwardDecoderPlan:
    spec = state.spec
    geometry = spec.geometry
    decode = spec.decode
    decoder_threads = min(geometry.num_threads, 128)
    rows = (
        geometry.depth_u
        * geometry.macro_tile1
        // (decoder_threads * decode.decoder_width)
    )
    decoder_capability = state.contract.mechanism.decoder
    payload_register_count = decoder_capability.payload_register_count
    packed_load_count = decoder_capability.packed_load_count(decode, rows)

    full_instruction_pairing = decode.pairing is BackwardPairing.Full
    return BackwardDecoderPlan(
        threads=decoder_threads,
        rows=rows,
        payload_register_count=payload_register_count,
        packed_load_count=packed_load_count,
        full_instruction_pairing=full_instruction_pairing,
    )


def _derive_lds_num_bytes(state: DerivedBackwardState) -> int:
    geometry = state.spec.geometry
    memory = state.spec.memory
    single_buffer = 2 * (geometry.depth_u + memory.lds_pad_b) * geometry.macro_tile1
    return single_buffer * (
        2 if state.spec.pipeline.lds_buffering is LdsBuffering.Double else 1
    )


def derive_backward_physical_plan(
    state: DerivedBackwardState,
    *,
    codebook_in_lds: bool = True,
) -> BackwardPhysicalPlan:
    spec = state.spec
    geometry = spec.geometry
    decoder = _derive_decoder(state)
    mechanism = state.contract.mechanism
    decoder_capability = mechanism.decoder
    m_tiles = geometry.matrix_instruction[5]
    n_tiles = geometry.matrix_instruction[6]
    extended_a = mechanism.address.uses_extended_a(spec.pipeline.iteration, m_tiles)
    a_row_slot_offset = max(4, m_tiles, decoder.rows)
    a_row_slots = m_tiles if spec.pipeline.iteration.prefetch_activation else 2
    address_state_offset = max(6, a_row_slot_offset + a_row_slots, decoder.rows)
    needs_separate_low_shift = mechanism.extended_quant_address_state and (
        extended_a or decoder.rows > 2
    )
    address_register_count = max(
        mechanism.address.register_count(spec.pipeline.iteration, m_tiles),
        address_state_offset + (3 if needs_separate_low_shift else 2),
    )

    whole = RegisterLifetime(0, 0)
    quant_shape = mechanism.quant_register_shape.for_decode(spec.decode)
    temporary_count = decoder_capability.temporary_register_count(
        spec.decode, decoder.rows
    )
    if state.contract.quant_type == "IQ2_S":
        temporary_count = max(temporary_count, 9)
    vgpr_roles: dict[str, RegisterRole] = {
        "accum": RegisterRole("accum", 8 * m_tiles * n_tiles, whole, alignment=8),
        "valu_a": RegisterRole(
            "valu_a", 8 * m_tiles * spec.pipeline.global_read_prefetch, whole, 4
        ),
        "valu_b": RegisterRole(
            "valu_b", 16 * spec.pipeline.local_read_prefetch, whole, 4
        ),
        "global_read_b": RegisterRole(
            "global_read_b", decoder.payload_register_count * decoder.rows, whole, 4
        ),
        "quant_dm": RegisterRole(
            "quant_dm", quant_shape.dm_registers_per_row * decoder.rows, whole
        ),
    }
    if quant_shape.scale_alias_offset is None:
        vgpr_roles["quant_scale"] = RegisterRole(
            "quant_scale", quant_shape.scale_registers_per_row * decoder.rows, whole
        )
    if spec.memory.lds_swizzle_chunk_b:
        vgpr_roles["lds_address"] = RegisterRole(
            "lds_address", 32 // spec.memory.lds_swizzle_chunk_b, whole
        )
    vgpr_roles["address"] = RegisterRole(
        "address", address_register_count, whole, alignment=2
    )
    vgpr_roles["temporary"] = RegisterRole("temporary", temporary_count, whole)
    vgpr_roles["serial"] = RegisterRole("serial", 1, whole)
    if spec.pipeline.decoded_b_pipeline:
        if not spec.memory.lds_swizzle_chunk_b:
            vgpr_roles["pipeline_read_lds"] = RegisterRole(
                "pipeline_read_lds", 1, whole
            )
        pipeline_addr_count = (
            4
            if spec.memory.lds_swizzle_chunk_b == 4
            else 2
            if spec.memory.lds_swizzle_chunk_b in (8, 16)
            else 1
        )
        vgpr_roles["pipeline_read_addrs"] = RegisterRole(
            "pipeline_read_addrs", pipeline_addr_count, whole
        )
    vplan = DeterministicRegisterPlan.allocate(
        vgpr_roles, tuple(vgpr_roles), max_registers=256
    )
    accum = vplan.assignment("accum").first_register
    valu_a = vplan.assignment("valu_a").first_register
    valu_b = vplan.assignment("valu_b").first_register
    global_read_b = vplan.assignment("global_read_b").first_register
    quant_dm = vplan.assignment("quant_dm").first_register
    quant_scale = (
        quant_dm + quant_shape.scale_alias_offset
        if quant_shape.scale_alias_offset is not None
        else vplan.assignment("quant_scale").first_register
    )
    lds_address = (
        vplan.assignment("lds_address").first_register
        if spec.memory.lds_swizzle_chunk_b
        else -1
    )
    address = vplan.assignment("address").first_register
    temporary = vplan.assignment("temporary").first_register
    serial = vplan.assignment("serial").first_register
    pipeline_read_lds = (
        vplan.assignment("pipeline_read_lds").first_register
        if "pipeline_read_lds" in vgpr_roles
        else None
    )
    pipeline_read_addrs = (
        tuple(vplan.assignment("pipeline_read_addrs").registers)
        if "pipeline_read_addrs" in vgpr_roles
        else ()
    )

    lds_num_bytes = _derive_lds_num_bytes(state)
    buffer_bytes = lds_num_bytes // 2
    needs_buffer_delta = (
        spec.pipeline.decoded_b_pipeline and (buffer_bytes & (buffer_bytes - 1)) != 0
    )

    sgpr_roles: dict[str, RegisterRole] = {
        "kernarg": RegisterRole("kernarg", 6, whole, alignment=2, minimum_register=5),
        "loop_counter": RegisterRole("loop_counter", 1, whole, minimum_register=5),
        "block_offset": RegisterRole("block_offset", 1, whole, minimum_register=5),
        "input_half": RegisterRole("input_half", 1, whole, minimum_register=5),
        "scalar_temporary": RegisterRole(
            "scalar_temporary", 2, whole, minimum_register=5
        ),
    }
    if state.contract.quant_type in ("IQ2_S", "IQ2_XXS"):
        sgpr_roles["codebook_base"] = RegisterRole(
            "codebook_base", 2, whole, alignment=2, minimum_register=5
        )
    if needs_buffer_delta:
        sgpr_roles["lds_buffer_delta"] = RegisterRole(
            "lds_buffer_delta", 1, whole, minimum_register=5
        )
    splan = DeterministicRegisterPlan.allocate(
        sgpr_roles,
        tuple(sgpr_roles),
        max_registers=GFX1151_RESOURCE_CAPACITY.max_sgprs,
    )
    kernarg = splan.assignment("kernarg").first_register
    loop_counter = splan.assignment("loop_counter").first_register
    block_offset = splan.assignment("block_offset").first_register
    input_half = splan.assignment("input_half").first_register
    scalar_temporary = splan.assignment("scalar_temporary").first_register
    codebook_base = (
        splan.assignment("codebook_base").first_register
        if "codebook_base" in sgpr_roles
        else -1
    )
    lds_buffer_delta = (
        splan.assignment("lds_buffer_delta").first_register
        if "lds_buffer_delta" in sgpr_roles
        else None
    )
    registers = BackwardRegisterPlan(
        accum=accum,
        valu_a=valu_a,
        valu_b=valu_b,
        global_read_b=global_read_b,
        quant_dm=quant_dm,
        quant_scale=quant_scale,
        lds_address=lds_address,
        address=address,
        temporary=temporary,
        serial=serial,
        total_vgprs=vplan.register_count,
        kernarg=kernarg,
        loop_counter=loop_counter,
        block_offset=block_offset,
        input_half=input_half,
        scalar_temporary=scalar_temporary,
        codebook_base=codebook_base,
        lds_buffer_delta=lds_buffer_delta,
        total_sgprs=splan.register_count,
    )
    dependency_width = spec.decode.dependency_width
    if dependency_width > 1:
        decode_values = tuple(
            registers.valu_b + 2 * slot for slot in range(dependency_width)
        )
    else:
        decode_values = (registers.temporary + 1 + 2 * decoder.rows,)
    dependency_decode = BackwardDependencyDecodePlan(
        dependency_width=dependency_width,
        value_registers=decode_values,
        rounding_registers=tuple(value + 1 for value in decode_values),
    )
    lds_address_register = address + address_state_offset
    quant_shift = lds_address_register + 1
    low_bitfield_shift = quant_shift + 1 if needs_separate_low_shift else address + 2
    address_plan = BackwardAddressPlan(
        uses_extended_a_pointer_state=extended_a,
        register_count=address_register_count,
        a_row_base=address + a_row_slot_offset,
        lds=lds_address_register,
        pipeline_read_lds=pipeline_read_lds,
        pipeline_read_addrs=pipeline_read_addrs,
        quant_shift=quant_shift,
        low_bitfield_shift=low_bitfield_shift,
    )
    codebook_bytes = (
        {
            "IQ2_S": IQ2_S_GRID_BYTES,
            "IQ2_XXS": IQ2_XXS_PERM_GRID_BYTES,
        }.get(state.contract.quant_type, 0)
        if codebook_in_lds
        else 0
    )
    resource_lds_num_bytes = lds_num_bytes + codebook_bytes
    lds = BackwardLdsPlan(
        num_bytes=lds_num_bytes,
        row_stride_bytes=2 * (geometry.depth_u + spec.memory.lds_pad_b),
        swizzle_chunk=spec.memory.lds_swizzle_chunk_b,
        codebook_in_lds=codebook_in_lds,
    )
    return BackwardPhysicalPlan(
        registers=registers,
        decoder=decoder,
        dependency_decode=dependency_decode,
        address=address_plan,
        lds=lds,
        resources=PhysicalResourceUsage(
            vgprs=registers.total_vgprs,
            sgprs=registers.total_sgprs,
            lds_bytes=resource_lds_num_bytes,
        ),
    )
