import hashlib
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path

from tools.abi import KernelAbi, KernelArgumentKind

from .schema import require


@dataclass(frozen=True)
class RegisterLifetime:
    first_stage: int
    last_stage: int

    def __post_init__(self) -> None:
        require(
            not (self.first_stage < 0 or self.last_stage < self.first_stage),
            "failed requirement: not (self.first_stage < 0 or self.last_stage < self.first_stage)",
        )

    def overlaps(self, other: "RegisterLifetime") -> bool:
        return not (
            self.last_stage < other.first_stage or other.last_stage < self.first_stage
        )


@dataclass(frozen=True)
class RegisterRole:
    name: str
    width: int
    lifetime: RegisterLifetime
    alignment: int = 1
    minimum_register: int = 0
    bank_mod4: int | None = None

    def __post_init__(self) -> None:
        require(
            not (not self.name or self.width <= 0),
            "failed requirement: not (not self.name or self.width <= 0)",
        )
        require(
            not (self.alignment <= 0 or self.minimum_register < 0),
            "failed requirement: not (self.alignment <= 0 or self.minimum_register < 0)",
        )
        require(
            self.bank_mod4 is None or self.bank_mod4 in (0, 1, 2, 3),
            "failed requirement: self.bank_mod4 is None or self.bank_mod4 in (0, 1, 2, 3)",
        )
        if self.bank_mod4 is not None and self.alignment % 4 == 0:
            require(self.bank_mod4 == 0, "failed requirement: self.bank_mod4 == 0")


@dataclass(frozen=True)
class RegisterAssignment:
    role: RegisterRole
    first_register: int

    @property
    def registers(self) -> range:
        return range(self.first_register, self.first_register + self.role.width)


@dataclass(frozen=True)
class DeterministicRegisterPlan:
    """First-fit allocation over an explicit semantic role order."""

    assignments: tuple[RegisterAssignment, ...]
    register_count: int

    @classmethod
    def allocate(
        cls,
        roles: Mapping[str, RegisterRole],
        role_order: tuple[str, ...],
        *,
        max_registers: int,
        reserved: tuple[RegisterAssignment, ...] = (),
    ) -> "DeterministicRegisterPlan":
        require(max_registers > 0, "failed requirement: max_registers > 0")
        require(
            not (
                len(role_order) != len(set(role_order)) or set(role_order) != set(roles)
            ),
            "failed requirement: not ( len(role_order) != len(set(role_order)) or set(role_order) != set(roles) )",
        )
        assigned = list(reserved)
        for name in role_order:
            role = roles[name]
            require(role.name == name, "failed requirement: role.name == name")
            candidate = _align_register(
                role.minimum_register, role.alignment, role.bank_mod4
            )
            while candidate + role.width <= max_registers:
                proposed = range(candidate, candidate + role.width)
                conflict = any(
                    role.lifetime.overlaps(item.role.lifetime)
                    and _register_ranges_overlap(proposed, item.registers)
                    for item in assigned
                )
                if not conflict:
                    assigned.append(RegisterAssignment(role, candidate))
                    break
                candidate = _align_register(
                    candidate + 1, role.alignment, role.bank_mod4
                )
            else:
                raise ValueError(
                    f"unable to allocate {role.width} registers for {role.name!r}"
                )
        register_count = max(
            (assignment.registers.stop for assignment in assigned),
            default=0,
        )
        return cls(tuple(assigned), register_count)

    def assignment(self, role_name: str) -> RegisterAssignment:
        for assignment in self.assignments:
            if assignment.role.name == role_name:
                return assignment
        raise KeyError(role_name)


class DeterministicRegisterPool:
    """Explicit first-fit checkout/checkin pool over a fixed register set."""

    def __init__(self, registers: tuple[int, ...]) -> None:
        require(
            not (not registers or any(register < 0 for register in registers)),
            "failed requirement: not (not registers or any(register < 0 for register in registers))",
        )
        require(
            len(registers) == len(set(registers)),
            "failed requirement: len(registers) == len(set(registers))",
        )
        self._registers = tuple(sorted(registers))
        self._assignments: dict[str, RegisterAssignment] = {}
        self._owners: dict[int, str] = {}

    def checkout(
        self,
        role: RegisterRole,
        *,
        preferred_register: int | None = None,
    ) -> RegisterAssignment:
        require(
            role.name not in self._assignments,
            "failed requirement: role.name not in self._assignments",
        )
        candidates = self._registers
        if preferred_register is not None:
            candidates = (preferred_register,)
        for first in candidates:
            if first % role.alignment or first < role.minimum_register:
                continue
            registers = range(first, first + role.width)
            if all(
                register in self._registers and register not in self._owners
                for register in registers
            ):
                assignment = RegisterAssignment(role, first)
                self._assignments[role.name] = assignment
                for register in registers:
                    self._owners[register] = role.name
                return assignment
        raise ValueError(
            f"unable to check out {role.width} registers for {role.name!r}"
        )

    def checkin(self, role_name: str) -> RegisterAssignment:
        require(
            role_name in self._assignments,
            "failed requirement: role_name in self._assignments",
        )
        assignment = self._assignments.pop(role_name)
        for register in assignment.registers:
            require(
                self._owners.pop(register, None) == role_name,
                "failed requirement: self._owners.pop(register, None) == role_name",
            )
        return assignment

    def assignment(self, role_name: str) -> RegisterAssignment:
        return self._assignments[role_name]

    @property
    def checked_out(self) -> tuple[RegisterAssignment, ...]:
        return tuple(self._assignments[name] for name in sorted(self._assignments))


def _align_register(register: int, alignment: int, bank_mod4: int | None = None) -> int:
    aligned = (register + alignment - 1) // alignment * alignment
    if bank_mod4 is not None:
        while aligned % 4 != bank_mod4:
            aligned += alignment
    return aligned


def _register_ranges_overlap(left: range, right: range) -> bool:
    return left.start < right.stop and right.start < left.stop


class Assembly:
    def __init__(self, *, indent: str = "  ") -> None:
        self.indent = indent
        self.lines: list[str] = []

    def line(self, text: str) -> None:
        self.lines.append(text)

    def comment(self, text: str) -> None:
        self.lines.append(f"// {text}")

    def label(self, name: str) -> None:
        self.lines.append(f"{name}:")

    def inst(self, text: str, comment: str = "") -> None:
        suffix = f" // {comment}" if comment else ""
        self.lines.append(f"{self.indent}{text}{suffix}")

    def text(self) -> str:
        return "\n".join(self.lines) + "\n"


@dataclass(frozen=True)
class LoweringResult:
    """Format-neutral body and ordered sections emitted by one lowering."""

    body: str
    trailing_sections: tuple[str, ...] = ()


@dataclass(frozen=True)
class KernelEmissionPlan:
    """Complete deterministic AMDGPU code-object-v5 assembly rendering plan."""

    kernel_name: str
    isa: tuple[int, int, int]
    wavefront_size: int
    code_object_version: int
    group_segment_size: int
    sgpr_work_group: tuple[int, int, int]
    vgpr_work_item: int
    flat_workgroup_size: int
    total_vgprs: int
    total_sgprs: int
    abi: KernelAbi
    description: str
    lowering: LoweringResult

    def render(self) -> str:
        isa = f"gfx{self.isa[0]}{self.isa[1]}{self.isa[2]}"
        banner = (
            f"/* {self.description:<38} */"
            if len(self.description) <= 38
            else f"/* {self.description} */"
        )
        lines = [
            f'.amdgcn_target "amdgcn-amd-amdhsa--{isa}"',
            ".text",
            f".protected {self.kernel_name}",
            f".globl {self.kernel_name}",
            ".p2align 8",
            f".type {self.kernel_name},@function",
            ".section .rodata,#alloc",
            ".p2align 6",
            f".amdhsa_kernel {self.kernel_name}",
            "  .amdhsa_user_sgpr_kernarg_segment_ptr 1",
            f"  .amdhsa_next_free_vgpr {self.total_vgprs} // vgprs",
            f"  .amdhsa_next_free_sgpr {self.total_sgprs} // sgprs",
            f"  .amdhsa_group_segment_fixed_size {self.group_segment_size} // lds bytes",
            "  .amdhsa_wavefront_size32 1 // 32-thread wavefronts",
            "  .amdhsa_private_segment_fixed_size 0",
            f"  .amdhsa_system_sgpr_workgroup_id_x {self.sgpr_work_group[0]}",
            f"  .amdhsa_system_sgpr_workgroup_id_y {self.sgpr_work_group[1]}",
            f"  .amdhsa_system_sgpr_workgroup_id_z {self.sgpr_work_group[2]}",
            f"  .amdhsa_system_vgpr_workitem_id {self.vgpr_work_item}",
            "  .amdhsa_float_denorm_mode_32 3",
            "  .amdhsa_float_denorm_mode_16_64 3",
            ".end_amdhsa_kernel",
            ".text",
            f"/* Num VGPR   ={self.total_vgprs} */",
            "/* Num AccVGPR=0 */",
            f"/* Num SGPR   ={self.total_sgprs} */",
            "",
            "/******************************************/",
            banner,
            "/******************************************/",
            ".amdgpu_metadata",
            "---",
            "custom.config:",
            "  InternalSupportParams:",
            "    KernArgsVersion: 0",
            "amdhsa.version:",
            "  - 1",
            "  - 2",
            "amdhsa.kernels:",
            f"  - .name: {self.kernel_name}",
            f"    .symbol: '{self.kernel_name}.kd'",
            "    .language:                   OpenCL C",
            "    .language_version:",
            "      - 2",
            "      - 0",
            "    .args:",
        ]
        for item in self.abi.layout:
            arg = item.argument
            lines.extend(
                [
                    f"      - .name:            {arg.name}",
                    f"        .size:            {arg.size}",
                    f"        .offset:          {item.offset}",
                    f"        .value_kind:      {arg.kind.value}",
                    f"        .value_type:      {arg.value_type.value}",
                ]
            )
            if arg.kind is KernelArgumentKind.GlobalBuffer:
                lines.append("        .address_space:   generic")
        lines.extend(
            [
                f"    .group_segment_fixed_size:   {self.group_segment_size}",
                f"    .kernarg_segment_align:      {self.abi.segment_alignment}",
                f"    .kernarg_segment_size:       {self.abi.segment_size}",
                f"    .max_flat_workgroup_size:    {self.flat_workgroup_size}",
                "    .private_segment_fixed_size: 0",
                f"    .sgpr_count:                 {self.total_sgprs}",
                "    .sgpr_spill_count:           0",
                f"    .vgpr_count:                 {self.total_vgprs}",
                "    .vgpr_spill_count:           0",
                f"    .wavefront_size:             {self.wavefront_size}",
                "...",
                ".end_amdgpu_metadata",
                f"{self.kernel_name}:",
            ]
        )
        source = "\n".join(lines) + "\n" + self.lowering.body
        for section in self.lowering.trailing_sections:
            source += "\n" + section
        return source

    def write(self, output: Path) -> str:
        return write_assembly_source(output, self.render())


def write_assembly_source(output: Path, source: str) -> str:
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_suffix(output.suffix + ".tmp")
    temporary.write_text(source, encoding="utf-8")
    temporary.replace(output)
    return hashlib.sha256(source.encode("utf-8")).hexdigest()


SRD_UPPER_VALUE_GFX11 = (0x16 << 12) | (1 << 24) | (3 << 28)  # 0x31016000


def emit_flatten_workitem_xy(
    assembly: Assembly,
    serial: int,
    temporary: int,
    *,
    comment: str = "Flatten gfx11 packed workitem X/Y before v0 becomes C storage.",
) -> None:
    """Flatten gfx11 packed workitem X/Y into a linear wave32 serial ID."""
    assembly.comment(comment)
    assembly.inst(f"v_bfe_u32 v{serial}, v0, 10, 10")
    assembly.inst(f"v_lshlrev_b32 v{serial}, 5, v{serial}")
    assembly.inst(f"v_and_b32 v{temporary}, 0x3ff, v0")
    assembly.inst(f"v_add_nc_u32 v{serial}, v{serial}, v{temporary}")


def emit_pointer_kernarg_loads(
    assembly: Assembly,
    kernarg: int,
    abi: KernelAbi,
    *,
    wait: bool = True,
) -> None:
    pointers = tuple(
        item
        for item in abi.layout
        if item.argument.kind is KernelArgumentKind.GlobalBuffer
    )
    require(len(pointers) >= 3, "failed requirement: len(pointers) >= 3")
    for index, pointer in enumerate(pointers[:3]):
        first = kernarg + 2 * index
        assembly.inst(
            f"s_load_dwordx2 s[{first}:{first + 1}], s[0:1], 0x{pointer.offset:x}"
        )
    if wait:
        assembly.inst("s_waitcnt lgkmcnt(0)")


def emit_srd_setup(
    assembly: Assembly,
    srd_sgpr: int,
    pointer_sgpr: int,
    byte_size: int | str,
    *,
    upper_value: int = SRD_UPPER_VALUE_GFX11,
) -> None:
    """Populate a 4-SGPR gfx11 MUBUF buffer resource descriptor (SRD)."""
    require(srd_sgpr % 4 == 0, "failed requirement: srd_sgpr % 4 == 0")
    require(pointer_sgpr % 2 == 0, "failed requirement: pointer_sgpr % 2 == 0")
    if srd_sgpr != pointer_sgpr:
        assembly.inst(
            f"s_mov_b64 s[{srd_sgpr}:{srd_sgpr + 1}], "
            f"s[{pointer_sgpr}:{pointer_sgpr + 1}]"
        )
    if str(byte_size) != f"s{srd_sgpr + 2}":
        assembly.inst(f"s_mov_b32 s{srd_sgpr + 2}, {byte_size}")
    assembly.inst(f"s_mov_b32 s{srd_sgpr + 3}, 0x{upper_value:08x}")


def _buffer_modifiers(*, offen: bool, offset: int) -> str:
    require(0 <= offset < 4096, "failed requirement: 0 <= offset < 4096")
    parts: list[str] = []
    if offen:
        parts.append("offen")
    if offset:
        parts.append(f"offset:{offset}")
    return (" " + " ".join(parts)) if parts else ""


def emit_buffer_load(
    assembly: Assembly,
    opcode: str,
    vdst: str,
    voffset: int | str,
    srd_sgpr: int,
    soffset: int | str = 0,
    *,
    offset: int = 0,
    offen: bool = True,
) -> None:
    """Emit one gfx11 MUBUF buffer_load_* instruction."""
    require(srd_sgpr % 4 == 0, "failed requirement: srd_sgpr % 4 == 0")
    voff = f"v{voffset}" if isinstance(voffset, int) else voffset
    soff = str(soffset)
    mods = _buffer_modifiers(offen=offen, offset=offset)
    assembly.inst(
        f"{opcode} {vdst}, {voff}, s[{srd_sgpr}:{srd_sgpr + 3}], {soff}{mods}"
    )


def emit_buffer_store(
    assembly: Assembly,
    opcode: str,
    vsrc: str,
    voffset: int | str,
    srd_sgpr: int,
    soffset: int | str = 0,
    *,
    offset: int = 0,
    offen: bool = True,
) -> None:
    """Emit one gfx11 MUBUF buffer_store_* instruction."""
    require(srd_sgpr % 4 == 0, "failed requirement: srd_sgpr % 4 == 0")
    voff = f"v{voffset}" if isinstance(voffset, int) else voffset
    soff = str(soffset)
    mods = _buffer_modifiers(offen=offen, offset=offset)
    assembly.inst(
        f"{opcode} {vsrc}, {voff}, s[{srd_sgpr}:{srd_sgpr + 3}], {soff}{mods}"
    )


def emit_zero_vgpr_pairs(assembly: Assembly, first_register: int, count: int) -> None:
    """Zero an even range of consecutive VGPRs using VOPD dual moves."""
    require(
        count >= 0 and count % 2 == 0, "failed requirement: even non-negative count"
    )
    for offset in range(0, count, 2):
        assembly.inst(
            f"v_dual_mov_b32 v{first_register + offset}, 0 :: "
            f"v_dual_mov_b32 v{first_register + offset + 1}, 0"
        )


def emit_kernel_trailer(assembly: Assembly, kernel_name: str) -> None:
    assembly.inst("s_endpgm")
    assembly.lines.append(f".L{kernel_name}_end:")
    assembly.lines.append(f".size {kernel_name}, .L{kernel_name}_end - {kernel_name}")


def emit_bf16_rne(
    assembly: Assembly,
    value_register: int,
    temporary_register: int,
    *,
    round_const: str = "0x7fff",
) -> None:
    assembly.inst(f"v_bfe_u32 v{temporary_register}, v{value_register}, 16, 1")
    assembly.inst(
        f"v_add3_u32 v{value_register}, v{temporary_register}, "
        f"v{value_register}, {round_const}"
    )


def emit_bf16_rne_batch(
    assembly: Assembly,
    values: tuple[int, ...],
    temporaries: tuple[int, ...],
    *,
    round_const: str = "0x7fff",
) -> None:
    """Batch f32->bf16 RNE across multiple values to hide v_bfe->v_add3 RAW latency."""
    require(bool(values) and bool(temporaries), "failed requirement: non-empty batch")
    width = len(temporaries)
    for start in range(0, len(values), width):
        chunk = values[start : start + width]
        temps = temporaries[: len(chunk)]
        for value, temp in zip(chunk, temps, strict=True):
            assembly.inst(f"v_bfe_u32 v{temp}, v{value}, 16, 1")
        for value, temp in zip(chunk, temps, strict=True):
            assembly.inst(f"v_add3_u32 v{value}, v{temp}, v{value}, {round_const}")


def pick_bank_safe_vgpr(avoid_register: int, candidates: tuple[int, ...]) -> int:
    """Select the first candidate VGPR whose mod-4 bank differs from avoid_register."""
    for candidate in candidates:
        if candidate % 4 != avoid_register % 4:
            return candidate
    raise ValueError(
        f"no candidate in {candidates} avoids VGPR bank {avoid_register % 4}"
    )


def emit_u64_stride_pointer_rebase(
    assembly: Assembly,
    *,
    index_sgpr: int,
    stride_sgpr: int,
    temporary_lo: int,
    temporary_hi: int,
    pointers: tuple[int, ...],
    stride_hi_is_zero: bool = False,
    scratch_sgpr: int | None = None,
) -> None:
    """Add full 64-bit `index * stride` byte offset to one or more 64-bit SGPR pointers."""
    if stride_hi_is_zero:
        assembly.inst(f"s_mul_i32 s{temporary_lo}, s{index_sgpr}, s{stride_sgpr}")
        assembly.inst(f"s_mul_hi_u32 s{temporary_hi}, s{index_sgpr}, s{stride_sgpr}")
    else:
        require(
            scratch_sgpr is not None,
            "failed requirement: scratch_sgpr is not None when stride_hi is non-zero",
        )
        assembly.inst(f"s_mul_i32 s{scratch_sgpr}, s{index_sgpr}, s{stride_sgpr + 1}")
        assembly.inst(f"s_mul_hi_u32 s{temporary_hi}, s{index_sgpr}, s{stride_sgpr}")
        assembly.inst(f"s_add_u32 s{temporary_hi}, s{temporary_hi}, s{scratch_sgpr}")
        assembly.inst(f"s_mul_i32 s{temporary_lo}, s{index_sgpr}, s{stride_sgpr}")
    for pointer in pointers:
        assembly.inst(f"s_add_u32 s{pointer}, s{pointer}, s{temporary_lo}")
        assembly.inst(f"s_addc_u32 s{pointer + 1}, s{pointer + 1}, s{temporary_hi}")


def emit_scale_u32(
    assembly: Assembly,
    destination: int,
    scale: int,
    source: int,
) -> None:
    if scale > 0 and scale & (scale - 1) == 0:
        shift = scale.bit_length() - 1
        assembly.inst(f"v_lshlrev_b32 v{destination}, {shift}, v{source}")
    else:
        assembly.inst(f"v_mul_lo_u32 v{destination}, {scale}, v{source}")


def emit_scale_sgpr_u32(
    assembly: Assembly,
    destination: int,
    scale: int,
    source: int,
) -> None:
    if scale > 0 and scale & (scale - 1) == 0:
        shift = scale.bit_length() - 1
        assembly.inst(f"s_lshl_b32 s{destination}, s{source}, {shift}")
    else:
        assembly.inst(f"s_mul_i32 s{destination}, s{source}, {scale}")


def emit_scale_sgpr_to_vgpr_u32(
    assembly: Assembly,
    destination: int,
    scale: int,
    source: int,
) -> None:
    if scale > 0 and scale & (scale - 1) == 0:
        shift = scale.bit_length() - 1
        assembly.inst(f"v_lshlrev_b32 v{destination}, {shift}, s{source}")
    else:
        assembly.inst(f"v_mul_lo_u32 v{destination}, {scale}, s{source}")


def emit_add_pointer(
    assembly: Assembly,
    destination: int,
    scalar_pointer: int,
    offset: int,
) -> None:
    assembly.inst(f"v_add_co_u32 v{destination}, vcc_lo, s{scalar_pointer}, v{offset}")
    assembly.inst(
        f"v_add_co_ci_u32_e64 v{destination + 1}, null, "
        f"s{scalar_pointer + 1}, 0, vcc_lo"
    )
