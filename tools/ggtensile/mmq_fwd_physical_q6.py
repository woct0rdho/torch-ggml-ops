"""Pure physical planning for structured Q6_K forward lowering."""

from dataclasses import dataclass
from typing import Literal

from tools.quant_formats import Q8_1_F32_D4_BLOCK_BYTES

from .kernel_writer_assembly import (
    DeterministicRegisterPool,
    RegisterAssignment,
    RegisterLifetime,
    RegisterRole,
)
from .mmq_fwd_lds import Q6LdsLayout
from .physical_resources import PhysicalResourceUsage
from .quant_semantics import QuantForwardSemantics
from .schema import require

_Q6_PHYSICAL_SEMANTICS = QuantForwardSemantics.for_quant_type("Q6_K")


@dataclass(frozen=True)
class Q6Vgpr:
    """One typed physical VGPR operand at the final Q6 emission boundary."""

    register: int

    def __post_init__(self) -> None:
        require(self.register >= 0, "failed requirement: self.register >= 0")

    def __str__(self) -> str:
        return f"v{self.register}"


@dataclass(frozen=True)
class Q6Sgpr:
    """One typed physical SGPR operand at the final Q6 emission boundary."""

    register: int

    def __post_init__(self) -> None:
        require(self.register >= 0, "failed requirement: self.register >= 0")

    def __str__(self) -> str:
        return f"s{self.register}"


@dataclass(frozen=True)
class Q6Immediate:
    """One integer address operand with explicit decimal or hexadecimal spelling."""

    value: int
    hexadecimal: bool = False

    def __str__(self) -> str:
        return hex(self.value) if self.hexadecimal else str(self.value)


Q6AddressOperand = Q6Vgpr | Q6Sgpr | Q6Immediate
Q6DelayKind = Literal["VALU_DEP", "SALU_CYCLE"]
Q6DelaySkip = Literal["NEXT", "SKIP_1", "SKIP_2", "SKIP_3"]


@dataclass(frozen=True)
class Q6DependencyDelay:
    """One typed single- or dual-dependency s_delay_alu expression."""

    kind: Q6DelayKind
    first_distance: int
    skip: Q6DelaySkip | None = None
    second_distance: int | None = None

    def __post_init__(self) -> None:
        require(
            self.kind in ("VALU_DEP", "SALU_CYCLE"),
            'failed requirement: self.kind in ("VALU_DEP", "SALU_CYCLE")',
        )
        require(self.first_distance > 0, "failed requirement: self.first_distance > 0")
        require(
            not (
                self.skip is not None
                and self.skip not in ("NEXT", "SKIP_1", "SKIP_2", "SKIP_3")
            ),
            'failed requirement: not ( self.skip is not None and self.skip not in ("NEXT", "SKIP_1", "SKIP_2", "SKIP_3") )',
        )
        require(
            (self.skip is None) == (self.second_distance is None),
            "failed requirement: (self.skip is None) == (self.second_distance is None)",
        )
        require(
            not (self.second_distance is not None and self.second_distance <= 0),
            "failed requirement: not (self.second_distance is not None and self.second_distance <= 0)",
        )

    def __str__(self) -> str:
        expression = f"instid0({self.kind}_{self.first_distance})"
        if self.skip is not None and self.second_distance is not None:
            expression += (
                f" | instskip({self.skip}) | "
                f"instid1({self.kind}_{self.second_distance})"
            )
        return expression


@dataclass(frozen=True)
class Q6OffsetAddress:
    """One derived byte-offset address based on a physical VGPR pair."""

    destination: int
    byte_offset: int
    base_register: int
    delay_after_low: bool


Q6AddressBatch = tuple[Q6OffsetAddress, ...]


Q6HalfName = Literal["l", "h"]
Q6PackedPayloadPlane = Literal["ql", "qh"]


@dataclass(frozen=True)
class Q6HalfRegister:
    """One typed 16-bit half of a physical Q6 VGPR."""

    register: int
    half: Q6HalfName

    def __post_init__(self) -> None:
        require(self.register >= 0, "failed requirement: self.register >= 0")
        require(self.half in ("l", "h"), 'failed requirement: self.half in ("l", "h")')

    def __str__(self) -> str:
        return f"v{self.register}.{self.half}"


@dataclass(frozen=True)
class Q6OwnershipRegisterPlan:
    """Typed payload ownership shared by setup, decode, LDS, and refill."""

    output_tile_rows: int
    packed_payloads: tuple[RegisterAssignment, ...]
    activation_payloads: tuple[RegisterAssignment, ...]
    refill_payloads: tuple[RegisterAssignment, ...]

    @classmethod
    def for_output_tile_rows(cls, output_tile_rows: int):
        source_pairs = {
            1: (
                (10, 122),
                (8, 79),
                (7, 9),
                (6, 80),
                (84, 88),
                (83, 86),
                (82, 85),
                (81, 87),
                (109, 113),
                (108, 111),
                (107, 110),
                (106, 112),
                (121, 120),
                (116, 119),
                (118, 117),
                (114, 115),
            ),
            2: (
                (112, 172),
                (9, 10),
                (7, 8),
                (6, 111),
                (119, 120),
                (116, 117),
                (114, 115),
                (113, 118),
                (162, 163),
                (159, 160),
                (157, 158),
                (156, 161),
                (170, 171),
                (168, 169),
                (166, 167),
                (164, 165),
            ),
        }.get(output_tile_rows)
        if source_pairs is None:
            raise ValueError("failed requirement: source_pairs is not None")

        packed_payloads = tuple(
            RegisterAssignment(
                RegisterRole(
                    f"packed_payload.{atom}.{plane}",
                    1,
                    RegisterLifetime(0, 2 * atom + (plane == "qh")),
                    minimum_register=register,
                ),
                register,
            )
            for atom, (low, high) in enumerate(source_pairs)
            for plane, register in (("ql", low), ("qh", high))
        )
        activation_registers = (
            (5, 89, *range(90, 96), *range(97, 105))
            if output_tile_rows == 1
            else (
                5,
                *range(121, 128),
                153,
                *range(128, 135),
                146,
                *range(135, 142),
                145,
                142,
                143,
                147,
                *range(148, 152),
                144,
                152,
            )
        )
        refill_registers = (
            (8, 9, 10, 79, 80, 81, 82, 83, 84, 7, 85, 86, 87, 88, 89, 4, 6, 2)
            if output_tile_rows == 1
            else (
                10,
                113,
                114,
                115,
                116,
                117,
                118,
                119,
                134,
                120,
                121,
                122,
                123,
                124,
                125,
                126,
                6,
                127,
                128,
                129,
                130,
                131,
                132,
                8,
                7,
                9,
                133,
                112,
                135,
                136,
                137,
                4,
                111,
                5,
                138,
                2,
            )
        )
        activation_payloads = tuple(
            RegisterAssignment(
                RegisterRole(
                    f"activation_payload.{slot}",
                    1,
                    RegisterLifetime(1, 3),
                    minimum_register=register,
                ),
                register,
            )
            for slot, register in enumerate(activation_registers)
        )
        refill_payloads = tuple(
            RegisterAssignment(
                RegisterRole(
                    f"refill_payload.{slot}",
                    1,
                    RegisterLifetime(6, 7),
                    minimum_register=register,
                ),
                register,
            )
            for slot, register in enumerate(refill_registers)
        )
        return cls(
            output_tile_rows,
            packed_payloads,
            activation_payloads,
            refill_payloads,
        )

    def packed_payload(
        self, atom: int, plane: Q6PackedPayloadPlane
    ) -> RegisterAssignment:
        require(atom in range(16), "failed requirement: atom in range(16)")
        plane_index = 0 if plane == "ql" else 1
        return self.packed_payloads[2 * atom + plane_index]


@dataclass(frozen=True)
class Q6PackedDecodeSourceRole:
    """One logical QL/QH source pair consumed by a Q6 decode atom."""

    atom: int
    low_payload: RegisterAssignment
    high_payload: RegisterAssignment


@dataclass(frozen=True)
class Q6DecodedInt8PairRole:
    """The low/high signed int8 dwords produced by one Q6 decode atom."""

    atom: int
    low: RegisterAssignment
    high: RegisterAssignment


@dataclass(frozen=True)
class Q6DecodeRegisterPlan:
    """Typed Q6 decode operands and deterministic source-to-output reuse."""

    output_tile_rows: int
    sources: tuple[Q6PackedDecodeSourceRole, ...]
    outputs: tuple[Q6DecodedInt8PairRole, ...]
    lane_shift_register: int
    factor_source_register: int
    factor_register: int
    initial_scratch_register: int
    activation_payload_registers: tuple[int, ...]

    @classmethod
    def for_output_tile_rows(cls, output_tile_rows: int):
        ownership = Q6OwnershipRegisterPlan.for_output_tile_rows(output_tile_rows)
        source_assignments = tuple(
            (
                ownership.packed_payload(atom, "ql"),
                ownership.packed_payload(atom, "qh"),
            )
            for atom in range(16)
        )
        if output_tile_rows == 1:
            lane_shift_register = 42
            factor_source_register = 124
            factor_register = 142
            initial_scratch_register = 123
        else:
            lane_shift_register = 69
            factor_source_register = 174
            factor_register = 205
            initial_scratch_register = 173

        atom_count = len(source_assignments)
        output_last_stage = 2 * atom_count + 1
        pool = DeterministicRegisterPool(
            tuple(
                sorted(
                    {
                        initial_scratch_register,
                        *(
                            assignment.first_register
                            for pair in source_assignments
                            for assignment in pair
                        ),
                    }
                )
            )
        )
        sources = []
        for atom, (low_assignment, high_assignment) in enumerate(source_assignments):
            sources.append(
                Q6PackedDecodeSourceRole(
                    atom,
                    pool.checkout(
                        low_assignment.role,
                        preferred_register=low_assignment.first_register,
                    ),
                    pool.checkout(
                        high_assignment.role,
                        preferred_register=high_assignment.first_register,
                    ),
                )
            )

        outputs = []
        for source in sources:
            atom = source.atom
            pool.checkin(source.low_payload.role.name)
            low_role = RegisterRole(
                f"decoded_int8.{atom}.low",
                1,
                RegisterLifetime(2 * atom + 1, output_last_stage),
            )
            high_role = RegisterRole(
                f"decoded_int8.{atom}.high",
                1,
                RegisterLifetime(2 * atom + 1, output_last_stage),
            )
            low = pool.checkout(
                low_role,
                preferred_register=source.low_payload.first_register,
            )
            high = pool.checkout(high_role)
            pool.checkin(source.high_payload.role.name)
            outputs.append(Q6DecodedInt8PairRole(atom, low, high))

        return cls(
            output_tile_rows=output_tile_rows,
            sources=tuple(sources),
            outputs=tuple(outputs),
            lane_shift_register=lane_shift_register,
            factor_source_register=factor_source_register,
            factor_register=factor_register,
            initial_scratch_register=initial_scratch_register,
            activation_payload_registers=tuple(
                assignment.first_register
                for assignment in ownership.activation_payloads
            ),
        )

    @property
    def factor_write_address(self) -> int:
        return 28 + 27 * self.output_tile_rows

    @property
    def scale_write_address_base(self) -> int:
        return 29 + 28 * self.output_tile_rows

    @property
    def cooperative_write_address(self) -> int:
        return 25 + 27 * self.output_tile_rows


@dataclass(frozen=True)
class Q6AddressAdd:
    destination: int
    left: Q6AddressOperand
    right: Q6AddressOperand
    high: Q6AddressOperand
    high_left: Q6AddressOperand = Q6Immediate(0)
    delay_after_low: Q6DependencyDelay | None = None
    delay_after_high: Q6DependencyDelay | None = None


@dataclass(frozen=True)
class Q6GlobalRead:
    destination_register: int
    address_register: int
    offset: int = 0
    width_bits: int = 32
    local_write_slot: int | None = None

    def __post_init__(self) -> None:
        require(
            not (
                not isinstance(self.destination_register, int)
                or self.destination_register < 0
            ),
            "failed requirement: not ( not isinstance(self.destination_register, int) or self.destination_register < 0 )",
        )
        require(
            not (
                not isinstance(self.address_register, int) or self.address_register < 0
            ),
            "failed requirement: not ( not isinstance(self.address_register, int) or self.address_register < 0 )",
        )
        require(
            self.width_bits in (16, 32),
            "failed requirement: self.width_bits in (16, 32)",
        )
        require(
            not (self.local_write_slot is not None and self.local_write_slot < 0),
            "failed requirement: not (self.local_write_slot is not None and self.local_write_slot < 0)",
        )


@dataclass(frozen=True)
class Q6AccumulatorOutputRole:
    """One semantic output pair carried through the Q6 dot epilogue."""

    group: int
    element: int
    left_register: int
    right_register: int
    left_product_index: int
    right_product_index: int
    lifetime: RegisterLifetime


@dataclass(frozen=True)
class Q6PhysicalRegisterMap:
    """Typed physical roles for one wave's retained Q6 lowering."""

    assignments: tuple[RegisterAssignment, ...]
    output_roles: tuple[Q6AccumulatorOutputRole, ...]

    @classmethod
    def for_output_tile_rows(cls, output_tile_rows: int):
        if output_tile_rows == 1:
            accumulator_registers = (
                32,
                46,
                44,
                43,
                40,
                39,
                38,
                37,
                36,
                35,
                33,
                31,
                *range(30, 10, -1),
            )
            right_products = (9, 10, 11, 8, 13, 12, 15, 14)
        elif output_tile_rows == 2:
            accumulator_registers = (
                110,
                105,
                97,
                91,
                84,
                76,
                72,
                71,
                67,
                66,
                65,
                64,
                63,
                62,
                60,
                59,
                *range(58, 10, -1),
            )
            right_products = (10, 11, 9, 13, 15, 8, 12, 14)
        else:
            raise AssertionError
        assignments = [
            RegisterAssignment(
                RegisterRole(
                    f"accumulator.{index}",
                    1,
                    RegisterLifetime(5, 8),
                    minimum_register=register,
                ),
                register,
            )
            for index, register in enumerate(accumulator_registers)
        ]
        base = 48 + 32 * output_tile_rows
        roles = (
            ("row_pointer", base - 1, RegisterLifetime(0, 8)),
            ("weight_address", base, RegisterLifetime(0, 8)),
            ("activation_address", base + 1, RegisterLifetime(0, 8)),
            ("product", base + 2, RegisterLifetime(5, 7)),
            ("first_fragment", base + 18, RegisterLifetime(5, 7)),
            ("scale", base + 18 + 36 * output_tile_rows, RegisterLifetime(5, 7)),
            ("factor", base + 18 + 32 * output_tile_rows, RegisterLifetime(5, 7)),
            ("output_index", 7 + 27 * output_tile_rows, RegisterLifetime(0, 8)),
            (
                "first_stage_weight.0",
                38 + 58 * output_tile_rows,
                RegisterLifetime(1, 4),
            ),
            (
                "first_stage_weight.1",
                55 + 50 * output_tile_rows,
                RegisterLifetime(1, 4),
            ),
            (
                "first_stage_write_address",
                25 + 27 * output_tile_rows,
                RegisterLifetime(1, 4),
            ),
            (
                "first_stage_read_address",
                44 + 31 * output_tile_rows,
                RegisterLifetime(4, 5),
            ),
        )
        assignments.extend(
            RegisterAssignment(
                RegisterRole(name, 1, lifetime, minimum_register=register), register
            )
            for name, register, lifetime in roles
        )
        output_roles = []
        accumulator_lifetime = RegisterLifetime(5, 8)
        standard_right_products = (9, 8, 11, 10, 13, 12, 15, 14)
        for group in range(2 * output_tile_rows):
            group_right_products = (
                right_products if group == 0 else standard_right_products
            )
            group_base = 16 * group
            output_roles.extend(
                Q6AccumulatorOutputRole(
                    group=group,
                    element=element,
                    left_register=accumulator_registers[group_base + element],
                    right_register=accumulator_registers[
                        group_base + group_right_products[element]
                    ],
                    left_product_index=group_base + element,
                    right_product_index=group_base + group_right_products[element],
                    lifetime=accumulator_lifetime,
                )
                for element in range(8)
            )
        return cls(tuple(assignments), tuple(output_roles))

    def assignment(self, role: str) -> RegisterAssignment:
        for assignment in self.assignments:
            if assignment.role.name == role:
                return assignment
        raise KeyError(role)

    def register(self, role: str) -> int:
        return self.assignment(role).first_register

    @property
    def accumulator_registers(self) -> tuple[int, ...]:
        return tuple(
            assignment.first_register
            for assignment in self.assignments
            if assignment.role.name.startswith("accumulator.")
        )

    def group_output_roles(self, group: int) -> tuple[Q6AccumulatorOutputRole, ...]:
        roles = tuple(role for role in self.output_roles if role.group == group)
        require(len(roles) == 8, "failed requirement: len(roles) == 8")
        return roles


@dataclass(frozen=True)
class Q6PhysicalLayout:
    """Selected physical role layout derived from per-wave output ownership."""

    output_tile_rows: int

    @classmethod
    def from_wave_group_m(
        cls, output_tile_rows: int, wave_group_m: int
    ) -> "Q6PhysicalLayout":
        require(wave_group_m == 4, "failed requirement: wave_group_m == 4")
        return cls(output_tile_rows)

    def __post_init__(self) -> None:
        require(
            self.output_tile_rows in (1, 2),
            "failed requirement: self.output_tile_rows in (1, 2)",
        )

    @property
    def registers(self) -> Q6PhysicalRegisterMap:
        return Q6PhysicalRegisterMap.for_output_tile_rows(self.output_tile_rows)

    @property
    def tile_count(self) -> int:
        return 4 * self.output_tile_rows

    @property
    def lds(self) -> Q6LdsLayout:
        return Q6LdsLayout(self.output_tile_rows)

    @property
    def macro_tile0(self) -> int:
        return 64 * self.output_tile_rows

    @property
    def macro_rows_per_wave_group(self) -> int:
        return 64 * self.output_tile_rows

    @property
    def activation_row_dwords(self) -> int:
        return Q8_1_F32_D4_BLOCK_BYTES // 4

    @property
    def ownership(self) -> Q6OwnershipRegisterPlan:
        return Q6OwnershipRegisterPlan.for_output_tile_rows(self.output_tile_rows)

    @property
    def decode(self) -> Q6DecodeRegisterPlan:
        return Q6DecodeRegisterPlan.for_output_tile_rows(self.output_tile_rows)

    def packed_read(
        self,
        atom: int,
        plane: Q6PackedPayloadPlane,
        address: int,
    ) -> Q6GlobalRead:
        return Q6GlobalRead(
            self.ownership.packed_payload(atom, plane).first_register,
            address,
            _Q6_PHYSICAL_SEMANTICS.q6_packed_payload_offset(atom, plane),
        )

    def refill_read(
        self,
        slot: int,
        address: int,
        offset: int = 0,
    ) -> Q6GlobalRead:
        require(
            slot in range(len(self.ownership.refill_payloads)),
            "failed requirement: slot in range(len(self.ownership.refill_payloads))",
        )
        destination = self.ownership.refill_payloads[slot].first_register
        return Q6GlobalRead(
            destination,
            address,
            offset,
            local_write_slot=slot,
        )

    def decoded_write_address(self, atom: int) -> int:
        require(atom in range(16), "failed requirement: atom in range(16)")
        base = 31 + 28 * self.output_tile_rows
        if self.output_tile_rows == 1:
            return base + atom
        return base + atom + int(atom >= 4) + int(atom >= 9)

    def decoded_write_offsets(self, atom: int) -> tuple[int, int]:
        require(atom in range(16), "failed requirement: atom in range(16)")
        canonical_atom = atom if self.output_tile_rows == 1 else (atom + 12) % 16
        if canonical_atom < 9:
            offset0 = (64 + 48 * canonical_atom) % 256
        elif canonical_atom == 9:
            offset0 = 112
        else:
            offset0 = (32 + 48 * (canonical_atom - 10)) % 256
        return offset0, offset0 + 16

    @property
    def weight_address_base(self) -> int:
        return self.registers.register("weight_address")

    @property
    def activation_address_base(self) -> int:
        return self.registers.register("activation_address")

    @property
    def row_pointer_base(self) -> int:
        return self.registers.register("row_pointer")

    @property
    def product_base(self) -> int:
        return self.registers.register("product")

    @property
    def scale_base(self) -> int:
        return self.registers.register("scale")

    @property
    def factor_base(self) -> int:
        return self.registers.register("factor")

    @property
    def first_fragment_base(self) -> int:
        return self.registers.register("first_fragment")

    @property
    def accumulator_registers(self) -> tuple[int, ...]:
        return self.registers.accumulator_registers

    @property
    def output_index_register(self) -> int:
        return self.registers.register("output_index")

    @property
    def scratch_base(self) -> int:
        return max((*self.accumulator_registers, self.output_index_register)) + 1

    @property
    def declared_vgprs(self) -> int:
        return 106 + 52 * self.output_tile_rows

    @property
    def declared_sgprs(self) -> int:
        return 27

    @property
    def first_stage_weight_values(self) -> tuple[int, int]:
        return (
            self.registers.register("first_stage_weight.0"),
            self.registers.register("first_stage_weight.1"),
        )

    @property
    def first_stage_vmem_wait(self) -> int | None:
        return 0 if self.output_tile_rows == 1 else None

    @property
    def loop_exit_annotation(self) -> str:
        macro_tile_m = self.macro_tile0
        exit_index = 68 + 88 * self.output_tile_rows
        return (
            "; %bb.5:                                ; "
            f"%_ZL18mmq_vec_dot_targetIL9ggml_type14ELi{macro_tile_m}"
            f"ELb1ELb0EEvPKiS2_Pfi.exit{exit_index}.i"
        )

    @property
    def first_stage_write_address(self) -> int:
        return self.registers.register("first_stage_write_address")

    @property
    def first_stage_read_address_base(self) -> int:
        return self.registers.register("first_stage_read_address")

    @property
    def stage_pointer_sources(self) -> tuple[int, int, int]:
        return (
            self.first_stage_write_address - 1,
            self.first_stage_write_address - self.output_tile_rows - 2,
            self.first_stage_write_address - 2,
        )

    def stage_reads(
        self, destination_base: int
    ) -> tuple[tuple[tuple[int, int], int, int, int], ...]:
        return tuple(
            (
                (
                    destination_base + 2 * role.pair,
                    destination_base + 2 * role.pair + 1,
                ),
                self.first_stage_read_address_base + role.pair,
                role.offset0,
                role.offset1,
            )
            for role in self.lds.stage_read_roles
        )


@dataclass(frozen=True)
class Q6StructuredPhysicalPlan:
    layout: Q6PhysicalLayout
    resources: PhysicalResourceUsage


def q6_structured_physical_plan(
    output_tile_rows: int,
    wave_group_m: int = 4,
) -> Q6StructuredPhysicalPlan:
    layout = Q6PhysicalLayout.from_wave_group_m(output_tile_rows, wave_group_m)
    return Q6StructuredPhysicalPlan(
        layout=layout,
        resources=PhysicalResourceUsage(
            vgprs=layout.declared_vgprs,
            sgprs=layout.declared_sgprs,
            lds_bytes=layout.lds.total_bytes,
        ),
    )
