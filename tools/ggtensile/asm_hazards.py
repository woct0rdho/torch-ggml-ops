"""Static AMDGPU control-flow hazard linter for GGTensile assembly.

The linter is layered like a conventional linter, so every check stays small and
independent:
- the frontend (`Assembly`, `Instruction`, `Label`) parses a kernel body into an
  instruction list with a label table and answers control-flow questions.
- the predicate domain (`Predicates`) records the scalar comparisons a path has
  already resolved, so only feasible edges are explored and the "inactive wave"
  guards of the grouped kernels do not turn into phantom reports.
- the rules (`DuplicateLabelRule`, `ClauseRule`, `DivergentBarrierRule`,
  `LdsRaceRule`, `WaitCounterRule`) are independent checks that return
  `Finding`s and never mutate the IR. `WaitCounterRule` models the hardware
  counters themselves: completion order (in-order for VMEM, per-operation for
  the LGKM domain), saturation at the counter depth, and waits that retire more
  than the following code consumes (a backward liveness pass proves a value
  dead).
- the engine (`forward_flow`, `lint_assembly`) runs a rule set over one body.
- the drivers (`lint_instance`, `lint_catalog`, `main`) wire the rules to the
  checked-in catalogs and to the command line.
"""

import argparse
import re
from collections import Counter, deque
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, replace
from functools import cache
from pathlib import Path
from typing import Any, Protocol, Self, TypeVar

from .campaign import DEFAULT_CATALOG_DIR, catalog_instances
from .family_registry import (
    emission_plan_for_instance,
    instance_name,
    mapping_for_instance,
)
from .model import KernelInstance

_LABEL_RE = re.compile(r"^([.A-Za-z_][A-Za-z0-9_$.]*):\s*$")
_BRANCH_RE = re.compile(r"^(s_branch|s_cbranch_\w+)\s+([.A-Za-z_][A-Za-z0-9_$.]*)$")
_COMPARE_RE = re.compile(r"^(s_cmp_\w+)\s+s(\d+),\s*(.+)$")
_READFIRSTLANE_RE = re.compile(r"^v_readfirstlane_b32\s+s(\d+),\s*v(\d+)$")
_OFFSET_RE = re.compile(r"\boffset:(\d+)\b")
_VMCNT_RE = re.compile(r"vmcnt\((\d+)\)")
_LGKMCNT_RE = re.compile(r"lgkmcnt\((\d+)\)")
_CODEBOOK_LDS_BASE_RE = re.compile(r"v_add_nc_u32\s+v\d+,\s*(\d+),")

_CODEBOOK_STAGE_MARKER = "codebook once in disjoint LDS"
_DOUBLE_BUFFERED_MARKER = "DecodedBPipelineLoop"


def is_lds_write(op: str) -> bool:
    return op.startswith(("ds_write", "ds_store"))


def is_lds_read(op: str) -> bool:
    return op.startswith(("ds_read", "ds_load"))


def is_scalar_load(op: str) -> bool:
    return op.startswith("s_load_")


def is_vmem_load(op: str) -> bool:
    return op.startswith(("global_load_", "buffer_load_"))


def clause_class(op: str) -> str | None:
    """Memory class an `s_clause` run may cover, or `None` for a non-memory op."""
    if is_vmem_load(op):
        return "vmem_load"
    if op.startswith(("global_store_", "buffer_store_")):
        return "vmem_store"
    if is_scalar_load(op):
        return "smem"
    if is_lds_read(op) or is_lds_write(op):
        return "lds"
    return None


@dataclass(frozen=True)
class Instruction:
    """One assembly instruction with its 1-based source line."""

    line_no: int
    raw: str
    op: str
    args: str


@dataclass(frozen=True)
class Label:
    """A local label: the instruction index it names and its source line."""

    pc: int
    line_no: int


@dataclass(frozen=True)
class Assembly:
    """Parsed kernel body plus the control-flow queries the rules need."""

    instructions: tuple[Instruction, ...]
    labels: Mapping[str, Label]
    duplicates: tuple[tuple[str, int, int], ...] = ()

    @classmethod
    def parse(cls, body_text: str) -> Self:
        instructions: list[Instruction] = []
        labels: dict[str, Label] = {}
        duplicates: list[tuple[str, int, int]] = []
        for line_no, raw_line in enumerate(body_text.splitlines(), start=1):
            line = _strip_comment(raw_line)
            if not line or line.startswith(("/*", "*")):
                continue
            match = _LABEL_RE.match(line)
            if match is not None:
                name = match.group(1)
                if name in labels:
                    duplicates.append((name, line_no, labels[name].line_no))
                    continue
                labels[name] = Label(len(instructions), line_no)
                continue
            if line.startswith("."):
                continue
            fields = line.split(None, 1)
            instructions.append(
                Instruction(
                    line_no,
                    line,
                    fields[0],
                    fields[1] if len(fields) > 1 else "",
                )
            )
        return cls(tuple(instructions), labels, tuple(duplicates))

    def __len__(self) -> int:
        return len(self.instructions)

    def at(self, pc: int) -> Instruction:
        return self.instructions[pc]

    def pc_of(self, label: str) -> int | None:
        entry = self.labels.get(label)
        return None if entry is None else entry.pc

    def label_pcs(self, token: str) -> tuple[int, ...]:
        """Instruction indices of every label whose name contains `token`."""
        return tuple(entry.pc for name, entry in self.labels.items() if token in name)

    def fallthrough(self, pc: int) -> int | None:
        return pc + 1 if pc + 1 < len(self.instructions) else None

    def cfg_successors(self, pc: int) -> tuple[int, ...]:
        """Statically reachable successor PCs, ignoring scalar predicates."""
        instruction = self.instructions[pc]
        if instruction.op == "s_endpgm":
            return ()
        branch = _branch_of(instruction)
        if branch is None:
            return self._only(self.fallthrough(pc))
        op, target = branch
        jump = self.pc_of(target)
        if op == "s_branch":
            return self._only(jump)
        fallthrough = self._only(self.fallthrough(pc))
        return fallthrough if jump is None else (jump, *fallthrough)

    @staticmethod
    def _only(pc: int | None) -> tuple[int, ...]:
        return () if pc is None else (pc,)


def _strip_comment(raw_line: str) -> str:
    return raw_line.split("//", 1)[0].split(";", 1)[0].strip()


def _branch_of(instruction: Instruction) -> tuple[str, str] | None:
    match = _BRANCH_RE.match(instruction.raw)
    if match is None:
        return None
    return match.group(1), match.group(2)


Registers = tuple[str, int]

_EMPTY_REGISTERS: frozenset[Registers] = frozenset()
_OPERANDLESS_OPS = (
    "s_waitcnt",
    "s_barrier",
    "s_clause",
    "s_setprio",
    "s_delay_alu",
    "s_endpgm",
)
_STORE_PREFIXES = ("ds_write", "ds_store", "global_store", "buffer_store")
_COMPARE_PREFIXES = ("s_cmp_", "s_bitcmp")
_ACCUMULATING_POINTER_OPS = (
    "v_add_co_u32",
    "v_sub_co_u32",
    "v_subrev_co_u32",
    "v_add_co_ci_u32_e64",
)


@cache
def def_use(
    instruction: Instruction,
) -> tuple[frozenset[Registers], frozenset[Registers]]:
    """Conservative definition and use sets for one GFX11 instruction.

    The result is shared across states and rules, so it is immutable. Decoding one
    instruction dominates the dataflow cost and every kernel reuses instruction
    shapes heavily.
    """
    if "::" in instruction.raw:
        return _dual_issue_def_use(instruction)
    return _single_def_use(instruction)


def _dual_issue_def_use(
    instruction: Instruction,
) -> tuple[frozenset[Registers], frozenset[Registers]]:
    defs: frozenset[Registers] = frozenset()
    uses: frozenset[Registers] = frozenset()
    for part in instruction.raw.split("::"):
        fields = part.strip().split(None, 1)
        if not fields:
            continue
        sub = Instruction(
            instruction.line_no,
            part.strip(),
            fields[0],
            fields[1] if len(fields) > 1 else "",
        )
        sub_defs, sub_uses = def_use(sub)
        defs |= sub_defs
        uses |= sub_uses
    return defs, uses


def _single_def_use(
    instruction: Instruction,
) -> tuple[frozenset[Registers], frozenset[Registers]]:
    op = instruction.op
    args = instruction.args
    if not args:
        return _EMPTY_REGISTERS, _EMPTY_REGISTERS
    operands = [operand.strip() for operand in args.split(",")]
    if op.startswith(_STORE_PREFIXES) or op.startswith(_COMPARE_PREFIXES):
        return _EMPTY_REGISTERS, _registers_in(args)
    if op.startswith("v_cmp_"):
        return _vector_compare_def_use(op, operands)
    if op in _OPERANDLESS_OPS or op.startswith(("s_cbranch", "s_branch")):
        return _EMPTY_REGISTERS, _EMPTY_REGISTERS
    if op in _ACCUMULATING_POINTER_OPS:
        return (
            _registers_in(operands[0]) | _registers_in(operands[1]),
            _registers_in(",".join(operands[2:])),
        )
    defs = _registers_in(operands[0])
    uses = _registers_in(",".join(operands[1:]))
    if "fmac" in op or "mac" in op:
        uses |= defs
    return defs, uses


def _vector_compare_def_use(
    op: str, operands: Sequence[str]
) -> tuple[frozenset[Registers], frozenset[Registers]]:
    if "_e64" in op:
        return _registers_in(operands[0]), _registers_in(",".join(operands[1:]))
    return _EMPTY_REGISTERS, _registers_in(",".join(operands))


def _registers_in(text: str) -> frozenset[Registers]:
    out: set[Registers] = set()
    for match in re.finditer(r"\b([vs])\[(\d+):(\d+)\]", text):
        kind = match.group(1)
        first, last = int(match.group(2)), int(match.group(3))
        out.update((kind, register) for register in range(first, last + 1))
    for match in re.finditer(r"\b([vs])(\d+)\b", text):
        out.add((match.group(1), int(match.group(2))))
    return frozenset(out)


CmpKey = tuple[str, str, str]
Assumptions = tuple[tuple[CmpKey, bool], ...]

_MAX_ASSUMPTIONS = 6
_SCALAR_RESET_PREFIXES = ("s_add", "s_sub", "s_and", "s_or", "s_lsh", "s_cmp")


@dataclass(frozen=True)
class Predicates:
    """Scalar facts a path has established, used to prune infeasible CFG edges."""

    last_compare: CmpKey | None = None
    assumptions: Assumptions = ()
    readfirstlane: tuple[tuple[int, int], ...] = ()

    def after(
        self, instruction: Instruction, defs: Iterable[Registers]
    ) -> "Predicates":
        """Predicates in effect once `instruction` has executed."""
        written = tuple(defs)
        aliases = _readfirstlane_after(instruction, self.readfirstlane, written)
        return Predicates(
            last_compare=_compare_key(instruction, self.last_compare, aliases),
            assumptions=_drop_assumptions(self.assumptions, written),
            readfirstlane=aliases,
        )

    def successors(
        self, assembly: Assembly, pc: int
    ) -> tuple[tuple[int, "Predicates"], ...]:
        """Feasible successor PCs with the predicates each edge establishes."""
        branch = _branch_of(assembly.at(pc))
        taken_value = None if branch is None else _scc_taken(branch[0])
        jump = None if branch is None else assembly.pc_of(branch[1])
        if taken_value is None or jump is None or self.last_compare is None:
            return tuple((target, self) for target in assembly.cfg_successors(pc))
        edges: list[tuple[int, Predicates]] = []
        if self._admits(taken_value):
            edges.append((jump, self._assuming(taken_value)))
        fallthrough = assembly.fallthrough(pc)
        if fallthrough is not None and self._admits(not taken_value):
            edges.append((fallthrough, self._assuming(not taken_value)))
        return tuple(edges)

    def _admits(self, value: bool) -> bool:
        for key, assumed in self.assumptions:
            if key == self.last_compare:
                return assumed == value
        return True

    def _assuming(self, value: bool) -> "Predicates":
        key = self.last_compare
        if key is None:
            return self
        assumptions = dict(self.assumptions)
        assumptions[key] = value
        kept = list(assumptions.items())[-_MAX_ASSUMPTIONS:]
        return replace(self, assumptions=tuple(sorted(kept)))


def _scc_taken(op: str) -> bool | None:
    if op == "s_cbranch_scc1":
        return True
    if op == "s_cbranch_scc0":
        return False
    return None


def _drop_assumptions(
    assumptions: Assumptions, written: Iterable[Registers]
) -> Assumptions:
    killed = _written_names(written)
    if not assumptions or not killed:
        return assumptions
    return tuple((key, value) for key, value in assumptions if key[1] not in killed)


def _written_names(written: Iterable[Registers]) -> set[str]:
    return {f"s{reg}" if kind == "s" else f"rfl_v{reg}" for kind, reg in written}


def _compare_key(
    instruction: Instruction,
    previous: CmpKey | None,
    readfirstlane: tuple[tuple[int, int], ...],
) -> CmpKey | None:
    match = _COMPARE_RE.match(instruction.raw)
    if match is not None:
        aliases = dict(readfirstlane)
        sgpr = int(match.group(2))
        operand = f"rfl_v{aliases[sgpr]}" if sgpr in aliases else f"s{sgpr}"
        return match.group(1), operand, match.group(3).strip()
    if instruction.op.startswith(_SCALAR_RESET_PREFIXES):
        return None
    return previous


def _readfirstlane_after(
    instruction: Instruction,
    aliases: tuple[tuple[int, int], ...],
    written: Iterable[Registers],
) -> tuple[tuple[int, int], ...]:
    """Record the wave-uniform VGPR behind each `v_readfirstlane_b32` result."""
    match = _READFIRSTLANE_RE.match(instruction.raw)
    if match is not None:
        updated = dict(aliases)
        updated[int(match.group(1))] = int(match.group(2))
        return tuple(sorted(updated.items()))
    killed = {register for _, register in written}
    if not aliases or not killed:
        return aliases
    return tuple(
        sorted(
            (sgpr, vgpr)
            for sgpr, vgpr in aliases
            if sgpr not in killed and vgpr not in killed
        )
    )


@dataclass(frozen=True)
class Finding:
    """One reported hazard, identified by the check that produced it."""

    code: str
    line_no: int
    message: str

    def __str__(self) -> str:
        return f"{self.code} L{self.line_no}: {self.message}"


@dataclass(frozen=True)
class HazardConfig:
    """Kernel facts the rules cannot infer from the instruction stream alone."""

    codebook_lds_offset: int | None = None
    double_buffered_b: bool = False

    @classmethod
    def for_body(cls, body_text: str, *, double_buffered_b: bool | None = None) -> Self:
        """Derive the config from markers that the double-buffered lowerings emit."""
        return cls(
            codebook_lds_offset=codebook_lds_offset(body_text),
            double_buffered_b=(
                _DOUBLE_BUFFERED_MARKER in body_text
                if double_buffered_b is None
                else double_buffered_b
            ),
        )


def codebook_lds_offset(body_text: str) -> int | None:
    """LDS byte where the kernel stages a perm-grid codebook, when it stages one."""
    lines = body_text.splitlines()
    for index, line in enumerate(lines):
        if "Stage the IQ2_" not in line or _CODEBOOK_STAGE_MARKER not in line:
            continue
        for candidate in lines[index : index + 12]:
            match = _CODEBOOK_LDS_BASE_RE.search(candidate)
            if match is not None:
                return int(match.group(1))
    return None


class Rule(Protocol):
    """One independent check over a parsed assembly."""

    def check(self, assembly: Assembly, config: HazardConfig) -> list[Finding]: ...


class FlowState(Protocol):
    """Dataflow state carrying the scalar predicates of the path it reached."""

    @property
    def predicates(self) -> Predicates: ...

    def with_predicates(self, predicates: Predicates) -> Self: ...


_StateT = TypeVar("_StateT", bound=FlowState)


def forward_flow(
    assembly: Assembly,
    initial: _StateT,
    transfer: Callable[[int, _StateT], tuple[_StateT, Sequence[Finding]]],
    *,
    max_states_per_pc: int,
) -> list[Finding]:
    """Bounded forward dataflow over the CFG, deduplicated by check and line."""
    frontier: deque[tuple[int, _StateT]] = deque([(0, initial)])
    visited: set[tuple[int, _StateT]] = {(0, initial)}
    expansions: Counter[int] = Counter()
    reported: dict[tuple[str, int], Finding] = {}
    while frontier:
        pc, state = frontier.popleft()
        next_state, findings = transfer(pc, state)
        for finding in findings:
            reported.setdefault((finding.code, finding.line_no), finding)
        for target, predicates in next_state.predicates.successors(assembly, pc):
            successor = (
                next_state
                if predicates is next_state.predicates
                else next_state.with_predicates(predicates)
            )
            key = (target, successor)
            if key in visited:
                continue
            expansions[target] += 1
            if expansions[target] > max_states_per_pc:
                continue
            visited.add(key)
            frontier.append((target, successor))
    return [reported[key] for key in sorted(reported)]


class DuplicateLabelRule:
    """A label may be defined once. The first definition owns the PC."""

    def check(self, assembly: Assembly, config: HazardConfig) -> list[Finding]:
        del config
        return [
            Finding(
                "DUP_LABEL",
                line_no,
                f"label {name} is already defined at L{first_line}",
            )
            for name, line_no, first_line in assembly.duplicates
        ]


_MAX_CLAUSE_COVERAGE = 64


class ClauseRule:
    """`s_clause` must cover a contiguous run of one memory class."""

    def check(self, assembly: Assembly, config: HazardConfig) -> list[Finding]:
        del config
        findings: list[Finding] = []
        for pc, instruction in enumerate(assembly.instructions):
            if instruction.op != "s_clause":
                continue
            finding = _clause_finding(assembly, pc)
            if finding is not None:
                findings.append(finding)
        return findings


def _clause_finding(assembly: Assembly, pc: int) -> Finding | None:
    instruction = assembly.at(pc)
    coverage = int(instruction.args.strip(), 0) + 1
    if not 1 <= coverage <= _MAX_CLAUSE_COVERAGE:
        return Finding(
            "CLAUSE_RANGE", instruction.line_no, f"s_clause covers {coverage} slots"
        )
    covered = assembly.instructions[pc + 1 : pc + 1 + coverage]
    if len(covered) != coverage:
        return Finding(
            "CLAUSE_EOF",
            instruction.line_no,
            f"s_clause covers {coverage} instructions but the kernel ends first",
        )
    expected = clause_class(covered[0].op)
    if expected is None:
        return Finding(
            "CLAUSE_NONMEM",
            instruction.line_no,
            f"s_clause is followed by {covered[0].op}",
        )
    for index, item in enumerate(covered):
        actual = clause_class(item.op)
        if actual != expected:
            return Finding(
                "CLAUSE_MISMATCH",
                instruction.line_no,
                f"s_clause covers {expected} but item {index + 1} at "
                f"L{item.line_no} is {item.op} ({actual})",
            )
    return None


class DivergentBarrierRule:
    """No path may skip a `s_barrier` behind a wave-divergent predicate."""

    def check(self, assembly: Assembly, config: HazardConfig) -> list[Finding]:
        del config
        return _divergent_barriers(assembly, _wave_taint(assembly))


def _wave_taint(assembly: Assembly) -> tuple[frozenset[int], ...]:
    """SGPRs holding per-wave values (`v_readfirstlane` results) at each PC."""
    tainted: list[frozenset[int]] = [frozenset()] * len(assembly)
    reached = [False] * len(assembly)
    reached[0] = True
    frontier = [0]
    while frontier:
        pc = frontier.pop()
        current = set(tainted[pc])
        instruction = assembly.at(pc)
        defs, uses = def_use(instruction)
        scalar_defs = {register for kind, register in defs if kind == "s"}
        scalar_uses = {register for kind, register in uses if kind == "s"}
        if instruction.op == "v_readfirstlane_b32":
            current |= scalar_defs
        elif scalar_defs:
            if scalar_uses & current:
                current |= scalar_defs
            else:
                current -= scalar_defs
        for target in assembly.cfg_successors(pc):
            merged = frozenset(current | set(tainted[target]))
            if reached[target] and merged == tainted[target]:
                continue
            tainted[target] = merged
            reached[target] = True
            frontier.append(target)
    return tuple(tainted)


def _divergent_barriers(
    assembly: Assembly, tainted: tuple[frozenset[int], ...]
) -> list[Finding]:
    findings: list[Finding] = []
    compare_tainted = False
    for pc, instruction in enumerate(assembly.instructions):
        if _COMPARE_RE.match(instruction.raw) is not None:
            _, uses = def_use(instruction)
            compare_tainted = any(
                kind == "s" and register in tainted[pc] for kind, register in uses
            )
        elif instruction.op.startswith("s_cbranch_scc"):
            if compare_tainted:
                finding = _skipped_barrier(assembly, pc, instruction)
                if finding is not None:
                    findings.append(finding)
            compare_tainted = False
        elif instruction.op.startswith(_SCALAR_RESET_PREFIXES):
            compare_tainted = False
    return findings


def _skipped_barrier(
    assembly: Assembly, pc: int, instruction: Instruction
) -> Finding | None:
    branch = _branch_of(instruction)
    if branch is None:
        return None
    jump = assembly.pc_of(branch[1])
    if jump is None or jump <= pc:
        return None
    for skipped in assembly.instructions[pc + 1 : jump]:
        if skipped.op == "s_barrier":
            return Finding(
                "BARRIER_DIV",
                instruction.line_no,
                f"wave-divergent branch skips s_barrier at L{skipped.line_no}",
            )
    return None


# RDNA1-RDNA3.5 hold 63 in-flight entries on both the LGKM and the VMEM counter,
# so a wait can express at most that many outstanding operations.
_COUNTER_DEPTH = 63
_LDS_MAX_STATES_PER_PC = 128


class LdsRaceRule:
    """LDS read/write ordering across barriers, with bank and codebook awareness."""

    def check(self, assembly: Assembly, config: HazardConfig) -> list[Finding]:
        flow = _LdsFlow(assembly, _LdsRegions.build(assembly, config))
        return flow.run()


@dataclass(frozen=True)
class _LdsState:
    """LDS regions touched since the last barrier, plus pending DS operations."""

    wrote: frozenset[str] = frozenset()
    read: frozenset[str] = frozenset()
    lgkm: int = 0
    pending_write: bool = False
    pending_read: bool = False
    bank_phase: int = 0
    predicates: Predicates = Predicates()
    write_line: int = 0
    read_line: int = 0

    def with_predicates(self, predicates: Predicates) -> "_LdsState":
        return replace(self, predicates=predicates)


@dataclass(frozen=True)
class _LdsRegions:
    """Which LDS region an access touches, and how barriers rotate the banks."""

    codebook_offset: int | None
    codebook_done_pc: int
    double_buffered: bool
    prime_barriers: frozenset[int]
    swap_barriers: frozenset[int]
    tile_entries: frozenset[int]

    @classmethod
    def build(cls, assembly: Assembly, config: HazardConfig) -> "_LdsRegions":
        prime, swap = (
            _bank_barriers(assembly)
            if config.double_buffered_b
            else (frozenset(), frozenset())
        )
        return cls(
            codebook_offset=config.codebook_lds_offset,
            codebook_done_pc=_first_barrier(assembly),
            double_buffered=config.double_buffered_b,
            prime_barriers=prime,
            swap_barriers=swap,
            tile_entries=frozenset(assembly.label_pcs("RowTile")),
        )

    def region(
        self, pc: int, instruction: Instruction, *, read: bool, phase: int
    ) -> str:
        if self.codebook_offset is not None:
            if pc < self.codebook_done_pc:
                return "codebook"
            if read:
                offset = _OFFSET_RE.search(instruction.args)
                if offset is not None and int(offset.group(1)) >= self.codebook_offset:
                    return "codebook_ro"
        if self.double_buffered:
            return f"bank{(phase >> 1) & 1 if read else phase & 1}"
        return "work"


def _first_barrier(assembly: Assembly) -> int:
    for pc, instruction in enumerate(assembly.instructions):
        if instruction.op == "s_barrier":
            return pc
    return -1


def _bank_barriers(assembly: Assembly) -> tuple[frozenset[int], frozenset[int]]:
    """Barrier PCs that toggle the decoded-B write bank and that swap both banks."""
    prime: set[int] = set()
    swap: set[int] = set()
    finals = assembly.label_pcs("DecodedBPipelineFinal")
    for loop_pc in assembly.label_pcs("DecodedBPipelineLoop"):
        before = [pc for pc in range(loop_pc) if assembly.at(pc).op == "s_barrier"]
        if before:
            prime.add(before[-1])
        following = [pc for pc in finals if pc > loop_pc]
        end = min(following) if following else len(assembly)
        swap.update(
            pc for pc in range(loop_pc, end) if assembly.at(pc).op == "s_barrier"
        )
    return frozenset(prime), frozenset(swap)


@dataclass(frozen=True)
class _LdsFlow:
    assembly: Assembly
    regions: _LdsRegions

    def run(self) -> list[Finding]:
        return forward_flow(
            self.assembly,
            _LdsState(),
            self._transfer,
            max_states_per_pc=_LDS_MAX_STATES_PER_PC,
        )

    def _transfer(self, pc: int, state: _LdsState) -> tuple[_LdsState, list[Finding]]:
        instruction = self.assembly.at(pc)
        defs, _ = def_use(instruction)
        state = self._with_transfer_state(pc, instruction, defs, state)
        if is_lds_write(instruction.op):
            return self._on_write(pc, instruction, state)
        if is_lds_read(instruction.op):
            return self._on_read(pc, instruction, state)
        if is_scalar_load(instruction.op):
            return replace(state, lgkm=min(_COUNTER_DEPTH, state.lgkm + 1)), []
        if instruction.op == "s_waitcnt":
            return self._on_wait(instruction, state), []
        if instruction.op == "s_barrier":
            return self._on_barrier(pc, instruction, state)
        return state, []

    def _with_transfer_state(
        self,
        pc: int,
        instruction: Instruction,
        defs: frozenset[Registers],
        state: _LdsState,
    ) -> _LdsState:
        """Apply the per-instruction predicate update and any tile-entry bank reset."""
        reset_banks = self.regions.double_buffered and pc in self.regions.tile_entries
        return replace(
            state,
            predicates=state.predicates.after(instruction, defs),
            bank_phase=0 if reset_banks else state.bank_phase,
        )

    def _on_write(
        self, pc: int, instruction: Instruction, state: _LdsState
    ) -> tuple[_LdsState, list[Finding]]:
        region = self.regions.region(
            pc, instruction, read=False, phase=state.bank_phase
        )
        findings = []
        if region in state.read:
            findings.append(
                Finding(
                    "LDS_WAR",
                    instruction.line_no,
                    f"write to {region} after read at L{state.read_line} "
                    "without s_barrier",
                )
            )
        return (
            replace(
                state,
                wrote=state.wrote | {region},
                lgkm=min(_COUNTER_DEPTH, state.lgkm + 1),
                pending_write=True,
                write_line=state.write_line or instruction.line_no,
            ),
            findings,
        )

    def _on_read(
        self, pc: int, instruction: Instruction, state: _LdsState
    ) -> tuple[_LdsState, list[Finding]]:
        region = self.regions.region(pc, instruction, read=True, phase=state.bank_phase)
        findings = []
        if region != "codebook_ro":
            if region in state.wrote:
                findings.append(
                    Finding(
                        "LDS_RAW",
                        instruction.line_no,
                        f"read of {region} after write at L{state.write_line} "
                        "without s_barrier",
                    )
                )
            state = replace(
                state,
                read=state.read | {region},
                read_line=state.read_line or instruction.line_no,
            )
        return (
            replace(state, lgkm=min(_COUNTER_DEPTH, state.lgkm + 1), pending_read=True),
            findings,
        )

    @staticmethod
    def _on_wait(instruction: Instruction, state: _LdsState) -> _LdsState:
        match = _LGKMCNT_RE.search(instruction.args)
        if match is None:
            return state
        pending = min(state.lgkm, int(match.group(1)))
        return replace(
            state,
            lgkm=pending,
            pending_write=state.pending_write and pending != 0,
            pending_read=state.pending_read and pending != 0,
        )

    def _on_barrier(
        self, pc: int, instruction: Instruction, state: _LdsState
    ) -> tuple[_LdsState, list[Finding]]:
        findings = []
        if state.pending_write:
            findings.append(
                Finding(
                    "BARRIER_PEND_W",
                    instruction.line_no,
                    f"s_barrier with a pending ds_write (lgkmcnt={state.lgkm})",
                )
            )
        if state.pending_read:
            findings.append(
                Finding(
                    "BARRIER_PEND_R",
                    instruction.line_no,
                    f"s_barrier with a pending ds_read (lgkmcnt={state.lgkm})",
                )
            )
        return (
            replace(
                state,
                wrote=frozenset(),
                read=frozenset(),
                write_line=0,
                read_line=0,
                bank_phase=self._next_phase(pc, state.bank_phase),
            ),
            findings,
        )

    def _next_phase(self, pc: int, phase: int) -> int:
        if pc in self.regions.prime_barriers:
            return 0b01
        if pc in self.regions.swap_barriers:
            return phase ^ 0b11
        return phase


_WAIT_MAX_STATES_PER_PC = 64


class WaitCounterRule:
    """`s_waitcnt` must retire what the next reads need, and nothing older.

    Three counter behaviours drive this rule:
    - completion is in issue order for the whole VMEM domain, but only for the DS
      operations of the LGKM domain - a scalar load may return out of order, so
      a partial `lgkmcnt(N)` proves nothing about it (only `lgkmcnt(0)` does).
    - both counters saturate at their depth, so a wait whose count is the depth
      waits for nothing, and once saturated no partial wait can be replayed onto
      the operations the counter no longer distinguishes.
    - a wait that retires only values nobody reads before they are redefined
      stalls the pipeline for nothing.
    """

    def check(self, assembly: Assembly, config: HazardConfig) -> list[Finding]:
        del config
        return _WaitFlow(assembly, _live_in(assembly)).run()


class RedundantWaitRule:
    """A wait whose counter is already empty has nothing to retire.

    Kept out of the default rule set: a redundant wait is one instruction that
    passes the scoreboard immediately, not a correctness defect. `TIGHTNESS_RULES`
    runs it so the known instruction-count debt can be tracked.
    """

    def check(self, assembly: Assembly, config: HazardConfig) -> list[Finding]:
        del config
        return _WaitFlow(assembly, None, report_redundant=True).run()


@dataclass(frozen=True)
class _InFlight:
    """One issued operation: the registers it writes and whether it retires in order."""

    registers: frozenset[Registers]
    ordered: bool


@dataclass(frozen=True)
class _Queues:
    """Operations outstanding on one wait counter, oldest first."""

    entries: tuple[_InFlight, ...] = ()
    unknown: frozenset[Registers] = frozenset()

    def issue(self, entry: _InFlight) -> "_Queues":
        if len(self.entries) >= _COUNTER_DEPTH:
            # The counter saturates at its depth: its bookkeeping cannot distinguish
            # this operation from the ones it already holds, so nothing short of a
            # full wait may claim it retired.
            return _Queues(self.entries, self.unknown | entry.registers)
        return _Queues((*self.entries, entry), self.unknown)

    def surviving(self, keep: int) -> "_Queues":
        """The operations still outstanding after `s_waitcnt <domain>(keep)`."""
        if keep == 0:
            return _Queues()
        if self.unknown:
            return self
        cut = max(0, len(self.entries) - keep)
        unordered = tuple(entry for entry in self.entries[:cut] if not entry.ordered)
        return _Queues(unordered + self.entries[cut:])

    def retired(self, keep: int) -> tuple[_InFlight, ...]:
        """The operations `s_waitcnt <domain>(keep)` provably completes."""
        if keep == 0:
            return self.entries
        if self.unknown:
            return ()
        cut = max(0, len(self.entries) - keep)
        return tuple(entry for entry in self.entries[:cut] if entry.ordered)

    def pending(self) -> frozenset[Registers]:
        merged = set(self.unknown)
        for entry in self.entries:
            merged |= entry.registers
        return frozenset(merged)


@dataclass(frozen=True)
class _WaitState:
    """Outstanding VMEM and LGKM operations, plus the scalar predicates of the path."""

    vmem: _Queues = _Queues()
    lgkm: _Queues = _Queues()
    predicates: Predicates = Predicates()

    def with_predicates(self, predicates: Predicates) -> "_WaitState":
        return replace(self, predicates=predicates)


@dataclass(frozen=True)
class _WaitFlow:
    assembly: Assembly
    live_in: tuple[frozenset[Registers], ...] | None
    report_redundant: bool = False

    def run(self) -> list[Finding]:
        return forward_flow(
            self.assembly,
            _WaitState(),
            self._transfer,
            max_states_per_pc=_WAIT_MAX_STATES_PER_PC,
        )

    def _transfer(self, pc: int, state: _WaitState) -> tuple[_WaitState, list[Finding]]:
        instruction = self.assembly.at(pc)
        defs, uses = def_use(instruction)
        state = replace(state, predicates=state.predicates.after(instruction, defs))
        if instruction.op == "s_waitcnt":
            return self._on_wait(pc, instruction, state)
        return self._on_issue(instruction, defs, uses, state)

    def _on_wait(
        self, pc: int, instruction: Instruction, state: _WaitState
    ) -> tuple[_WaitState, list[Finding]]:
        findings = self._tightness_findings(pc, instruction, state)
        vmem_count = _wait_count(instruction, _VMCNT_RE)
        lgkm_count = _wait_count(instruction, _LGKMCNT_RE)
        return (
            replace(
                state,
                vmem=(
                    state.vmem
                    if vmem_count is None
                    else state.vmem.surviving(vmem_count)
                ),
                lgkm=(
                    state.lgkm
                    if lgkm_count is None
                    else state.lgkm.surviving(lgkm_count)
                ),
            ),
            findings,
        )

    def _tightness_findings(
        self, pc: int, instruction: Instruction, state: _WaitState
    ) -> list[Finding]:
        findings: list[Finding] = []
        live = None if self.live_in is None else self.live_in[pc]
        for domain, queue, pattern in (
            ("vmcnt", state.vmem, _VMCNT_RE),
            ("lgkmcnt", state.lgkm, _LGKMCNT_RE),
        ):
            count = _wait_count(instruction, pattern)
            if count is None:
                continue
            if self.report_redundant and not queue.entries and not queue.unknown:
                findings.append(_redundant_wait_finding(domain, instruction))
                continue
            retired = queue.retired(count)
            if not retired:
                continue
            # Only operations with a register destination can be proven dead. An
            # LDS store is consumed through memory, which this rule does not model.
            if any(not entry.registers for entry in retired):
                continue
            if live is None or any(entry.registers & live for entry in retired):
                continue
            findings.append(_over_wait_finding(domain, instruction, retired))
        return findings

    @staticmethod
    def _on_issue(
        instruction: Instruction,
        defs: frozenset[Registers],
        uses: frozenset[Registers],
        state: _WaitState,
    ) -> tuple[_WaitState, list[Finding]]:
        vmem_pending = state.vmem.pending()
        lgkm_pending = state.lgkm.pending()
        findings: list[Finding] = []
        for code, pending, touched in (
            ("VM_RAW", vmem_pending, uses),
            ("VM_WAW", vmem_pending, defs),
            ("LGKM_RAW", lgkm_pending, uses),
            ("LGKM_WAW", lgkm_pending, defs),
        ):
            overlap = touched & pending
            if overlap:
                findings.append(_overlap_finding(code, instruction, overlap))
        return _enqueue(instruction, defs, state), findings


def _live_in(assembly: Assembly) -> tuple[frozenset[Registers], ...]:
    """Registers read on some path before they are next written, per instruction."""
    live: list[frozenset[Registers]] = [frozenset()] * len(assembly)
    changed = True
    while changed:
        changed = False
        for pc in range(len(assembly) - 1, -1, -1):
            defs, uses = def_use(assembly.at(pc))
            after: set[Registers] = set()
            for successor in assembly.cfg_successors(pc):
                after |= live[successor]
            reached = frozenset(uses | (after - defs))
            if reached != live[pc]:
                live[pc] = reached
                changed = True
    return tuple(live)


def _redundant_wait_finding(domain: str, instruction: Instruction) -> Finding:
    return Finding(
        "REDUNDANT_WAIT_VM" if domain == "vmcnt" else "REDUNDANT_WAIT_LGKM",
        instruction.line_no,
        f"{domain} waits on a counter where nothing is outstanding",
    )


def _over_wait_finding(
    domain: str, instruction: Instruction, retired: tuple[_InFlight, ...]
) -> Finding:
    registers = set().union(*(entry.registers for entry in retired))
    names = ", ".join(f"{kind}{register}" for kind, register in sorted(registers))
    return Finding(
        "OVER_WAIT_VM" if domain == "vmcnt" else "OVER_WAIT_LGKM",
        instruction.line_no,
        f"{domain} retires {len(retired)} operation(s) whose values nothing "
        f"reads before their registers are rewritten ({names})",
    )


def _overlap_finding(
    code: str, instruction: Instruction, overlap: frozenset[Registers]
) -> Finding:
    registers = ", ".join(f"{kind}{register}" for kind, register in sorted(overlap))
    verb = "reads" if code.endswith("_RAW") else "writes"
    return Finding(code, instruction.line_no, f"{verb} pending {registers}")


def _enqueue(
    instruction: Instruction, defs: frozenset[Registers], state: _WaitState
) -> _WaitState:
    vmem = state.vmem
    lgkm = state.lgkm
    if is_vmem_load(instruction.op):
        vmem = vmem.issue(_InFlight(defs, ordered=True))
    elif is_lds_read(instruction.op):
        lgkm = lgkm.issue(_InFlight(defs, ordered=True))
    elif is_lds_write(instruction.op):
        lgkm = lgkm.issue(_InFlight(frozenset(), ordered=True))
    elif is_scalar_load(instruction.op):
        lgkm = lgkm.issue(_InFlight(defs, ordered=False))
    return replace(state, vmem=vmem, lgkm=lgkm)


def _wait_count(instruction: Instruction, pattern: re.Pattern[str]) -> int | None:
    match = pattern.search(instruction.args)
    return None if match is None else int(match.group(1))


DEFAULT_RULES: tuple[Rule, ...] = (
    DuplicateLabelRule(),
    ClauseRule(),
    DivergentBarrierRule(),
    LdsRaceRule(),
    WaitCounterRule(),
)
# Waits that do nothing cost an instruction, not correctness, so they are tracked
# separately from the gate above.
REDUNDANCY_RULES: tuple[Rule, ...] = (RedundantWaitRule(),)
TIGHTNESS_RULES: tuple[Rule, ...] = (*DEFAULT_RULES, *REDUNDANCY_RULES)


def lint_assembly(
    body_text: str,
    *,
    config: HazardConfig | None = None,
    rules: Sequence[Rule] = DEFAULT_RULES,
) -> list[Finding]:
    """Run the hazard rule set over one kernel body."""
    assembly = Assembly.parse(body_text)
    resolved = HazardConfig.for_body(body_text) if config is None else config
    return [
        finding
        for rule in rules
        for finding in sorted(
            rule.check(assembly, resolved), key=lambda item: (item.code, item.line_no)
        )
    ]


def lint_instance(
    instance: KernelInstance,
    *,
    rules: Sequence[Rule] = DEFAULT_RULES,
) -> list[Finding]:
    """Lint one kernel instance, deriving the rules' config from its spec."""
    return _lint_instance_with(instance, rules)


def _lint_instance_with(
    instance: KernelInstance, rules: Sequence[Rule]
) -> list[Finding]:
    mapping: dict[str, Any] = mapping_for_instance(instance)
    spec: dict[str, Any] = mapping["KernelSpec"]
    compute: dict[str, Any] = spec.get("Compute", spec)
    pipeline: dict[str, Any] = compute.get("Pipeline", {})
    body = emission_plan_for_instance(instance).lowering.body
    return lint_assembly(
        body,
        config=HazardConfig(
            codebook_lds_offset=codebook_lds_offset(body),
            double_buffered_b=pipeline.get("LdsBuffering") == "Double",
        ),
        rules=rules,
    )


def lint_catalog(
    directory: Path = DEFAULT_CATALOG_DIR,
    *,
    rules: Sequence[Rule] = DEFAULT_RULES,
) -> dict[str, list[Finding]]:
    """Lint every selected kernel of every catalog in `directory`, by kernel name."""
    return {
        instance_name(instance): _lint_instance_with(instance, rules)
        for instance in catalog_instances(directory)
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "assembly",
        nargs="*",
        type=Path,
        help="kernel bodies to lint. Defaults to every checked-in catalog instance",
    )
    parser.add_argument("--catalog-dir", type=Path, default=DEFAULT_CATALOG_DIR)
    parser.add_argument(
        "--tightness",
        action="store_true",
        help="also report waits that do nothing (instruction-count debt)",
    )
    args = parser.parse_args()
    rules = TIGHTNESS_RULES if args.tightness else DEFAULT_RULES

    if args.assembly:
        problems = [
            f"{path}: {finding}"
            for path in args.assembly
            for finding in lint_assembly(path.read_text(encoding="utf-8"), rules=rules)
        ]
        checked = f"{len(args.assembly)} assembly files"
    else:
        catalog = lint_catalog(args.catalog_dir, rules=rules)
        problems = [
            f"{name}: {finding}"
            for name, findings in catalog.items()
            for finding in findings
        ]
        checked = f"{len(catalog)} catalog kernels"
    if problems:
        raise SystemExit("assembly hazards:\n" + "\n".join(problems))
    print(f"no assembly hazards in {checked}")


if __name__ == "__main__":
    main()
