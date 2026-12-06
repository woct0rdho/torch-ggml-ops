from dataclasses import dataclass
from pathlib import Path
from typing import Literal, Protocol

from tools.ggtensile.campaign import DeploymentCatalog, load_catalog
from tools.ggtensile.identity import KernelFamily
from tools.ggtensile.inspection import ArtifactInspection, inspect_artifact
from tools.ggtensile.kernel_instance import KernelInstance
from tools.ggtensile.model import ProblemSize, ProblemType
from tools.ggtensile.toolchain import Toolchain

_CONFIG_DIR = Path("tools/ggtensile/configs")
_REPO_ROOT = Path(__file__).resolve().parents[2]
SHARED_WRITER_SOURCE_PATH = _REPO_ROOT / "tools/ggtensile/kernel_writer_assembly.py"
FWD_WRITER_SOURCE_PATH = (
    _REPO_ROOT / "tools/ggtensile/kernel_writer_assembly_mmq_fwd.py"
)
FWD_PHYSICAL_SOURCE_PATH = _REPO_ROOT / "tools/ggtensile/mmq_fwd_physical.py"
FWD_LOWERING_SOURCE_PATHS = tuple(
    sorted((_REPO_ROOT / "tools/ggtensile").glob("mmq_fwd_lowering*.py"))
)
BWD_WRITER_SOURCE_PATH = (
    _REPO_ROOT / "tools/ggtensile/kernel_writer_assembly_mmq_bwd.py"
)
BWD_PHYSICAL_SOURCE_PATHS = tuple(
    sorted((_REPO_ROOT / "tools/ggtensile").glob("mmq_bwd_physical*.py"))
)
BWD_LOWERING_SOURCE_PATHS = tuple(
    sorted((_REPO_ROOT / "tools/ggtensile").glob("mmq_bwd_lowering*.py"))
)
BWD_IMPLEMENTATION_SOURCE_PATHS = tuple(
    path
    for path in sorted((_REPO_ROOT / "tools/ggtensile").glob("mmq_bwd_*.py"))
    if path.name != "mmq_bwd_search.py"
)
WRITER_SOURCE_PATHS = (
    SHARED_WRITER_SOURCE_PATH,
    FWD_WRITER_SOURCE_PATH,
    FWD_PHYSICAL_SOURCE_PATH,
    *FWD_LOWERING_SOURCE_PATHS,
    BWD_WRITER_SOURCE_PATH,
    *BWD_IMPLEMENTATION_SOURCE_PATHS,
)


@dataclass(frozen=True)
class GGTensileInventoryCase:
    direction: Literal["fwd", "bwd"]
    quant_type: str
    entry_count: int
    m_values: frozenset[int]
    solution_count: int

    @property
    def id(self) -> str:
        return f"{self.direction}-{self.quant_type.lower()}"

    @property
    def problem_type(self) -> ProblemType:
        factory = (
            ProblemType.mmq_forward
            if self.direction == "fwd"
            else ProblemType.mmq_backward
        )
        return factory(self.quant_type)

    @property
    def catalog_path(self) -> Path:
        return (
            _CONFIG_DIR / f"mmq_{self.direction}_{self.quant_type.lower()}_catalog.json"
        )


MMQ_FWD_INVENTORY_CASES = (
    GGTensileInventoryCase(
        "fwd",
        "Q3_K",
        6,
        frozenset({2048, 8192, 32768}),
        1,
    ),
    GGTensileInventoryCase(
        "fwd",
        "Q4_K",
        12,
        frozenset({2048, 8192, 32768}),
        5,
    ),
    GGTensileInventoryCase(
        "fwd",
        "Q5_K",
        6,
        frozenset({2048, 8192, 32768}),
        5,
    ),
    GGTensileInventoryCase(
        "fwd",
        "Q6_K",
        3,
        frozenset({64, 128, 256}),
        2,
    ),
    GGTensileInventoryCase(
        "fwd",
        "Q8_0",
        23,
        frozenset({32, 64, 128, 256, 512, 2048, 8192, 32768}),
        4,
    ),
)
MMQ_FWD_INVENTORY_CASE_IDS = tuple(case.id for case in MMQ_FWD_INVENTORY_CASES)

MMQ_BWD_INVENTORY_CASES = (
    GGTensileInventoryCase(
        "bwd",
        "Q3_K",
        6,
        frozenset({2048, 8192, 32768}),
        5,
    ),
    GGTensileInventoryCase(
        "bwd",
        "Q4_K",
        12,
        frozenset({2048, 8192, 32768}),
        4,
    ),
    GGTensileInventoryCase(
        "bwd",
        "Q5_K",
        6,
        frozenset({2048, 8192, 32768}),
        4,
    ),
    GGTensileInventoryCase(
        "bwd",
        "Q6_K",
        3,
        frozenset({64, 128, 256}),
        3,
    ),
    GGTensileInventoryCase(
        "bwd",
        "Q8_0",
        23,
        frozenset({32, 64, 128, 256, 512, 2048, 8192, 32768}),
        10,
    ),
)
MMQ_BWD_INVENTORY_CASE_IDS = tuple(case.id for case in MMQ_BWD_INVENTORY_CASES)


def load_inventory_case(case: GGTensileInventoryCase) -> DeploymentCatalog:
    return load_catalog(case.catalog_path)


def selected_instances(
    catalog: DeploymentCatalog,
) -> tuple[KernelInstance, ...]:
    if not all(
        instance.family in {KernelFamily.OrdinaryForward, KernelFamily.OrdinaryBackward}
        for instance in catalog.instances
    ):
        raise TypeError("ordinary inventory contains a non-ordinary instance")
    return catalog.instances


def ordinary_forward_instance(
    quant_type: str,
    problem_size: ProblemSize,
    kernel_spec: object,
) -> KernelInstance:
    return KernelInstance.for_gfx1151(
        KernelFamily.OrdinaryForward,
        ProblemType.mmq_forward(quant_type),
        problem_size,
        kernel_spec,
    )


def ordinary_backward_instance(
    quant_type: str,
    problem_size: ProblemSize,
    kernel_spec: object,
) -> KernelInstance:
    return KernelInstance.for_gfx1151(
        KernelFamily.OrdinaryBackward,
        ProblemType.mmq_backward(quant_type),
        problem_size,
        kernel_spec,
    )


def grouped_backward_instance(
    quant_type: str,
    problem_size: ProblemSize,
    kernel_spec: object,
) -> KernelInstance:
    return KernelInstance.for_gfx1151(
        KernelFamily.GroupedBackward,
        ProblemType.grouped_mmq_backward(quant_type),
        problem_size,
        kernel_spec,
    )


class AssemblyWriter(Protocol):
    def write(self, output: Path) -> str: ...


@dataclass(frozen=True)
class BuiltArtifact:
    source_hash: str
    source: str
    inspection: ArtifactInspection


def build_and_inspect(
    instance: KernelInstance,
    writer: AssemblyWriter,
    toolchain: Toolchain,
    output_dir: Path,
    *,
    stem: str = "kernel",
) -> BuiltArtifact:
    assembly = output_dir / f"{stem}.s"
    object_path = output_dir / f"{stem}.o"
    code_object = output_dir / f"{stem}.hsaco"
    source_hash = writer.write(assembly)
    toolchain.assemble(assembly, object_path)
    toolchain.link(object_path, code_object)
    return BuiltArtifact(
        source_hash,
        assembly.read_text(encoding="utf-8"),
        inspect_artifact(instance, code_object, toolchain),
    )


def assert_resource_clean(
    inspection: ArtifactInspection,
    *,
    sgpr_count: int = 16,
) -> None:
    assert inspection.sgpr_count == sgpr_count
    assert inspection.private_segment_bytes == 0
    assert inspection.vgpr_spill_count == 0
    assert inspection.sgpr_spill_count == 0
