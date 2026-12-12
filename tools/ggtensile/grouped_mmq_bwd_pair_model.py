"""Strict identities for paired grouped backward kernels."""

from dataclasses import dataclass
from enum import Enum

from .mmq_bwd_spec import BackwardKernelSpec
from .schema import require


class PairCodebookStorage(str, Enum):
    Lds = "Lds"
    Global = "Global"


class PairPointerMode(str, Enum):
    Swapped = "Swapped"
    Direct = "Direct"


class PairReadConcurrency(str, Enum):
    Serial = "Serial"
    OverlapSecond = "OverlapSecond"
    Concurrent = "Concurrent"


@dataclass(frozen=True)
class GroupedBackwardPairProjectionPolicy:
    dual_lds: bool
    codebook_storage: PairCodebookStorage
    split_full_tiles: bool
    pointer_mode: PairPointerMode
    read_concurrency: PairReadConcurrency
    pipeline_k: bool

    @property
    def concurrent_reads(self) -> bool:
        return self.read_concurrency is PairReadConcurrency.Concurrent

    @property
    def direct_second_pointers(self) -> bool:
        return self.pointer_mode is PairPointerMode.Direct

    @property
    def uses_global_codebook(self) -> bool:
        return self.codebook_storage is PairCodebookStorage.Global

    @property
    def overlaps_second_read(self) -> bool:
        return self.read_concurrency is PairReadConcurrency.OverlapSecond

    def validate(self, quant_type: str, compute: BackwardKernelSpec) -> None:
        prefetch_activation = compute.pipeline.iteration.prefetch_activation
        needs_second_lds = (
            self.pointer_mode is PairPointerMode.Direct
            or self.read_concurrency is not PairReadConcurrency.Serial
            or self.pipeline_k
        )
        if needs_second_lds:
            require(self.dual_lds, "failed requirement: self.dual_lds")
        if not self.dual_lds:
            require(
                not prefetch_activation, "failed requirement: not prefetch_activation"
            )
            require(
                self.codebook_storage is PairCodebookStorage.Lds,
                "failed requirement: self.codebook_storage is PairCodebookStorage.Lds",
            )
        if self.overlaps_second_read:
            require(
                self.pointer_mode is PairPointerMode.Direct,
                "failed requirement: self.pointer_mode is PairPointerMode.Direct",
            )
            require(prefetch_activation, "failed requirement: prefetch_activation")
        if self.pipeline_k:
            require(self.dual_lds, "failed requirement: self.dual_lds")
            require(
                self.pointer_mode is PairPointerMode.Direct,
                "failed requirement: self.pointer_mode is PairPointerMode.Direct",
            )
            require(
                self.read_concurrency is PairReadConcurrency.Concurrent,
                "failed requirement: self.read_concurrency is PairReadConcurrency.Concurrent",
            )
            require(prefetch_activation, "failed requirement: prefetch_activation")
            require(
                compute.geometry.depth_u == 32,
                "failed requirement: compute.geometry.depth_u == 32",
            )
            require(
                compute.pipeline.global_read_prefetch > 1,
                "failed requirement: compute.pipeline.global_read_prefetch > 1",
            )
            require(
                compute.pipeline.prefetch_next_packed_weight,
                "failed requirement: compute.pipeline.prefetch_next_packed_weight",
            )
        if self.codebook_storage is PairCodebookStorage.Global:
            require(quant_type == "IQ2_S", 'failed requirement: quant_type == "IQ2_S"')


@dataclass(frozen=True)
class GroupedBackwardPairRouteOwnership:
    kind: str
    split_factor: int
    row_task_rows: int | None = None

    @property
    def is_row_tasks(self) -> bool:
        return self.kind == "DeviceRowTasks"

    @classmethod
    def serial(cls) -> "GroupedBackwardPairRouteOwnership":
        return cls("Serial", 1)

    @classmethod
    def packed_split(cls, factor: int) -> "GroupedBackwardPairRouteOwnership":
        require(
            factor > 1 and not factor & (factor - 1),
            "failed requirement: factor > 1 and not factor & (factor - 1)",
        )
        return cls("PackedSplit", factor)

    @classmethod
    def device_row_tasks(
        cls, row_task_rows: int
    ) -> "GroupedBackwardPairRouteOwnership":
        require(
            0 < row_task_rows <= 0xFFFFFFFF,
            "failed requirement: 0 < row_task_rows <= 0xFFFFFFFF",
        )
        return cls("DeviceRowTasks", 1, row_task_rows=row_task_rows)

    def validate(self, macro_tile0: int) -> None:
        require(self.split_factor > 0, "failed requirement: self.split_factor > 0")
        require(
            not (self.split_factor & (self.split_factor - 1)),
            "failed requirement: not (self.split_factor & (self.split_factor - 1))",
        )
        require(
            self.kind in {"Serial", "PackedSplit", "DeviceRowTasks"},
            'failed requirement: self.kind in {"Serial", "PackedSplit", "DeviceRowTasks"}',
        )
        if self.kind == "DeviceRowTasks":
            require(
                self.split_factor == 1, "failed requirement: self.split_factor == 1"
            )
            if self.row_task_rows is None:
                raise ValueError("failed requirement: self.row_task_rows is not None")
            require(
                0 < self.row_task_rows <= macro_tile0,
                "failed requirement: 0 < self.row_task_rows <= macro_tile0",
            )
            return
        if self.row_task_rows is not None:
            raise ValueError("failed requirement: self.row_task_rows is None")
        require(
            (self.kind == "Serial") == (self.split_factor == 1),
            'failed requirement: (self.kind == "Serial") == (self.split_factor == 1)',
        )
        require(
            self.split_factor * macro_tile0 <= 0xFFFFFFFF,
            "failed requirement: self.split_factor * macro_tile0 <= 0xFFFFFFFF",
        )


@dataclass(frozen=True)
class GroupedBackwardPairProblem:
    """One exact two-projection routed backward sum."""

    quant_data_type: str
    aggregate_rows: int
    out_features: int
    in_features: int
    physical_experts: int
    max_route_entries: int
    projection_count: int
