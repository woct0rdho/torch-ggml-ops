"""Assembly writer facade for batched Q8_0 backward."""

from tools.abi import BATCHED_BWD_ABI

from .batched_mmq_bwd_lowering import BatchedQ8BackwardLowering
from .batched_mmq_bwd_model import BatchedBackwardProblem
from .batched_mmq_bwd_spec import (
    BatchedBackwardKernelSpec,
    DerivedBatchedBackwardState,
)
from .batched_mmq_bwd_validation import (
    validate_batched_backward_solution,
)
from .kernel_writer_assembly import AssemblyKernelWriter, KernelEmissionPlan
from .toolchain import Toolchain


class BatchedBackwardKernelWriterAssembly(AssemblyKernelWriter):
    """Emit one strict six-argument batched Q8_0 backward kernel."""

    def __init__(
        self,
        problem: BatchedBackwardProblem,
        kernel_spec: BatchedBackwardKernelSpec,
        kernel_name: str,
        toolchain: Toolchain,
    ) -> None:
        validate_batched_backward_solution(problem, kernel_spec)
        self.kernel_name = kernel_name
        self.state = DerivedBatchedBackwardState.from_problem_spec(problem, kernel_spec)
        self.assembler = toolchain.assembler

    def emission_plan(self) -> KernelEmissionPlan:
        state = self.state
        resources = state.physical.resources
        geometry = state.spec.compute.geometry
        emission = BatchedQ8BackwardLowering(self.kernel_name, state).emission()
        return KernelEmissionPlan(
            module_name="GGTensileBatchedBackwardKernel",
            kernel_name=self.kernel_name,
            isa=geometry.isa,
            wavefront_size=geometry.wavefront_size,
            temporary_prefix="ggtensile-batched-backward-rocisa-",
            code_object_version=5,
            group_segment_size=resources.lds_bytes,
            sgpr_work_group=(1, 1, 1),
            vgpr_work_item=1,
            flat_workgroup_size=geometry.num_threads,
            total_vgprs=resources.vgprs,
            total_sgprs=resources.sgprs,
            abi=BATCHED_BWD_ABI,
            description="GGTensile batched Q8_0 backward",
            lowering=emission,
        )
