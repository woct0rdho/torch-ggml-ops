"""Assembly writer facade for the batched Q8_0 forward ABI."""

from tools.abi import BATCHED_FWD_ABI

from .batched_mmq_fwd_lowering import (
    BatchedForwardLoweringContext,
    BatchedQ8ForwardLowering,
)
from .batched_mmq_fwd_model import BatchedForwardProblem
from .batched_mmq_fwd_spec import (
    BatchedForwardKernelSpec,
    DerivedBatchedForwardState,
)
from .batched_mmq_fwd_validation import validate_batched_forward_solution
from .kernel_writer_assembly import (
    AssemblyKernelWriter,
    KernelEmissionPlan,
    LoweringResult,
)
from .toolchain import Toolchain


class BatchedForwardKernelWriterAssembly(AssemblyKernelWriter):
    """Emit one strict six-argument batched Q8_0 kernel."""

    def __init__(
        self,
        problem: BatchedForwardProblem,
        kernel_spec: BatchedForwardKernelSpec,
        kernel_name: str,
        toolchain: Toolchain,
    ) -> None:
        validate_batched_forward_solution(problem, kernel_spec)
        state = DerivedBatchedForwardState.from_problem_spec(problem, kernel_spec)
        self.kernel_name = kernel_name
        self.state = state
        self.context = BatchedForwardLoweringContext(kernel_name, state)
        self.assembler = toolchain.assembler

    def emission_plan(self) -> KernelEmissionPlan:
        resources = self.state.physical.resources
        return KernelEmissionPlan(
            module_name="GGTensileBatchedForwardKernel",
            kernel_name=self.kernel_name,
            isa=self.state.contract.isa,
            wavefront_size=self.state.contract.wavefront_size,
            temporary_prefix="ggtensile-batched-forward-rocisa-",
            code_object_version=5,
            group_segment_size=resources.lds_bytes,
            sgpr_work_group=(1, 1, 1),
            vgpr_work_item=1,
            flat_workgroup_size=self.state.ordinary.num_threads,
            total_vgprs=resources.vgprs,
            total_sgprs=resources.sgprs,
            abi=BATCHED_FWD_ABI,
            description=("GGTensile batched Q8_0 forward, Q8_1 F32_D4 activations"),
            lowering=LoweringResult(BatchedQ8ForwardLowering(self.context).body()),
        )
