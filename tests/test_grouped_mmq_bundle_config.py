from pathlib import Path

from tools.ggtensile.campaign import load_catalog
from tools.mmb_deployment import deployed_rows
from tools.mmq_deployment_bundle import kernels
from tools.mmq_deployment_spec import deployments, header_text

ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "tools/ggtensile/configs"
# Support artifacts ship for every deployment: the Q8_1 activation producers,
# the shared device row-task setup, and the dense split-contraction reduction.
SUPPORT_SYMBOLS = frozenset({"grouped_row_task_setup", "dense_bwd_split_k_reduce"})


def _is_support(kernel) -> bool:
    """Whether one bundle item is a support artifact rather than a compute kernel."""

    return kernel.symbol.startswith("quantize") or kernel.symbol in SUPPORT_SYMBOLS


def _is_hip_kernel(kernel, support: set[str]) -> bool:
    """Whether one bundle item is a selected HIP compute kernel.

    A prepacked artifact is a HIP kernel too, but it is described by its own
    record array, so it is not one of these.
    """

    return (
        kernel.instance is None
        and kernel.hip_config is not None
        and kernel.cpp_id not in support
        and not _is_support(kernel)
        and kernel.mmb is None
    )


def test_checked_in_configs_contain_only_selected_kernels() -> None:
    for path in CONFIG.glob("mmq_*_catalog.json"):
        catalog = load_catalog(path)
        assert catalog.entries
        assert len(catalog.entries) == len(
            {entry.problem_size for entry in catalog.entries}
        )


def test_public_bundle_ships_only_the_selected_hip_compute_artifacts() -> None:
    """Every shipped HIP artifact is selected, and every HIP record has one.

    The public launch resolves GGTensile first and the HIP deployment table
    second, so the bundle carries the support artifacts plus exactly the HIP
    kernels that resolution picks.
    """

    bundle = kernels()
    support = {kernel.cpp_id for kernel in bundle if _is_support(kernel)}
    # Every bundle item is one of three things: a GGTensile kernel, a support
    # artifact, or a HIP compute kernel the resolution selects. The support
    # artifacts are the quantizers, the shared row-task setup, and the
    # split-contraction reduction.
    assert all(
        kernel.instance is not None
        or _is_support(kernel)
        or kernel.mmb is not None
        or _is_hip_kernel(kernel, support)
        for kernel in bundle
    )
    hip_records = [entry for entry in deployments(bundle) if entry.implementation == 1]
    shipped = {
        index for index, kernel in enumerate(bundle) if _is_hip_kernel(kernel, support)
    }
    assert hip_records
    assert shipped == {entry.kernel_index for entry in hip_records}


def test_the_prepacked_rows_are_their_own_record_array() -> None:
    """A prepacked row ships as an artifact and as a record of its own."""

    bundle = kernels()
    prepacked = [kernel for kernel in bundle if kernel.mmb is not None]
    assert prepacked
    assert {kernel.symbol for kernel in prepacked} == {
        row.symbol for row in deployed_rows()
    }
    # The artifacts are in the symbol array and their records are in their own
    # array. The MMQ record resolution is the same table either way.
    header = header_text(bundle)
    assert (
        f"std::array<MMBDeploymentRecord, {len(prepacked)}> kMMBDeployments" in header
    )
    for kernel in prepacked:
        assert f'    "{kernel.symbol}",' in header
    host = tuple(kernel for kernel in bundle if kernel.mmb is None)
    assert deployments(bundle) == deployments(host)
