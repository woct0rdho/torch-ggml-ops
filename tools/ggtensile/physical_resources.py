"""Canonical gfx1151 resource capacity, occupancy, and LDS bank helpers."""

from collections.abc import Sequence
from dataclasses import dataclass

from .schema import require


@dataclass(frozen=True)
class HardwareResourceCapacity:
    """Fixed gfx1151 WGP capacity and allocation granules."""

    max_vgprs: int = 256
    max_sgprs: int = 106
    max_lds_bytes: int = 64 * 1024
    require_zero_spills: bool = True
    physical_vgprs_per_simd: int = 1536
    vgpr_granule: int = 24
    lds_granule_bytes: int = 1024
    wgp_lds_bytes: int = 128 * 1024
    simds_per_wgp: int = 4
    max_waves_per_simd: int = 16
    lds_banks: int = 32
    lds_bank_bytes: int = 4


GFX1151_RESOURCE_CAPACITY = HardwareResourceCapacity()


@dataclass(frozen=True)
class PhysicalResourceUsage:
    """Static resources exposed by every generated physical plan."""

    vgprs: int
    sgprs: int
    lds_bytes: int
    private_bytes: int = 0
    vgpr_spills: int = 0
    sgpr_spills: int = 0

    def admit(self, capacity: HardwareResourceCapacity) -> None:
        require(self.vgprs >= 0, "failed requirement: self.vgprs >= 0")
        require(self.sgprs >= 0, "failed requirement: self.sgprs >= 0")
        require(self.lds_bytes >= 0, "failed requirement: self.lds_bytes >= 0")
        require(self.private_bytes >= 0, "failed requirement: self.private_bytes >= 0")
        require(self.vgpr_spills >= 0, "failed requirement: self.vgpr_spills >= 0")
        require(self.sgpr_spills >= 0, "failed requirement: self.sgpr_spills >= 0")
        require(
            self.vgprs <= capacity.max_vgprs,
            "failed requirement: self.vgprs <= capacity.max_vgprs",
        )
        require(
            self.sgprs <= capacity.max_sgprs,
            "failed requirement: self.sgprs <= capacity.max_sgprs",
        )
        require(
            self.lds_bytes <= capacity.max_lds_bytes,
            "failed requirement: self.lds_bytes <= capacity.max_lds_bytes",
        )
        if capacity.require_zero_spills:
            require(
                not (self.private_bytes or self.vgpr_spills or self.sgpr_spills),
                "failed requirement: not (self.private_bytes or self.vgpr_spills or self.sgpr_spills)",
            )

    def allocated_vgprs(
        self, capacity: HardwareResourceCapacity = GFX1151_RESOURCE_CAPACITY
    ) -> int:
        if self.vgprs <= 0:
            return 0
        g = capacity.vgpr_granule
        return (self.vgprs + g - 1) // g * g

    def allocated_lds_bytes(
        self, capacity: HardwareResourceCapacity = GFX1151_RESOURCE_CAPACITY
    ) -> int:
        if self.lds_bytes <= 0:
            return 0
        g = capacity.lds_granule_bytes
        return (self.lds_bytes + g - 1) // g * g

    def waves_per_simd_from_vgprs(
        self, capacity: HardwareResourceCapacity = GFX1151_RESOURCE_CAPACITY
    ) -> int:
        alloc = self.allocated_vgprs(capacity)
        if alloc == 0:
            return capacity.max_waves_per_simd
        return min(
            capacity.max_waves_per_simd,
            capacity.physical_vgprs_per_simd // alloc,
        )

    def workgroups_per_wgp_from_lds(
        self, capacity: HardwareResourceCapacity = GFX1151_RESOURCE_CAPACITY
    ) -> int:
        alloc = self.allocated_lds_bytes(capacity)
        if alloc == 0:
            return capacity.max_waves_per_simd * capacity.simds_per_wgp
        return capacity.wgp_lds_bytes // alloc

    def wgp_occupancy_waves_per_simd(
        self,
        workgroup_waves: int,
        capacity: HardwareResourceCapacity = GFX1151_RESOURCE_CAPACITY,
    ) -> int:
        """Estimate resident waves per SIMD on one gfx1151 WGP."""
        require(workgroup_waves > 0, "failed requirement: workgroup_waves > 0")
        vgpr_waves = self.waves_per_simd_from_vgprs(capacity)
        wg_from_vgpr = (vgpr_waves * capacity.simds_per_wgp) // workgroup_waves
        wg_from_lds = self.workgroups_per_wgp_from_lds(capacity)
        resident_wgs = min(wg_from_vgpr, wg_from_lds)
        return (resident_wgs * workgroup_waves) // capacity.simds_per_wgp


def lds_access_no_block_carry(
    byte_offsets: Sequence[int],
    width_bytes: int,
    *,
    capacity: HardwareResourceCapacity = GFX1151_RESOURCE_CAPACITY,
) -> bool:
    """Return True if a 32-lane LDS op avoids multi-cycle bank conflicts.

    On gfx1151 (32 banks x 4 bytes), a `width_bytes` op touches
    `width_bytes // 4` consecutive banks per lane across each 16-lane half-wave
    for 32/64-bit ops, or 8-lane quarter-waves for 128-bit ops.
    """
    if width_bytes not in (2, 4, 8, 16):
        raise ValueError(f"unsupported LDS access width {width_bytes}")
    dwords = max(1, width_bytes // capacity.lds_bank_bytes)
    group_lanes = capacity.lds_banks // dwords
    for start in range(0, len(byte_offsets), group_lanes):
        group = byte_offsets[start : start + group_lanes]
        seen_banks: dict[int, int] = {}
        for offset in group:
            base_dword = offset // capacity.lds_bank_bytes
            for step in range(dwords):
                dword = base_dword + step
                bank = dword % capacity.lds_banks
                prev = seen_banks.get(bank)
                if prev is not None and prev != dword:
                    return False
                seen_banks[bank] = dword
    return True
