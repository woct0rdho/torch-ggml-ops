"""Shared assembly primitives and deterministic register-plan behavior."""

from pathlib import Path

import pytest

from tools.abi import (
    DENSE_FWD_ABI,
    KernelAbi,
    KernelArgument,
    KernelArgumentKind,
    KernelValueType,
)
from tools.ggtensile.identity import sha256_hex
from tools.ggtensile.kernel_writer_assembly import (
    SRD_UPPER_VALUE_GFX11,
    Assembly,
    DeterministicRegisterPlan,
    DeterministicRegisterPool,
    RegisterAssignment,
    RegisterLifetime,
    RegisterRole,
    emit_add_pointer,
    emit_bf16_rne,
    emit_kernel_trailer,
    emit_pointer_kernarg_loads,
    emit_scale_u32,
    emit_srd_setup,
    emit_zero_vgpr_pairs,
    pick_bank_safe_vgpr,
    write_assembly_source,
)
from tools.ggtensile.physical_resources import (
    GFX1151_RESOURCE_CAPACITY,
    PhysicalResourceUsage,
    lds_access_no_block_carry,
)


def test_shared_assembly_primitives_and_source_write(tmp_path: Path) -> None:
    assembly = Assembly()
    assembly.comment("shared")
    assembly.label(".LShared")
    assembly.inst("s_nop 0", "comment")
    emit_pointer_kernarg_loads(assembly, 4, DENSE_FWD_ABI)
    emit_pointer_kernarg_loads(assembly, 4, DENSE_FWD_ABI, wait=False)
    emit_zero_vgpr_pairs(assembly, 0, 4)
    emit_srd_setup(assembly, 12, 4, 4096)
    emit_srd_setup(assembly, 16, 16, "s10")
    emit_scale_u32(assembly, 0, 8, 1)
    emit_scale_u32(assembly, 2, 3, 4)
    emit_add_pointer(assembly, 6, 8, 10)
    emit_bf16_rne(assembly, 12, 13)
    emit_kernel_trailer(assembly, "shared")
    source = assembly.text()
    output = tmp_path / "shared.s"
    digest = write_assembly_source(output, source)
    assert output.read_text(encoding="utf-8") == source
    assert digest == sha256_hex(source.encode("utf-8"))
    assert "v_lshlrev_b32 v0, 3, v1" in source
    assert "v_mul_lo_u32 v2, 3, v4" in source
    assert "v_dual_mov_b32 v0, 0 :: v_dual_mov_b32 v1, 0" in source
    assert f"s_mov_b32 s15, 0x{SRD_UPPER_VALUE_GFX11:08x}" in source
    assert "s_mov_b32 s14, 4096" in source
    assert "s_mov_b32 s18, s10" in source
    with pytest.raises(ValueError):
        emit_srd_setup(Assembly(), 13, 4, 4096)
    with pytest.raises(ValueError):
        emit_srd_setup(Assembly(), 12, 5, 4096)
    with pytest.raises(ValueError):
        emit_zero_vgpr_pairs(Assembly(), 0, 3)

    short_abi = KernelAbi(
        (
            KernelArgument(
                "only_pointer",
                KernelArgumentKind.GlobalBuffer,
                KernelValueType.Struct,
            ),
        )
    )
    with pytest.raises(ValueError):
        emit_pointer_kernarg_loads(Assembly(), 4, short_abi)


def test_deterministic_register_plan_uses_explicit_order_and_lifetimes() -> None:
    active = RegisterLifetime(0, 2)
    retired = RegisterLifetime(3, 4)
    roles = {
        "accumulator": RegisterRole("accumulator", 2, active),
        "operand": RegisterRole("operand", 2, active),
        "epilogue": RegisterRole("epilogue", 2, retired),
        "aligned": RegisterRole("aligned", 2, active, alignment=4, minimum_register=1),
    }
    plan = DeterministicRegisterPlan.allocate(
        roles,
        ("accumulator", "operand", "epilogue", "aligned"),
        max_registers=8,
    )
    assert tuple(plan.assignment("accumulator").registers) == (0, 1)
    assert tuple(plan.assignment("operand").registers) == (2, 3)
    assert tuple(plan.assignment("epilogue").registers) == (0, 1)
    assert tuple(plan.assignment("aligned").registers) == (4, 5)
    assert plan.register_count == 6
    with pytest.raises(KeyError):
        plan.assignment("missing")

    bank_roles = {
        "c": RegisterRole("c", 8, active, alignment=4, bank_mod4=0),
        "a": RegisterRole("a", 8, active, alignment=2, bank_mod4=2),
        "b": RegisterRole("b", 8, active, alignment=1, bank_mod4=1),
    }
    bank_plan = DeterministicRegisterPlan.allocate(
        bank_roles, ("c", "a", "b"), max_registers=32
    )
    assert bank_plan.assignment("c").first_register % 4 == 0
    assert bank_plan.assignment("a").first_register % 4 == 2
    assert bank_plan.assignment("b").first_register % 4 == 1
    with pytest.raises(ValueError):
        RegisterRole("bad_bank", 4, active, alignment=4, bank_mod4=2)


def test_deterministic_register_plan_rejects_incomplete_or_impossible_plans() -> None:
    with pytest.raises(ValueError):
        RegisterLifetime(2, 1)
    with pytest.raises(ValueError):
        RegisterRole("", 0, RegisterLifetime(0, 0))
    with pytest.raises(ValueError):
        RegisterRole("bad", 1, RegisterLifetime(0, 0), alignment=0)
    role = RegisterRole("value", 2, RegisterLifetime(0, 1))
    with pytest.raises(ValueError):
        DeterministicRegisterPlan.allocate({}, (), max_registers=0)
    with pytest.raises(ValueError):
        DeterministicRegisterPlan.allocate({"value": role}, (), max_registers=2)
    with pytest.raises(ValueError):
        DeterministicRegisterPlan.allocate({"other": role}, ("other",), max_registers=2)
    reserved_role = RegisterRole("reserved", 2, RegisterLifetime(0, 1))
    reserved = RegisterAssignment(reserved_role, 0)
    with pytest.raises(ValueError):
        DeterministicRegisterPlan.allocate(
            {"value": role},
            ("value",),
            max_registers=2,
            reserved=(reserved,),
        )


def test_deterministic_register_pool_uses_explicit_checkout_and_reuse() -> None:
    pool = DeterministicRegisterPool((3, 1, 2))
    lifetime = RegisterLifetime(0, 1)
    preferred = pool.checkout(
        RegisterRole("preferred", 1, lifetime),
        preferred_register=2,
    )
    first_fit = pool.checkout(RegisterRole("first_fit", 1, lifetime))
    assert preferred.first_register == 2
    assert first_fit.first_register == 1
    assert pool.assignment("preferred") == preferred
    assert tuple(item.role.name for item in pool.checked_out) == (
        "first_fit",
        "preferred",
    )
    assert pool.checkin("first_fit") == first_fit
    reused = pool.checkout(RegisterRole("reused", 1, lifetime))
    assert reused.first_register == 1

    with pytest.raises(ValueError):
        pool.checkout(RegisterRole("reused", 1, lifetime))
    with pytest.raises(ValueError):
        pool.checkout(
            RegisterRole("too_wide", 2, lifetime),
            preferred_register=3,
        )
    with pytest.raises(ValueError):
        pool.checkout(RegisterRole("too_high", 1, lifetime, minimum_register=4))
    with pytest.raises(ValueError):
        pool.checkin("missing")
    with pytest.raises(KeyError):
        pool.assignment("missing")


def test_deterministic_register_pool_rejects_invalid_state() -> None:
    with pytest.raises(ValueError):
        DeterministicRegisterPool(())
    with pytest.raises(ValueError):
        DeterministicRegisterPool((-1,))
    with pytest.raises(ValueError):
        DeterministicRegisterPool((1, 1))

    pool = DeterministicRegisterPool((0,))
    assignment = pool.checkout(RegisterRole("owned", 1, RegisterLifetime(0, 0)))
    pool._owners[assignment.first_register] = "other"
    with pytest.raises(ValueError):
        pool.checkin("owned")


def test_gfx1151_occupancy_and_lds_bank_carry() -> None:
    assert PhysicalResourceUsage(vgprs=1, sgprs=32, lds_bytes=1).allocated_vgprs() == 24
    assert (
        PhysicalResourceUsage(vgprs=96, sgprs=32, lds_bytes=0).allocated_vgprs() == 96
    )
    assert (
        PhysicalResourceUsage(vgprs=97, sgprs=32, lds_bytes=0).allocated_vgprs() == 120
    )
    assert (
        PhysicalResourceUsage(vgprs=32, sgprs=32, lds_bytes=1).allocated_lds_bytes()
        == 1024
    )
    assert (
        PhysicalResourceUsage(vgprs=32, sgprs=32, lds_bytes=32768).allocated_lds_bytes()
        == 32768
    )
    assert (
        PhysicalResourceUsage(
            vgprs=96, sgprs=32, lds_bytes=0
        ).waves_per_simd_from_vgprs()
        == 16
    )
    assert (
        PhysicalResourceUsage(
            vgprs=192, sgprs=32, lds_bytes=0
        ).waves_per_simd_from_vgprs()
        == 8
    )
    assert (
        PhysicalResourceUsage(
            vgprs=193, sgprs=32, lds_bytes=0
        ).waves_per_simd_from_vgprs()
        == 7
    )
    assert (
        PhysicalResourceUsage(
            vgprs=96, sgprs=32, lds_bytes=32768
        ).workgroups_per_wgp_from_lds()
        == 4
    )
    assert (
        PhysicalResourceUsage(
            vgprs=96, sgprs=32, lds_bytes=65536
        ).workgroups_per_wgp_from_lds()
        == 2
    )
    assert (
        PhysicalResourceUsage(
            vgprs=96, sgprs=48, lds_bytes=32768
        ).wgp_occupancy_waves_per_simd(workgroup_waves=4)
        == 4
    )
    assert (
        PhysicalResourceUsage(
            vgprs=192, sgprs=48, lds_bytes=16384
        ).wgp_occupancy_waves_per_simd(workgroup_waves=4)
        == 8
    )
    # 8 lanes reading consecutive 16B vectors hit all 32 banks conflict-free.
    assert lds_access_no_block_carry([16 * lane for lane in range(32)], 16)
    # Stride-128B hits bank 0 on every lane (8-way bank conflict).
    assert not lds_access_no_block_carry([128 * lane for lane in range(32)], 16)
    # Broadcast of the same dword is conflict-free.
    assert lds_access_no_block_carry([0] * 32, 4)
    # Swizzled 32-bit stride-32B with XOR avoids conflicts across 16-lane half-wave.
    assert lds_access_no_block_carry(
        [128 * lane + 4 * (lane % 32) for lane in range(32)], 4
    )
    assert GFX1151_RESOURCE_CAPACITY.vgpr_granule == 24


def test_pick_bank_safe_vgpr_selects_or_raises() -> None:
    assert pick_bank_safe_vgpr(4, (8, 9, 10)) == 9
    with pytest.raises(ValueError, match="avoids VGPR bank"):
        pick_bank_safe_vgpr(4, (0, 8, 12))
