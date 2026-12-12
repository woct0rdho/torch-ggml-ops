"""Shared validation and arithmetic for backward work-group mappings."""

_U32_MAX = 0xFFFFFFFF


def work_group_mapping_shift(mapping: int) -> int:
    """Return the shift used to decode a power-of-two mapping lane."""
    if not (0 < mapping <= _U32_MAX):
        raise ValueError(f"work-group mapping must be in 1..{_U32_MAX}, got {mapping}")
    if mapping & (mapping - 1):
        raise ValueError(f"work-group mapping must be a power of two, got {mapping}")
    return mapping.bit_length() - 1


def mapped_m_tile_count(m_tiles: int, mapping: int) -> int:
    """Return the outer M-tile count after applying a work-group mapping."""
    work_group_mapping_shift(mapping)
    if m_tiles <= 0:
        raise ValueError(f"m_tiles must be positive, got {m_tiles}")
    if m_tiles % mapping != 0:
        raise ValueError(
            f"m_tiles ({m_tiles}) must be divisible by work-group mapping ({mapping})"
        )
    return m_tiles // mapping


def mapped_grid_extent(tile_count: int, mapping: int) -> int:
    """Return a mapping-expanded grid extent that fits HIP's u32 grid ABI."""
    work_group_mapping_shift(mapping)
    if tile_count <= 0:
        raise ValueError(f"tile_count must be positive, got {tile_count}")
    result = tile_count * mapping
    if result > _U32_MAX:
        raise ValueError(f"mapped grid extent {result} exceeds u32 range")
    return result


def mapped_route_stride(split_factor: int, mapping: int) -> int:
    """Return the M-task stride after composing route split and WGM."""
    work_group_mapping_shift(mapping)
    if split_factor <= 0:
        raise ValueError(f"split_factor must be positive, got {split_factor}")
    result = split_factor * mapping
    if result > _U32_MAX:
        raise ValueError(f"mapped route stride {result} exceeds u32 range")
    return result
