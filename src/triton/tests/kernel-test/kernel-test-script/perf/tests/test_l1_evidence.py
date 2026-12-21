from __future__ import annotations

from perf.l1_evidence import FORMAL_KERNEL_COUNT, _formal_inventory


def test_formal_inventory_is_derived_from_progress_rows() -> None:
    inventory = _formal_inventory()

    assert len(inventory) == FORMAL_KERNEL_COUNT == 179
    assert len({row["kernel_id"] for row in inventory}) == FORMAL_KERNEL_COUNT
    shared = next(row for row in inventory if row["kernel_id"] == "mul_rows_group_mat_kernel_f32")
    assert shared["source"] == "cudamatrix/vec_rowcol.py"
    assert shared["duplicate_sources"] == "cudamatrix/activation_diff.py"
