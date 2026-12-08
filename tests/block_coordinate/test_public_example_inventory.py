from __future__ import annotations

from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
EXAMPLES = ROOT / "docs/source/examples"

PUBLIC_EXAMPLE_APPLICABILITY = {
    "network_model": "loading_partitioning_and_missing_measurement_rejection",
    "simple_example_01": "complete_fixed_routing_block_map",
    "simple_example_02": "complete_regularized_fixed_routing_block_map",
    "geneva_gtfs": "structural_preflight_bounded_anytime_and_slow_sweep",
    "direct_scheduled_case_template": "direct_scheduled_checkpointed_prior_and_shared_feasibility_workflow",
}


def test_every_public_example_has_explicit_block_coordinate_applicability():
    discovered = {
        path.name
        for path in EXAMPLES.iterdir()
        if path.is_dir()
        and not path.name.startswith(".")
        and not path.name.startswith("__")
        # Git does not preserve empty directories from retired examples.
        and any(file.is_file() for file in path.rglob("*"))
    }
    assert discovered == set(PUBLIC_EXAMPLE_APPLICABILITY)
    assert all(PUBLIC_EXAMPLE_APPLICABILITY.values())
