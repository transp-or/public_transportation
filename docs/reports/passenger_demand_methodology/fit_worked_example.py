"""Fit the methodology report's two-row example and print its results as JSON."""

from __future__ import annotations

import json
from math import log

import jax
import jax.numpy as jnp
import numpy as np

from public_transportation.inference.compact_od_assignment_layout import (
    CompactODAssignmentLayout,
)
from public_transportation.inference.fixed_routing_measurement_operator import (
    FixedRoutingMeasurementOperator,
    MeasurementOperatorMetrics,
)
from public_transportation.inference.gravity import (
    GravityComponentSpecification,
    GravityEstimatorConfig,
    GravityExecutionPolicy,
    GravityFeatures,
    GravityLikelihood,
    GravityLikelihoodSpecification,
    GravityModelSpecification,
    GravityObjectiveProblem,
    GravityParameterLayout,
    estimate_gravity_model,
    validate_full_data_gravity_adequacy,
)


@jax.enable_x64()
def fit_example() -> dict[str, object]:
    """Estimate one destination contrast with a supplied assignment response."""
    layout = CompactODAssignmentLayout(
        num_od_total=3,
        active_full_indices=(0, 1, 2),
        removed_zero_full_indices=(),
        full_to_compact=(0, 1, 2),
        free_full_indices=(0, 1),
        free_compact_indices=(0, 1),
        free_baseline_values=(60.0, 60.0),
        fixed_compact_indices=(2,),
        fixed_compact_values=(8.0,),
    )
    features = GravityFeatures(
        canonical_od_index=np.array([0, 1]),
        origin_index=np.array([0, 0]),
        destination_index=np.array([0, 1]),
        departure_time_index=np.array([0, 0]),
        origin_time_group_index=np.array([0, 0]),
        journey_time=np.array([10.0, 10.0]),
        transfer_count=np.array([0, 0]),
        structural_feasible=np.array([True, True]),
        origin_time_totals=np.array([120.0]),
        destination_attractiveness=np.ones(2),
        num_origins=1,
        num_destinations=2,
        num_departure_times=1,
        od_layout_fingerprint=layout.fingerprint,
    )
    matrix = jnp.array([[0.75, 1.0], [1.0, 0.0]], dtype=jnp.float64)
    operator = FixedRoutingMeasurementOperator(
        matrix=matrix,
        fixed_measurement_offset=jnp.array([8.0, 0.0], dtype=jnp.float64),
        representation="dense",
        num_active_od=3,
        num_free_od=2,
        num_measurements=2,
        od_layout_fingerprint=layout.fingerprint,
        compact_layout_fingerprint=layout.fingerprint,
        assignment_fingerprint="worked-example-supplied-assignment",
        graph_fingerprint="worked-example-illustrative-network",
        mapping_fingerprint="worked-example-two-event-rows",
        theta=1.0,
        dtype=str(matrix.dtype),
        metrics=MeasurementOperatorMetrics(
            construction_seconds=0.0,
            dense_bytes=matrix.nbytes,
            stored_bytes=matrix.nbytes,
            peak_construction_bytes=0,
            nonzero_entries=3,
            total_entries=4,
            density=0.75,
            chunk_size=2,
        ),
    )
    specification = GravityModelSpecification(
        model_name="worked_example",
        likelihood=GravityLikelihoodSpecification(family="poisson"),
        components=(
            GravityComponentSpecification(
                "journey_time", "fixed", "fixed", fixed_value=1.0
            ),
            GravityComponentSpecification(
                "transfer", "fixed", "fixed", fixed_value=1.0
            ),
            GravityComponentSpecification("dispersion", "none", "fixed"),
            GravityComponentSpecification(
                "destination_attractiveness",
                "destination",
                "additive",
                grouping="destination_index",
                group_count=2,
                constraint="reference",
                reference_category=1,
                source="feature_cache",
            ),
        ),
    )
    parameters = GravityParameterLayout(specification)
    observations = np.array([100.0, 70.0])
    problem = GravityObjectiveProblem(
        features=features,
        parameter_layout=parameters,
        operator=operator,
        observations=observations,
        likelihood=GravityLikelihood.POISSON,
        rho=0.9,
    )
    result = estimate_gravity_model(
        problem=problem,
        compact_layout=layout,
        initial_raw_parameters=np.array([log(2.0)]),
        config=GravityEstimatorConfig(
            optimizer="scipy",
            gradient_tolerance=1e-7,
            objective_tolerance=1e-13,
        ),
        execution=GravityExecutionPolicy(gradient_strategy="adjoint"),
    )
    if not result.success:
        raise RuntimeError(
            f"Worked example did not converge: {result.message}; "
            f"scaled gradient {result.scaled_gradient_inf_norm}"
        )
    adequacy = validate_full_data_gravity_adequacy(
        result=result, problem=problem, compact_layout=layout
    )

    return {
        "status": result.status,
        "optimizer": result.optimizer,
        "parameters": dict(
            zip(
                result.parameter_names, result.physical_parameters.tolist(), strict=True
            )
        ),
        "full_od_demand": result.full_od_demand.tolist(),
        "observed": observations.tolist(),
        "modeled": result.predicted_measurements.tolist(),
        "residual": adequacy.residual.tolist(),
        "poisson_deviance": adequacy.poisson_deviance,
        "scaled_gradient_inf_norm": result.scaled_gradient_inf_norm,
    }


if __name__ == "__main__":
    print(json.dumps(fit_example(), indent=2))
