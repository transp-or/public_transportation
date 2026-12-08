"""Full-data model-adequacy diagnostics for fitted gravity models."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any

import numpy as np
from scipy.special import gammaln, xlogy  # type: ignore[import-untyped]

from public_transportation.inference.block_coordinate._canonical import (
    canonical_json,
    fingerprint,
)
from public_transportation.inference.compact_od_assignment_layout import (
    CompactODAssignmentLayout,
)

from .estimator import GravityEstimationResult, gravity_model_fingerprint
from .objective import GravityObjectiveProblem, predict_gravity_measurements
from .specification import GravityModelSpecification


def _immutable(value: object, *, name: str, length: int) -> np.ndarray:
    array = np.array(value, copy=True)
    if array.ndim != 1 or array.size != length:
        raise ValueError(f"{name} must have shape ({length},).")
    array.setflags(write=False)
    return array


@dataclass(frozen=True, slots=True)
class GravityValidationMetadata:
    """Optional labels for counts, in exactly the observation-vector order.

    Supply the row count and a one-dimensional array of that length for each
    available label. Stop, line, direction, measurement type, and other
    identifiers describe count channels. ``observation_time`` labels a
    count timestamp and ``time_period`` its aggregation period; neither
    describes the departure interval of an OD cell.
    """

    num_measurements: int
    measurement_type: np.ndarray | None = None
    line: np.ndarray | None = None
    direction: np.ndarray | None = None
    stop: np.ndarray | None = None
    time_period: np.ndarray | None = None
    origin_zone: np.ndarray | None = None
    destination_zone: np.ndarray | None = None
    vehicle_journey: np.ndarray | None = None
    method_id: np.ndarray | None = None
    observation_time: np.ndarray | None = None

    def __post_init__(self) -> None:
        if self.num_measurements <= 0:
            raise ValueError("num_measurements must be positive.")
        for name in (
            "method_id",
            "measurement_type",
            "line",
            "direction",
            "stop",
            "observation_time",
            "time_period",
            "origin_zone",
            "destination_zone",
            "vehicle_journey",
        ):
            value = getattr(self, name)
            if value is not None:
                object.__setattr__(
                    self,
                    name,
                    _immutable(value, name=name, length=self.num_measurements),
                )

    def to_dict(self) -> dict[str, object]:
        """Return JSON-compatible, measurement-aligned metadata."""
        fields = (
            "method_id",
            "measurement_type",
            "line",
            "direction",
            "stop",
            "observation_time",
            "time_period",
            "origin_zone",
            "destination_zone",
            "vehicle_journey",
        )
        return {
            "num_measurements": self.num_measurements,
            **{
                name: None
                if (value := getattr(self, name)) is None
                else value.tolist()
                for name in fields
            },
        }

    @classmethod
    def from_dict(cls, payload: Mapping[str, object]) -> "GravityValidationMetadata":
        """Restore measurement metadata from JSON-compatible data."""
        if not isinstance(payload, Mapping):
            raise TypeError("gravity validation metadata payload must be a mapping.")
        if "num_measurements" not in payload:
            raise ValueError("gravity validation metadata is missing num_measurements.")
        raw_num_measurements = payload["num_measurements"]
        if isinstance(raw_num_measurements, bool):
            raise ValueError("num_measurements must be an integer.")
        try:
            numeric_num_measurements = float(raw_num_measurements)
        except (TypeError, ValueError) as error:
            raise ValueError("num_measurements must be an integer.") from error
        if not np.isfinite(numeric_num_measurements) or not numeric_num_measurements.is_integer():
            raise ValueError("num_measurements must be an integer.")
        num_measurements = int(numeric_num_measurements)
        fields = (
            "method_id",
            "measurement_type",
            "line",
            "direction",
            "stop",
            "observation_time",
            "time_period",
            "origin_zone",
            "destination_zone",
            "vehicle_journey",
        )
        values: dict[str, object] = {}
        for name in fields:
            value = payload.get(name)
            if value is None:
                values[name] = None
            elif isinstance(value, (str, bytes)):
                raise ValueError(f"metadata field {name!r} must be an array or null.")
            else:
                try:
                    values[name] = np.asarray(value)
                except (TypeError, ValueError) as error:
                    raise ValueError(
                        f"metadata field {name!r} must be an array or null."
                    ) from error
        return cls(num_measurements=num_measurements, **values)


@dataclass(frozen=True, slots=True)
class GravityAdequacyConfig:
    """Thresholds for descriptive count diagnostics.

    :param standardized_residual_thresholds: Ascending, unique positive
        cutoffs on absolute standardized residuals.
    :param systematic_group_mean_threshold: Positive cutoff on the magnitude
        of a group's mean standardized residual.
    :param journey_correlation_threshold: Cutoff in [0, 1] on the magnitude
        of within-journey adjacent residual correlation.
    """

    standardized_residual_thresholds: tuple[float, ...] = (2.0, 3.0)
    systematic_group_mean_threshold: float = 1.0
    journey_correlation_threshold: float = 0.5

    def __post_init__(self) -> None:
        thresholds = self.standardized_residual_thresholds
        if not thresholds or any(
            not np.isfinite(value) or value <= 0 for value in thresholds
        ):
            raise ValueError("residual thresholds must be finite and positive.")
        if tuple(sorted(set(thresholds))) != thresholds:
            raise ValueError("residual thresholds must be unique and ascending.")
        if self.systematic_group_mean_threshold <= 0:
            raise ValueError("systematic_group_mean_threshold must be positive.")
        if not 0 <= self.journey_correlation_threshold <= 1:
            raise ValueError("journey_correlation_threshold must lie in [0, 1].")


@dataclass(frozen=True, slots=True)
class GravityGroupedResidualSummary:
    grouping: str
    label: str
    measurements: int
    observed_total: float
    modeled_total: float
    mean_residual: float
    mae: float
    rmse: float
    weighted_rmse: float
    mean_standardized_residual: float
    maximum_absolute_standardized_residual: float


@dataclass(frozen=True, slots=True)
class GravityJourneyCorrelationSummary:
    journey: str
    measurements: int
    adjacent_residual_correlation: float | None


@dataclass(frozen=True, slots=True)
class GravityAdequacyFindings:
    demand_restriction_pattern: bool
    possible_routing_or_timing_pattern: bool
    isolated_suspect_observations: bool
    systematic_overdispersion: bool
    messages: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class GravityAdequacyReport:
    """Diagnostics for the measurement rows supplied by the caller.

    Residuals retain observation order and are observed minus modeled;
    positive values mean underprediction. The historical field
    ``standardized_nb_residual`` uses the chosen likelihood's variance
    for both Poisson and negative-binomial models. MAE, RMSE, and weighted
    RMSE have count units; weighted RMSE uses normalized inverse-variance
    weights. Negative-binomial deviance is absent for a Poisson request.

    Grouped and journey summaries depend on the supplied labels. Threshold
    flags are screening diagnostics; count agreement alone does not
    establish the reliability of individual OD estimates.
    """

    schema_version: int
    model_fingerprint: str
    report_fingerprint: str
    measurements: int
    observed_total: float
    modeled_total: float
    negative_binomial_deviance: float | None
    poisson_deviance: float
    mae: float
    rmse: float
    weighted_rmse: float
    residual: np.ndarray
    standardized_nb_residual: np.ndarray
    threshold_counts: tuple[tuple[float, int, float], ...]
    observed_predicted_quantiles: tuple[tuple[float, float, float], ...]
    grouped_summaries: tuple[GravityGroupedResidualSummary, ...]
    journey_correlations: tuple[GravityJourneyCorrelationSummary, ...]
    findings: GravityAdequacyFindings
    specification_fingerprint: str = ""
    model_specification: dict[str, object] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.schema_version != 1:
            raise ValueError("unsupported gravity adequacy schema version.")
        for name in ("residual", "standardized_nb_residual"):
            value = np.array(getattr(self, name), copy=True)
            value.setflags(write=False)
            object.__setattr__(self, name, value)
        if not isinstance(self.specification_fingerprint, str):
            raise ValueError("specification_fingerprint must be a string.")
        if not isinstance(self.model_specification, dict):
            raise ValueError("model_specification must be a dictionary.")
        object.__setattr__(
            self,
            "model_specification",
            dict(self.model_specification),
        )


def _nb_logpmf(y: np.ndarray, mu: np.ndarray, dispersion: float) -> np.ndarray:
    return (
        gammaln(y + dispersion)
        - gammaln(dispersion)
        - gammaln(y + 1)
        - dispersion * np.log1p(mu / dispersion)
        + xlogy(y, mu)
        - xlogy(y, dispersion + mu)
    )


def _poisson_deviance(observed: np.ndarray, modeled: np.ndarray) -> float:
    return float(
        max(
            0.0,
            2
            * np.sum(
                xlogy(observed, observed / modeled) - (observed - modeled)
            ),
        )
    )


def _negative_binomial_deviance(
    observed: np.ndarray, modeled: np.ndarray, dispersion: float
) -> float:
    saturated_mean = np.maximum(observed, np.finfo(modeled.dtype).tiny)
    return float(max(0.0, 2 * np.sum(
        _nb_logpmf(observed, saturated_mean, dispersion)
        - _nb_logpmf(observed, modeled, dispersion)
    )))


def _summary(
    grouping: str,
    label: str,
    indices: np.ndarray,
    observed: np.ndarray,
    modeled: np.ndarray,
    residual: np.ndarray,
    standardized: np.ndarray,
    variance: np.ndarray,
) -> GravityGroupedResidualSummary:
    local_residual = residual[indices]
    weights = 1 / variance[indices]
    return GravityGroupedResidualSummary(
        grouping,
        label,
        int(indices.size),
        float(np.sum(observed[indices])),
        float(np.sum(modeled[indices])),
        float(np.mean(local_residual)),
        float(np.mean(np.abs(local_residual))),
        float(np.sqrt(np.mean(local_residual**2))),
        float(np.sqrt(np.sum(weights * local_residual**2) / np.sum(weights))),
        float(np.mean(standardized[indices])),
        float(np.max(np.abs(standardized[indices]), initial=0.0)),
    )


def _groups(
    metadata: GravityValidationMetadata,
    observed: np.ndarray,
    modeled: np.ndarray,
    residual: np.ndarray,
    standardized: np.ndarray,
    variance: np.ndarray,
) -> tuple[GravityGroupedResidualSummary, ...]:
    summaries = []
    for name in (
        "method_id",
        "measurement_type",
        "line",
        "direction",
        "stop",
        "time_period",
        "origin_zone",
        "destination_zone",
    ):
        labels = getattr(metadata, name)
        if labels is None:
            continue
        for label in sorted(np.unique(labels).tolist(), key=str):
            indices = np.flatnonzero(labels == label)
            summaries.append(
                _summary(
                    name,
                    str(label),
                    indices,
                    observed,
                    modeled,
                    residual,
                    standardized,
                    variance,
                )
            )
    return tuple(summaries)


def _journeys(
    labels: np.ndarray | None, standardized: np.ndarray
) -> tuple[GravityJourneyCorrelationSummary, ...]:
    if labels is None:
        return ()
    result = []
    for label in sorted(np.unique(labels).tolist(), key=str):
        values = standardized[labels == label]
        correlation = None
        if values.size >= 3 and np.std(values[:-1]) > 0 and np.std(values[1:]) > 0:
            correlation = float(np.corrcoef(values[:-1], values[1:])[0, 1])
        result.append(
            GravityJourneyCorrelationSummary(str(label), int(values.size), correlation)
        )
    return tuple(result)


def build_gravity_adequacy_report(
    *,
    observations: object,
    modeled: object,
    model_fingerprint: str = "",
    likelihood: str = "negative_binomial",
    dispersion: float | None = None,
    metadata: GravityValidationMetadata | None = None,
    config: GravityAdequacyConfig = GravityAdequacyConfig(),
    specification: GravityModelSpecification | None = None,
) -> GravityAdequacyReport:
    """Build adequacy diagnostics from already computed observations and means.

    :param observations: Nonempty one-dimensional vector of finite,
        nonnegative observed counts.
    :param modeled: Finite, strictly positive means in the same units,
        order and shape as the observed counts.
    :param model_fingerprint: Optional identity to carry into the report.
    :param likelihood: ``poisson`` or ``negative_binomial``; determines
        the variance used for standardization and weighting.
    :param dispersion: Positive finite negative-binomial size parameter,
        required for that likelihood. Its variance is the mean plus the
        squared mean divided by size.
    :param metadata: Optional measurement labels for grouping and journey diagnostics.
    :param config: Thresholds for residual and correlation findings.
    :param specification: Optional model specification to record as provenance.
    :return: Descriptive diagnostics, including signed residuals, deviances,
        and optional group and journey summaries.
    :raises ValueError: If the inputs, likelihood, or dispersion are invalid.

    The function neither runs assignment nor chooses which rows to score.
    For holdout validation, pass only the withheld rows and their matching
    labels; passing the calibration rows measures in-sample fit.
    """
    observed = np.asarray(observations, dtype=np.float64)
    modeled_array = np.asarray(modeled, dtype=np.float64)
    if observed.ndim != 1 or modeled_array.shape != observed.shape:
        raise ValueError("observations and modeled must be aligned one-dimensional vectors.")
    if observed.size == 0:
        raise ValueError("observations must not be empty.")
    if np.any(~np.isfinite(observed)) or np.any(observed < 0.0):
        raise ValueError("observations must be finite and non-negative.")
    if np.any(~np.isfinite(modeled_array)) or np.any(modeled_array <= 0.0):
        raise ValueError("modeled measurements must be finite and strictly positive.")

    selected_metadata = metadata or GravityValidationMetadata(observed.size)
    if selected_metadata.num_measurements != observed.size:
        raise ValueError("validation metadata has the wrong measurement dimension.")
    try:
        likelihood_value = str(likelihood.value)
    except AttributeError:
        likelihood_value = str(likelihood)
    if likelihood_value == "poisson":
        resolved_dispersion = None
        variance = modeled_array
    elif likelihood_value == "negative_binomial":
        if dispersion is None or not np.isfinite(dispersion) or dispersion <= 0:
            raise ValueError("negative-binomial adequacy requires positive dispersion.")
        resolved_dispersion = float(dispersion)
        variance = modeled_array + modeled_array**2 / resolved_dispersion
    else:
        raise ValueError(f"unsupported likelihood {likelihood_value!r}.")
    residual = observed - modeled_array
    standardized = residual / np.sqrt(variance)
    poisson_deviance = _poisson_deviance(observed, modeled_array)
    nb_deviance = (
        None
        if resolved_dispersion is None
        else _negative_binomial_deviance(observed, modeled_array, resolved_dispersion)
    )
    weights = 1 / variance
    grouped = _groups(
        selected_metadata,
        observed,
        modeled_array,
        residual,
        standardized,
        variance,
    )
    journeys = _journeys(selected_metadata.vehicle_journey, standardized)
    threshold_counts = tuple(
        (
            threshold,
            int(np.count_nonzero(np.abs(standardized) > threshold)),
            float(np.mean(np.abs(standardized) > threshold)),
        )
        for threshold in config.standardized_residual_thresholds
    )
    quantiles = tuple(
        (float(q), float(np.quantile(observed, q)), float(np.quantile(modeled_array, q)))
        for q in (0.0, 0.25, 0.5, 0.75, 1.0)
    )
    systematic_groups = tuple(
        item
        for item in grouped
        if abs(item.mean_standardized_residual)
        >= config.systematic_group_mean_threshold
    )
    coherent_journeys = tuple(
        item
        for item in journeys
        if item.adjacent_residual_correlation is not None
        and abs(item.adjacent_residual_correlation)
        >= config.journey_correlation_threshold
    )
    isolated = bool(
        threshold_counts[-1][1] > 0
        and threshold_counts[-1][2] < 0.05
        and not systematic_groups
    )
    overdispersion = bool(
        nb_deviance is not None
        and poisson_deviance > 1.25 * max(nb_deviance, 1e-12)
    )
    messages = []
    if systematic_groups:
        messages.append(
            "Systematic grouped residuals may be explainable by gravity-demand restrictions."
        )
    if coherent_journeys:
        messages.append(
            "Coherent within-journey residuals may indicate routing or timing discrepancies."
        )
    if isolated:
        messages.append("A small number of isolated observations are suspect.")
    if overdispersion:
        messages.append("Poisson variation is insufficient relative to the NB model.")
    if not messages:
        messages.append("No configured structural discrepancy flag was triggered.")
    findings = GravityAdequacyFindings(
        bool(systematic_groups),
        bool(coherent_journeys),
        isolated,
        overdispersion,
        tuple(messages),
    )
    report_payload: dict[str, Any] = {
        "schema_version": 1,
        "model_fingerprint": model_fingerprint,
        "observed": observed,
        "modeled": modeled_array,
        "likelihood": likelihood_value,
        "dispersion": resolved_dispersion,
        "metadata": {
            name: getattr(selected_metadata, name)
            for name in selected_metadata.__dataclass_fields__
        },
        "config": config,
    }
    specification_fingerprint = "" if specification is None else specification.fingerprint
    model_specification = {} if specification is None else specification.to_dict()
    report_payload["specification_fingerprint"] = specification_fingerprint
    report_payload["model_specification"] = model_specification
    return GravityAdequacyReport(
        1,
        model_fingerprint,
        fingerprint(report_payload),
        observed.size,
        float(np.sum(observed)),
        float(np.sum(modeled_array)),
        nb_deviance,
        poisson_deviance,
        float(np.mean(np.abs(residual))),
        float(np.sqrt(np.mean(residual**2))),
        float(np.sqrt(np.sum(weights * residual**2) / np.sum(weights))),
        residual,
        standardized,
        threshold_counts,
        quantiles,
        grouped,
        journeys,
        findings,
        specification_fingerprint,
        model_specification,
    )


def _result_specification(
    result: GravityEstimationResult,
    specification: GravityModelSpecification,
) -> None:
    """Require a fitted result to carry the exact problem specification."""
    raw = result.model_specification
    if raw is None or not isinstance(raw, Mapping):
        raise ValueError(
            "gravity result is missing model_specification; regenerate the fit "
            "with a package version that persists the exact specification."
        )
    try:
        parsed = GravityModelSpecification.from_dict(dict(raw))
    except (TypeError, ValueError) as error:
        raise ValueError("gravity result model_specification is invalid.") from error
    serialized = parsed.to_dict()
    expected = specification.to_dict()
    if (
        canonical_json(serialized) != canonical_json(expected)
        or canonical_json(dict(raw)) != canonical_json(expected)
    ):
        raise ValueError(
            "gravity result model_specification differs from the validation problem."
        )
    if result.specification_fingerprint != specification.fingerprint:
        raise ValueError(
            "gravity result specification_fingerprint differs from the validation "
            "problem specification."
        )
    if parsed.fingerprint != result.specification_fingerprint:
        raise ValueError(
            "gravity result specification_fingerprint does not match its "
            "serialized model_specification."
        )


def validate_full_data_gravity_adequacy(
    *,
    result: GravityEstimationResult,
    problem: GravityObjectiveProblem,
    compact_layout: CompactODAssignmentLayout,
    metadata: GravityValidationMetadata | None = None,
    config: GravityAdequacyConfig = GravityAdequacyConfig(),
) -> GravityAdequacyReport:
    """Recompute predictions for the original all-measurement calibration problem.

    :param result: Fitted result with the original model and operator identity.
    :param problem: Matching objective inputs, with every count row in calibration.
    :param compact_layout: Matching compact OD layout.
    :param metadata: Optional labels aligned with measurement rows.
    :param config: Thresholds for the returned count diagnostics.
    :return: Full-data calibration report after agreement with the saved
        prediction and free-demand vectors has been checked.
    :raises ValueError: If the mask, model, or operator identity does not match.
    :raises AssertionError: If recomputed predictions or demand disagree beyond
        the numerical tolerance.

    The function evaluates the supplied fit without optimizing it. For a
    holdout score use the withheld vectors with ``build_gravity_adequacy_report``.
    """
    mask = problem.calibration_mask
    assert mask is not None
    if not np.all(mask):
        raise ValueError(
            "full-data adequacy requires every measurement in calibration."
        )
    if result.model_fingerprint != gravity_model_fingerprint(problem, compact_layout):
        raise ValueError("gravity result and validation problem fingerprints differ.")
    expected_operator_artifact = getattr(problem.operator, "artifact_fingerprint", None)
    if (
        expected_operator_artifact is not None
        and result.direct_operator_artifact_fingerprint
        and str(expected_operator_artifact)
        != result.direct_operator_artifact_fingerprint
    ):
        raise ValueError(
            "gravity result and validation problem use different "
            "estimation_assignment_mapping artifacts."
        )
    specification = problem.parameter_layout.specification
    _result_specification(result, specification)
    predicted, demand = predict_gravity_measurements(
        result.raw_parameters, problem=problem
    )
    modeled = np.asarray(predicted, dtype=np.float64)
    tolerance = 5.0e-6 if problem.features.dtype == np.dtype(np.float32) else 1.0e-8
    np.testing.assert_allclose(
        modeled, result.predicted_measurements, rtol=tolerance, atol=tolerance
    )
    np.testing.assert_allclose(
        demand, result.free_od_demand, rtol=tolerance, atol=tolerance
    )
    observed = np.asarray(problem.observations, dtype=np.float64)
    selected_metadata = metadata or GravityValidationMetadata(observed.size)
    names = tuple(str(name) for name in result.parameter_names)
    if problem.likelihood.value == "poisson":
        dispersion = None
    else:
        try:
            dispersion = float(result.physical_parameters[names.index("dispersion")])
        except (ValueError, IndexError):
            dispersion = float(result.physical_parameters[2])
    return build_gravity_adequacy_report(
        observations=observed,
        modeled=modeled,
        model_fingerprint=result.model_fingerprint,
        likelihood=problem.likelihood.value,
        dispersion=dispersion,
        metadata=selected_metadata,
        config=config,
        specification=specification,
    )
