Model estimation
================

The gravity entry points fit demand against an assignment-backed
measurement model. The generic estimation engines instead take a
user-defined log-likelihood and, when needed, a prior.

Gravity models
--------------

Create the model specification and parameter layout, then build
``GravityObjectiveProblem`` from matching free-cell features, the
measurement operator, and row-aligned observations. Call
``estimate_gravity_model`` with the same compact OD layout and a raw parameter
vector in layout order. If the specification requires a calibration mask,
mark the rows the fit is allowed to use. Predictions are returned for
all rows, so held-out rows can be scored separately.

Use ``free_od_demand`` for forward operator products, ``active_od_demand``
for the prepared routing support, and ``full_od_demand`` when joining back
to the original OD table. Pair every vector with the corresponding index;
equal lengths alone do not establish alignment.

Both optimizers use the same final scaled-gradient acceptance test. The
scale for each raw parameter should reflect a typical magnitude in that
coordinate, and the objective scale should be in the units of the
minimized objective. Inspect ``success``, ``status``, and the reported
scaled gradient. A stopped fit can provide a diagnostic iterate or a
checkpoint, but its predictions are not evidence of convergence.

.. autoclass:: public_transportation.inference.gravity.GravityModelSpecification

.. autofunction:: public_transportation.inference.gravity.load_gravity_model_specification

.. autoclass:: public_transportation.inference.gravity.GravityObjectiveProblem

.. autoclass:: public_transportation.inference.gravity.GravityEstimatorConfig

.. autoclass:: public_transportation.inference.gravity.GravityExecutionPolicy

.. autofunction:: public_transportation.inference.gravity.estimate_gravity_model

.. autoclass:: public_transportation.inference.gravity.GravityEstimationResult

Generic likelihood and Bayesian estimation
------------------------------------------

.. autofunction:: public_transportation.estimation.maximum_likelihood.run_ml

.. autoclass:: public_transportation.estimation.maximum_likelihood.MLResult

.. autofunction:: public_transportation.estimation.bayesian.run_vi

.. autoclass:: public_transportation.estimation.bayesian.VIResult
