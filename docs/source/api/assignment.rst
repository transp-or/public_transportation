Assignment and measurement mapping
==================================

Assignment maps demand to network link flows. A measurement mapping then
aggregates those flows to the observed count channels. When routing is fixed,
a linear operator can be prepared once and reused across demand evaluations.

Assignment
----------

For repeated evaluations, prepare the scenario once and keep the demand
vector in the scenario's OD record order:

.. code-block:: python

   from public_transportation.assignment import AssignmentConfig
   from public_transportation.assignment.assign import assign, prepare_assignment
   from public_transportation.domain import Scenario

   scenario = Scenario.from_folder("path/to/scenario", strict=True)
   artifacts = prepare_assignment(scenario, AssignmentConfig())
   od = [record.flow for record in scenario.demand.records]
   result = assign(od, artifacts)
   link_flows = result.link_flow

Each OD value is a count of journeys in its departure interval. The output is
in the order of the time-expanded graph's links; one journey can traverse
multiple links. Route-choice dispersion and generalized costs are in
generalized minutes.

.. autoclass:: public_transportation.assignment.AssignmentConfig

.. autofunction:: public_transportation.assignment.assign.prepare_assignment

.. autofunction:: public_transportation.assignment.load_or_prepare_assignment

.. autofunction:: public_transportation.assignment.assign.assign

.. autofunction:: public_transportation.assignment.assign.assign_from_scenario

.. autoclass:: public_transportation.assignment.assign.AssignmentResult

Measurement mapping
-------------------

The operator's rows follow the observation aggregation, and its columns
follow the free OD cells. Under fixed routing, ``operator.jax_matvec(q)``
returns the raw flow attributable to free demand ``q``. Add
``operator.fixed_measurement_offset`` for the fixed-demand component.
The observation model, not the linear operator, applies measurement scales
and the mean floor. A fixed-routing NumPy archive is distinct from the
temporal-block artifacts used by the viewer's on-demand service.

.. autoclass:: public_transportation.measurement.mapping.AggregationSpec

.. autofunction:: public_transportation.measurement.aggregation_numpy.aggregate_link_flow_to_measurements

.. autofunction:: public_transportation.inference.assignment_adapter.build_assignment_inputs

.. autofunction:: public_transportation.inference.assignment_adapter.prepare_fixed_routing

.. autoclass:: public_transportation.inference.fixed_routing_measurement_operator.FixedRoutingMeasurementOperator

.. autofunction:: public_transportation.inference.fixed_routing_measurement_operator.prepare_fixed_routing_measurement_operator

.. autofunction:: public_transportation.inference.fixed_routing_measurement_operator.save_fixed_routing_measurement_operator

.. autofunction:: public_transportation.inference.fixed_routing_measurement_operator.load_fixed_routing_measurement_operator
