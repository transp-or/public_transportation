Validation, reports, and viewer bundles
=======================================

Use validation to compare modeled counts with observations. Reports and
viewer bundles package the fitted estimates and diagnostics for inspection.
The persisted-data entry points work from saved artifacts without refitting.

Validation and reports
----------------------

For the original all-row calibration problem, use
``validate_full_data_gravity_adequacy`` to verify that evaluating the fitted
parameters reproduces the saved means and free OD demand. When scoring a
holdout, slice observations, saved predictions, and metadata to the same
withheld rows before calling ``build_gravity_adequacy_report``.

Read totals together with row-wise errors: matching aggregate counts can
hide overprediction on some rows and underprediction on others. Use the
signed residuals for direction, MAE for typical absolute error, and RMSE
to give larger misses more weight. Holdout counts test prediction under
the chosen split; they are not direct observations of the OD matrix.

Use the in-memory writer when the fit and vectors are already loaded.
Use the persisted writer with completed manifests from the same run.
Preserve the full OD layout and the assignment, mapping, model, and source
revision identities when moving artifacts. See ``report.json`` for
diagnostic availability and ``full_od.csv`` and
``predicted_measurements.csv`` for row-level data.

.. autoclass:: public_transportation.inference.gravity.GravityValidationMetadata

.. autoclass:: public_transportation.inference.gravity.GravityAdequacyConfig

.. autoclass:: public_transportation.inference.gravity.GravityAdequacyReport

.. autofunction:: public_transportation.inference.gravity.build_gravity_adequacy_report

.. autofunction:: public_transportation.inference.gravity.validate_full_data_gravity_adequacy

.. autoclass:: public_transportation.inference.gravity.GravityDetailedReport

.. autofunction:: public_transportation.inference.gravity.write_gravity_detailed_report

.. autofunction:: public_transportation.inference.gravity.write_persisted_gravity_detailed_report

Viewer bundles
--------------

Open the directory that contains ``bundle_manifest.json``. The browser's
basic reports, OD explorer, and included map data are read-only. Stops with
matching measurement rows can be inspected from the map when the bundle
includes the required stop lookup.

An on-demand bundle stores a descriptor for a compatible sparse mapping
rather than precomputing a complete contribution table. To enable the
queries, start the local service with that bundle, its exact fit manifest
and its temporal-block mapping. The installed package includes the viewer
assets, so the command works from any directory:

.. code-block:: sh

   python -m public_transportation.inference.gravity.viewer_query_service \
     --bundle /path/to/bundle \
     --fit-manifest /path/to/fit-manifest.json \
     --mapping-artifact /path/to/temporal-mapping

Open ``http://127.0.0.1:8765/`` and select the bundle directory. Pass
``--rho`` if the bundle was produced with an explicit observation scale,
using exactly the fitted value. Path browsing also needs a compatible
prepared route-choice source supplied via ``--route-choice-query-factory``.
The service checks fit and mapping identities and verifies selected block
payloads before using them. It does not fit a model or compute a new
assignment.

Contributions explain the **modeled mean** for a measurement, not the
observed count. The raw linear-flow and modeled-mean contributions are
distinct; fixed offsets, additive terms and floor adjustments are kept
separate. An aggregate fixed offset cannot be assigned to individual OD
pairs without per-cell mapping information.

.. autoclass:: public_transportation.inference.gravity.GravityViewerBundle
   :members: iter_table, read_table, query_measurement_od_contributions, query_od_measurement_contributions

.. autofunction:: public_transportation.inference.gravity.write_gravity_viewer_bundle

.. autofunction:: public_transportation.inference.gravity.write_persisted_gravity_viewer_bundle

.. autofunction:: public_transportation.inference.gravity.read_gravity_viewer_bundle
