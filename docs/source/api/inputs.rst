Scenario inputs and preprocessing
=================================

A scenario combines the timetable, stops, departure intervals, and
origin–destination demand. Preprocessing turns those inputs into reusable
indices and identifies cells that are structurally infeasible.

Scenario data
-------------

.. autoclass:: public_transportation.domain.Scenario
   :members: from_folder

.. autoclass:: public_transportation.domain.Timetable

.. autoclass:: public_transportation.domain.Stop

.. autoclass:: public_transportation.domain.TimeBin

.. autoclass:: public_transportation.domain.ODRecord

.. autoclass:: public_transportation.domain.ODDemand

.. autofunction:: public_transportation.domain.read_fixed_demand_csv

Preprocessing
-------------

.. autofunction:: public_transportation.preprocessing.build_canonical_timetable_index

.. autofunction:: public_transportation.preprocessing.run_structural_zero_preprocessing

.. autofunction:: public_transportation.inference.build_od_parameter_layout
