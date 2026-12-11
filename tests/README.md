# Deterministic tests

The release test suite must check correctness rather than the speed of the
machine on which it runs.

- Use an injected logical clock for deadlines, elapsed-time calculations,
  progress throttling and other time-dependent decisions. Test exact clock
  boundaries explicitly.
- Coordinate concurrent work with events, barriers or controlled futures,
  not sleeps or assumptions about thread completion order. A generous
  watchdog timeout may detect a hang; it must not be a performance target.
  Always release synchronization gates on failure.
- For periodic progress, explicitly drive the clock or keep the operation
  active until the expected notification is received. Do not require a
  particular number of real-time heartbeats during a finite computation.
- Fix random seeds and control simulated hardware capacity when testing
  resource-admission policies. Test legitimate variations in execution
  strategies against the same mathematical result.
- Compare numerical results with justified tolerances. Keep live hardware
  performance measurements separate from correctness assertions; comparisons
  against fixed, committed benchmark artifacts are reproducible.
- Do not use retries to make a flaky correctness test pass. Identify and
  remove the uncontrolled input or ordering assumption instead.
