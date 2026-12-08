# Release notes

## 1.0.0

This release documents and packages the workflow for preparing scheduled
transit data, estimating origin–destination demand from passenger counts, and
validating and inspecting the resulting estimates.

- **Estimation.** Fit scheduled, fixed-routing gravity models with Poisson or
  negative-binomial count likelihoods. Reuse the sparse linear measurement
  mapping across compatible fits, including models with fixed OD cells.
  Biogeme TR-BFGS is the default gravity optimizer; SciPy L-BFGS-B remains
  available.
- **Validation.** Inspect observed and modeled counts, residuals and
  likelihood-based fit metrics. Grouped holdout re-estimation and local
  identifiability diagnostics help distinguish predictive count fit from
  the reliability of individual OD estimates.
- **Viewer.** Standard pip installations include the HTML and JavaScript.
  The local viewer service serves both the page and the on-demand queries.
  Explore departure-time demand, inspect the OD contributors to measured
  rows using the saved sparse mapping, and highlight modeled paths when a
  compatible prepared route-choice source is available.
- **Documentation.** The Sphinx site includes a quick start, user guides
  and a curated API reference. The methodology report includes a runnable
  fit, and the public Geneva tram walkthrough covers data preparation, model
  comparison, validation and viewer use.

### Compatibility

- Python 3.12–3.15 is supported; JAX and jaxlib are pinned to 0.12.1.
  Installation requires a compatible jaxlib distribution for the platform.
- Existing bundles, mappings, and checkpoints remain subject to their
  format, revision, identity, and integrity checks. Use the
  [viewer guide](guides/gravity_viewer_guide.md) to check bundle compatibility
  before reusing an older bundle.
- The experimental all-OD post-fit route-flow and OD-to-section exports are
  outside the 1.0.0 API. Measured-row OD contributions remain available in
  both query directions when supported by the supplied mapping.

## Development history

The following entries preserve the detailed development record.

### Provenance-aware measurement residual analysis

- Added fit-integrated observed-versus-modelled diagnostics with explicit raw,
  relative, Pearson, and Poisson/negative-binomial deviance residual
  conventions; supplied-likelihood variance handling; all requested line,
  direction, stop, time, destination, measurement-type, method, and journey
  groupings; deterministic vehicle-journey bootstrap confidence intervals;
  journey-sequence and boarding/alighting-balance diagnostics; conservative
  candidate-pattern detection; and advisory data-audit/model-review
  suggestions. Reports retain the historical residual files and add
  `residual_analysis.json`, rich grouped and journey tables, suggestions, and
  a provenance manifest. The analysis never modifies data, fitted parameters,
  calibration masks, or routing artifacts and explicitly remains in-sample.

### Desired-departure response averaging

- Added supply-independent uniform-midpoint sampling of desired passenger
  departure times, completed-journey feasibility conditioning, deterministic
  weighted path/response merging, controlled infeasibility reasons, sampling
  preflight and convergence reports, pre-estimation observation diagnostics,
  advisory recommendations, structured progress, and phase-specific persistent
  invalidation. The legacy one-representative-departure mode remains available
  only as an explicitly low-fidelity comparison.

### Composable reduced-dimensional demand family

- Added a resolved specification with independently selectable production,
  attraction, impedance, low-rank interaction, and Poisson/NB/ZIP/ZINB blocks;
  deterministic named layouts and warm starts; generic hierarchical grouping;
  and evidence-versus-assumption diagnostics. The former minimal gravity API
  remains available as the reproducibility baseline.

### Reduced-OD numerical and model-admission hardening

- Likelihood comparison now accepts separate Poisson and negative-binomial fit
  configurations, resolves optional named bounds against canonical raw
  parameter names, records resolved layouts and bounds, and emits structured
  compilation, optimization, checkpoint, deadline, and scenario progress.
- Added an explicit float64-required precision contract with compiled dtype and
  objective-scale tolerance-resolution diagnostics. Float32 demotion cannot
  silently satisfy an unrepresentable L-BFGS-B function tolerance.
- Separated raw optimizer termination from finite projected-gradient numerical
  convergence and caller-controlled scientific admission, while preserving
  SciPy status and messages.
- Added transformed parameter, compact origin-period production, bounds, MAP
  contribution, symmetric Hessian, rank, condition, and named weak-direction
  diagnostics.
- Added reusable Poisson/negative-binomial comparison and deterministic prior
  sensitivity utilities that operate on one prepared compact problem.
- Split preprocessing configuration identities by phase. Model-only changes
  reuse timetable, journey choices, measurement response, equivalence, and the
  reduced response operator; production changes rebuild only dependent compact
  features, while journey-policy changes reuse the timetable and rebuild
  downstream phases.
- Added throttled structured progress inside the journey-query loop.

- Added progressive-fidelity gravity objective and gradient evaluation with a
  validated 1--100 effort contract, deterministic nested stratified shard
  selection, Horvitz--Thompson additive-count expansion, matching sampled
  adjoints, replicate-group quality estimates, measurement coverage, reusable
  control-variate anchors, atomic checkpoints, progress, deadlines, and exact
  deterministic resume. Effort 100 preserves the established exact adjoint
  API. A public benchmark documents improving accuracy but no speed advantage
  on a small dense problem, where fixed dispatch overhead dominates.

### Measurement models and execution diagnostics

- Added an optional journey-level latent-class measurement equation for
  aggregate boarding/alighting counts. Independent journey classes are
  marginalized into a probability-weighted positive flow effect while the
  configured Poisson or negative-binomial count likelihood remains the sole
  count likelihood. Stable bounded logits/effects, reference-class scale
  identification, gradients, fit/checkpoint fingerprints, result provenance,
  and reuse-only prepared-artifact compatibility are covered by deterministic
  float32 tests and documentation.

- Added a generic hierarchical progress contract for long-running phases. Flat
  progress fields remain backward compatible while reporters can now expose
  nested work stacks, active/queued units and workers, weighted progress,
  robust ETA intervals and confidence, phase/job clocks, checkpoint reuse and
  deadline margins. The contract is integrated into scheduled routing, gravity
  and block-coordinate estimation, and structural-zero preprocessing. These
  fields are reporting metadata only and do not alter numerical identities or
  artifact fingerprints.

- Separated support-discovery workers from numerical shard-construction workers
  while preserving the legacy default (`support_workers` inherits `workers`).
  Added per-destination-group timing records, worker/cache/memory diagnostics,
  nested destination-group/origin-chunk progress and weighted ETA reporting,
  and an isolated JSON profile/pilot utility. Profiling is observational and
  cannot change support sets, numerical values, checkpoints, scheduling, or
  computational fingerprints.

- The progressive-fidelity guide now records the 2026-08-05 full-network
  stochastic-gravity validation. Sequential streaming reduced internal peak
  RSS from 98.67 GiB exact to about 8.5 GiB, validating the memory bound, but
  uniform persisted-shard sampling did not provide an optimization-quality
  tradeoff: 10% effort had 19.2% relative gradient error, while 25% effort was
  slower than exact and still had 17.2% gradient error. Sub-100% uniform
  evaluation remains an experimental diagnostic capability; quality indicators
  are not error bounds.

### Parallel partial-routing foundation

- Added versioned execution contracts for routing work units, microshard plans,
  fixed batches, and selected-work plans.
- Added non-invasive per-batch instrumentation for the existing exact sharded
  operator.
- Added metadata-only routing cost estimation and deterministic balanced
  microshard planning. The active numerical backend is unchanged.
- Added a persistent public routing worker pool, reusable fixed-shape partial
  forward/reverse kernels, and cost-prioritized dynamic batch scheduling as a
  comparison backend. Production gravity execution remains unchanged pending
  the exact-equivalence performance gate.
- Added the formal parallel-exact promotion gate and a complete gravity adjoint
  adapter. The public gate passes numerical equivalence and eight-lane usage but
  retains the established backend because its measured 1.010 speedup is below
  the required 1.10 threshold.
- Added deterministic fixed-budget nested partial selection, matched weighted
  parallel forward/reverse products, and bounded prepared-batch retention. The
  public partial gate passes from 10% through 75% effort; the feature remains
  experimental and the established backend remains mandatory at 100%.
- Added strict, serializable exact gravity anchors and delta-demand
  control-variate evaluation. The public benchmark reduces 25%-effort gradient
  error from 8.31% to 0.60% while remaining 2.26 times faster than exact.

- Formalized a common gravity measurement-operator protocol and replaced the
  sharded operator's production Python graph traversal with reusable
  fixed-shape compiled forward, reverse, and multi-right-hand-side kernels over
  persisted routing probabilities. Added bounded shard execution batches,
  structured product progress, predictive deadlines and cancellation, detailed
  timing/residency metrics, estimator deadline propagation, a phase-bounded
  public gravity preflight, and a scalable synthetic operator benchmark. Added
  a conservative first-batch deadline estimate, an atomic run-manifest writer,
  and a shared durable JSONL sink for operator and optimizer progress.
- Added bounded concurrent dispatch of independent compiled routing-shard
  products. CPU, shard-count, and in-flight routing-byte ceilings constrain the
  worker count, while canonical ordered accumulation preserves deterministic
  forward, reverse, and matmat results. Whole-product deadline projection now
  stops after a measured wave when all remaining work cannot finish. Public
  8,192-node measurements improved warm forward throughput by 2.01 times with
  eight workers; aggregate scan batching and vectorized-group loading remain
  benchmarked alternatives.

### Structural-zero preprocessing progress

- Added immutable structured progress events and optional callbacks across
  scenario loading, topology construction, destination profiles, cell
  classification, fixed-demand reconciliation, artifact rendering, atomic
  writes, and completion. Large loops use bounded count/time throttling.
- Added an optional context-managed `tqdm` adapter that renders one phase at a
  time on stderr, plus `--progress`/`--no-progress` support in the documented
  structural-zero example CLI. Library behavior remains silent by default.

### Reduced-dimensional gravity demand

- Added immutable, fingerprinted sparse cell-level gravity features with exact
  compact-layout validation, prepared production totals, fixed attractiveness
  offsets, and eager shape/index/finite-value validation.
- Added the minimal declarative gravity specification and explicit three-value
  parameter layout with stable positive transformations.
- Added a JAX masked grouped-softmax demand generator that preserves structural
  zeros and origin-time totals without a dense OD-time tensor, plus a NumPy
  testing reference.
- Connected gravity demand to existing dense and BCOO fixed-routing measurement
  operators, including fixed positive-demand offsets and compact-layout checks.
- Added Poisson and shared mean/dispersion negative-binomial objectives with
  calibration-mask decomposition, plus batched-forward and adjoint JAX gradient
  strategies verified against direct differentiation and finite differences.
- Added the minimal checkpointed L-BFGS gravity estimator with immutable full-OD
  results, exact model fingerprints, clean iteration-boundary deadlines, and
  compatible resume.
- Added bounded automatic batched-forward/adjoint preflight with separate JAX
  tracing, lowering, compilation, first-execution, and warm-execution metrics,
  plus optional persistent compilation-cache configuration.
- Added full-calibration gravity model-adequacy reports with Poisson/NB deviance,
  residual thresholds, generic grouped summaries, optional within-journey
  correlation, immutable fingerprints, and cautious non-causal findings.
- Added atomic destination-zone attractiveness, broad time-period journey-time,
  and origin-zone production relaxations with exact sum-zero parameterizations,
  parent-preserving warm starts, ridge regularization, applicability checks, and
  explicit parameter/execution-impact descriptions.
- Added immutable advisory relaxation catalogs that score applicable centered
  children from new-coordinate gradients and regularized Hessian blocks, combine
  those scores with grouped residual evidence, disclose support and identification
  warnings, and flag possible routing, timing, or observation problems without
  changing or fitting a child model.
- Added immutable gravity-model lineage nodes containing complete specifications,
  estimates, routing/input provenance, optimizer and adequacy state, runtime/memory
  diagnostics, checkpoint locations, and explicit measurement identities. Added
  an explicit-selection progression API that verifies the child warm start,
  estimates and compares one child, and returns a new lineage preserving both fits.
- Added deterministic, serializable, fingerprinted grouped holdout splits for
  journeys, stop-time series, lines, directions, time blocks, and explicit groups,
  with optional operational and geographic stratification. Added calibration-only
  parameter re-estimation followed by separate full-assignment calibration and
  untouched-holdout predictive metrics, including explicit no-leakage tests.
- Added a public multi-parameter gravity performance benchmark covering dense and
  BCOO routing, forward and transpose products, tracing/lowering/compilation,
  batched-forward and adjoint gradients, warm parameter reuse, memory, dimensions,
  and honest in-process compilation-cache counts. Added relaxed-model BCOO and
  checkpoint/resume hardening tests.
- Added a bounded end-to-end gravity validation on the public Geneva snapshot:
  scheduled feature preparation, direct sparse fixed-routing construction, minimal
  NB estimation, adequacy, recommendations, a selected period child, immutable
  lineage, and grouped journey holdout. Corrected adequacy recomputation checks to
  use explicit float32 tolerances while retaining stricter float64 validation.
- Added worked gravity-estimation scripts and reference summaries for both simple
  synthetic examples. Example 01 demonstrates exact frozen-positive offsets;
  Example 02 demonstrates fitting, explicit period relaxation, an exact child
  warm start, lineage, and grouped journey holdout.
- Added a typed device-native gravity measurement-operator protocol. Existing
  dense and BCOO operators and the matrix-free fixed-routing operator now expose
  forward, transpose, and bounded multiple-right-hand-side JAX products without
  requiring gravity code to access `.matrix`.
- Refactored batched-forward and adjoint gravity gradients to reuse their routed
  prediction instead of performing a duplicate forward product. Matrix-free
  automatic strategy selection now chooses adjoint directly and avoids compiling
  both expensive cold full-network strategies.
- Added forward-mode transformation support to the linear matrix-free product,
  deadline-governed forward/transpose preparation with separated cold and warm
  diagnostics, and a bounded packaged-example benchmark proving that no global
  operator is constructed.

### Bounded large-network MAP pilots

- Added bounded destination-group fixed-routing shards with deterministic byte-
  limited planning, one padded compiled shape, atomic fingerprinted persistence,
  resumable manifests, structured progress, deadline/RSS/cache controls, and
  explicit cache refresh semantics.
- Added an on-demand sharded matrix-free measurement operator with bounded LRU
  residency and an explicit reverse-topological custom VJP. Public numerical
  tests and a packaged benchmark verify complete-routing equivalence without a
  global measurement matrix.
- Added synchronized warm-shard phase diagnostics and controlled scaling
  benchmarks, confirming that the current dynamic program traverses the full
  graph independently of enabled-link density.
- Enabled deterministic bounded thread-pool construction with one shared XLA
  executable, per-dispatch RSS admission, canonical progress and manifest
  commits, worker-failure recovery, and rolling deadline prediction. Serial,
  two-worker, and four-worker public outputs are numerically identical.
- Completed opt-in profiling for that threaded path: workers return immutable
  synchronized phase and density diagnostics, the coordinator attaches the
  canonical manifest-commit time, and planning/cache-scan plus bounded dispatch
  progress events make long warm-shard runs observable.
- Corrected parallel progress to derive active, buffered, queued, failed, and
  completed counts from the complete coordinator state, with an exact lifecycle
  invariant and full sorted active-shard tuples. Added warm shared-executable
  concurrency measurements and context-switch diagnostics without changing
  production kernel or cache identity.
- Added an experimental fixed-shape batched routing-shard execution strategy,
  synchronized batch CPU diagnostics, partial-batch padding, per-shard atomic
  persistence/resume, predictive batch deadlines, and temporary-memory
  admission. Existing thread-produced shards remain reusable because execution
  strategy changes compiled shape identity but not routing-data identity.
- Extended worker recommendations with optional measured-throughput calibration
  while retaining a conservative one-worker default when target measurements
  are unavailable. Public benchmarks now cover default and controlled external
  thread environments plus explicit two-device CPU `pmap` placement.

- Fixed matrix-free initialization for layouts without positive fixed demand:
  the exact fixed offset is now a read-only zero vector and triggers no routing
  assignment or JAX compilation.
- Made complete forward and transpose compilation lazy and independent, added a
  shareable absolute preparation/estimation deadline, and exposed structured
  offset, compilation, execution, and deadline diagnostics.
- Propagated the same absolute deadline into the production selected-block
  builder. Bounded internal checks now stop safely with structured diagnostics,
  preserve atomic cache validity, and leave the pending block and pre-update
  checkpoint unchanged for exact retry on resume.

- Added an explicit, fingerprinted global-product policy for initial, periodic,
  resume, and final diagnostics. Periodic exact products can now be disabled
  with `None`.
- Added validated supplied initial predictions, deferred resume validation,
  restricted pilot schedules, structured global/block/checkpoint work metrics,
  and safe update-budget extension across resume.
- Added selected-block subset authorization and a separate exact final
  validation API. Deferred modes postpone—not replace—global consistency and
  optimality checks.
- Extended the monotonic deadline across initialization and indivisible phases;
  JAX compilation cannot be interrupted in-process, and deadline overshoot is
  reported explicitly.

### Selected fixed-routing block construction

- Removed closure capture of complete graph arrays from selected-block JAX
  kernels; graph and routing arrays are explicit dynamic arguments.
- Added separate tracing, lowering, compilation, synchronized execution, host
  transfer, RSS, shape/dtype, backend/device, and captured-constant diagnostics.
- Added a bounded, lock-protected compiled-kernel cache keyed by assignment
  provenance, backend, dtype, fixed shapes, and kernel schema. Deadline and
  callback state do not affect compiled identity.
- Added immediate structured phase-start/completion callbacks and an optional
  flushed, fsync-capable JSONL sink so scheduler cancellation preserves the
  identity of the active tracing, lowering, compilation, execution, or transfer
  phase independently of numerical-cache publication.
- Added diagnostic stop boundaries after tracing, lowering, compilation, and
  execution to the public support-preflight benchmark.

- Added independently memory-guarded OD batching to
  `FixedRoutingSelectedBlockBuilder`. Automatic mode chooses the largest safe
  batch and explicit batch factors fall back deterministically when necessary.
- Hoisted measurement indexing, enabled-link filtering, local-row translation,
  and padded edge planning out of the OD loop.
- Added programmatic phase timings and work counters for mapping preparation,
  OD preparation, graph evaluation, support filtering, sparse triplets,
  duplicate reduction, CSR/CSC assembly, persistence, candidate contributions,
  and accepted nonzeros.
- Updated selected-block cache schema to version 2. Pure scheduling parameters,
  including OD batch size, no longer fragment the cache because canonical
  per-column accumulation is unchanged. Existing schema-1 numerical caches are
  rejected and rebuilt; selected-support artifacts remain compatible.
- Added a public 512-column synthetic benchmark. Automatic batching reduced
  graph evaluations from 512 to 1 and numerical construction time from 0.361 s
  to 0.101 s (3.58×) while producing exactly identical sparse operators.
- Corrected desired-departure integration to preserve canonical free,
  fixed-zero, and fixed-positive cell status independently of timetable
  feasibility. Sampling now accepts exact sparse origin-period support, cache
  identity includes that support and fixed values, fixed-only groups do not
  create production requirements, and preflight reports avoided Cartesian
  queries. Legacy diagnostic payloads that no longer match the installed
  dataclass schema are now reported as incompatible caches, allowing
  `reuse_or_build` to rebuild them safely instead of leaking a decoding
  `TypeError`.
