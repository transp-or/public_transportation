# src/public_transportation/measurement/likelihood_jax.py
"""
JAX-compatible measurement equation and likelihood.

This module provides pure-JAX functions that:
  1) aggregate assignment link flows into predicted measurement quantities, and
  2) compute a (properly normalized) Negative Binomial log-likelihood.

Key design choices
------------------
- The mapping from measurements to assignment links is represented by integer
  index arrays ("AggregationSpec") that are built ONCE in Python (strict mapper),
  and then used inside JAX without any Python logic.
- No "methods" are modeled here: a single scalar rho is used to scale predicted
  continuous flows into expected counts.
- The assignment itself remains the sole owner of its indexing conventions.
  The mapper's output is only (measurement_index, link_index, num_measurements).

All functions in this file are pure JAX (JIT-safe) and are suitable for use inside
PyMC/JAX graphs. This module intentionally contains no PyMC code, no IO, and no
assignment-wiring logic.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp
from jax.scipy.special import gammaln, xlogy

Array = jnp.ndarray


@jax.jit(static_argnames=("spec_num_measurements",))
def predict_measurements_from_link_flow(
    link_flow: jnp.ndarray,
    spec_num_measurements: int,
    spec_measurement_index: jnp.ndarray,
    spec_link_index: jnp.ndarray,
) -> jnp.ndarray:
    """Aggregate assignment link flows into predicted measurement quantities.

    Parameters
    ----------
    link_flow : jax.Array
        Assignment link flows in graph order, shape ``(num_links,)``.
    spec_num_measurements : int
        Number of rows in the output, normally ``spec.num_measurements``.
    spec_measurement_index : jax.Array
        Target measurement row of each contribution in ``spec.measurement_index``.
    spec_link_index : jax.Array
        Source link of each contribution in ``spec.link_index``. Its shape
        matches ``spec_measurement_index``.

    Returns
    -------
    jax.Array
        Predicted measurement vector, shape ``(spec_num_measurements,)``.
    """
    # Gather the contributing link flows
    contrib = link_flow[spec_link_index]  # (K,)
    y_pred = jnp.zeros((spec_num_measurements,), dtype=link_flow.dtype)
    y_pred = y_pred.at[spec_measurement_index].add(contrib)
    return y_pred


def negbinom_logpmf_mu_r(y: Array, mu: Array, r: Array) -> Array:
    """Negative Binomial log pmf with mean mu and dispersion r (shape/size).

    Parameterization:
      Var(Y) = mu + mu^2 / r
      p = r / (r + mu)

    log pmf:
      log Γ(y+r) - log Γ(r) - log Γ(y+1)
      + r log p + y log(1-p)

    All operations are JAX-compatible.
    """
    # Evaluate the mean/dispersion parameterization directly.  Forming
    # p = r / (r + mu) is numerically unsafe in float32: for small positive mu,
    # p rounds to exactly one and the gradient of y*log(1-p) becomes NaN when
    # y=0.  The expression below is algebraically identical but uses log1p and
    # never subtracts two nearly equal probabilities.
    return (
        gammaln(y + r)
        - gammaln(r)
        - gammaln(y + 1.0)
        - r * jnp.log1p(mu / r)
        + xlogy(y, mu)
        - xlogy(y, r + mu)
    )


def poisson_logpmf(y: Array, mu: Array) -> Array:
    """Poisson log PMF with stable zero-count handling."""
    return xlogy(y, mu) - mu - gammaln(y + 1.0)


@jax.jit
def negbinom_loglikelihood(
    *,
    y_obs: Array,
    mu: Array,
    r: Array,
) -> Array:
    """Return the total NB log-likelihood sum_m log p(y_obs[m] | mu[m], r).

    y_obs should be nonnegative (integer-valued in principle).
    """
    return jnp.sum(negbinom_logpmf_mu_r(y_obs, mu, r))


@jax.jit
def poisson_loglikelihood(*, y_obs: Array, mu: Array) -> Array:
    return jnp.sum(poisson_logpmf(y_obs, mu))


@jax.jit(static_argnames=("spec_num_measurements",))
def measurement_loglik_from_link_flow(
    *,
    link_flow: Array,
    y_obs: Array,
    theta: Array,
    rho: Array,
    r: Array,
    # Aggregation spec components (passed explicitly for JIT-friendliness)
    spec_num_measurements: int,
    spec_measurement_index: Array,
    spec_link_index: Array,
    eps_mu: float = 1e-9,
) -> Array:
    """Compute log p(y_obs | link_flow, theta, rho, r) under NB.

    Notes
    -----
    - theta appears explicitly in the signature for clarity and to match the
      intended statistical model. It is not used here directly because theta
      acts through link_flow (produced by the assignment). Keeping it in the
      signature is useful for PyMC graphs and for later extensions.
    - rho is a *single scalar* scaling continuous predicted flows into expected
      counts: mu = rho * y_pred.
    - eps_mu avoids mu=0 which would create log(0) issues.
    """
    # Predicted continuous quantities in measurement space
    y_pred = predict_measurements_from_link_flow(
        link_flow=link_flow,
        spec_num_measurements=spec_num_measurements,
        spec_measurement_index=spec_measurement_index,
        spec_link_index=spec_link_index,
    )

    # Mean of counts
    mu = rho * y_pred
    mu = jnp.maximum(mu, jnp.asarray(eps_mu, dtype=mu.dtype))
    # NB loglik
    _ = theta  # theta influences link_flow; included for explicitness.
    return negbinom_loglikelihood(y_obs=y_obs, mu=mu, r=r)
