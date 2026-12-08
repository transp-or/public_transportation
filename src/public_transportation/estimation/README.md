# Generic statistical estimation

Replacement for `bayesian_estimation`.

The package is organized around one common statistical model specification and
two estimation engines.

```text
estimation/
  common/
    model_blackbox.py
    persistence_utils.py
  bayesian/
    core.py
    config.py
    results.py
    ...
  maximum_likelihood/
    core.py
    config.py
    results.py
    ...
```

## Shared model contract

Both engines take a scalar, JAX-differentiable log-likelihood
`loglik(theta, data)`. In the following examples, `logprior(theta)` is
the absolute log-density of the intended prior, up to a constant.

```python
import jax.numpy as jnp

data = jnp.array([1.0, 2.0, 3.0])
dim = 1


def loglik(theta, data):
    # Independent normal observations with mean theta[0] and unit variance.
    return -0.5 * jnp.sum((data - theta[0]) ** 2)


def logprior(theta):
    # Normal prior centered at zero with standard deviation 2.
    return -0.5 * jnp.sum((theta / 2.0) ** 2)
```

For ML, `prior_weight=0` ignores the prior and `prior_weight=1` gives
the MAP criterion induced by it. For variational inference, pass
`use_base_normal_correction=True` to supply the same absolute log-prior.
Under the default `False`, NumPyro's standard normal latent-site density
already enters the model, so the supplied function must return the
intended log-prior minus that standard normal log-density.

## Bayesian

```python
from public_transportation.estimation.bayesian import run_vi

result = run_vi(
    dim=dim,
    data=data,
    loglik=loglik,
    logprior=logprior,
    use_base_normal_correction=True,
    num_steps=1000,
    num_posterior_draws=500,
)
```

## Maximum likelihood

```python
from public_transportation.estimation.maximum_likelihood import run_ml

result = run_ml(
    dim=dim,
    data=data,
    loglik=loglik,
    logprior=logprior,
    prior_weight=0.0,  # pure ML
)
```

Use `prior_weight=1.0` for MAP/penalized ML using the same prior strength as
Bayesian estimation.
