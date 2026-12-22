"""
Adapter between the vector-CMDP environments of this repo and the lab's MPAC.

There is no MPAC implementation in this repo or online (checked December 2026). The
algorithm is specified in the lab's draft, background_material/MPAC_AAAI_2027 (5).pdf
(proposal reference segev2026mpac): Algorithm 1 and Appendix C. In short:
  * backbone: MPO (Abdolmaleki et al., 2018), an E-step on a nonparametric policy and an
    M-step fit with a KL trust region;
  * one critic per reward component, each with its own coherent distortion risk measure
    evaluated inside the Bellman backup over an ambiguity set of transition models
    (perturbed next states);
  * a conservative cost critic and influence-based, state-dependent weights phi_i(s)
    over the reward components;
  * constrained policy improvement in the style of CRPO: when a constraint is violated,
    the step improves that constraint instead of the reward.
We use the version with VECTORIZED constraints: every entry of info["cost_vector"] is
its own constraint against the matching entry of info["budgets"], never one summed
constraint (the costs are in kWh, cu and a share of prosumers).

Plugging in the lab's code
--------------------------
Set   MPAC_IMPL=<python.module.path>:<ClassName>   (the module must be importable).
The class must implement:

    __init__(self, env_fns, reward_dim, cost_dim, budgets, seed=0, **hyperparameters)
        env_fns: list of zero-argument callables, each returning a gymnasium env whose
        step() info carries "reward_vector" [reward_dim], "cost_vector" [cost_dim] and
        "budgets" [cost_dim]. The scalar reward of step() must be ignored.
    learn(self, total_timesteps, on_step=None)
        on_step(infos) is called after every vectorized step with the list of infos
        (the training scripts count constraint violations through it).
    predict(self, obs, deterministic=True) -> action (numpy array)
    save(self, path)
    @classmethod load(cls, path, env_fns) -> instance

Without MPAC_IMPL, building the adapter raises MPACNotAvailable with this text.
"""

import importlib
import os

import numpy as np

ENV_VAR = "MPAC_IMPL"


class MPACNotAvailable(RuntimeError):
    pass


def implementation():
    """The class named by MPAC_IMPL, or raise MPACNotAvailable."""
    spec = os.environ.get(ENV_VAR, "").strip()
    if not spec:
        raise MPACNotAvailable(f"{ENV_VAR} is not set. " + (__doc__ or ""))
    module_name, _, class_name = spec.partition(":")
    if not class_name:
        raise MPACNotAvailable(f"{ENV_VAR} must look like 'package.module:ClassName', got {spec!r}")
    return getattr(importlib.import_module(module_name), class_name)


def check_env(env, steps: int = 2):
    """Assert that an env exposes the vector interface MPAC consumes; return its dims."""
    env.reset(seed=0)
    dims = None
    for _ in range(steps):
        _, _, terminated, truncated, info = env.step(env.action_space.sample())
        for key in ("reward_vector", "cost_vector", "budgets"):
            if key not in info:
                raise ValueError(f"info lacks {key!r}")
        r, c, b = (np.asarray(info[k], float) for k in ("reward_vector", "cost_vector",
                                                         "budgets"))
        if r.ndim != 1 or c.ndim != 1 or c.shape != b.shape:
            raise ValueError("reward_vector must be 1-D and cost_vector match budgets")
        if not (np.all(np.isfinite(r)) and np.all(np.isfinite(c))):
            raise ValueError("non-finite reward or cost vector")
        dims = (r.size, c.size)
        if terminated or truncated:
            env.reset()
    return dims


class MPACAdapter:
    """Builds the lab's MPAC (or any class with the interface above) on vector envs."""

    def __init__(self, env_fns, seed: int = 0, impl=None, **hyperparameters):
        cls = impl or implementation()
        probe = env_fns[0]()
        reward_dim, cost_dim = check_env(probe)
        budgets = np.asarray(probe.budgets, dtype=float)
        probe.close()
        self.agent = cls(env_fns=env_fns, reward_dim=reward_dim, cost_dim=cost_dim,
                         budgets=budgets, seed=seed, **hyperparameters)

    @classmethod
    def load(cls, path, env_fns, impl=None):
        self = cls.__new__(cls)
        self.agent = (impl or implementation()).load(path, env_fns)
        return self

    def learn(self, total_timesteps: int, on_step=None):
        return self.agent.learn(total_timesteps, on_step=on_step)

    def predict(self, obs, deterministic: bool = True):
        return self.agent.predict(obs, deterministic=deterministic)

    def save(self, path):
        return self.agent.save(path)
