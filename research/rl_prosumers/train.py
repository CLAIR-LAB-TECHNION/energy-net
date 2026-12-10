"""
E-RL1: do *learned* prosumers herd under uniform prices, and does the
personal-reference tariff still coordinate them?

The D2/D3 results assume exact LP best responses. Here one shared policy
(parameter sharing, SB3 PPO or SAC) is trained on single-prosumer episodes
drawn from a pool of (day, tariff design) pairs, then deployed on every
prosumer of held-out markets at once (PolicyResponse). For each design we
report value capture, EUE and peak under the learned fleet, next to the LP
best response, so the gap is the price of bounded rationality.

Local smoke test:  python -m research.rl_prosumers.train --steps 2000 --n-envs 2 --quick
Cluster:           sbatch research/rl_prosumers/slurm/train.sbatch   (see README.md)
"""

import argparse
import json
import pathlib
import time

import numpy as np

from energy_net.gym_envs.market_prosumer_env import MarketProsumerEnv, PolicyResponse
from energy_net.market import (
    LPBestResponse,
    PassiveResponse,
    designs,
    make_synthetic_market,
    summarize,
    value_capture,
)

OUT = pathlib.Path(__file__).resolve().parent / "results"
TRAIN_CURVATURES = (0.003, 0.03, 0.1, 0.3)


def day_designs(market, day, capacity):
    """Tariffs the prosumers may face: what the ISO posts in D2/D3."""
    n, t = market.n, market.steps_per_day
    sol = market.plan(day, capacity)
    load, pv, _ = market.day_inputs(day)
    reference = load - pv + sol.battery
    out = {
        "tou": designs.time_of_use(n, t),
        "uniform_mc": designs.uniform_marginal_cost(n, sol.marginal_cost),
        "uniform_quadratic_c0.01": designs.uniform_quadratic(n, sol.marginal_cost, 0.01),
    }
    for c in TRAIN_CURVATURES:
        out[f"personal_ref_c{c}"] = designs.personal_reference(sol.marginal_cost, reference, c)
    return out, sol


def build_pool(seeds, days, share, n_prosumers, n_scenarios):
    pool, markets = [], {}
    for seed in seeds:
        market = make_synthetic_market(n_prosumers=n_prosumers, days=max(days) + 1, seed=seed,
                                       prosumer_energy_share=share)
        markets[seed] = market
        for d in days:
            tariffs, _ = day_designs(market, d, market.scenarios(d, n_scenarios, seed))
            pool += [(seed, d, tt) for tt in tariffs.values()]
    return pool, markets


def make_env_fn(pool, markets, lookahead, forecast_noise, rank):
    def thunk():
        seeds = sorted(markets)
        # One env per market seed keeps the env stateless; rank picks the market.
        seed = seeds[rank % len(seeds)]
        entries = [(d, tt) for s, d, tt in pool if s == seed]
        return MarketProsumerEnv(markets[seed], entries, lookahead=lookahead,
                                 forecast_noise=forecast_noise, seed=1000 + rank)
    return thunk


def evaluate(policy, seeds, days, share, n_prosumers, n_scenarios, lookahead, forecast_noise):
    rows = []
    for seed in seeds:
        market = make_synthetic_market(n_prosumers=n_prosumers, days=max(days) + 1, seed=seed,
                                       prosumer_energy_share=share)
        battery = market.population.battery
        learned = PolicyResponse(policy, lookahead=lookahead, forecast_noise=forecast_noise, seed=seed)
        exact = LPBestResponse(degradation_cost=market.degradation_cost)
        for d in days:
            capacity = market.scenarios(d, n_scenarios, seed)
            tariffs, sol = day_designs(market, d, capacity)
            load, pv, _ = market.day_inputs(d)
            cp = market.outcome(d, PassiveResponse().respond(load, pv, battery, None), capacity).system_cost
            co = market.outcome(d, market.planner_response(d, sol), capacity).system_cost
            for name, tt in tariffs.items():
                for kind, model in (("learned", learned), ("lp", exact)):
                    m = summarize(market.evaluate(d, tt, model, capacity))
                    rows.append({"seed": seed, "day": d, "design": name, "prosumers": kind,
                                 "value_capture": value_capture(m["system_cost"], cp, co),
                                 "eue": m["eue"], "peak": m["peak"], "system_cost": m["system_cost"]})
    return rows


def latest_checkpoint(folder: pathlib.Path):
    """The newest SB3 CheckpointCallback file (model_<steps>_steps.zip), if any."""
    files = list(folder.glob("model_*_steps.zip")) if folder.exists() else []
    return max(files, key=lambda f: int(f.stem.split("_")[1])) if files else None


def summarize_rows(rows):
    table = {}
    for r in rows:
        table.setdefault((r["design"], r["prosumers"]), []).append(r)
    out = []
    for (design, kind), rs in sorted(table.items()):
        vc = np.array([r["value_capture"] for r in rs])
        out.append({"design": design, "prosumers": kind, "value_capture": float(vc.mean()),
                    "value_capture_se": float(vc.std(ddof=1) / np.sqrt(len(vc))) if len(vc) > 1 else 0.0,
                    "eue": float(np.mean([r["eue"] for r in rs])),
                    "peak": float(np.mean([r["peak"] for r in rs]))})
    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--algo", default="ppo", choices=["ppo", "sac"])
    parser.add_argument("--steps", type=int, default=2_000_000)
    parser.add_argument("--n-envs", type=int, default=8)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--share", type=float, default=0.3)
    parser.add_argument("--n-prosumers", type=int, default=40)
    parser.add_argument("--lookahead", type=int, default=48)
    parser.add_argument("--forecast-noise", type=float, default=0.0)
    parser.add_argument("--quick", action="store_true", help="tiny pool/eval for a smoke test")
    parser.add_argument("--tag", default=None)
    args = parser.parse_args()

    from stable_baselines3 import PPO, SAC
    from stable_baselines3.common.callbacks import CheckpointCallback
    from stable_baselines3.common.vec_env import DummyVecEnv, SubprocVecEnv, VecMonitor

    train_seeds = (100,) if args.quick else (100, 101, 102, 103)
    train_days = range(2) if args.quick else range(14)
    test_seeds = (200,) if args.quick else (200, 201, 202)
    test_days = range(1) if args.quick else range(5)
    n_scen = 4 if args.quick else 16
    tag = args.tag or f"{args.algo}_s{args.seed}_share{args.share}_noise{args.forecast_noise}"
    out = OUT / tag
    out.mkdir(parents=True, exist_ok=True)

    t0 = time.time()
    pool, markets = build_pool(train_seeds, train_days, args.share, args.n_prosumers, n_scen)
    fns = [make_env_fn(pool, markets, args.lookahead, args.forecast_noise, r) for r in range(args.n_envs)]
    vec = VecMonitor(SubprocVecEnv(fns) if args.n_envs > 1 else DummyVecEnv(fns))
    print(f"pool of {len(pool)} (day, tariff) pairs built in {time.time() - t0:.0f}s", flush=True)

    algo = PPO if args.algo == "ppo" else SAC
    checkpoint = latest_checkpoint(out / "checkpoints")
    if checkpoint is not None:  # SLURM requeue after preemption: continue where we stopped
        model = algo.load(checkpoint, env=vec)
        print(f"resuming from {checkpoint.name} at {model.num_timesteps} steps", flush=True)
    elif args.algo == "ppo":
        model = PPO("MlpPolicy", vec, n_steps=48 * 32 // max(args.n_envs // 4, 1), batch_size=1536,
                    gamma=1.0, gae_lambda=0.95, learning_rate=3e-4, ent_coef=0.0,
                    policy_kwargs=dict(net_arch=[256, 256]), seed=args.seed, verbose=1)
    else:
        model = SAC("MlpPolicy", vec, gamma=0.995, learning_rate=3e-4, batch_size=512,
                    policy_kwargs=dict(net_arch=[256, 256]), seed=args.seed, verbose=1)
    remaining = max(args.steps - model.num_timesteps, 0)
    saver = CheckpointCallback(save_freq=max(100_000 // args.n_envs, 1),
                               save_path=str(out / "checkpoints"), name_prefix="model")
    model.learn(total_timesteps=remaining, callback=saver, reset_num_timesteps=checkpoint is None)
    model.save(out / "model")
    vec.close()

    policy = lambda obs: model.predict(obs, deterministic=True)[0]
    rows = evaluate(policy, test_seeds, test_days, args.share, args.n_prosumers, n_scen,
                    args.lookahead, args.forecast_noise)
    summary = summarize_rows(rows)
    (out / "evaluation.json").write_text(json.dumps({"args": vars(args), "rows": rows,
                                                     "summary": summary}, indent=1))
    for s in summary:
        print(f"{s['design']:>26} {s['prosumers']:>8}: value capture {s['value_capture']:.3f} "
              f"± {s['value_capture_se']:.3f}  EUE {s['eue']:.3f}  peak {s['peak']:.1f}")
    print(f"done in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
