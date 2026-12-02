#!/usr/bin/env python3
"""Train the crime dog's local driver with TD7 on the GPU (GoalReachEnv; loop follows APEx-2.0 apex_rl).

    python -m navigation.rl.train_td7 --timesteps 1000000 --out runs/td7_goal          # GPU when available
    python -m navigation.rl.train_td7 --timesteps 10000 --start 2000 --eval-every 5000 --out runs/td7_smoke
    python -m navigation.rl.train_td7 --evaluate runs/td7_goal/best_td7.pt --episodes 200

TD7 does one gradient step per environment step on 256-wide networks, so the GPU does real work here
(the environment stays on the CPU). Evaluation uses fixed held-out seeds; the best policy by success rate
(ties: fewer collisions and stain steps) is kept as best_td7.pt.
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from gpu import setup_gpu  # noqa: E402
from navigation.rl.goal_env import GoalEnvConfig, GoalReachEnv  # noqa: E402

EVAL_SEED_BASE = 900_000


def look_ahead_follower(obs):
    """Baseline driver: turn toward the look-ahead point, drive when roughly facing it."""
    s, c = obs[27], obs[28]
    return np.array([max(c, 0.0), 0.0, float(np.clip(2 * np.arctan2(s, c), -1, 1))])


def evaluate(policy, episodes=100, seed_base=EVAL_SEED_BASE):
    env = GoalReachEnv(GoalEnvConfig(), randomize=True)
    res = {"success": 0, "severe": 0, "collisions": 0, "stain_steps": 0, "steps": 0, "ret": 0.0}
    for ep in range(episodes):
        obs, _ = env.reset(seed=seed_base + ep)
        done = False
        while not done:
            obs, r, te, tr, info = env.step(policy(obs))
            res["ret"] += r
            res["steps"] += 1
            done = te or tr
        res["success"] += int(info["arrived"])
        res["severe"] += int(info["severe"])
        res["collisions"] += info["collisions"]
        res["stain_steps"] += info["stain_steps"]
    n = episodes
    return {"success_rate": res["success"] / n, "severe_rate": res["severe"] / n,
            "collisions_per_ep": res["collisions"] / n, "stain_steps_per_ep": res["stain_steps"] / n,
            "mean_return": res["ret"] / n, "mean_steps": res["steps"] / n}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--timesteps", type=int, default=1_000_000)
    ap.add_argument("--start", type=int, default=25_000, help="random-action steps before training")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", type=Path, default=ROOT / "runs/td7_goal")
    ap.add_argument("--eval-every", type=int, default=50_000)
    ap.add_argument("--eval-episodes", type=int, default=100)
    ap.add_argument("--device", default="auto", help="auto | cuda | cpu")
    ap.add_argument("--evaluate", type=Path, help="only evaluate this td7.pt (or 'baseline')")
    ap.add_argument("--episodes", type=int, default=200)
    a = ap.parse_args()

    import torch
    from navigation.rl.td7 import TD7Agent, TD7Config, TD7Policy

    device = setup_gpu(a.device)
    if a.evaluate:
        pol = look_ahead_follower if str(a.evaluate) == "baseline" else TD7Policy(a.evaluate, device)
        print(json.dumps(evaluate(pol, a.episodes), indent=1))
        return 0

    a.out.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(a.seed)
    np.random.seed(a.seed)
    env = GoalReachEnv(GoalEnvConfig())
    sd, ad = env.observation_space.shape[0], env.action_space.shape[0]
    writer = None
    try:
        from torch.utils.tensorboard import SummaryWriter
        writer = SummaryWriter(str(a.out / "tb"))
    except ImportError:
        pass
    agent = TD7Agent(sd, ad, TD7Config(), device, writer)
    print(f"TD7 on {agent.device}: obs {sd}, actions {ad}", flush=True)
    base = evaluate(look_ahead_follower, a.eval_episodes)
    print(f"baseline (look-ahead follower): {base}", flush=True)
    (a.out / "config.json").write_text(json.dumps({"env": GoalEnvConfig().to_dict(), "td7": agent.cfg.to_dict(),
                                                   "timesteps": a.timesteps, "start": a.start, "seed": a.seed,
                                                   "baseline": base}, indent=2, default=str))
    csv = a.out / "eval.csv"
    csv.write_text("step,success_rate,severe_rate,collisions_per_ep,stain_steps_per_ep,mean_return,wall_s\n")
    best, t0, episode = None, time.time(), 0
    obs, _ = env.reset(seed=a.seed)
    ep_ret, ep_len, next_eval = 0.0, 0, a.eval_every
    for t in range(1, a.timesteps + 1):
        training = t > a.start
        act = agent.select_action(obs) if training else env.action_space.sample()
        nobs, r, term, trunc, _ = env.step(act)
        agent.replay_buffer.add(obs, act, nobs, r, float(term))   # a time-out is not a terminal state
        obs, ep_ret, ep_len = nobs, ep_ret + r, ep_len + 1
        if training and not agent.cfg.use_checkpoints:
            agent.train()
        if term or trunc:
            if training:
                agent.end_episode(ep_len, ep_ret)
            episode += 1
            obs, _ = env.reset(seed=a.seed + episode)
            ep_ret, ep_len = 0.0, 0
            if training and t >= next_eval:
                next_eval += a.eval_every
                agent.save(a.out / "td7.pt")
                res = evaluate(TD7Policy(a.out / "td7.pt", device), a.eval_episodes)
                with csv.open("a") as f:
                    f.write(f"{t},{res['success_rate']:.3f},{res['severe_rate']:.3f},{res['collisions_per_ep']:.2f},"
                            f"{res['stain_steps_per_ep']:.2f},{res['mean_return']:.2f},{time.time() - t0:.0f}\n")
                print(f"step {t:>8}  success {res['success_rate']:5.1%}  severe {res['severe_rate']:5.1%}  "
                      f"collisions/ep {res['collisions_per_ep']:5.1f}  stain steps/ep {res['stain_steps_per_ep']:4.1f}  "
                      f"({time.time() - t0:.0f} s, {t / (time.time() - t0):.0f} steps/s)", flush=True)
                key = (res["success_rate"], -res["collisions_per_ep"] - res["stain_steps_per_ep"])
                if best is None or key > best:
                    best = key
                    agent.save(a.out / "best_td7.pt")
    agent.save(a.out / "td7.pt")
    if not (a.out / "best_td7.pt").exists():
        agent.save(a.out / "best_td7.pt")
    print(f"saved {a.out / 'best_td7.pt'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
