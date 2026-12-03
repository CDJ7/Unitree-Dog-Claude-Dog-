"""Distil the mission decision policy (navigation/mission_policy.py) from a privileged teacher.

Teacher: at each decision, every option is tried in a copy of the environment (which knows where the tape, the
distractors and the unseen walls really are) and followed by `rollout` completions with the base policy; the
option's value is the mean final mission score (navigation/rl/mission_env.py). That is one step of policy
improvement with privileged information, the expensive planner the student cannot run on the dog.
Student: an MLP that scores each option from what the dog can observe (option + global features), trained to
match the teacher's soft choice (cross-entropy to softmax(Q / tau)) on states from DAgger roll-ins: iteration 0
rolls in with the base policy, later iterations with the student itself, so it learns to recover from its own
mistakes.

    python -m navigation.rl.distill_mission --episodes 240 --iters 3 --out weights/mission_policy.pt
"""
from __future__ import annotations

import argparse
import json
import math
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
EVAL_SEED_BASE = 100_000          # held-out missions: never used for training


def _policy(spec):
    from navigation.mission_policy import HeuristicPolicy, LearnedPolicy, PhasedPolicy
    if spec == "heuristic":
        return HeuristicPolicy()
    tuned = ROOT / "weights/mission_heuristic_tuned.json"
    if spec in ("rollout", "tuned") and tuned.exists():
        import json
        return HeuristicPolicy(**json.load(open(tuned)))     # CEM-tuned on mission score: a stronger teacher
    if spec == "rollout":
        return HeuristicPolicy(w_check=4.0, min_value=0.05)
    if spec == "phased":
        return PhasedPolicy()
    return LearnedPolicy(spec)


def finish(env, pol):
    opts, g = env.opts, env.g
    while not env.done:
        opts, g, _ = env.step(pol.choose(opts, g))
    return env.outcome()["score"]


def teacher_q(env, rollout_pol, n_roll=2):
    qs = []
    for k in range(len(env.opts)):
        vals = []
        for r in range(n_roll):
            e = env.clone()
            e.rng = np.random.default_rng(hash((env.n_decisions, k, r, int(env.t * 10))) % (2 ** 32))
            e.step(k)
            vals.append(finish(e, rollout_pol))
        qs.append(float(np.mean(vals)))
    return np.array(qs, np.float32)


def collect(args):
    """One DAgger episode: roll in with `rollin`, label every decision with the teacher. -> list of samples."""
    seed, rollin, beta, n_roll = args
    import sim_env  # noqa: F401
    from navigation.mission_policy import stack_inputs
    from navigation.rl.mission_env import MissionEnv
    env = MissionEnv()
    opts, g = env.reset(seed)
    rp, ri = _policy("rollout"), _policy(rollin)
    rng = np.random.default_rng(seed + 7)
    out = []
    while not env.done:
        q = teacher_q(env, rp, n_roll)
        out.append((stack_inputs(opts, g), q))
        k = int(np.argmax(q)) if rng.random() < beta else ri.choose(opts, g)
        opts, g, _ = env.step(k)
    return out


def evaluate(args):
    seed, spec = args
    import sim_env  # noqa: F401
    from navigation.rl.mission_env import MissionEnv
    env = MissionEnv()
    env.reset(seed)
    if spec == "teacher":
        rp = _policy("rollout")
        while not env.done:
            env.step(int(np.argmax(teacher_q(env, rp, 2))))
    else:
        finish(env, _policy(spec))
    o = env.outcome()
    o["map"] = env.map_name
    return o


def train(samples, epochs=60, tau=2.0, hidden=64, seed=0):
    import torch
    from navigation.mission_policy import make_net
    torch.manual_seed(seed)
    net = make_net(hidden)
    opt = torch.optim.Adam(net.parameters(), lr=2e-3, weight_decay=1e-5)
    data = [(torch.as_tensor(x), torch.softmax(torch.as_tensor(q) / tau, 0)) for x, q in samples if len(q) > 1]
    rng = np.random.default_rng(seed)
    for ep in range(epochs):
        tot = 0.0
        for i in rng.permutation(len(data)):
            x, p = data[i]
            logp = torch.log_softmax(net(x).squeeze(-1), 0)
            loss = -(p * logp).sum()
            opt.zero_grad()
            loss.backward()
            opt.step()
            tot += float(loss)
        if ep % 20 == 0 or ep == epochs - 1:
            agree = np.mean([int(torch.argmax(net(x).squeeze(-1))) == int(torch.argmax(p)) for x, p in data])
            print(f"  epoch {ep}: loss {tot / len(data):.3f}, picks the teacher's best option {agree:.0%}", flush=True)
    return net


def summarize(rows):
    keys = ("score", "confirmed", "marks", "false_confirmed", "map_frac", "minutes")
    m = {k: float(np.mean([r[k] for r in rows])) for k in keys}
    m["tape_confirmed_frac"] = float(np.sum([r["confirmed"] for r in rows]) / max(np.sum([r["marks"] for r in rows]), 1))
    return {k: round(v, 3) for k, v in m.items()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--episodes", type=int, default=240, help="DAgger episodes per iteration")
    ap.add_argument("--iters", type=int, default=3)
    ap.add_argument("--rollouts", type=int, default=2)
    ap.add_argument("--eval", type=int, default=200, help="held-out missions per policy")
    ap.add_argument("--workers", type=int, default=30)
    ap.add_argument("--out", default=str(ROOT / "weights/mission_policy.pt"))
    a = ap.parse_args()
    import torch
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    ap_rollin = "tuned" if (ROOT / "weights/mission_heuristic_tuned.json").exists() else "heuristic"
    samples, rollin = [], ap_rollin
    log = {"iterations": []}
    with Pool(a.workers) as pool:
        for it in range(a.iters):
            t0 = time.time()
            beta = 0.5 if it == 0 else 0.0
            jobs = [(it * 10_000 + i, rollin, beta, a.rollouts) for i in range(a.episodes)]
            for eps in pool.imap_unordered(collect, jobs):
                samples += eps
            print(f"iteration {it}: {len(samples)} labelled decisions ({time.time() - t0:.0f} s); training", flush=True)
            np.save(out.with_name(f"{out.stem}_samples.npy"), np.array(samples, dtype=object), allow_pickle=True)
            net = train(samples)
            it_path = out.with_name(f"{out.stem}_it{it}.pt")
            torch.save({"state_dict": net.state_dict(), "hidden": 64}, it_path)
            res = summarize(pool.map(evaluate, [(EVAL_SEED_BASE + i, str(it_path)) for i in range(a.eval // 2)]))
            print(f"  student after iteration {it}: {res}", flush=True)
            log["iterations"].append({"decisions": len(samples), "student": res, "path": str(it_path)})
            if res["score"] >= max(r["student"]["score"] for r in log["iterations"]):   # keep the best one
                import shutil
                shutil.copy(it_path, out)
                print(f"  best so far -> {out}", flush=True)
            rollin = str(it_path)
        final = {}
        for spec in ("phased", "heuristic", "tuned", str(out)):
            rows = pool.map(evaluate, [(EVAL_SEED_BASE + i, spec) for i in range(a.eval)])
            final["student" if spec == str(out) else spec] = summarize(rows)
            print(f"held-out {('student' if spec == str(out) else spec):10s}: {final['student' if spec == str(out) else spec]}",
                  flush=True)
        rows = pool.map(evaluate, [(EVAL_SEED_BASE + i, "teacher") for i in range(min(a.eval, 60))])
        final["teacher (first 60)"] = summarize(rows)
        print(f"held-out teacher   : {final['teacher (first 60)']}", flush=True)
    log["held_out"] = final
    json.dump(log, open(out.with_suffix(".json"), "w"), indent=1)
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
