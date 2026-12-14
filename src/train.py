"""Rollout / R-STDP training loop for DrosophilaAgent in hoop CorridorEnv.

Usage:
  python -m src.train --episodes 5 --lr 0          # zero-learning baseline sanity check
  python -m src.train --episodes 200 --lr 0.01     # R-STDP training
"""

from __future__ import annotations

import argparse
import csv
import time
from pathlib import Path

import numpy as np

from src.agent import DrosophilaAgent
from src.sim import CorridorEnv


def run_episode(agent: DrosophilaAgent, env: CorridorEnv, learn: bool) -> dict:
    agent.reset()
    obs = env.reset()
    done, total_r = False, 0.0
    reward, spike_rate, yaws, fwds, n = 0.0, 0.0, [], [], 0
    info: dict = {}
    while not done:
        out = agent.step(
            obs.gray,
            reward=reward,
            learn=learn,
            hoop_mask=obs.hoop_mask,
            hoop_dx=obs.hoop_dx,
            hoop_size=obs.hoop_size,
            hoop_visible=obs.hoop_visible,
        )
        res = env.step(out.yaw_cmd, out.forward_cmd)
        obs, reward, done, info = res.obs, res.reward, res.done, res.info
        total_r += reward
        spike_rate += float(out.cx.spikes.mean())
        yaws.append(out.yaw_cmd)
        fwds.append(out.forward_cmd)
        n += 1
    return {
        "reward": total_r,
        "steps": n,
        "hoops_passed": int(info.get("hoops_passed", 0)),
        "collided": int(info.get("collided", 0)),
        "success": int(info.get("success", 0)),
        "mean_spike_rate": spike_rate / max(n, 1),
        "mean_abs_yaw": float(np.mean(np.abs(yaws))),
        "mean_fwd": float(np.mean(fwds)),
    }


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--episodes", type=int, default=5)
    p.add_argument("--lr", type=float, default=0.0)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--course", choices=("open_loop", "u_turn", "zigzag", "corner"), default="open_loop")
    p.add_argument("--loop-hoops", action="store_true", default=None, help="Loop hoops continuously")
    p.add_argument("--randomize", action="store_true", help="Randomize hoop positions/angles each episode")
    p.add_argument("--warmup-episodes", type=int, default=0, help="Fixed-course episodes before enabling randomize")
    p.add_argument("--resume", type=str, default=None, help="Path to saved CX weights (.pt) to resume from")
    p.add_argument("--out", default="runs")
    args = p.parse_args()

    initial_rand = args.randomize and args.warmup_episodes == 0
    env = CorridorEnv(seed=args.seed, course=args.course, loop_hoops=args.loop_hoops, randomize=initial_rand)
    agent = DrosophilaAgent(lr=args.lr)
    if args.resume:
        agent.load_weights(args.resume)
    learn = args.lr > 0
    run_dir = Path(args.out) / time.strftime("%Y%m%d-%H%M%S")
    run_dir.mkdir(parents=True, exist_ok=True)

    rows = []
    best = -1e9
    for ep in range(args.episodes):
        if args.randomize and ep >= args.warmup_episodes:
            env.randomize = True
        stats = run_episode(agent, env, learn)
        stats["episode"] = ep
        rows.append(stats)
        print({k: (round(v, 3) if isinstance(v, float) else v) for k, v in stats.items()})
        if learn and stats["reward"] > best:
            best = stats["reward"]
            agent.save_weights(run_dir / "best_weights.pt")
    if learn:
        agent.save_weights(run_dir / "last_weights.pt")
    with open(run_dir / "log.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print(f"Logs saved to {run_dir}")


if __name__ == "__main__":
    main()
