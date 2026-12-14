"""Periodic Train-Test (R-STDP training + frozen evaluation) loop.

Usage:
  python -m src.train_test --course open_loop --train-episodes 50 --eval-interval 10 --eval-episodes 5
  python -m src.train_test --course open_loop --warmup-episodes 20 --randomize --train-episodes 60
"""

from __future__ import annotations

import argparse
import csv
import time
from pathlib import Path

import numpy as np
from tqdm import tqdm

from src.agent import DrosophilaAgent
from src.sim import CorridorEnv
from src.train import run_episode


def evaluate_agent(
    agent: DrosophilaAgent,
    course: str = "open_loop",
    num_episodes: int = 5,
    randomize: bool = False,
    base_seed: int = 1000,
    max_steps: int = 600,
) -> dict:
    """Evaluate agent with R-STDP frozen (learn=False) over fixed deterministic seeds."""
    rewards, hoops, collisions, successes, steps_list = [], [], [], [], []
    for i in range(num_episodes):
        eval_env = CorridorEnv(
            course=course,
            randomize=randomize,
            seed=base_seed + i,
            max_steps=max_steps,
        )
        stats = run_episode(agent, eval_env, learn=False)
        rewards.append(stats["reward"])
        hoops.append(stats["hoops_passed"])
        collisions.append(stats["collided"])
        successes.append(stats["success"])
        steps_list.append(stats["steps"])

    horizon_min = (max_steps * 0.1) / 60.0
    hoops_per_min = [h / max(horizon_min, 1e-6) for h in hoops]

    return {
        "eval_hoops_per_min": float(np.mean(hoops_per_min)),
        "eval_mean_hoops": float(np.mean(hoops)),
        "eval_max_hoops": int(np.max(hoops)),
        "eval_mean_reward": float(np.mean(rewards)),
        "eval_collision_rate": float(np.mean(collisions)),
        "eval_success_rate": float(np.mean(successes)),
        "eval_mean_steps": float(np.mean(steps_list)),
    }


def run_train_test_loop(
    course: str = "open_loop",
    eval_course: str | None = None,
    train_episodes: int = 40,
    eval_interval: int = 10,
    eval_episodes: int = 5,
    lr: float = 0.003,
    randomize: bool = False,
    warmup_episodes: int = 0,
    resume: str | None = None,
    seed: int = 0,
    max_steps: int = 600,
    out_dir: str | Path = "runs/train_test",
) -> Path:
    """Run interleaved R-STDP training and frozen evaluation, saving best eval weights."""
    target_eval_course = eval_course or course
    run_dir = Path(out_dir) / time.strftime("%Y%m%d-%H%M%S")
    run_dir.mkdir(parents=True, exist_ok=True)

    initial_rand = randomize and warmup_episodes == 0
    train_env = CorridorEnv(course=course, randomize=initial_rand, seed=seed, max_steps=max_steps)
    agent = DrosophilaAgent(lr=lr)
    if resume:
        agent.load_weights(resume)

    train_rows: list[dict] = []
    eval_rows: list[dict] = []
    best_eval_score = -1e9

    # Baseline eval at episode 0 before any training
    init_eval = evaluate_agent(
        agent, course=target_eval_course, num_episodes=eval_episodes, randomize=False, max_steps=max_steps
    )
    init_eval["after_episode"] = 0
    eval_rows.append(init_eval)
    best_eval_key = (init_eval["eval_hoops_per_min"], init_eval["eval_mean_reward"])
    agent.save_weights(run_dir / "best_eval_weights.pt")
    print(
        f"[EVAL @ ep 0] hoops/min={init_eval['eval_hoops_per_min']:.2f} "
        f"(max {init_eval['eval_max_hoops']}) reward={init_eval['eval_mean_reward']:.2f} "
        f"coll={init_eval['eval_collision_rate']:.0%}",
        flush=True,
    )

    pbar = tqdm(range(1, train_episodes + 1), desc=f"Train[{course}]", unit="ep", dynamic_ncols=True)
    for ep in pbar:
        if randomize and ep > warmup_episodes:
            train_env.randomize = True
        t0 = time.perf_counter()
        stats = run_episode(agent, train_env, learn=(lr > 0))
        dt = time.perf_counter() - t0
        stats["episode"] = ep
        train_rows.append(stats)

        mode = "RAND" if train_env.randomize else "FIX"
        pbar.set_postfix(
            mode=mode,
            hoops=stats["hoops_passed"],
            rew=f"{stats['reward']:.1f}",
            coll=stats["collided"],
            da=f"{agent.modulator.dopamine:.2f}",
            sec=f"{dt:.1f}s",
        )

        if ep % eval_interval == 0 or ep == train_episodes:
            ev = evaluate_agent(
                agent, course=target_eval_course, num_episodes=eval_episodes, randomize=False, max_steps=max_steps
            )
            ev["after_episode"] = ep
            eval_rows.append(ev)
            ev_key = (ev["eval_hoops_per_min"], ev["eval_mean_reward"])
            is_best = ev_key > best_eval_key
            if is_best:
                best_eval_key = ev_key
                agent.save_weights(run_dir / "best_eval_weights.pt")
            tag = " ★ NEW BEST" if is_best else ""
            tqdm.write(
                f"[EVAL @ ep {ep}/{train_episodes}] hoops/min={ev['eval_hoops_per_min']:.2f} "
                f"(max {ev['eval_max_hoops']}) reward={ev['eval_mean_reward']:.2f} "
                f"coll={ev['eval_collision_rate']:.0%}{tag}"
            )

    agent.save_weights(run_dir / "last_weights.pt")
    _write_csv(run_dir / "train_log.csv", train_rows)
    _write_csv(run_dir / "eval_log.csv", eval_rows)
    print(f"Train-Test logs & weights saved to {run_dir}")
    return run_dir


def _write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        return
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--course", choices=("open_loop", "u_turn", "zigzag", "corner"), default="open_loop")
    p.add_argument("--eval-course", choices=("open_loop", "u_turn", "zigzag", "corner"), default=None)
    p.add_argument("--train-episodes", type=int, default=40)
    p.add_argument("--eval-interval", type=int, default=10)
    p.add_argument("--eval-episodes", type=int, default=5)
    p.add_argument("--lr", type=float, default=0.003)
    p.add_argument("--randomize", action="store_true")
    p.add_argument("--warmup-episodes", type=int, default=0)
    p.add_argument("--resume", type=str, default=None)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", default="runs/train_test")
    args = p.parse_args()

    run_train_test_loop(
        course=args.course,
        eval_course=args.eval_course,
        train_episodes=args.train_episodes,
        eval_interval=args.eval_interval,
        eval_episodes=args.eval_episodes,
        lr=args.lr,
        randomize=args.randomize,
        warmup_episodes=args.warmup_episodes,
        resume=args.resume,
        seed=args.seed,
        out_dir=args.out,
    )


if __name__ == "__main__":
    main()
