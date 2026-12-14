"""Tests for the hoop-based corridor simulator and rollout loop."""

import numpy as np

from src.agent import DrosophilaAgent
from src.sim import CorridorEnv
from src.sim.live_server import LiveSimulation
from src.train import run_episode
from src.train_test import run_train_test_loop


def test_env_renders_walls_and_visible_hoop():
    env = CorridorEnv(seed=0, max_steps=200)
    obs = env.reset()
    assert obs.gray.shape == (12, 16)
    assert obs.hoop_mask.shape == (12, 16)
    assert 0.0 <= obs.gray.min() and obs.gray.max() <= 1.0
    assert obs.gray.std() > 0.05  # textured walls visible
    assert obs.hoop_visible
    assert obs.hoop_size > 0.0
    assert -1.0 <= obs.hoop_dx <= 1.0


def test_hoop_pass_gives_reward_and_advances():
    env = CorridorEnv(seed=0, max_steps=200)
    env.reset()
    # Aim straight at hoop 0 (0.90, 3.75) and fly forward through it
    env.x, env.y, env.theta = 0.90, 3.20, np.pi / 2
    passed = False
    for _ in range(30):
        res = env.step(0.0, 1.0)
        if res.info["passed_hoop"]:
            passed = True
            assert res.reward >= 5.0
            assert res.info["hoops_passed"] == 1
            assert env.hoop_cooldowns[0] > 0
            break
    assert passed

    # Also verify free-order passing: fly through hoop 6 (right side, 3.60, 3.75) directly
    env.x, env.y, env.theta = 3.60, 4.25, -np.pi / 2
    passed_any = False
    for _ in range(20):
        res = env.step(0.0, 1.0)
        if res.info["passed_hoop"]:
            passed_any = True
            assert res.info["hoops_passed"] == 2
            break
    assert passed_any


def test_baseline_rollout_runs():
    env = CorridorEnv(seed=1, max_steps=120)
    agent = DrosophilaAgent(lr=0.0)
    stats = run_episode(agent, env, learn=False)
    assert stats["steps"] > 0
    assert stats["mean_fwd"] > 0.3
    assert 0.0 <= stats["mean_spike_rate"] <= 1.0
    assert np.isfinite(stats["reward"])


def test_live_simulation_serialization():
    sim = LiveSimulation(lr=0.0, seed=0)
    init = sim.init_payload()
    assert init["type"] == "init"
    assert len(init["walls"]) == 4
    assert len(init["hoops"]) == 12

    step = sim.step_and_serialize()
    assert step["type"] == "step"
    assert len(step["gray"]) == 12
    assert len(step["gray"][0]) == 16
    assert len(step["hoop_mask"]) == 12
    assert 0.7 <= step["z"] <= 1.0
    assert -1.0 <= step["yaw_cmd"] <= 1.0


def test_curriculum_courses_and_randomizer():
    for course_name, expected_hoops in (("zigzag", 4), ("corner", 4), ("open_loop", 12)):
        env = CorridorEnv(course=course_name, randomize=True, seed=42)
        env.reset()
        first_pos = (env.hoops[0].cx, env.hoops[0].cy)
        env.reset()
        second_pos = (env.hoops[0].cx, env.hoops[0].cy)
        assert len(env.hoops) == expected_hoops
        assert first_pos != second_pos


def test_train_test_loop_creates_logs_and_weights(tmp_path):
    run_dir = run_train_test_loop(
        course="open_loop",
        train_episodes=4,
        eval_interval=2,
        eval_episodes=2,
        lr=0.01,
        max_steps=40,
        out_dir=tmp_path,
    )
    assert (run_dir / "best_eval_weights.pt").exists()
    assert (run_dir / "last_weights.pt").exists()
    assert (run_dir / "train_log.csv").exists()
    assert (run_dir / "eval_log.csv").exists()
