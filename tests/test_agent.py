"""End-to-end integration tests for DrosophilaAgent."""

import numpy as np
import torch

from src.agent import DrosophilaAgent


def test_agent_end_to_end_step_and_learning(tmp_path):
    agent = DrosophilaAgent(frame_height=12, frame_width=16, lr=0.02)
    agent.reset()

    # Feed a sequence of uint8 RGB frames with rightward motion on the right half
    for t in range(6):
        frame = np.zeros((12, 16, 3), dtype=np.uint8)
        x = min(15, 9 + t)
        frame[:, x : x + 1, :] = 255
        out = agent.step(frame, reward=0.5, learn=True)

        assert -1.0 <= out.yaw_cmd <= 1.0
        assert 0.0 <= out.forward_cmd <= 1.0

    assert agent.modulator.dopamine > 0.0

    # Save & reload weights round-trip
    ckpt = tmp_path / "cx_weights.pt"
    agent.save_weights(ckpt)
    saved_copy = agent.cx.weights.data.clone()
    agent.cx.weights.data.zero_()
    agent.load_weights(ckpt)
    assert torch.allclose(agent.cx.weights.data, saved_copy)
