"""Unit tests for Optic Lobe T4/T5 motion and LPLC2 looming detectors."""

import torch

from src.optic_lobe import LPLC2LoomingDetector, T4T5MotionDetector


def _make_bar_frame(h: int, w: int, x_pos: int) -> torch.Tensor:
    frame = torch.zeros(h, w)
    frame[:, max(0, x_pos) : min(w, x_pos + 2)] = 1.0
    return frame


def _make_square_frame(h: int, w: int, radius: int) -> torch.Tensor:
    frame = torch.zeros(h, w)
    cy, cx = h // 2, w // 2
    y0, y1 = max(0, cy - radius), min(h, cy + radius)
    x0, x1 = max(0, cx - radius), min(w, cx + radius)
    frame[y0:y1, x0:x1] = 1.0
    return frame


def test_t4_t5_directional_selectivity():
    det = T4T5MotionDetector(height=12, width=16, delay_alpha=0.5)
    # Move bright bar rightward across frames
    right_scores = []
    left_scores = []
    for x in range(2, 10):
        out = det(_make_bar_frame(12, 16, x))
        right_scores.append(out.direction_maps[0].sum().item())
        left_scores.append(out.direction_maps[1].sum().item())

    assert sum(right_scores) > sum(left_scores) * 2.0

    # Reset and move bar leftward
    det.reset_state()
    right_scores.clear()
    left_scores.clear()
    for x in range(12, 4, -1):
        out = det(_make_bar_frame(12, 16, x))
        right_scores.append(out.direction_maps[0].sum().item())
        left_scores.append(out.direction_maps[1].sum().item())

    assert sum(left_scores) > sum(right_scores) * 2.0


def test_lplc2_looming_vs_panning():
    mot = T4T5MotionDetector(height=16, width=16, delay_alpha=0.5)
    loom = LPLC2LoomingDetector(beta=0.75, threshold=0.04, gain=6.0)

    # Expanding square (looming) should yield high expansion_score and spikes
    loom_scores = []
    loom_spikes = 0.0
    for r in (1, 2, 3, 4, 5, 6):
        m_out = mot(_make_square_frame(16, 16, r))
        l_out = loom(m_out.direction_maps)
        loom_scores.append(l_out.expansion_score.item())
        loom_spikes += l_out.spikes.sum().item()

    assert max(loom_scores) > 0.05
    assert loom_spikes >= 1.0

    # Pure horizontal translation (panning) should have near-zero looming expansion
    mot.reset_state()
    loom.reset_state()
    pan_scores = []
    for x in range(2, 10):
        m_out = mot(_make_bar_frame(16, 16, x))
        l_out = loom(m_out.direction_maps)
        pan_scores.append(l_out.expansion_score.item())

    assert max(pan_scores) < max(loom_scores) * 0.25
