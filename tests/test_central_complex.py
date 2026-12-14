"""Unit tests for connectome-grounded Central Complex SNN and R-STDP."""

import torch

from src.central_complex import CentralComplexSNN, DopamineOctopamineModulator


def test_cx_loads_hemibrain_and_steers_directionally():
    cx = CentralComplexSNN(connectome_dir="data/connectome")
    assert cx.num_neurons == 708
    assert len(cx.groups["epg"]) == 46
    assert len(cx.groups["pfl3_l"]) > 0
    assert len(cx.groups["pfl3_r"]) > 0

    # Right-side motion imbalance (> 0) should drive left turn (yaw_cmd < 0)
    cx.reset_state()
    yaw_right_imbalance = []
    for _ in range(10):
        drive = cx.build_external_drive(yaw_imbalance=0.8)
        out = cx(drive)
        yaw_right_imbalance.append(out.yaw_cmd.item())

    assert sum(yaw_right_imbalance) < 0.0

    # Left-side motion imbalance (< 0) should drive right turn (yaw_cmd > 0)
    cx.reset_state()
    yaw_left_imbalance = []
    for _ in range(10):
        drive = cx.build_external_drive(yaw_imbalance=-0.8)
        out = cx(drive)
        yaw_left_imbalance.append(out.yaw_cmd.item())

    assert sum(yaw_left_imbalance) > 0.0


def test_looming_reduces_forward_cmd():
    cx = CentralComplexSNN(connectome_dir="data/connectome")
    cx.reset_state()
    fwd_clear = []
    for _ in range(8):
        out = cx(cx.build_external_drive(forward_drive=0.8, looming_left=0.0, looming_right=0.0))
        fwd_clear.append(out.forward_cmd.item())

    cx.reset_state()
    fwd_loom = []
    for _ in range(8):
        out = cx(cx.build_external_drive(forward_drive=0.8, looming_left=1.0, looming_right=1.0))
        fwd_loom.append(out.forward_cmd.item())

    assert sum(fwd_loom) < sum(fwd_clear)


def test_rstdp_preserves_dales_law_and_sparsity():
    cx = CentralComplexSNN(connectome_dir="data/connectome")
    mod = DopamineOctopamineModulator(
        num_neurons=cx.num_neurons,
        plastic_mask=cx.struct_mask,
        sign_mask=cx.sign_mask,
        lr=0.05,
    )
    initial_signs = torch.sign(cx.weights.data.clone())
    initial_zeros = cx.weights.data == 0

    for _ in range(5):
        pre = cx.prev_spikes.clone()
        out = cx(cx.build_external_drive(yaw_imbalance=0.6))
        mod.step(cx.weights.data, pre_spikes=pre, post_spikes=out.spikes, reward=1.0, arousal=0.5)

    # Zero synapses stay zero; non-zero signs never flip
    assert torch.all(cx.weights.data[initial_zeros] == 0)
    assert torch.all(torch.sign(cx.weights.data) * initial_signs >= 0)
    assert mod.arousal_gain > 1.0
