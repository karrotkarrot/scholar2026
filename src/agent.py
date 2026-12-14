"""End-to-end Drosophila Optic Lobe + Central Complex + R-STDP agent."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

from src.central_complex import CXOutput, CentralComplexSNN, DopamineOctopamineModulator
from src.optic_lobe import LPLC2LoomingDetector, LoomingOutput, MotionOutput, T4T5MotionDetector


@dataclass
class AgentStepOutput:
    """Complete per-tick output from the Optic Lobe -> CX -> Modulator pipeline."""

    yaw_cmd: float       # [-1, 1] (+ right, - left)
    forward_cmd: float   # [0, 1]
    motion: MotionOutput
    looming: LoomingOutput
    cx: CXOutput
    dopamine: float
    octopamine: float


def build_default_plastic_mask(cx: CentralComplexSNN) -> torch.Tensor:
    """Restrict R-STDP plasticity to excitatory visual-to-compass and goal-to-steering pathways.

    Keeps the internal EPG <-> PEN <-> Delta7 compass backbone and inhibitory ER weights fixed.
    """
    mask = torch.zeros_like(cx.struct_mask)
    pre_visual = cx.groups["tubu"]
    post_compass = cx.groups["epg"]
    if len(pre_visual) > 0 and len(post_compass) > 0:
        mask[pre_visual[:, None], post_compass[None, :]] = 1.0

    pre_goal = cx.groups["fc2"]
    post_steer = torch.cat([cx.groups["pfl3_l"], cx.groups["pfl3_r"]])
    if len(pre_goal) > 0 and len(post_steer) > 0:
        mask[pre_goal[:, None], post_steer[None, :]] = 1.0

    return mask * cx.struct_mask


class DrosophilaAgent(nn.Module):
    """Unified Optic Lobe + Central Complex SNN flight controller."""

    def __init__(
        self,
        frame_height: int = 12,
        frame_width: int = 16,
        connectome_dir: str | Path = "data/connectome",
        lr: float = 0.003,
        plastic_mask: torch.Tensor | None = None,
    ) -> None:
        super().__init__()
        self.optic_motion = T4T5MotionDetector(height=frame_height, width=frame_width)
        self.optic_looming = LPLC2LoomingDetector(
            beta=0.80, threshold=0.13, gain=4.5, center_roi_fraction=0.6
        )
        self.cx = CentralComplexSNN(connectome_dir=connectome_dir)
        self._blind_latch_steps = 0
        self._last_hoop_dx = 0.0
        self._last_hoop_size = 0.0
        self._saccade_steps = 0
        self._saccade_cooldown = 0
        self._saccade_dir = 1.0
        self._last_yaw_sign = 1.0
        self._saccade_steps = 0
        self._saccade_cooldown = 0
        self._saccade_dir = 1.0  # +1 right, -1 left
        self._last_yaw_sign = 1.0

        p_mask = plastic_mask if plastic_mask is not None else build_default_plastic_mask(self.cx)
        self.modulator = DopamineOctopamineModulator(
            num_neurons=self.cx.num_neurons,
            plastic_mask=p_mask,
            sign_mask=self.cx.sign_mask,
            lr=lr,
        )

    def reset(self) -> None:
        """Reset all temporal states (Optic Lobe, CX, and neuromodulator registers)."""
        self.optic_motion.reset_state()
        self.optic_looming.reset_state()
        self.cx.reset_state()
        self.modulator.reset()
        self._blind_latch_steps = 0
        self._last_hoop_dx = 0.0
        self._last_hoop_size = 0.0
        self._saccade_steps = 0
        self._saccade_cooldown = 0
        self._saccade_dir = 1.0
        self._last_yaw_sign = 1.0

    def _prepare_frame(self, frame: np.ndarray | torch.Tensor) -> torch.Tensor:
        if isinstance(frame, np.ndarray):
            tensor = torch.from_numpy(frame).float()
        else:
            tensor = frame.float()
        if tensor.ndim == 3 and tensor.shape[-1] in (1, 3):
            # Convert HWC to grayscale HW
            tensor = tensor.mean(dim=-1)
        if tensor.max() > 1.0:
            tensor = tensor / 255.0
        return tensor.to(self.cx.weights.device)

    def step(
        self,
        frame: np.ndarray | torch.Tensor,
        forward_drive: float = 0.6,
        reward: float = 0.0,
        arousal: float | None = None,
        learn: bool = False,
        hoop_mask: np.ndarray | torch.Tensor | None = None,
        hoop_dx: float = 0.0,
        hoop_size: float = 0.0,
        hoop_visible: bool = False,
    ) -> AgentStepOutput:
        """Process one visual frame (+ optional hoop landmark) and return flight commands."""
        gray = self._prepare_frame(frame)
        motion = self.optic_motion(gray)

        ignore_mask = None
        if hoop_mask is not None:
            ignore_mask = (
                torch.from_numpy(hoop_mask).float()
                if isinstance(hoop_mask, np.ndarray)
                else hoop_mask.float()
            ).to(gray.device)
        looming = self.optic_looming(motion.direction_maps, ignore_mask=ignore_mask)

        # Blind-zone latch: if a close hoop just left FOV, keep momentum straight briefly
        if hoop_visible:
            self._last_hoop_dx = hoop_dx
            self._last_hoop_size = hoop_size
            self._blind_latch_steps = 0
            eff_dx, eff_size = hoop_dx, hoop_size
        elif self._last_hoop_size > 0.55 and self._blind_latch_steps < 5:
            self._blind_latch_steps += 1
            eff_dx, eff_size = 0.0, 0.3
        else:
            self._last_hoop_size = 0.0
            eff_dx, eff_size = hoop_dx, hoop_size

        # Saccade sharp-turn latch: suppress spurious triggers while aligned on a visible hoop
        if self._saccade_cooldown > 0:
            self._saccade_cooldown -= 1
        hoop_centered = hoop_visible and abs(hoop_dx) < 0.35 and hoop_size > 0.12
        if (
            looming.spikes.sum().item() > 0
            and self._saccade_steps == 0
            and self._saccade_cooldown == 0
            and not hoop_centered
        ):
            self._saccade_steps = 5
            self._saccade_cooldown = 12
            self.optic_looming.reset_state()
            if hoop_visible and abs(hoop_dx) > 0.1:
                self._saccade_dir = 1.0 if hoop_dx > 0.0 else -1.0
            elif abs(motion.yaw_imbalance.item()) > 1e-3:
                # More flow on right -> left is more open (-1); more flow on left -> right (+1)
                self._saccade_dir = -1.0 if motion.yaw_imbalance.item() > 0.0 else 1.0
            else:
                self._saccade_dir = self._last_yaw_sign

        # Auto-arousal from looming spikes if not explicitly provided
        auto_arousal = float(looming.spikes.sum().item()) * 0.5
        effective_arousal = auto_arousal if arousal is None else arousal

        pre_spikes = self.cx.prev_spikes.clone()
        if self._saccade_steps > 0:
            self._saccade_steps -= 1
            if self._saccade_steps == 0:
                self.optic_looming.reset_state()
            # Drive CX strongly toward saccade direction & brake forward speed
            saccade_l = 1.2 if self._saccade_dir > 0 else 0.0
            saccade_r = 1.2 if self._saccade_dir < 0 else 0.0
            drive = self.cx.build_external_drive(
                yaw_imbalance=0.0,
                looming_left=saccade_l,
                looming_right=saccade_r,
                forward_drive=0.1,
                arousal_gain=self.modulator.arousal_gain,
                hoop_dx=0.0,
                hoop_size=0.0,
            )
            cx_out = self.cx(drive)
            yaw_cmd = float(np.clip(self._saccade_dir * max(0.85, abs(cx_out.yaw_cmd.item())), -1.0, 1.0))
            forward_cmd = min(float(cx_out.forward_cmd.item()), 0.1)
        else:
            drive = self.cx.build_external_drive(
                yaw_imbalance=motion.yaw_imbalance * 4.0,
                looming_left=looming.spikes[0],
                looming_right=looming.spikes[1],
                forward_drive=forward_drive,
                arousal_gain=self.modulator.arousal_gain,
                hoop_dx=eff_dx,
                hoop_size=eff_size,
            )
            cx_out = self.cx(drive)
            yaw_cmd = float(cx_out.yaw_cmd.item())
            forward_cmd = float(cx_out.forward_cmd.item())

        if abs(yaw_cmd) > 0.05:
            self._last_yaw_sign = 1.0 if yaw_cmd > 0.0 else -1.0

        if learn:
            # Small exploration noise on yaw during training so R-STDP discovers better trajectories
            yaw_cmd = float(np.clip(yaw_cmd + np.random.normal(0.0, 0.04), -1.0, 1.0))
            self.modulator.step(
                self.cx.weights.data,
                pre_spikes=pre_spikes,
                post_spikes=cx_out.spikes,
                reward=reward,
                arousal=effective_arousal,
            )

        return AgentStepOutput(
            yaw_cmd=yaw_cmd,
            forward_cmd=forward_cmd,
            motion=motion,
            looming=looming,
            cx=cx_out,
            dopamine=self.modulator.dopamine,
            octopamine=self.modulator.octopamine,
        )

    def save_weights(self, path: str | Path) -> None:
        """Save current CX synaptic weights to disk."""
        out_path = Path(path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(self.cx.weights.data.cpu(), out_path)

    def load_weights(self, path: str | Path) -> None:
        """Load saved CX synaptic weights from disk."""
        loaded = torch.load(path, map_location=self.cx.weights.device, weights_only=True)
        with torch.no_grad():
            self.cx.weights.copy_(loaded)
