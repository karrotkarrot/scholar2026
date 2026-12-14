"""T4 (ON) and T5 (OFF) 4-direction Hassenstein-Reichardt motion detector."""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class MotionOutput:
    """Structured output from T4/T5 motion detection."""

    # Direction order: [Right (+x), Left (-x), Down (+y), Up (-y)]
    direction_maps: torch.Tensor  # (4, H, W)
    left_hemifield_flow: torch.Tensor
    right_hemifield_flow: torch.Tensor
    yaw_imbalance: torch.Tensor  # positive -> more motion on right -> steer left
    spikes: torch.Tensor         # binary spike representation of direction_maps


class T4T5MotionDetector(nn.Module):
    """Parametric 2D grid T4 (ON) and T5 (OFF) motion detector.

    Models lamina temporal differentiation into ON/OFF channels followed by
    opponent Hassenstein-Reichardt correlation along 4 cardinal directions.
    """

    def __init__(
        self,
        height: int = 12,
        width: int = 16,
        delay_alpha: float = 0.6,
        spike_threshold: float = 0.02,
    ) -> None:
        super().__init__()
        self.height = height
        self.width = width
        self.delay_alpha = delay_alpha
        self.spike_threshold = spike_threshold

        self.register_buffer("prev_frame", torch.zeros(height, width))
        self.register_buffer("delay_on", torch.zeros(height, width))
        self.register_buffer("delay_off", torch.zeros(height, width))
        self._initialized = False

    def reset_state(self) -> None:
        """Reset temporal frame and delay buffers."""
        self.prev_frame.zero_()
        self.delay_on.zero_()
        self.delay_off.zero_()
        self._initialized = False

    @staticmethod
    def _hrc_pair(curr: torch.Tensor, delayed: torch.Tensor, dy: int, dx: int) -> torch.Tensor:
        """Opponent Hassenstein-Reichardt correlation along shift (dy, dx)."""
        # Shift current and delayed fields by 1 pixel along (dy, dx)
        pad = (1, 1, 1, 1)
        curr_p = F.pad(curr.unsqueeze(0), pad, mode="replicate").squeeze(0)
        del_p = F.pad(delayed.unsqueeze(0), pad, mode="replicate").squeeze(0)

        h, w = curr.shape
        y0, y1 = 1 - dy, 1 - dy + h
        x0, x1 = 1 - dx, 1 - dx + w

        # Preferred direction: delayed(x - dx) * curr(x) minus null: delayed(x) * curr(x - dx)
        preferred = del_p[y0:y1, x0:x1] * curr
        null = delayed * curr_p[y0:y1, x0:x1]
        return torch.clamp(preferred - null, min=0.0)

    def _compute_4dir(self, curr: torch.Tensor, delayed: torch.Tensor) -> torch.Tensor:
        """Compute [Right, Left, Down, Up] motion maps for one channel."""
        shifts = ((0, 1), (0, -1), (1, 0), (-1, 0))
        return torch.stack([self._hrc_pair(curr, delayed, dy, dx) for dy, dx in shifts], dim=0)

    def forward(self, frame: torch.Tensor) -> MotionOutput:
        """Process a single grayscale frame of shape (H, W) or (1, H, W) in [0, 1]."""
        if frame.ndim == 3:
            frame = frame.squeeze(0)
        if frame.shape != (self.height, self.width):
            frame = F.interpolate(
                frame.unsqueeze(0).unsqueeze(0),
                size=(self.height, self.width),
                mode="bilinear",
                align_corners=False,
            ).squeeze(0).squeeze(0)

        if not self._initialized:
            self.prev_frame.copy_(frame)
            self._initialized = True
            zeros = torch.zeros(4, self.height, self.width, device=frame.device, dtype=frame.dtype)
            zero_scalar = torch.tensor(0.0, device=frame.device, dtype=frame.dtype)
            return MotionOutput(zeros, zero_scalar, zero_scalar, zero_scalar, zeros)

        delta = frame - self.prev_frame
        self.prev_frame.copy_(frame)

        on_curr = torch.clamp(delta, min=0.0)
        off_curr = torch.clamp(-delta, min=0.0)

        t4_maps = self._compute_4dir(on_curr, self.delay_on)
        t5_maps = self._compute_4dir(off_curr, self.delay_off)

        a = self.delay_alpha
        self.delay_on.copy_(a * self.delay_on + (1.0 - a) * on_curr)
        self.delay_off.copy_(a * self.delay_off + (1.0 - a) * off_curr)

        direction_maps = t4_maps + t5_maps
        mid_x = self.width // 2
        left_flow = direction_maps[:, :, :mid_x].mean()
        right_flow = direction_maps[:, :, mid_x:].mean()
        yaw_imbalance = right_flow - left_flow
        spikes = (direction_maps >= self.spike_threshold).to(frame.dtype)

        return MotionOutput(
            direction_maps=direction_maps,
            left_hemifield_flow=left_flow,
            right_hemifield_flow=right_flow,
            yaw_imbalance=yaw_imbalance,
            spikes=spikes,
        )
