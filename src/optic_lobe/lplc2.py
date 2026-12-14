"""LPLC2 looming (rapid obstacle approach) detector using snnTorch LIF."""

from __future__ import annotations

from dataclasses import dataclass

import snntorch as snn
import torch
import torch.nn as nn


@dataclass
class LoomingOutput:
    """Spiking and analog looming signals for left/right visual hemifields."""

    spikes: torch.Tensor          # (2,) [left_loom, right_loom]
    membrane: torch.Tensor        # (2,)
    expansion_score: torch.Tensor # scalar outward radial expansion strength


class LPLC2LoomingDetector(nn.Module):
    """Detects outward radial motion (looming) while rejecting uniform panning.

    Pools outward-directed T4/T5 channels across quadrants:
      - Right half moving Right (+x) paired with Left half moving Left (-x)
      - Bottom half moving Down (+y) paired with Top half moving Up (-y)
    """

    def __init__(
        self,
        beta: float = 0.75,
        threshold: float = 0.05,
        gain: float = 4.0,
        center_roi_fraction: float = 0.6,
    ) -> None:
        super().__init__()
        self.gain = gain
        self.center_roi_fraction = center_roi_fraction
        self.lif = snn.Leaky(beta=beta, threshold=threshold)
        self.register_buffer("mem", torch.zeros(2))

    def reset_state(self) -> None:
        """Reset LIF membrane potential."""
        self.mem.zero_()

    def forward(
        self,
        direction_maps: torch.Tensor,
        ignore_mask: torch.Tensor | None = None,
    ) -> LoomingOutput:
        """Evaluate looming from T4/T5 direction_maps of shape (4, H, W).

        Optional ignore_mask (H, W) in {0, 1} masks out target hoop regions so
        approaching an open hoop does not trigger obstacle looming.
        """
        if ignore_mask is not None:
            direction_maps = direction_maps * (1.0 - ignore_mask.unsqueeze(0))
        # Channel order: 0=Right, 1=Left, 2=Down, 3=Up
        _, h, w = direction_maps.shape
        mid_y, mid_x = h // 2, w // 2
        half_roi_x = max(1, int(round(w * self.center_roi_fraction * 0.5)))
        x0 = max(0, mid_x - half_roi_x)
        x1 = min(w, mid_x + half_roi_x)

        out_right = direction_maps[0, :, mid_x:x1].mean()
        out_left = direction_maps[1, :, x0:mid_x].mean()
        out_down = direction_maps[2, mid_y:, x0:x1].mean()
        out_up = direction_maps[3, :mid_y, x0:x1].mean()

        # Geometric mean suppresses uniform translation (one side ~0 -> product ~0)
        horiz_loom = torch.sqrt(torch.clamp(out_left * out_right, min=0.0) + 1e-12)
        vert_loom = torch.sqrt(torch.clamp(out_up * out_down, min=0.0) + 1e-12)
        expansion = self.gain * (horiz_loom + vert_loom)

        # Bias left/right LPLC2 units by which horizontal side expands faster
        left_drive = expansion * (0.5 + out_left / (out_left + out_right + 1e-6))
        right_drive = expansion * (0.5 + out_right / (out_left + out_right + 1e-6))
        drive = torch.stack([left_drive, right_drive])

        spk, mem = self.lif(drive, self.mem)
        self.mem = mem.detach()

        return LoomingOutput(spikes=spk, membrane=mem, expansion_score=expansion)
