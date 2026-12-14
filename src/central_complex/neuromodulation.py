"""Dopamine (R-STDP) and Octopamine (arousal gain) neuromodulation."""

from __future__ import annotations

import torch


class DopamineOctopamineModulator:
    """Hardware-friendly global neuromodulator + local STDP eligibility traces.

    Approximates chemical diffusion using scalar decaying concentration registers
    (dopamine for reward/punishment, octopamine for arousal/gain).
    """

    def __init__(
        self,
        num_neurons: int,
        plastic_mask: torch.Tensor,
        sign_mask: torch.Tensor,
        da_decay: float = 0.875,
        oa_decay: float = 0.75,
        trace_decay: float = 0.875,
        lr: float = 0.01,
        max_weight: float = 1.0,
    ) -> None:
        self.da_decay = da_decay
        self.oa_decay = oa_decay
        self.trace_decay = trace_decay
        self.lr = lr
        self.max_weight = max_weight

        self.plastic_mask = plastic_mask.float()
        self.sign_mask = sign_mask.float()

        self.dopamine = 0.0
        self.octopamine = 0.0
        self.pre_trace = torch.zeros(num_neurons, dtype=torch.float32)
        self.post_trace = torch.zeros(num_neurons, dtype=torch.float32)
        self.eligibility = torch.zeros((num_neurons, num_neurons), dtype=torch.float32)

    def reset(self) -> None:
        """Reset concentration registers and STDP eligibility traces."""
        self.dopamine = 0.0
        self.octopamine = 0.0
        self.pre_trace.zero_()
        self.post_trace.zero_()
        self.eligibility.zero_()

    @property
    def arousal_gain(self) -> float:
        """Octopamine-modulated sensory/steering gain >= 1.0."""
        return 1.0 + max(0.0, self.octopamine)

    def step(
        self,
        weights: torch.Tensor,
        pre_spikes: torch.Tensor,
        post_spikes: torch.Tensor,
        reward: float = 0.0,
        arousal: float = 0.0,
    ) -> torch.Tensor:
        """Update global DA/OA registers, eligibility traces, and plastic weights."""
        self.dopamine = self.da_decay * self.dopamine + float(reward)
        self.octopamine = self.oa_decay * self.octopamine + float(arousal)

        # Update pre/post exponential spike traces
        self.pre_trace = self.trace_decay * self.pre_trace + pre_spikes.detach().cpu()
        self.post_trace = self.trace_decay * self.post_trace + post_spikes.detach().cpu()

        # STDP eligibility: LTP (pre before post) - LTD (post before pre)
        ltp = torch.outer(self.pre_trace, post_spikes.detach().cpu())
        ltd = torch.outer(pre_spikes.detach().cpu(), self.post_trace)
        self.eligibility = self.trace_decay * self.eligibility + (ltp - 0.5 * ltd)

        # R-STDP update gated by dopamine concentration & Dale's Law sign preservation
        if abs(self.dopamine) > 1e-6:
            delta_w = self.lr * self.dopamine * self.eligibility * self.plastic_mask
            with torch.no_grad():
                updated = weights + delta_w.to(weights.device)
                # Keep excitatory >= 0 and inhibitory <= 0 (Dale's Law)
                pos_mask = self.sign_mask > 0
                neg_mask = self.sign_mask < 0
                updated = torch.where(pos_mask, torch.clamp(updated, 0.0, self.max_weight), updated)
                updated = torch.where(neg_mask, torch.clamp(updated, -self.max_weight, 0.0), updated)
                weights.copy_(updated)

        return weights
