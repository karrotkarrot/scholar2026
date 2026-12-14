"""Connectome-grounded Central Complex (CX) SNN using snnTorch LIF neurons."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import snntorch as snn
import torch
import torch.nn as nn


@dataclass
class CXOutput:
    """Decoded flight control commands and neural state from the CX SNN."""

    spikes: torch.Tensor       # (N,) current timestep spikes
    membrane: torch.Tensor     # (N,) current membrane potentials
    yaw_cmd: torch.Tensor      # scalar in [-1, 1], positive = turn right, negative = turn left
    forward_cmd: torch.Tensor  # scalar in [0, 1], reduced when looming/braking is high
    pfl3_left_rate: torch.Tensor
    pfl3_right_rate: torch.Tensor


class CentralComplexSNN(nn.Module):
    """Recurrent LIF SNN initialized from the Hemibrain CX connectome."""

    def __init__(
        self,
        connectome_dir: str | Path = "data/connectome",
        beta: float = 0.875,
        threshold: float = 0.35,
        recurrent_gain: float = 1.2,
    ) -> None:
        super().__init__()
        cdir = Path(connectome_dir)
        meta = json.loads((cdir / "cx_metadata.json").read_text(encoding="utf-8"))
        neurons_df = pd.read_csv(cdir / "cx_neurons.csv")
        w_norm = np.load(cdir / "cx_weight_matrix_norm.npy")

        self.num_neurons = int(meta["num_neurons"])
        self.ordered_body_ids: list[int] = meta["ordered_body_ids"]
        self.ordered_types: list[str] = meta["ordered_types"]
        self.recurrent_gain = recurrent_gain

        # Map bodyId -> instance name for L/R lateralization
        id_to_inst = neurons_df.set_index("bodyId")["instance"].fillna("").to_dict()
        self.ordered_instances = [str(id_to_inst.get(bid, "")) for bid in self.ordered_body_ids]

        # Build index groups for key functional populations
        self.groups = self._build_index_groups()

        w_tensor = torch.from_numpy(w_norm).float()
        self.register_buffer("struct_mask", (w_tensor != 0).float())
        self.register_buffer("sign_mask", torch.sign(w_tensor))
        self.weights = nn.Parameter(w_tensor, requires_grad=False)

        self.lif = snn.Leaky(beta=beta, threshold=threshold)
        self.register_buffer("mem", torch.zeros(self.num_neurons))
        self.register_buffer("prev_spikes", torch.zeros(self.num_neurons))

    def _indices_where(self, predicate) -> torch.Tensor:
        idx = [i for i, (t, inst) in enumerate(zip(self.ordered_types, self.ordered_instances)) if predicate(t, inst)]
        return torch.tensor(idx, dtype=torch.long)

    def _build_index_groups(self) -> dict[str, torch.Tensor]:
        return {
            "epg": self._indices_where(lambda t, _: t == "EPG"),
            "pen_a_l": self._indices_where(lambda t, inst: t.startswith("PEN_a") and "_L" in inst),
            "pen_a_r": self._indices_where(lambda t, inst: t.startswith("PEN_a") and "_R" in inst),
            "tubu": self._indices_where(lambda t, _: t.startswith("TuBu")),
            "er": self._indices_where(lambda t, _: t.startswith("ER")),
            "delta7": self._indices_where(lambda t, _: t == "Delta7"),
            "pfl3_l": self._indices_where(lambda t, inst: t == "PFL3" and "_L" in inst),
            "pfl3_r": self._indices_where(lambda t, inst: t == "PFL3" and "_R" in inst),
            "pfl2": self._indices_where(lambda t, _: t == "PFL2"),
            "fc2": self._indices_where(lambda t, _: t.startswith("FC2")),
            "lplc2": self._indices_where(lambda t, _: t == "LPLC2"),
            "dna02": self._indices_where(lambda t, _: t == "DNa02"),
        }

    def reset_state(self) -> None:
        """Reset membrane potentials and previous spike vector."""
        self.mem.zero_()
        self.prev_spikes.zero_()

    def build_external_drive(
        self,
        yaw_imbalance: float | torch.Tensor = 0.0,
        looming_left: float | torch.Tensor = 0.0,
        looming_right: float | torch.Tensor = 0.0,
        forward_drive: float | torch.Tensor = 0.5,
        arousal_gain: float | torch.Tensor = 1.0,
        hoop_dx: float | torch.Tensor = 0.0,
        hoop_size: float | torch.Tensor = 0.0,
    ) -> torch.Tensor:
        """Encode Optic Lobe (T4/T5, LPLC2, hoop landmark) signals into an N-dim input current."""
        drive = torch.zeros(self.num_neurons, device=self.weights.device, dtype=self.weights.dtype)

        # 1. Optical flow & looming avoidance:
        #    Positive yaw_imbalance (more motion on right) -> steer left (PFL3_l)
        #    Negative yaw_imbalance (more motion on left)  -> steer right (PFL3_r)
        imb = torch.as_tensor(yaw_imbalance, device=drive.device, dtype=drive.dtype) * arousal_gain
        loom_l = torch.as_tensor(looming_left, device=drive.device, dtype=drive.dtype)
        loom_r = torch.as_tensor(looming_right, device=drive.device, dtype=drive.dtype)

        # 2. Hoop landmark tracking (TuBu/ER -> EPG + FC2 -> PFL3):
        #    Positive hoop_dx (hoop on right) -> steer right (PFL3_r)
        #    Negative hoop_dx (hoop on left)  -> steer left (PFL3_l)
        h_dx = torch.as_tensor(hoop_dx, device=drive.device, dtype=drive.dtype)
        h_sz = torch.as_tensor(hoop_size, device=drive.device, dtype=drive.dtype)
        hoop_right_drive = torch.clamp(h_dx, min=0.0) * (2.2 + 0.6 * h_sz)
        hoop_left_drive = torch.clamp(-h_dx, min=0.0) * (2.2 + 0.6 * h_sz)

        left_turn_drive = torch.clamp(imb, min=0.0) + 0.7 * loom_r + hoop_left_drive
        right_turn_drive = torch.clamp(-imb, min=0.0) + 0.7 * loom_l + hoop_right_drive

        if len(self.groups["tubu"]) > 0 and h_sz > 0:
            # Visual landmark drive into Anterior Visual Pathway (TuBu -> ER -> EPG)
            drive[self.groups["tubu"]] += 0.5 * (0.3 + h_sz)
        if len(self.groups["pen_a_l"]) > 0:
            drive[self.groups["pen_a_l"]] += 1.1 * left_turn_drive
        if len(self.groups["pen_a_r"]) > 0:
            drive[self.groups["pen_a_r"]] += 1.1 * right_turn_drive
        if len(self.groups["pfl3_l"]) > 0:
            drive[self.groups["pfl3_l"]] += 1.2 * left_turn_drive
        if len(self.groups["pfl3_r"]) > 0:
            drive[self.groups["pfl3_r"]] += 1.2 * right_turn_drive

        # 3. Forward goal drive into FC2; strong looming excites LPLC2 braking
        loom_total = loom_l + loom_r
        if len(self.groups["fc2"]) > 0:
            drive[self.groups["fc2"]] += 0.5 * forward_drive
        if len(self.groups["lplc2"]) > 0:
            drive[self.groups["lplc2"]] += 0.55 * loom_total

        return drive

    def forward(self, external_drive: torch.Tensor) -> CXOutput:
        """Run one discrete LIF timestep over the connectome graph."""
        effective_w = self.weights * self.struct_mask
        synaptic_input = torch.matmul(self.prev_spikes, effective_w) * self.recurrent_gain
        total_input = external_drive + synaptic_input

        spikes, mem = self.lif(total_input, self.mem)
        self.mem = mem.detach()
        self.prev_spikes = spikes.detach()

        pfl3_l_rate = spikes[self.groups["pfl3_l"]].mean() if len(self.groups["pfl3_l"]) > 0 else torch.tensor(0.0)
        pfl3_r_rate = spikes[self.groups["pfl3_r"]].mean() if len(self.groups["pfl3_r"]) > 0 else torch.tensor(0.0)
        lplc2_rate = spikes[self.groups["lplc2"]].mean() if len(self.groups["lplc2"]) > 0 else torch.tensor(0.0)

        # Positive yaw_cmd -> turn right; negative yaw_cmd -> turn left
        yaw_cmd = torch.clamp((pfl3_r_rate - pfl3_l_rate) * 1.8, -1.0, 1.0)
        forward_cmd = torch.clamp(1.0 - 0.75 * lplc2_rate, 0.25, 1.0)

        return CXOutput(
            spikes=spikes,
            membrane=mem,
            yaw_cmd=yaw_cmd,
            forward_cmd=forward_cmd,
            pfl3_left_rate=pfl3_l_rate,
            pfl3_right_rate=pfl3_r_rate,
        )
