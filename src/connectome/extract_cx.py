"""Extract Central Complex (CX) neurons and synaptic adjacency matrix from neuPrint.

Reads NEUPRINT_SERVER, NEUPRINT_DATASET, NEUPRINT_APPLICATION_CREDENTIALS,
and CONNECTOME_DATA_DIR from `.env`.
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from dotenv import load_dotenv
from neuprint import Client, NeuronCriteria, connection_table_to_matrix, fetch_adjacencies, fetch_neurons

# Regex matching core Central Complex + visual bridge (TuBu/ER) + looming (LPLC2) + descending (DNa02/DNp01)
CX_FULL_TYPE_REGEX = (
    r"^(EPG|PEN_a.*|PEN_b.*|Delta7|PFL[123]|FC2[ABC]|hDeltaB|ER.*|TuBu.*|LPLC2|DNa02|DNp01)$"
)


def infer_cell_sign(cell_type: str) -> int:
    """Return +1 (excitatory) or -1 (inhibitory) for Hemibrain CX/bridge types."""
    if not cell_type:
        return 1
    if cell_type == "Delta7" or cell_type.startswith("ER"):
        return -1  # Delta7 (glutamatergic) & ER ring neurons (GABAergic) are inhibitory
    return 1


def extract_central_complex(min_total_weight: int = 3) -> Path:
    """Query neuPrint for core CX neurons and save normalized signed matrices."""
    load_dotenv()

    server = os.getenv("NEUPRINT_SERVER", "neuprint.janelia.org").strip()
    dataset = os.getenv("NEUPRINT_DATASET", "hemibrain:v1.2.1").strip()
    token = os.getenv("NEUPRINT_APPLICATION_CREDENTIALS", "").strip()
    out_dir = Path(os.getenv("CONNECTOME_DATA_DIR", "data/connectome"))

    if not token:
        raise RuntimeError(
            "NEUPRINT_APPLICATION_CREDENTIALS is empty in .env. "
            "Paste your token from https://neuprint.janelia.org/ -> Auth Token into .env first."
        )

    out_dir.mkdir(parents=True, exist_ok=True)
    client = Client(server, dataset=dataset, token=token)

    criteria = NeuronCriteria(type=CX_FULL_TYPE_REGEX, regex=True, status="Traced")
    neurons_df = fetch_neurons(criteria, omit_rois=True, client=client)
    if neurons_df.empty:
        raise RuntimeError("No traced CX neurons returned from neuPrint.")

    body_ids = neurons_df["bodyId"].tolist()
    _, conn_df = fetch_adjacencies(
        sources=body_ids,
        targets=body_ids,
        min_total_weight=min_total_weight,
        omit_rois=True,
        client=client,
    )

    # Build square N x N matrix (rows=pre/source, cols=post/target) sorted by (type, bodyId)
    adj_matrix = connection_table_to_matrix(conn_df, "bodyId", make_square=True)
    id_to_type = neurons_df.set_index("bodyId")["type"].to_dict()
    ordered_ids = sorted(adj_matrix.index.tolist(), key=lambda bid: (id_to_type.get(bid, ""), bid))
    adj_matrix = adj_matrix.reindex(index=ordered_ids, columns=ordered_ids, fill_value=0.0)
    signs = np.array([infer_cell_sign(id_to_type.get(bid, "")) for bid in ordered_ids], dtype=np.float32)

    raw_weights = adj_matrix.to_numpy(dtype=np.float32)
    signed_weights = raw_weights * signs[:, None]

    # Normalize each postsynaptic column by its total incoming absolute weight (avoid div by zero)
    col_sums = np.abs(signed_weights).sum(axis=0, keepdims=True)
    col_sums[col_sums == 0] = 1.0
    norm_weights = signed_weights / col_sums

    neurons_df.to_csv(out_dir / "cx_neurons.csv", index=False)
    conn_df.to_csv(out_dir / "cx_adjacencies.csv", index=False)
    np.save(out_dir / "cx_weight_matrix_raw.npy", raw_weights)
    np.save(out_dir / "cx_weight_matrix_norm.npy", norm_weights)

    meta = {
        "server": server,
        "dataset": dataset,
        "min_total_weight": min_total_weight,
        "num_neurons": len(ordered_ids),
        "num_connections": int(len(conn_df)),
        "cell_type_counts": neurons_df["type"].value_counts().to_dict(),
        "ordered_body_ids": [int(x) for x in ordered_ids],
        "ordered_types": [id_to_type.get(bid, "unknown") for bid in ordered_ids],
    }
    (out_dir / "cx_metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return out_dir


if __name__ == "__main__":
    try:
        saved_dir = extract_central_complex()
        print(f"Saved Central Complex connectome to {saved_dir}")
    except Exception as exc:
        print(f"[extract_cx] {exc}", file=sys.stderr)
        sys.exit(1)
