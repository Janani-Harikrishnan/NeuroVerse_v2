#!/usr/bin/env python3
"""Step 4: 1-round six-client GPU smoke test for DDPF-Lite and DDPF-Neuro v2 R1.

Zero test-set access (test_manifests={}). Verifies Ray GPU simulation,
Val_macro computation, DDPF C6 diagnostic logging, and RTX 5060 VRAM/runtime.
"""

from __future__ import annotations

import copy
import json
import sys
import time
from pathlib import Path
from typing import Any

import pandas as pd
import torch

PROJECT_ROOT = Path("/home/janani/Projects/Neuroverse")
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from experiments.phase8.run_phase8 import load_phase8_config
from federated.phase8.runner import run_phase8_experiment


def main() -> None:
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU required for Phase 8 smoke test.")
    print(f"GPU: {torch.cuda.get_device_name(0)} | total_GB={torch.cuda.get_device_properties(0).total_memory / (1024**3):.2f}")

    m_root = PROJECT_ROOT / "dataset/phase8_manifests"
    sc_dir = m_root / "scenarios/combined_non_iid"
    client_manifests = {f"C{k}": sc_dir / f"C{k}.csv" for k in range(1, 7)}
    val_manifests = {
        "brats2021": m_root / "brats21_val.csv",
        "brats_africa": m_root / "africa_val_glioma.csv",
    }

    smoke_root = PROJECT_ROOT / "results/phase8/smoke_test"
    results: dict[str, Any] = {}

    for algo, cfg_file in (("ddpf_lite", "ddpf_lite.yaml"), ("ddpf_v2_r1", "ddpf_v2_r1.yaml")):
        cfg = copy.deepcopy(load_phase8_config(PROJECT_ROOT / "configs/phase8" / cfg_file))
        cfg["federated"]["num_rounds"] = 1
        cfg["federated"]["val_interval"] = 1
        cfg["paths"]["checkpoint_dir"] = str(smoke_root / "checkpoints")
        cfg["paths"]["log_dir"] = str(smoke_root / "logs")

        torch.cuda.reset_peak_memory_stats()
        t0 = time.time()
        res = run_phase8_experiment(
            cfg=cfg,
            algorithm=algo,
            scenario="combined_non_iid",
            client_manifests=client_manifests,
            val_manifests=val_manifests,
            test_manifests={},  # Never evaluate held-out test sets during smoke testing
            run_name=f"smoke_{algo}_r1_seed42",
            force=True,
        )
        elapsed = time.time() - t0
        log_dir = smoke_root / "logs" / f"smoke_{algo}_r1_seed42"
        diag_df = pd.read_csv(log_dir / "client_round_diagnostics.csv")
        hist_df = pd.read_csv(log_dir / "round_history.csv")
        c6_diag = diag_df[diag_df["client_id"] == "C6"].iloc[0].to_dict()
        results[algo] = {
            "wall_seconds": round(elapsed, 2),
            "round_history": hist_df.to_dict(orient="records"),
            "c6_diagnostics": c6_diag,
            "all_clients_diag": diag_df[["client_id", "num_examples", "reliability_score", "cos_to_median", "norm_ratio", "aggregation_weight"]].to_dict(orient="records"),
            "best_val_macro_dice": res["best_val_macro_dice"],
        }

    with open(smoke_root / "smoke_test_summary.json", "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    print("STEP 4 SMOKE TEST COMPLETE:")
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
