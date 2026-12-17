"""Isolated CLI entrypoint for Phase 8 verification/execution (pre-flight safe)."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import yaml

_PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from federated.phase8.runner import SUPPORTED_PHASE8_ALGORITHMS, check_storage_guard  # noqa: E402


def load_phase8_config(config_path: Path) -> dict[str, Any]:
    """Load Phase 8 algorithm YAML and merge with base_config if referenced."""
    with open(config_path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    if "base_config" in cfg:
        with open(Path(cfg["base_config"]), "r", encoding="utf-8") as bf:
            base = yaml.safe_load(bf)
        merged = dict(base)
        for k, v in cfg.items():
            if k in ("base_config",):
                continue
            if k == "training_overrides" and isinstance(v, dict):
                merged["training"] = {**merged.get("training", {}), **v}
            elif isinstance(v, dict) and isinstance(merged.get(k), dict):
                merged[k] = {**merged[k], **v}
            else:
                merged[k] = v
        return merged
    return cfg


def main() -> None:
    parser = argparse.ArgumentParser(description="Neuroverse Phase 8 Six-Client Experiment CLI.")
    parser.add_argument(
        "--config",
        type=Path,
        default=Path("/home/janani/Projects/Neuroverse/configs/phase8/phase8_base.yaml"),
    )
    parser.add_argument(
        "--algorithm",
        type=str,
        required=True,
        choices=SUPPORTED_PHASE8_ALGORITHMS,
    )
    parser.add_argument("--dry-run", action="store_true", help="Validate config and storage guard only.")
    args = parser.parse_args()

    cfg = load_phase8_config(args.config)
    free_gb = check_storage_guard(
        Path(cfg["paths"]["checkpoint_dir"]),
        min_free_gb=float(cfg.get("storage", {}).get("min_free_gb", 5.0)),
    )
    summary = {
        "algorithm": args.algorithm,
        "config": str(args.config),
        "seed": int(cfg["seed"]),
        "num_clients": int(cfg["federated"]["num_clients"]),
        "disk_free_gb": free_gb,
        "dry_run": bool(args.dry_run),
    }
    print(json.dumps(summary, indent=2))
    if not args.dry_run:
        raise RuntimeError(
            "Phase 8 dataset staging (Step 0) is not yet executed. Run --dry-run during pre-flight."
        )


if __name__ == "__main__":
    main()
