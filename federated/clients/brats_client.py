"""Flower 1.30.0 ClientApp factory for BraTS 2021 federated segmentation."""

from __future__ import annotations

import gc
from pathlib import Path
from typing import Any

from flwr.app import ArrayRecord, Context, Message, MetricRecord, RecordDict
from flwr.clientapp import ClientApp

from federated.evaluation.fl_evaluator import evaluate_model_on_split
from federated.models.unet_fl import build_fl_model
from federated.training.local_trainer import build_client_train_loader, run_local_training
from federated.utils.state import (
    atomic_torch_save,
    get_bn_parameter_keys,
    get_trainable_param_names,
    merge_fedbn_state_dict,
    split_fedbn_state_dict,
)


def build_client_app(
    cfg: dict[str, Any],
    algorithm: str,
    scenario_dir: Path,
    run_ckpt_dir: Path,
) -> ClientApp:
    """Create a Flower 1.30.0 ClientApp bound to one scenario and checkpoint dir."""
    algo = algorithm.lower()
    client_states_dir = run_ckpt_dir / "client_states"
    client_states_dir.mkdir(parents=True, exist_ok=True)
    preproc_dir = Path(cfg["paths"]["preprocessed_dir"])
    splits_dir = Path(cfg["paths"]["splits_dir"])

    client_app = ClientApp()

    @client_app.train()
    def train(msg: Message, context: Context) -> Message:
        # Flower 1.30.0 ArrayRecord.to_torch_state_dict checks sys.modules['torch'].
        import torch

        if not torch.cuda.is_available():
            raise RuntimeError("CUDA GPU is required for Neuroverse federated clients.")
        device = torch.device("cuda:0")

        partition_id = int(context.node_config["partition-id"])
        cid = f"C{partition_id + 1}"
        server_round = int(msg.content["config"]["server-round"])

        model = build_fl_model(algo, cfg["model"])
        incoming_sd = msg.content["arrays"].to_torch_state_dict()

        if algo == "fedbn":
            bn_keys = get_bn_parameter_keys(model)
            bn_path = client_states_dir / f"{cid}_fedbn.pt"
            if bn_path.exists():
                bn_local_sd = torch.load(bn_path, map_location="cpu", weights_only=True)
            else:
                # Initialize client BN state from initial global model on round 1.
                _, bn_local_sd = split_fedbn_state_dict(model.state_dict(), bn_keys)
            merged_sd = merge_fedbn_state_dict(incoming_sd, bn_local_sd)
            model.load_state_dict(merged_sd, strict=True)
        else:
            bn_local_sd = None
            model.load_state_dict(incoming_sd, strict=True)

        c_server = None
        c_local = None
        if algo == "scaffold":
            c_server = msg.content["c_server"].to_torch_state_dict()
            c_path = client_states_dir / f"{cid}_scaffold.pt"
            if c_path.exists():
                c_local = torch.load(c_path, map_location="cpu", weights_only=True)
            else:
                trainable = get_trainable_param_names(model)
                sd_ref = model.state_dict()
                c_local = {
                    k: torch.zeros_like(sd_ref[k], dtype=torch.float32, device="cpu")
                    for k in trainable
                }

        client_csv = scenario_dir / f"{cid}.csv"
        seed = int(cfg["seed"]) + server_round * 100 + partition_id
        train_ds, train_loader = build_client_train_loader(
            client_csv=client_csv,
            preprocessed_train_dir=preproc_dir / "train",
            cfg=cfg,
            seed=seed,
        )

        # Allow strategy config override of proximal_mu
        local_cfg = dict(cfg)
        local_cfg["training"] = dict(cfg["training"])
        if "proximal-mu" in msg.content["config"]:
            local_cfg["training"]["proximal_mu"] = float(msg.content["config"]["proximal-mu"])

        res = run_local_training(
            model=model,
            algorithm=algo,
            client_id=cid,
            server_round=server_round,
            train_loader=train_loader,
            train_ds=train_ds,
            cfg=local_cfg,
            device=device,
            c_server=c_server,
            c_local=c_local,
            bn_local_sd=bn_local_sd,
            show_progress=bool(cfg.get("logging", {}).get("show_client_progress", True)),
        )

        # Persist client state & local snapshot atomically for resume and per-client eval.
        atomic_torch_save(res["full_state_dict"], client_states_dir / f"{cid}_latest.pt")
        if algo == "fedbn" and res["bn_state_dict"] is not None:
            atomic_torch_save(res["bn_state_dict"], client_states_dir / f"{cid}_fedbn.pt")
            atomic_torch_save(
                res["bn_state_dict"], client_states_dir / f"{cid}_fedbn_r{server_round}.pt"
            )
        if algo == "scaffold" and res["c_local_new"] is not None:
            atomic_torch_save(res["c_local_new"], client_states_dir / f"{cid}_scaffold.pt")

        reply_dict: dict[str, Any] = {
            "arrays": ArrayRecord(res["upload_state_dict"]),
            "metrics": MetricRecord(res["metrics"]),
        }
        if algo == "scaffold" and res["delta_c"] is not None:
            reply_dict["delta_c"] = ArrayRecord(res["delta_c"])

        del model, train_loader, train_ds, res
        gc.collect()
        torch.cuda.empty_cache()

        return Message(content=RecordDict(reply_dict), reply_to=msg)

    @client_app.evaluate()
    def evaluate(msg: Message, context: Context) -> Message:
        import torch

        if not torch.cuda.is_available():
            raise RuntimeError("CUDA GPU is required for Neuroverse federated evaluation.")
        device = torch.device("cuda:0")

        partition_id = int(context.node_config["partition-id"])
        cid = f"C{partition_id + 1}"
        server_round = int(msg.content["config"]["server-round"])

        model = build_fl_model(algo, cfg["model"])
        incoming_sd = msg.content["arrays"].to_torch_state_dict()
        if algo == "fedbn":
            bn_path = client_states_dir / f"{cid}_fedbn.pt"
            bn_local_sd = torch.load(bn_path, map_location="cpu", weights_only=True)
            model.load_state_dict(merge_fedbn_state_dict(incoming_sd, bn_local_sd), strict=True)
        else:
            model.load_state_dict(incoming_sd, strict=True)

        _, val_summary = evaluate_model_on_split(
            model=model,
            manifest_csv=splits_dir / "val_patients.csv",
            data_dir=preproc_dir / "val",
            cfg=cfg,
            device=device,
            compute_hd=False,
            desc=f"[R{server_round} {algo.upper()} {cid} Val]",
        )
        metrics = MetricRecord(
            {
                "num-examples": int(val_summary["num_patients"]),
                "val_mean_dice": float(val_summary["mean_dice_mean"]),
                "val_WT_dice": float(val_summary["WT_dice_mean"]),
                "val_TC_dice": float(val_summary["TC_dice_mean"]),
                "val_ET_dice": float(val_summary["ET_dice_mean"]),
            }
        )
        del model
        gc.collect()
        torch.cuda.empty_cache()
        return Message(content=RecordDict({"metrics": metrics}), reply_to=msg)

    return client_app
