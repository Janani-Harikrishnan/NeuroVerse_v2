"""Flower 1.30.0 strategy implementations for FedAvg, FedProx, SCAFFOLD, and FedBN."""

from __future__ import annotations

import shutil
import time
from collections import OrderedDict
from collections.abc import Iterable
from pathlib import Path
from typing import Any

import torch
from flwr.app import ArrayRecord, ConfigRecord, Message, MetricRecord
from flwr.serverapp import Grid
from flwr.serverapp.strategy import FedAvg, FedProx
from flwr.serverapp.strategy.strategy_utils import aggregate_arrayrecords

from federated.utils.state import atomic_torch_save


class CommTrackingMixin:
    """Mixin tracking per-round downlink/uplink ArrayRecord bytes and wall-clock time."""

    def _init_comm_tracking(self) -> None:
        self.round_comm_bytes: dict[int, dict[str, int]] = {}
        self.round_train_seconds: dict[int, float] = {}
        self._round_t0: float = 0.0

    def _record_downlink(self, server_round: int, messages: list[Message]) -> None:
        down = 0
        for msg in messages:
            for k, val in msg.content.items():
                if isinstance(val, ArrayRecord):
                    down += int(val.count_bytes())
        entry = self.round_comm_bytes.setdefault(server_round, {"down_bytes": 0, "up_bytes": 0})
        entry["down_bytes"] += down
        self._round_t0 = time.time()

    def _record_uplink(self, server_round: int, replies: list[Message]) -> None:
        up = 0
        for msg in replies:
            for k, val in msg.content.items():
                if isinstance(val, ArrayRecord):
                    up += int(val.count_bytes())
        entry = self.round_comm_bytes.setdefault(server_round, {"down_bytes": 0, "up_bytes": 0})
        entry["up_bytes"] += up
        if self._round_t0 > 0:
            self.round_train_seconds[server_round] = round(time.time() - self._round_t0, 3)


class NeuroverseFedAvg(CommTrackingMixin, FedAvg):
    """FedAvg with exact ArrayRecord byte accounting and per-round checkpointing."""

    def __init__(self, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self._init_comm_tracking()

    def configure_train(
        self, server_round: int, arrays: ArrayRecord, config: ConfigRecord, grid: Grid
    ) -> Iterable[Message]:
        cfg = ConfigRecord(dict(config))
        cfg["server-round"] = int(server_round)
        msgs = list(super().configure_train(server_round, arrays, cfg, grid))
        self._record_downlink(server_round, msgs)
        return msgs

    def aggregate_train(
        self, server_round: int, replies: Iterable[Message]
    ) -> tuple[ArrayRecord | None, MetricRecord | None]:
        reply_list = list(replies)
        self._record_uplink(server_round, reply_list)
        return super().aggregate_train(server_round, reply_list)


class NeuroverseFedProx(CommTrackingMixin, FedProx):
    """FedProx with exact ArrayRecord byte accounting and proximal_mu config injection."""

    def __init__(self, proximal_mu: float = 0.01, **kwargs: Any) -> None:
        super().__init__(proximal_mu=proximal_mu, **kwargs)
        self._init_comm_tracking()

    def configure_train(
        self, server_round: int, arrays: ArrayRecord, config: ConfigRecord, grid: Grid
    ) -> Iterable[Message]:
        cfg = ConfigRecord(dict(config))
        cfg["server-round"] = int(server_round)
        msgs = list(super().configure_train(server_round, arrays, cfg, grid))
        self._record_downlink(server_round, msgs)
        return msgs

    def aggregate_train(
        self, server_round: int, replies: Iterable[Message]
    ) -> tuple[ArrayRecord | None, MetricRecord | None]:
        reply_list = list(replies)
        self._record_uplink(server_round, reply_list)
        return super().aggregate_train(server_round, reply_list)


class NeuroverseScaffold(CommTrackingMixin, FedAvg):
    """SCAFFOLD strategy maintaining server control variate c across rounds.

    Round protocol:
      - configure_train: attaches ArrayRecord('c_server') alongside 'arrays' (global model).
      - aggregate_train: extracts ArrayRecord('delta_c') from each client reply, updates
        c_server[k] += (1 / num_total_clients) * sum_i delta_c_i[k], and aggregates
        model parameters weighted by num-examples.
    """

    def __init__(
        self,
        initial_c_server: dict[str, torch.Tensor],
        num_total_clients: int = 5,
        **kwargs: Any,
    ) -> None:
        super().__init__(**kwargs)
        self._init_comm_tracking()
        self.num_total_clients = int(num_total_clients)
        self.c_server: OrderedDict[str, torch.Tensor] = OrderedDict(
            (k, v.detach().cpu().float().clone()) for k, v in initial_c_server.items()
        )

    def configure_train(
        self, server_round: int, arrays: ArrayRecord, config: ConfigRecord, grid: Grid
    ) -> Iterable[Message]:
        cfg = ConfigRecord(dict(config))
        cfg["server-round"] = int(server_round)
        msgs = list(super().configure_train(server_round, arrays, cfg, grid))
        c_record = ArrayRecord(self.c_server)
        for msg in msgs:
            msg.content["c_server"] = c_record
        self._record_downlink(server_round, msgs)
        return msgs

    def aggregate_train(
        self, server_round: int, replies: Iterable[Message]
    ) -> tuple[ArrayRecord | None, MetricRecord | None]:
        reply_list = list(replies)
        self._record_uplink(server_round, reply_list)

        # Pop extra ArrayRecord ('delta_c') before Flower's single-ArrayRecord check.
        extracted_delta_c: list[dict[str, torch.Tensor]] = []
        for msg in reply_list:
            if not msg.has_error() and "delta_c" in msg.content:
                dc_rec = msg.content.pop("delta_c")
                extracted_delta_c.append(dc_rec.to_torch_state_dict())

        valid_replies, _ = self._check_and_log_replies(reply_list, is_train=True)
        if not valid_replies:
            return None, None

        if len(extracted_delta_c) != len(valid_replies):
            raise KeyError("SCAFFOLD client reply missing 'delta_c' ArrayRecord.")

        # Update server control variate c <- c + (1 / N) * sum_{i in S} delta_c_i
        delta_sum: dict[str, torch.Tensor] = {
            k: torch.zeros_like(v, dtype=torch.float32) for k, v in self.c_server.items()
        }
        for dc_sd in extracted_delta_c:
            for k in delta_sum:
                delta_sum[k].add_(dc_sd[k].float())

        scale = 1.0 / float(self.num_total_clients)
        for k in self.c_server:
            self.c_server[k].add_(delta_sum[k] * scale)

        cleaned_contents = [msg.content for msg in valid_replies]
        agg_arrays = aggregate_arrayrecords(cleaned_contents, self.weighted_by_key)
        agg_metrics = self.train_metrics_aggr_fn(cleaned_contents, self.weighted_by_key)
        return agg_arrays, agg_metrics


class NeuroverseFedBN(CommTrackingMixin, FedAvg):
    """FedBN strategy aggregating non-BatchNorm parameters only.

    Clients retain their own BatchNorm parameters (weight, bias) and running
    statistics (running_mean, running_var, num_batches_tracked) locally.
    Validation runs via configure_evaluate on validation rounds using each
    client's local BatchNorm state.
    """

    def __init__(self, val_interval: int = 2, num_rounds: int = 10, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self._init_comm_tracking()
        self.val_interval = int(val_interval)
        self.num_rounds = int(num_rounds)

    def configure_train(
        self, server_round: int, arrays: ArrayRecord, config: ConfigRecord, grid: Grid
    ) -> Iterable[Message]:
        cfg = ConfigRecord(dict(config))
        cfg["server-round"] = int(server_round)
        msgs = list(super().configure_train(server_round, arrays, cfg, grid))
        self._record_downlink(server_round, msgs)
        return msgs

    def aggregate_train(
        self, server_round: int, replies: Iterable[Message]
    ) -> tuple[ArrayRecord | None, MetricRecord | None]:
        reply_list = list(replies)
        self._record_uplink(server_round, reply_list)
        return super().aggregate_train(server_round, reply_list)

    def configure_evaluate(
        self, server_round: int, arrays: ArrayRecord, config: ConfigRecord, grid: Grid
    ) -> Iterable[Message]:
        # Only evaluate on validation intervals or final round to avoid redundant overhead.
        if (server_round % self.val_interval != 0) and (server_round != self.num_rounds):
            return []
        cfg = ConfigRecord(dict(config))
        cfg["server-round"] = int(server_round)
        return super().configure_evaluate(server_round, arrays, cfg, grid)
