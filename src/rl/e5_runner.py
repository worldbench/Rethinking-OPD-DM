"""E5 reward-policy runner built on the existing DiffusionNFT backend."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import torch

from src.rewards.client import E5RewardClient
from src.rl.data import AlternatingRouteGroupSampler, GroupSampler
from src.rl.e5_assets import resolve_i2i_source
from src.rl.nft import RunningMoments
from src.rl.runner import DiffusionNFTRunner, _pil_data_url


class E5RewardClients(dict):
    def stats(self) -> dict[str, Any]:
        return {route: client.stats() for route, client in self.items()}


class E5DiffusionNFTRunner(DiffusionNFTRunner):
    def _uses_route_local_scale(self) -> bool:
        return self.config.reward_processing == "raw" and len(self.config.routes) > 1

    def _on_run_start(self) -> None:
        if self._uses_route_local_scale() and not hasattr(self, "route_running_moments"):
            self.route_running_moments = {
                route.logical_route: RunningMoments() for route in self.config.routes
            }
        self._active_segment_started = time.monotonic()
        self._active_segment_base_seconds = float(
            getattr(self, "e5_active_training_seconds", 0.0)
        )
        self.e5_active_timing_complete = bool(
            getattr(self, "e5_active_timing_complete", self.update == 0)
        )
        if self.accelerator.is_main_process:
            with (self.config.output_dir / "TRAINING.log").open("a", encoding="utf-8") as handle:
                handle.write(
                    f"start run={self.config.run_id} update={self.update} "
                    f"rows={self.config.condition_pool_size} seed={self.config.seed}\n"
                )

    def _on_update_end(self) -> bool:
        self.e5_active_training_seconds = self._active_segment_base_seconds + (
            time.monotonic() - self._active_segment_started
        )
        telemetry = self.last_update_telemetry
        if not isinstance(telemetry, dict):
            raise TypeError("E5 update lacks telemetry before timing attestation")
        telemetry["cumulative_active_seconds"] = self.e5_active_training_seconds
        telemetry["active_timing_complete"] = self.e5_active_timing_complete
        if self.accelerator.is_main_process:
            telemetry = dict(telemetry)
            with (self.config.output_dir / "TRAINING.log").open("a", encoding="utf-8") as handle:
                handle.write(json.dumps(self.last_update_telemetry, sort_keys=True) + "\n")
            with (self.config.output_dir / "PROGRESS.jsonl").open("a", encoding="utf-8") as handle:
                handle.write(
                    json.dumps(
                        {**telemetry, "event": "update", "run_id": self.config.run_id},
                        sort_keys=True,
                    )
                    + "\n"
                )
        return False

    def state_dict(self, *, rank_rng_states=None):
        state = {
            **super().state_dict(rank_rng_states=rank_rng_states),
            "e5_active_training_seconds": float(
                getattr(self, "e5_active_training_seconds", 0.0)
            ),
            "e5_active_timing_complete": bool(
                getattr(self, "e5_active_timing_complete", False)
            ),
        }
        if self._uses_route_local_scale():
            state["e5_route_running_moments"] = {
                route: moments.state_dict()
                for route, moments in self.route_running_moments.items()
            }
        return state

    def _restore_extra_state(self, state: dict[str, Any]) -> None:
        if self._uses_route_local_scale():
            saved = state.get("e5_route_running_moments")
            routes = {route.logical_route for route in self.config.routes}
            if not isinstance(saved, dict) or set(saved) != routes:
                raise ValueError("raw E5 direct checkpoint lacks route-local reward scales")
            self.route_running_moments = {route: RunningMoments() for route in routes}
            for route, moments in self.route_running_moments.items():
                moments.load_state_dict(saved[route])
        value = state.get("e5_active_training_seconds")
        complete = state.get("e5_active_timing_complete")
        if value is None or complete is None:
            telemetry = state.get("last_update_telemetry") or {}
            value = telemetry.get("cumulative_active_seconds", 0.0)
            complete = False
        value = float(value)
        if value < 0:
            raise ValueError("E5 checkpoint has negative cumulative active time")
        self.e5_active_training_seconds = value
        self.e5_active_timing_complete = bool(complete)

    def _run_report_fields(self) -> dict[str, Any]:
        return {
            "cumulative_active_seconds": float(
                getattr(self, "e5_active_training_seconds", 0.0)
            ),
            "active_timing_complete": bool(
                getattr(self, "e5_active_timing_complete", False)
            ),
            "compute_world_size": int(self.config.world_size),
        }

    def _running_moments_for_group(self, row: dict[str, Any]) -> RunningMoments:
        if self._uses_route_local_scale():
            return self.route_running_moments[str(row["logical_route"])]
        return self.running

    def _make_sampler(self, ids: tuple[str, ...]) -> GroupSampler:
        if self._uses_route_local_scale():
            return AlternatingRouteGroupSampler(
                ids,
                self.config.route,
                candidates_per_condition=self.config.candidates_per_condition,
                seed=self.config.seed,
                route_by_id={item: str(self.rows_by_id[item]["logical_route"]) for item in ids},
                groups_per_update=self.config.conditions_per_update,
            )
        return super()._make_sampler(ids)

    def _load_rows(self, maximum: int | None) -> list[dict[str, Any]]:
        package = json.loads(self.config.data_package.read_text(encoding="utf-8"))
        raw_i2i = (
            getattr(self.config, "reward_processing", "standardized") == "raw"
            and any(route.logical_route == "I2I-GENERAL" for route in self.config.routes)
        )
        expected_format = (
            "rethinkopd-e5-train-10k-raw-r8-v1"
            if raw_i2i else "rethinkopd-e5-train-10k-v1"
        )
        if (
            package.get("format") != expected_format
            or str(package.get("split", "")).lower() != "train"
            or int(package.get("seed", -1)) != self.config.seed
        ):
            raise ValueError("E5 data package format/split/seed differs from the frozen contract")
        package_routes = package.get("routes")
        if not isinstance(package_routes, dict):
            raise TypeError("E5 data package requires a routes mapping")
        rows: list[dict[str, Any]] = []
        for contract in self.config.routes:
            selected = package_routes.get(contract.logical_route)
            if not isinstance(selected, list) or len(selected) != contract.rows:
                raise ValueError(
                    f"E5 package requires {contract.rows} rows for {contract.logical_route}"
                )
            source_counts: dict[str, int] = {}
            for source in selected:
                row = dict(source)
                if str(row.get("split", "")).lower() != "train":
                    raise ValueError("E5 data package contains a non-train condition")
                if not row.get("sample_id") or not row.get("prompt"):
                    raise ValueError("E5 condition requires sample_id and prompt")
                row["logical_route"] = contract.logical_route
                row["data_route"] = str(row.get("route", "")).upper()
                row["sample_id"] = f"{contract.logical_route}:{row['sample_id']}"
                source_route = str(row.get("source_route", row.get("route", ""))).upper()
                source_counts[source_route] = source_counts.get(source_route, 0) + 1
                # TeacherGenerator is intentionally bound to the physical adapter
                # checkpoint route. Reward selection remains on logical_route.
                row["route"] = self.config.route
                if raw_i2i and contract.logical_route == "I2I-GENERAL":
                    source = str(row.get("source_image", ""))
                    resolved_source = resolve_i2i_source(source, self.config.data_package)
                    digest = str(row.get("source_image_sha256", ""))
                    if (
                        source != str(resolved_source)
                        or row.get("target_image") is not None
                        or not resolved_source.is_file()
                        or resolved_source.stat().st_size != row.get("source_image_size_bytes")
                        or len(digest) != 64
                        or any(character not in "0123456789abcdef" for character in digest.lower())
                    ):
                        raise ValueError(f"E5 raw I2I source binding is incomplete: {row['sample_id']}")
                    row["_e5_rl_square_resolution"] = self.config.resolution
                rows.append(row)
            if contract.logical_route == "I2I-GENERAL" and source_counts != {
                "I2I-GLOBAL": 5_000,
                "I2I-LOCAL": 5_000,
            }:
                raise ValueError("E5 I2I 10k must be I2I-GLOBAL 5k + I2I-LOCAL 5k")
            if contract.logical_route == "T2I-GENERAL" and source_counts != {"T2I-GENERAL": 10_000}:
                raise ValueError("E5 T2I 10k must contain only T2I-GENERAL rows")
        if maximum is not None and len(rows) != maximum:
            raise ValueError("E5 formal RL forbids shortening its condition pool")
        return rows

    def _make_reward_client(self):
        clients = E5RewardClients()
        if not self.accelerator.is_main_process:
            return clients
        for route in self.config.routes:
            clients[route.logical_route] = E5RewardClient(
                self.config.reward_endpoint,
                self.config.output_dir / f"reward-cache-{route.logical_route.lower()}.sqlite",
                self.config.output_dir / f"reward-raw-{route.logical_route.lower()}.jsonl",
                self.config.normalizations_for(route.logical_route),
                components=route.components,
                expected_bindings=(
                    {name: self.config.reward_service_bindings[name] for name in route.components}
                    if self.config.reward_processing == "raw" else None
                ),
                route=route.logical_route,
            )
        return clients

    def _normalization_contracts(self) -> dict[str, dict[str, dict[str, Any]]]:
        return {
            route.logical_route: {
                name: normalization.to_dict()
                for name, normalization in self.config.normalizations_for(
                    route.logical_route
                ).items()
            }
            for route in self.config.routes
        }

    def _reward_service_bindings(self) -> dict[str, dict[str, Any]]:
        return {route: dict(client.bindings) for route, client in self.client.items()}

    def _score_group(self, row: dict[str, Any], local_candidate) -> torch.Tensor:
        gathered: list[Any] = [None] * self.accelerator.num_processes
        torch.distributed.all_gather_object(gathered, _pil_data_url(local_candidate)[0])
        logical_route = str(row["logical_route"])
        route = next(item for item in self.config.routes if item.logical_route == logical_route)
        result: dict[str, Any] | None = None
        if self.accelerator.is_main_process:
            try:
                condition_images = [
                    image["data_url"] for image in self._reward_condition_images(row)
                ]
                rewards, raw = self.client[logical_route].score(
                    prompt=str(row["prompt"]),
                    candidates=gathered,
                    condition_images=condition_images,
                    components=route.components,
                )
                result = {"ok": True, "rewards": rewards, "raw": raw}
            except Exception as error:  # noqa: BLE001
                result = {"ok": False, "error": f"{type(error).__name__}: {error}"}
        values = [result]
        torch.distributed.broadcast_object_list(values, src=0)
        result = values[0]
        if not isinstance(result, dict) or not result.get("ok"):
            raise RuntimeError(f"E5 reward group failed: {result}")
        self.reward_watermark += len(result["rewards"])
        return torch.tensor(result["rewards"], device=self.accelerator.device, dtype=torch.float32)

    def _metadata(self) -> dict[str, Any]:
        metadata = super()._metadata()
        metadata.update(
            {
                "format": "rethinkopd-e5-diffusionnft-v1",
                "experiment": self.config.experiment,
                "run_id": self.config.run_id,
                "stage": self.config.stage,
                "suite": self.config.suite,
                "logical_routes": [
                    {
                        "route": route.logical_route,
                        "rows": route.rows,
                        "components": list(route.components),
                    }
                    for route in self.config.routes
                ],
                "initialization_role": self.config.initialization_role,
                "reward_normalization_sha256": dict(self.config.normalization_sha256 or {}),
                "reward_normalization": self._normalization_contracts(),
            }
        )
        if self.config.reward_processing == "raw":
            metadata["reward_processing"] = "raw_route_local_online_scale"
            metadata["reward_service_config_sha256"] = self.config.reward_service_config_sha256
        return metadata

    def export_teacher_bundle(self, checkpoint: str | Path, output: str | Path) -> Path:
        destination = super().export_teacher_bundle(checkpoint, output)
        if self.accelerator.is_main_process:
            card_path = destination / "TEACHER_CARD.json"
            card = json.loads(card_path.read_text(encoding="utf-8"))
            card["e5_reward_policy"] = {
                "experiment": self.config.experiment,
                "run_id": self.config.run_id,
                "stage": self.config.stage,
                "suite": self.config.suite,
                "roles": ["frozen_teacher"]
                if self.config.stage == "reward_teacher"
                else ["direct_rl"],
                "logical_routes": [route.logical_route for route in self.config.routes],
                "components": {
                    route.logical_route: list(route.components) for route in self.config.routes
                },
                "data_rows": {route.logical_route: route.rows for route in self.config.routes},
                "seed": self.config.seed,
                "initialization": {
                    "archive": str(self.config.initialization_archive),
                    "role": self.config.initialization_role,
                },
                "normalization_sha256": dict(self.config.normalization_sha256 or {}),
                "normalization": self._normalization_contracts(),
                "reward_service_bindings": self._reward_service_bindings(),
            }
            if self.config.reward_processing == "raw":
                card["e5_reward_policy"]["reward_processing"] = "raw_route_local_online_scale"
                card["e5_reward_policy"]["reward_service_config_sha256"] = (
                    self.config.reward_service_config_sha256
                )
            card_path.write_text(
                json.dumps(card, indent=2, sort_keys=True) + "\n", encoding="utf-8"
            )
        self.accelerator.wait_for_everyone()
        return destination
