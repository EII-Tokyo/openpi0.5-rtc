from openpi.robot.aloha_real import auto_rollout
from typing import Dict, Literal
import json
import logging
import pathlib
import time
import threading
import numpy as np
import tree
from typing_extensions import override

from openpi.serving import base_policy as _base_policy


class ChunkedPolicy(_base_policy.BasePolicy):
    """Wraps a policy to return action chunks one-at-a-time.

    Assumes that the first dimension of all action fields is the chunk size.

    A new inference call to the inner policy is only made when the current
    list of chunks is exhausted.
    """

    def __init__(
        self,
        policy: _base_policy.BasePolicy,
        sync_replan_interval: int,
        model_dir: str | None = None,
        adapt_to_pi: bool = True,
        chunking_mode: Literal["sync", "inference_time", "training_time"] = "inference_time",
        rtc_replan_start_step: int = 25,
        rtc_handoff_delay_steps: int = 10,
    ):
        self._policy = policy
        self._sync_replan_interval = sync_replan_interval
        self._rtc_replan_start_step = rtc_replan_start_step
        self._rtc_handoff_delay_steps = rtc_handoff_delay_steps
        self._cur_step: int = 0
        self._inference_prompt: str | None = None
        self._task_phase: str | None = None

        self._last_results: Dict[str, np.ndarray] | None = None
        self._last_origin_actions: np.ndarray | None = None
        self._background_results: Dict[str, np.ndarray] | None = None
        self._background_running: bool = False
        self._background_waiting = False
        # Reset may be requested by a live prompt update while an RTC RPC runs.
        # Normal action playback does not acquire this lock.
        self._reset_lock = threading.Lock()

        self._obs: Dict[str, np.ndarray] | None = None
        if chunking_mode not in {"sync", "inference_time", "training_time"}:
            raise ValueError(f"Unknown chunking_mode={chunking_mode!r}")
        self._chunking_mode = chunking_mode
        self._norm_stats = None
        self._joint_signs = np.ones(14)

        if self._chunking_mode != "sync":
            if model_dir is None:
                raise ValueError("model_dir is required when chunking_mode is not 'sync'.")
            self._norm_stats, self._joint_signs = self._load_runtime_assets(model_dir, adapt_to_pi)

            self._infer_thread = threading.Thread(target=self._background_infer)
            self._infer_thread.daemon = True
            self._infer_thread.start()

    @staticmethod
    def _joint_flip_mask() -> np.ndarray:
        return np.array([1, -1, -1, 1, 1, 1, 1, 1, -1, -1, 1, 1, 1, 1])

    @staticmethod
    def _resolve_asset_id(model_dir: str) -> str:
        assets_dir = pathlib.Path(model_dir) / "assets"
        asset_dirs = sorted(
            p.name for p in assets_dir.iterdir() if p.is_dir() and (p / "norm_stats.json").exists()
        ) if assets_dir.exists() else []

        if len(asset_dirs) == 1:
            return asset_dirs[0]
        if "trossen" in asset_dirs:
            return "trossen"
        raise ValueError(
            f"Could not determine asset_id for checkpoint '{model_dir}'. "
            f"Found assets={asset_dirs}"
        )

    def _load_runtime_assets(self, model_dir: str, adapt_to_pi: bool):
        asset_id = self._resolve_asset_id(model_dir)
        norm_stats_path = pathlib.Path(model_dir) / "assets" / asset_id / "norm_stats.json"
        norm_stats = json.loads(norm_stats_path.read_text())["norm_stats"]
        joint_signs = self._joint_flip_mask() if adapt_to_pi else np.ones(14)
        return norm_stats, joint_signs

    def _background_infer(self):
        while True:
            with self._reset_lock:
                try:
                    self._background_infer_once()
                except _base_policy.PolicyWaitingForObservation:
                    self._background_waiting = True
                    self._background_results = None
                except RuntimeError:
                    logging.exception("RTC request failed")
                    self._background_results = None
                finally:
                    self._background_running = False
            time.sleep(0.01)

    def _background_infer_once(self):
        if self._last_results is not None:
            if self._cur_step == self._rtc_replan_start_step:
                total_start = time.monotonic()
                self._background_running = True
                self._background_waiting = False

                # flip, normalize joint actions
                # norm_action = (np.array([1, -1, -1, 1, 1, 1, 1, 1, -1, -1, 1, 1, 1, 1]) * self._last_results["actions"] - np.array([1, -1, -1, 1, 1, 1, 1, 1, -1, -1, 1, 1, 1, 1]) * self._obs["state"][:14] - np.array(self._norm_stats["actions"]["mean"])[:14]) / (np.array(self._norm_stats["actions"]["std"])[:14] + 1e-6)
                prep_start = time.monotonic()
                q01 = np.array(self._norm_stats["actions"]["q01"])[:14]
                q99 = np.array(self._norm_stats["actions"]["q99"])[:14]
                scaled = self._joint_signs * (self._last_results["actions"] - self._obs["state"][:14])
                norm_action = (scaled - q01) / (q99 - q01 + 1e-6) * 2.0 - 1.0
                
                # get normalized gripper action
                norm_action[:, 6] = self._last_origin_actions[:, 6]
                norm_action[:, 13] = self._last_origin_actions[:, 13]
                
                zeros_padding = np.zeros((norm_action.shape[0], 18))
                norm_action = np.concatenate([norm_action, zeros_padding], axis=1)
                prep_ms = (time.monotonic() - prep_start) * 1000.0
                # np.savetxt("norm_action.txt", norm_action, fmt='%.6f')
                # np.savetxt("last_origin_actions.txt", self._last_origin_actions, fmt='%.6f')
                rpc_start = time.monotonic()
                if self._chunking_mode == "inference_time":
                    self._background_results = auto_rollout.infer(self,
                        self._obs,
                        prev_action=norm_action,
                        chunking_mode="inference_time",
                    )
                elif self._chunking_mode == "training_time":
                    action_prefix = np.zeros_like(norm_action)
                    overlap_prefix = norm_action[self._rtc_replan_start_step : self._rtc_replan_start_step + self._rtc_handoff_delay_steps]
                    action_prefix[: overlap_prefix.shape[0]] = overlap_prefix
                    self._background_results = auto_rollout.infer(self,
                        self._obs,
                        chunking_mode="training_time",
                        action_prefix=action_prefix,
                        handoff_delay_steps=overlap_prefix.shape[0],
                    )
                else:
                    raise RuntimeError("Background inference should only run for RTC chunking modes.")
                rpc_ms = (time.monotonic() - rpc_start) * 1000.0
                self._inference_prompt = self._background_results.get("inference_prompt")
                # break
                # 将后面18列都设为0
                # modified_actions = None
                # if self._last_origin_actions is not None:
                #     modified_actions = self._last_origin_actions.copy()
                #     modified_actions[:, 14:] = 0
                
                # self._background_results = self._policy.infer(self._obs, modified_actions, chunking_mode="inference_time")

                self._background_running = False
                total_ms = (time.monotonic() - total_start) * 1000.0
                server_timing = self._background_results.get("server_timing", {})
                policy_timing = self._background_results.get("policy_timing", {})
                server_infer_ms = server_timing.get("infer_ms")
                prev_total_ms = server_timing.get("prev_total_ms")
                policy_infer_ms = policy_timing.get("infer_ms")
                overhead_ms = None
                if server_infer_ms is not None:
                    overhead_ms = rpc_ms - float(server_infer_ms)
                log_parts = [
                    "RTC infer timing:",
                    f"prep_ms={prep_ms:.1f}",
                    f"rpc_ms={rpc_ms:.1f}",
                    f"total_ms={total_ms:.1f}",
                ]
                if server_infer_ms is not None:
                    log_parts.append(f"server_infer_ms={float(server_infer_ms):.1f}")
                if policy_infer_ms is not None:
                    log_parts.append(f"policy_infer_ms={float(policy_infer_ms):.1f}")
                if overhead_ms is not None:
                    log_parts.append(f"rpc_overhead_ms={float(overhead_ms):.1f}")
                if prev_total_ms is not None:
                    log_parts.append(f"prev_total_ms={float(prev_total_ms):.1f}")
                logging.debug(" ".join(log_parts))

    @override
    def infer(self, obs: Dict) -> Dict:  # noqa: UP006
        if self._chunking_mode != "sync":
            # init     
            if self._last_results is None:
                self._last_results = auto_rollout.infer(self, obs, chunking_mode="sync")
                self._inference_prompt = self._last_results.get("inference_prompt")
                self._task_phase = self._last_results.get("task_phase")
                self._last_origin_actions = self._last_results["origin_actions"]
                self._last_state = self._last_results["state"]
                self._last_results = {"actions": self._last_results["actions"]}
                self._cur_step = 0

            results = tree.map_structure(lambda x: x[self._cur_step, ...], self._last_results)
            if self._task_phase is not None:
                results["task_phase"] = self._task_phase
            self._obs = obs
            auto_rollout.select(self)
            self._cur_step += 1

            # Wait until the handoff point, then swap in the background RTC chunk.
            if self._cur_step == self._rtc_replan_start_step + self._rtc_handoff_delay_steps:
                while self._background_running:
                    time.sleep(0.01)
                if self._background_waiting:
                    # Start a fresh chunk from the held pose when Sol is ready.
                    # The in-flight high-level request and episode memory remain live.
                    self._clear_actions()
                    raise _base_policy.PolicyWaitingForObservation("Waiting for fresh Sol conditioning at RTC handoff")
                if self._background_results is None:
                    raise RuntimeError("No fresh RTC action chunk at the handoff")
                self._task_phase = self._background_results.get("task_phase")
                self._last_origin_actions = self._background_results["origin_actions"]
                self._last_state = self._background_results["state"]
                self._last_results = {"actions": self._background_results["actions"]}
                self._cur_step -= self._rtc_replan_start_step
                self._background_results = None
            # print(results)
            return results
        else:
            if self._last_results is None:
                self._last_results = auto_rollout.infer(self, obs)
                self._inference_prompt = self._last_results.get("inference_prompt")
                self._cur_step = 0

            def slicer(x):
                if isinstance(x, np.ndarray):
                    return x[self._cur_step, ...]
                else:
                    return x

            results = tree.map_structure(slicer, self._last_results)
            auto_rollout.select(self)
            self._cur_step += 1

            if self._cur_step >= self._sync_replan_interval:
                self._last_results = None

            return results

    @override
    def reset(self) -> None:
        with self._reset_lock:
            self._policy.reset()
            self._clear_actions()

    def _clear_actions(self):
        self._last_results = None
        self._last_origin_actions = None
        self._background_results = None
        self._background_waiting = False
        self._obs = None
        self._cur_step = 0
        self._inference_prompt = None
        self._task_phase = None

    @property
    def inference_prompt(self) -> str | None:
        """Prompt from the latest completed model inference, not the live raw state."""
        return self._inference_prompt
