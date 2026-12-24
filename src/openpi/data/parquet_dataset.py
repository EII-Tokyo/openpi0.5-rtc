"""Read verified local ALOHA Parquet and video snapshots without importing LeRobot."""

from openpi import hf_snapshot
from bisect import bisect_right
from collections import OrderedDict
import json
import os
from pathlib import Path

import numpy as np

from openpi.recording_cuts import recording_cuts, recording_stop
import pyarrow as pa
import pyarrow.parquet as pq
from PIL import Image

from openpi.data.action_loss_mask import action_loss_mask
from openpi.data.action_stage import action_stage_bounds, normalize_mistake
from openpi.data.merge_return_stages import RETURN_LABELS, merge_return_stages, six_task_stage_labels
from openpi.data.parquet_schema import MASK_PADDED_ACTIONS, SUBTASK_LAST_50
from openpi.data.parquet_schema import (
    padding_policy_from_receipt, repo_padding_policy, subtask_bounds, subtask_name, uses_legacy_padding_column,
)
from openpi.data.three_twist_stages import three_twist_stages
from openpi.shared.binary_twist_task import task_from_annotation
from openpi.shared.prompt_metadata import CAMERA_HIGH_TEXT, normalize_prompt_metadata


def read_shards(root, directory, columns=None, *, include_mistakes=False):
    paths = sorted((root / directory).rglob("*.parquet"))
    if not paths:
        raise ValueError(f"No Parquet shards in {root / directory}")
    if not include_mistakes:
        return pa.concat_tables([pq.read_table(path, columns=columns) for path in paths], promote_options="default")

    tables = []
    for path in paths:
        parquet = pq.ParquetFile(path)
        has_mistake = "mistake" in parquet.schema_arrow.names
        table = parquet.read(columns=[*columns, "mistake"] if has_mistake else columns)
        annotations = table["mistake"].to_pylist() if has_mistake else [None] * len(table)
        values = pa.array([normalize_mistake(value) for value in annotations], type=pa.string())
        if has_mistake:
            table = table.set_column(table.schema.get_field_index("mistake"), "mistake", values)
        else:
            table = table.append_column("mistake", values)
        tables.append(table)
    return pa.concat_tables(tables, promote_options="default")


class ParquetRepo:
    def __init__(self, root, repo_id, cameras, *, merge_disposal_return=False, use_action_stage=False,
                 six_task_catalog=False, camera_high_type=None, binary_current_task=False, three_current_tasks=False,
                 use_action_loss_mask=False):
        self.root = root / repo_id
        self.hf_revision = hf_snapshot.local_revision(repo_id, self.root)
        self.repo_id = repo_id
        info = json.loads((self.root / "meta/info.json").read_text())
        self.camera_high_type = camera_high_type
        if camera_high_type is not None:
            if camera_high_type not in CAMERA_HIGH_TEXT:
                raise ValueError(f"{repo_id}: camera high type must be realsense or gopro")
            published_type = info.get("camera_high_type")
            if published_type is not None and published_type != camera_high_type:
                raise ValueError(f"{repo_id}: configured camera high type differs from the published metadata")
        self.fps = float(info["fps"])
        self.video_path = info.get("video_path")
        self.cameras = tuple(f"observation.images.{name}" for name in cameras)
        self.image_columns = tuple(key for key in self.cameras if info["features"][key]["dtype"] == "image")
        columns = ["index", "frame_index", "episode_index", "timestamp", "task_index", "subtask",
                   "observation.state", "action"]
        self.binary_current_task = binary_current_task
        minimal_current_task = binary_current_task or three_current_tasks
        if three_current_tasks and (binary_current_task or not use_action_loss_mask):
            raise ValueError("The three-task catalog requires action masking and its own conditioning mode")
        if not minimal_current_task:
            columns.append(SUBTASK_LAST_50)
        if (not minimal_current_task or use_action_loss_mask) and uses_legacy_padding_column(info):
            columns.append(MASK_PADDED_ACTIONS)
        table = read_shards(self.root, "data", columns, include_mistakes=use_action_stage)
        self.hf_dataset = {name: table[name].combine_chunks().to_numpy(zero_copy_only=False)
                           for name in ("episode_index", "frame_index", "timestamp", "task_index", "subtask")}
        self.actions = np.asarray(table["action"].to_pylist(), dtype=np.float32)
        self.states = np.asarray(table["observation.state"].to_pylist(), dtype=np.float32)
        if not np.array_equal(table["index"].to_numpy(), np.arange(len(table))):
            raise ValueError(f"{repo_id}: invalid dense row indices")
        raw_subtasks = self.hf_dataset["subtask"]
        self.current_tasks = None
        self.merged_return_boundaries = []
        episode_ids = self.hf_dataset["episode_index"]
        if minimal_current_task:
            if merge_disposal_return or use_action_stage or six_task_catalog:
                raise ValueError("Minimal current task cannot be combined with the action-stage catalog")
            if three_current_tasks:
                self.current_tasks, self.labels, self.merged_return_boundaries = three_twist_stages(
                    episode_ids, raw_subtasks
                )
            else:
                tasks_by_annotation = {raw: task_from_annotation(raw) for raw in dict.fromkeys(raw_subtasks)}
                self.current_tasks = [tasks_by_annotation[raw] for raw in raw_subtasks]
            if use_action_loss_mask:
                self.mask_padding = padding_policy_from_receipt(self.root, info, table, repo_id)
                if not three_current_tasks:
                    self.labels = [subtask_name(raw) if raw is not None else "" for raw in raw_subtasks]
            else:
                self.mask_padding = False
                self.labels = [""] * len(table)
        else:
            if table[SUBTASK_LAST_50].type != pa.bool_() or table[SUBTASK_LAST_50].null_count:
                raise ValueError(f"{repo_id}: {SUBTASK_LAST_50} must contain one boolean per row")
            self.mask_padding = repo_padding_policy(info, table, repo_id)
            self.labels = [subtask_name(raw) for raw in raw_subtasks]
        self.stage_end, actual_tail = subtask_bounds(episode_ids, self.labels)
        if not minimal_current_task and not np.array_equal(actual_tail, table[SUBTASK_LAST_50].to_numpy()):
            raise ValueError(f"{repo_id}: subtask tail markers disagree with annotations")
        if six_task_catalog or merge_disposal_return:
            # Apply conditioning changes after validating the published base subtask flags.
            if six_task_catalog:
                merged_labels, self.merged_return_boundaries = six_task_stage_labels(episode_ids, self.labels)
            else:
                merged_labels, self.merged_return_boundaries = merge_return_stages(
                    episode_ids, self.labels, keep_unpaired_returns=use_action_stage
                )
            # Preserve source labels elsewhere so memory can distinguish adjustment from pickup evidence.
            annotations = self.hf_dataset["subtask"].copy()
            for _, start, _, end, label in self.merged_return_boundaries:
                for index in range(start, end):
                    payload = json.loads(annotations[index])
                    payload["subtask"] = label
                    annotations[index] = json.dumps(payload, ensure_ascii=False)
            self.hf_dataset["subtask"] = annotations
            self.labels = merged_labels
            self.stage_end, _ = subtask_bounds(episode_ids, self.labels)
        self.unpaired_returns = sum(
            label in RETURN_LABELS and (i == 0 or episode_ids[i] != episode_ids[i-1] or self.labels[i-1] != label)
            for i, label in enumerate(self.labels)
        ) if use_action_stage else 0
        self.action_stages = None
        self.mistakes = None
        if use_action_stage:
            self.mistakes = table["mistake"].to_pylist()
            if six_task_catalog and not all(self.mistakes):
                raise ValueError(f"{repo_id}: six-task conditioning requires an explicit mistake on every frame")
            # The published tail flag describes base subtasks. Compute composite boundaries after validating it.
            self.action_stages, self.stage_end, _ = action_stage_bounds(episode_ids, self.labels, self.mistakes)
        has_subtask = np.asarray(self.labels, dtype=bool)
        next_unlabeled = np.where(has_subtask, len(table), np.arange(len(table)))
        self.next_unlabeled = np.minimum.accumulate(next_unlabeled[::-1])[::-1]
        task_table = pq.read_table(self.root / "meta/tasks.parquet")
        task_columns = task_table.to_pydict()
        task_text = task_columns.get("task", task_columns.get("__index_level_0__"))
        self.tasks = dict(zip(task_columns["task_index"], task_text, strict=True))
        self.position = normalize_prompt_metadata(camera_low_position=info.get("camera_low_position")).get("camera_low_position", "")
        episodes = read_shards(self.root, "meta/episodes").to_pylist()
        self.episodes = {row["episode_index"]: row for row in episodes}
        self.recording_cuts = recording_cuts(info, self.episodes)
        cursor = 0
        for episode in sorted(episodes, key=lambda row: row["dataset_from_index"]):
            begin, end = episode["dataset_from_index"], episode["dataset_to_index"]
            if begin != cursor or end <= begin or end > len(table):
                raise ValueError(f"{repo_id}: invalid episode span {begin}:{end}")
            if not np.all(self.hf_dataset["episode_index"][begin:end] == episode["episode_index"]):
                raise ValueError(f"{repo_id}: episode metadata does not match frame rows")
            if not np.array_equal(self.hf_dataset["frame_index"][begin:end], np.arange(end - begin)):
                raise ValueError(f"{repo_id}: invalid frame indices in EP {episode['episode_index']}")
            cursor = end
        if cursor != len(table):
            raise ValueError(f"{repo_id}: incomplete episode coverage")
        self.data_path = info["data_path"]
        self._videos = OrderedDict()
        self._images = OrderedDict()

    def __getstate__(self):
        return {**self.__dict__, "_videos": OrderedDict(), "_images": OrderedDict()}

    def __len__(self):
        return len(self.actions)

    def _video(self, episode, key, timestamp):
        prefix = f"videos/{key}"
        path = self.root / self.video_path.format(video_key=key, chunk_index=episode[f"{prefix}/chunk_index"],
                                                  file_index=episode[f"{prefix}/file_index"])
        decoder = self._videos.pop(path, None)
        if decoder is None:
            from torchcodec.decoders import VideoDecoder
            decoder = VideoDecoder(str(path), dimension_order="NHWC", num_ffmpeg_threads=1)
        self._videos[path] = decoder
        if len(self._videos) > 8:
            self._videos.popitem(last=False)
        seconds = float(episode[f"{prefix}/from_timestamp"]) + float(timestamp)
        # Query the center of the expected video frame to tolerate float32 timestamp rounding.
        return decoder.get_frame_played_at(seconds + 0.5 / self.fps).data.numpy()

    def _image(self, episode, key, index):
        from io import BytesIO
        path = self.root / self.data_path.format(chunk_index=episode["data/chunk_index"],
                                                 file_index=episode["data/file_index"])
        cached = self._images.pop(path, None)
        if cached is None:
            table = pq.read_table(path, columns=["index", *self.image_columns])
            cached = (table, int(table["index"][0].as_py()))
        self._images[path] = cached
        if len(self._images) > 1:
            self._images.popitem(last=False)
        table, first = cached
        row = index - first
        if row < 0 or row >= len(table) or table["index"][row].as_py() != index:
            raise ValueError(f"{self.repo_id}: image shard is misaligned")
        value = table[key][row].as_py()
        with Image.open(BytesIO(value["bytes"]) if value["bytes"] else self.root / value["path"]) as im:
            return np.asarray(im.convert("RGB"))

    def sample(self, index, horizon, *, mask_subtask_boundaries):
        rows = self.hf_dataset
        episode_id = int(rows["episode_index"][index])
        episode = self.episodes[episode_id]
        end = recording_stop(getattr(self, "recording_cuts", ()), index, episode["dataset_to_index"])
        targets = index + np.arange(horizon)
        stage_end = int(self.stage_end[index]) if mask_subtask_boundaries else end
        valid, padded = action_loss_mask(
            index, horizon, end, min(stage_end, end),
            mask_padded_actions=self.mask_padding or end < episode["dataset_to_index"],
        )
        if self.labels[index] and self.next_unlabeled[index] < end:
            valid &= targets < self.next_unlabeled[index]
        result = {key: rows[key][index] for key in ("episode_index", "frame_index", "timestamp", "subtask")}
        result.update(index=index, action=self.actions[np.minimum(targets, end - 1)],
                      action_loss_mask=valid, action_is_pad=padded,
                      task=self.tasks[rows["task_index"][index]],
                      operator=episode.get("operator") or "", camera_low_position=self.position)
        if self.current_tasks is not None:
            result["current_task"] = self.current_tasks[index]
        if self.camera_high_type is not None:
            result["camera_high_type"] = self.camera_high_type
        if self.action_stages is not None:
            result["action_stage"] = self.action_stages[index]
            result["mistake"] = self.mistakes[index]
        result["observation.state"] = self.states[index]
        for key in self.cameras:
            result[key] = (self._image(episode, key, index) if key in self.image_columns
                           else self._video(episode, key, rows["timestamp"][index]))
        return result


class ParquetDataset:
    """Weighted local repo mixture, with deterministic indexing by contiguous ranges."""

    def __init__(self, repo_ids, cameras, horizon, *, mask_subtask_boundaries=True, merge_disposal_return=False,
                 use_action_stage=False, six_task_catalog=False, camera_high_type_by_repo=None, binary_current_task=False,
                 three_current_tasks=False, use_action_loss_mask=False):
        if not repo_ids or horizon <= 0:
            raise ValueError("Expected at least one repo and a positive action horizon")
        root = Path(os.environ.get("OPENPI_DATASET_ROOT") or os.environ["HF_LEROBOT_HOME"])
        camera_types = camera_high_type_by_repo or {}
        if camera_high_type_by_repo is not None and set(camera_types) != set(repo_ids):
            raise ValueError("Specify a camera high type for every selected repository")
        unique = {
            repo: ParquetRepo(root, repo, cameras, merge_disposal_return=merge_disposal_return,
                              use_action_stage=use_action_stage, six_task_catalog=six_task_catalog,
                              camera_high_type=camera_types.get(repo), binary_current_task=binary_current_task,
                              three_current_tasks=three_current_tasks, use_action_loss_mask=use_action_loss_mask)
            for repo in dict.fromkeys(repo_ids)
        }
        self._datasets = [unique[repo] for repo in repo_ids]
        self.ends = np.cumsum([len(repo) for repo in self._datasets])
        self.horizon = horizon
        self.mask_subtask_boundaries = mask_subtask_boundaries
        self.return_action_loss_mask = use_action_loss_mask or not binary_current_task

    def __len__(self):
        return int(self.ends[-1])

    def __getitem__(self, index):
        index = int(index)
        if not 0 <= index < len(self):
            raise IndexError(index)
        repo = bisect_right(self.ends, index)
        local = index - (int(self.ends[repo - 1]) if repo else 0)
        sample = self._datasets[repo].sample(local, self.horizon,
                                              mask_subtask_boundaries=self.mask_subtask_boundaries)
        if not self.return_action_loss_mask:
            sample.pop("action_loss_mask")
        sample["dataset_index"] = repo
        return sample
