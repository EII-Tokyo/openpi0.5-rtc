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
from openpi.data.parquet_schema import repo_padding_policy, subtask_bounds, subtask_name, uses_legacy_padding_column
from openpi.shared.prompt_metadata import camera_high_label, normalize_prompt_metadata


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
    mistake_only = False

    def __init__(self, root, repo_id, cameras, *, merge_disposal_return=False, use_action_stage=False,
                 six_task_catalog=False, mistake_only=False, camera_high_type=None):
        if mistake_only and (merge_disposal_return or use_action_stage or six_task_catalog):
            raise ValueError("Mistake-only masking is incompatible with subtask stages")
        self.mistake_only = mistake_only
        self.root = root / repo_id
        self.hf_revision = hf_snapshot.local_revision(repo_id, self.root)
        self.repo_id = repo_id
        info = json.loads((self.root / "meta/info.json").read_text())
        self.camera_high_type = ""
        if mistake_only:
            published_camera = camera_high_label(info.get("camera_high_type"))
            selected_camera = camera_high_label(camera_high_type)
            if published_camera and selected_camera and published_camera != selected_camera:
                raise ValueError(f"{repo_id}: published and configured camera high types disagree")
            self.camera_high_type = selected_camera or published_camera
        self.capture_steps = {}
        if mistake_only:
            for capture in info.get("recording_provenance") or ():
                self.capture_steps.setdefault(capture.get("checkpoint_config"), set()).add(capture.get("checkpoint_step"))
        self.fps = float(info["fps"])
        self.video_path = info.get("video_path")
        self.cameras = tuple(f"observation.images.{name}" for name in cameras)
        self.image_columns = tuple(key for key in self.cameras if info["features"][key]["dtype"] == "image")
        columns = ["index", "frame_index", "episode_index", "timestamp", "task_index", "subtask",
                   "observation.state", "action", SUBTASK_LAST_50]
        if uses_legacy_padding_column(info):
            columns.append(MASK_PADDED_ACTIONS)
        table = read_shards(self.root, "data", columns, include_mistakes=use_action_stage or mistake_only)
        self.hf_dataset = {name: table[name].combine_chunks().to_numpy(zero_copy_only=False)
                           for name in ("episode_index", "frame_index", "timestamp", "task_index", "subtask")}
        self.actions = np.asarray(table["action"].to_pylist(), dtype=np.float32)
        self.states = np.asarray(table["observation.state"].to_pylist(), dtype=np.float32)
        if not np.array_equal(table["index"].to_numpy(), np.arange(len(table))):
            raise ValueError(f"{repo_id}: invalid dense row indices")
        if table[SUBTASK_LAST_50].type != pa.bool_() or table[SUBTASK_LAST_50].null_count:
            raise ValueError(f"{repo_id}: {SUBTASK_LAST_50} must contain one boolean per row")
        self.mask_padding = repo_padding_policy(info, table, repo_id)
        self.labels = [subtask_name(raw) for raw in self.hf_dataset["subtask"]]
        episode_ids = self.hf_dataset["episode_index"]
        self.stage_end, actual_tail = subtask_bounds(episode_ids, self.labels)
        if not np.array_equal(actual_tail, table[SUBTASK_LAST_50].to_numpy()):
            raise ValueError(f"{repo_id}: subtask tail markers disagree with annotations")
        self.merged_return_boundaries = []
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
        if use_action_stage or mistake_only:
            self.mistakes = table["mistake"].to_pylist()
            if (six_task_catalog or mistake_only) and not all(self.mistakes):
                raise ValueError(f"{repo_id}: conditioning requires an explicit mistake on every frame")
            if mistake_only:
                # Exclusive end of the contiguous mistake label within this episode.
                self.stage_end, _ = subtask_bounds(episode_ids, self.mistakes)
            else:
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

    def _video_decoder(self, episode, key):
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
        return decoder

    def _video(self, episode, key, timestamp):
        prefix = f"videos/{key}"
        decoder = self._video_decoder(episode, key)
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

    def read_camera_frame(self, episode, key, index):
        if key in self.image_columns:
            return self._image(episode, key, index)
        return self._video(episode, key, self.hf_dataset["timestamp"][index])

    def read_camera_frames(self, episode, key, start, stop):
        """Read a contiguous row range with the same frame-center convention as sample()."""
        if key in self.image_columns:
            return np.stack([self._image(episode, key, row) for row in range(start, stop)])
        offset = float(episode[f"videos/{key}/from_timestamp"]) + 0.5 / self.fps
        timestamps = self.hf_dataset["timestamp"][start:stop].astype(np.float64) + offset
        decoder = self._video_decoder(episode, key)
        return decoder.get_frames_played_at(timestamps.tolist()).data.numpy()

    def action_masks(self, index, horizon, *, mask_subtask_boundaries):
        rows = self.hf_dataset
        episode_id = int(rows["episode_index"][index])
        episode = self.episodes[episode_id]
        end = recording_stop(getattr(self, "recording_cuts", ()), index, episode["dataset_to_index"])
        targets = index + np.arange(horizon)
        stage_end = int(self.stage_end[index]) if self.mistake_only or mask_subtask_boundaries else end
        valid, padded = action_loss_mask(
            index, horizon, end, min(stage_end, end),
            mask_padded_actions=self.mask_padding or end < episode["dataset_to_index"],
        )
        if not self.mistake_only and self.labels[index] and self.next_unlabeled[index] < end:
            valid &= targets < self.next_unlabeled[index]
        return valid, padded

    def prompt_operator(self, episode):
        operator = episode.get("operator") or ""
        if self.mistake_only and operator == "真机":
            capture_config = episode.get("checkpoint_config") or ""
            capture_step = episode.get("checkpoint_step")
            if capture_step is None and len(steps := self.capture_steps.get(capture_config, set())) == 1:
                capture_step = next(iter(steps))
            operator = f"{capture_config} @ {capture_step} steps" if capture_config and capture_step is not None else capture_config
        return operator

    def sample(self, index, horizon, *, mask_subtask_boundaries):
        rows = self.hf_dataset
        episode = self.episodes[int(rows["episode_index"][index])]
        end = recording_stop(getattr(self, "recording_cuts", ()), index, episode["dataset_to_index"])
        targets = index + np.arange(horizon)
        valid, padded = self.action_masks(index, horizon, mask_subtask_boundaries=mask_subtask_boundaries)
        result = {key: rows[key][index] for key in ("episode_index", "frame_index", "timestamp", "subtask")}
        result.update(index=index, action=self.actions[np.minimum(targets, end - 1)],
                      action_loss_mask=valid, action_is_pad=padded,
                      task=self.tasks[rows["task_index"][index]],
                      operator=self.prompt_operator(episode), camera_low_position=self.position)
        if self.mistake_only:
            result["camera_high_type"] = self.camera_high_type
            result["mistake"] = self.mistakes[index]
        if self.action_stages is not None:
            result["action_stage"] = self.action_stages[index]
            result["mistake"] = self.mistakes[index]
        result["observation.state"] = self.states[index]
        for key in self.cameras:
            result[key] = self.read_camera_frame(episode, key, index)
        return result


class ParquetDataset:
    """Weighted local repo mixture, with deterministic indexing by contiguous ranges."""

    def __init__(self, repo_ids, cameras, horizon, *, mask_subtask_boundaries=True, merge_disposal_return=False,
                 use_action_stage=False, six_task_catalog=False, mistake_only=False,
                 camera_high_types=None, split_mistake_windows=False, future_video_cache=None, future_video_revisions=None,
                 defer_cache_open_for_audit=False, mistake_boundary_review=None):
        if not repo_ids or horizon <= 0:
            raise ValueError("Expected at least one repo and a positive action horizon")
        root = Path(os.environ.get("OPENPI_DATASET_ROOT") or os.environ["HF_LEROBOT_HOME"])
        unique = {
            repo: ParquetRepo(root, repo, cameras, merge_disposal_return=merge_disposal_return,
                              use_action_stage=use_action_stage, six_task_catalog=six_task_catalog,
                              mistake_only=mistake_only, camera_high_type=(camera_high_types or {}).get(repo))
            for repo in dict.fromkeys(repo_ids)
        }
        if mistake_boundary_review is not None:
            from openpi.data.reviewed_mistakes import apply_review

            if not split_mistake_windows or not mistake_only:
                raise ValueError("A reviewed Mistake manifest requires split Mistake windows")
            apply_review(unique, mistake_boundary_review)
        self._future_video = {}
        self._pending_video = {}
        if future_video_cache is not None:
            from openpi.data.future_video import LatentCache, twist_cache_identity

            revisions = json.loads(Path(future_video_revisions).read_text())
            if unique.keys() != revisions.keys():
                raise ValueError("Future video revisions must cover exactly the configured repos")
            for repo_id, repo in unique.items():
                args = Path(future_video_cache), twist_cache_identity(repo, revisions[repo_id])
                if defer_cache_open_for_audit:
                    # The CPU audit can visit sealed repos while other repos are encoding.
                    # The trainer always opens and validates every cache immediately.
                    self._pending_video[repo_id] = args
                else:
                    self._future_video[repo_id] = LatentCache(*args)
        self._datasets = [unique[repo] for repo in repo_ids]
        self.windows = {}
        if split_mistake_windows:
            from openpi.data.mistake_windows import MistakeWindows

            self.windows = {name: MistakeWindows(repo, horizon) for name, repo in unique.items()}
        self.ends = np.cumsum([len(self.windows.get(repo.repo_id, repo)) for repo in self._datasets])
        # One constant for the entire weighted mixture, not a per-mask correction.
        self.window_scale = np.float32(self.ends[-1] / sum(map(len, self._datasets)))
        self.horizon = horizon
        self.mask_subtask_boundaries = mask_subtask_boundaries

    def __len__(self):
        return int(self.ends[-1])

    def __getitem__(self, index):
        index = int(index)
        if not 0 <= index < len(self):
            raise IndexError(index)
        repo = bisect_right(self.ends, index)
        local = index - (int(self.ends[repo - 1]) if repo else 0)
        source = self._datasets[repo]
        if self.windows:
            local, label, valid, ownership = self.windows[source.repo_id].masks(local)
        sample = source.sample(local, self.horizon, mask_subtask_boundaries=self.mask_subtask_boundaries)
        if self.windows:
            sample.update(mistake=label, action_loss_mask=valid, split_window_scale=self.window_scale)
        if source.repo_id in self._pending_video:
            from openpi.data.future_video import LatentCache

            self._future_video[source.repo_id] = LatentCache(*self._pending_video[source.repo_id])
            del self._pending_video[source.repo_id]
        if self._future_video:
            cache = self._future_video[source.repo_id]
            stage_end = int(source.stage_end[local]) if source.mistake_only and not self.windows else None
            if getattr(source, "recording_cuts", ()):
                stage_end = recording_stop(source.recording_cuts, local, len(source) if stage_end is None else stage_end)
            latents, mask = cache.sample(int(sample["episode_index"]), local, target_stop=stage_end)
            if self.windows:
                mask &= ownership
                if getattr(source, "recording_cuts", ()):
                    latents[~mask] = 0
            sample.update(future_video_latents=latents, future_video_mask=mask)
        sample["dataset_index"] = repo
        return sample
