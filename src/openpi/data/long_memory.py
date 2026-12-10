"""Join annotation-derived causal memory to the returned dataset sample."""

import random
import dataclasses
import json
from pathlib import Path

import numpy as np

from openpi.data.action_stage import action_stage_text

from openpi.shared.long_memory import MemoryTimeline, condition_at, encode_memory, episode_split, parse_annotation, memory_augmentation


def condition_mistake(sample, probability, rng):
    """Drop the mistake text independently of other prompt fields."""
    mistake = sample["mistake"]
    dropped = bool(probability and rng.random() < probability)
    sample["mistake_for_prompt"] = "" if dropped else mistake
    return {
        "mistake_dropout_draw": dropped,
        "mistake_dropout_applied": dropped and bool(mistake),
    }


class LongMemoryDataset:
    def __init__(self, dataset, *, raw_dataset, settings):
        self._dataset = dataset
        self.settings = settings
        self.timelines = {}
        self.summary_cache = {}
        if not settings.task_only:
            self._load_summary_cache()
        self._build_split(raw_dataset)

    def _load_summary_cache(self):
        settings = self.settings
        cache=json.loads(Path(settings.summary_cache_path).read_text())
        if cache.get('schema_version')!=2:raise ValueError('Summary cache v2 required')
        from openpi.shared.completed_memory_labels import TASK_CATALOG_VERSION, SIX_TASK_CATALOG_VERSION
        catalog = SIX_TASK_CATALOG_VERSION if settings.six_task_catalog else TASK_CATALOG_VERSION
        if cache.get('task_catalog_version') != catalog:
            raise ValueError('Regenerate memory cache for the exact task catalog and verified return contexts')
        self.summary_cache=cache['episodes']

    def _build_split(self, raw_dataset):
        settings = self.settings
        masks = []
        seen=set()
        bases = getattr(raw_dataset, "_datasets", [raw_dataset])
        self.repo_ids = [base.repo_id for base in bases]
        for dataset_index, base in enumerate(bases):
            table = base.hf_dataset
            episodes = np.asarray(table["episode_index"], dtype=np.int64)
            mask = np.ones(len(episodes), dtype=bool)
            # Consecutive runs, not episode ID alone, protect against malformed concatenations.
            boundaries = np.r_[0, np.flatnonzero(np.diff(episodes)) + 1, len(episodes)]
            for start, end in zip(boundaries[:-1], boundaries[1:], strict=True):
                key = (dataset_index, int(episodes[start]))
                if key in seen:
                    raise ValueError("An episode appears in disjoint blocks")
                seen.add(key)
                updates=self.summary_cache.get(base.repo_id,{}).get(str(key[1]))
                if updates is not None:self.timelines[key]=MemoryTimeline(updates)
                if episode_split(base.repo_id, key[1], settings.split_seed) != "train":
                    mask[start:end] = False
            masks.append(mask)
        self.train_mask = np.concatenate(masks)
        self.train_indices = np.flatnonzero(self.train_mask)
        if not len(self.train_indices):
            raise ValueError("No eligible training episodes remain after the shared episode split")

    def __len__(self):
        return len(self._dataset)

    def __getitem__(self, index):
        # Existing eligibility wrappers may redirect index. Use returned provenance,
        # NEVER the originally requested index, for the memory join.
        index = int(index)
        if not 0 <= index < len(self):
            raise IndexError(index)
        if not self.train_mask[index]:
            index = int(self.train_indices[random.randrange(len(self.train_indices))])
        sample = dict(self._dataset[index])
        key = (int(sample.get("dataset_index", 0)), int(sample["episode_index"]))
        if episode_split(self.repo_ids[key[0]], key[1], self.settings.split_seed) != "train":
            raise ValueError("Underlying wrapper returned an evaluation episode during training")
        if self.settings.task_only:
            from openpi.data.parquet_schema import subtask_name
            from openpi.shared.completed_step_memory import normalize_six_task

            label = subtask_name(sample["subtask"])
            task = normalize_six_task(label) if label else ""
            sample["current_task"] = (
                "" if random.random() < self.settings.subtask_dropout_probability else task
            )
            condition_mistake(sample, self.settings.mistake_dropout_probability, random)
            return sample

        time_s = float(sample["timestamp"])
        if key not in self.timelines:
            raise ValueError('This EP has no verified summary labels; prepare its cache before training')
        clean=self.timelines[key].at(time_s)
        # The instruction is this frame's actual annotation, independent of memory corruption.
        fields = parse_annotation(sample["subtask"])
        if fields is None:
            clean = dataclasses.replace(clean, current_task="")
        else:
            from openpi.shared.completed_step_memory import normalize_subtask, normalize_six_task

            description, subtask = fields
            task = (
                normalize_six_task(subtask) if self.settings.six_task_catalog
                else normalize_subtask(subtask, return_context=self.timelines[key].context_at(time_s))
            )
            if "mistake" in sample and not self.settings.separate_mistake_line:
                task = action_stage_text(task, sample["mistake"])
            clean = dataclasses.replace(clean, bottle_description=description or clean.bottle_description,
                                        current_task=task)
        clean,memory,augmentation=memory_augmentation(self.timelines[key],time_s,self.settings,training=True,rng=random,clean=clean)
        sample['long_memory_before_augmentation']=encode_memory(clean)
        if self.settings.separate_mistake_line:
            augmentation.update(condition_mistake(sample, self.settings.mistake_dropout_probability, random))
        sample['memory_augmentation']=augmentation
        from openpi.shared.completed_step_memory import parse_completed_memory
        parse_completed_memory(memory.memory)
        sample["long_memory"] = encode_memory(memory)
        return sample
