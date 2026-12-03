"""Join annotation-derived causal memory to the ACTUAL returned LeRobot sample."""

import random
import dataclasses
import json
from pathlib import Path

import numpy as np

from openpi.shared.long_memory import MemoryTimeline, condition_at, encode_memory, episode_split, parse_annotation, memory_augmentation


class LongMemoryDataset:
    def __init__(self, dataset, *, raw_dataset, settings, allowed_starts=None, frame_eligibility=None):
        self._dataset = dataset
        self.settings = settings
        self.timelines = {}
        cache=json.loads(Path(settings.summary_cache_path).read_text())
        if cache.get('schema_version')!=2:raise ValueError('Summary cache v2 required')
        from openpi.shared.completed_memory_labels import TASK_CATALOG_VERSION
        if cache.get('task_catalog_version')!=TASK_CATALOG_VERSION:
            raise ValueError('Regenerate memory cache for the exact task catalog and verified return contexts')
        self.summary_cache=cache['episodes']
        masks = []
        seen=set()
        bases = getattr(raw_dataset, "_datasets", [raw_dataset])
        self.repo_ids = [base.repo_id for base in bases]
        row_offset = 0
        if frame_eligibility is not None and len(frame_eligibility) != sum(len(b.hf_dataset["episode_index"]) for b in bases):
            raise ValueError("Frame eligibility must align with every weighted source row")
        for dataset_index, base in enumerate(bases):
            table = base.hf_dataset
            episodes = np.asarray(table["episode_index"], dtype=np.int64)
            times = np.asarray(table["timestamp"], dtype=float)
            labels = list(table["subtask"])
            if frame_eligibility is not None:
                eligible = np.asarray(frame_eligibility[row_offset:row_offset + len(episodes)], dtype=bool)
            elif "is_for_training" in table.column_names:
                eligible = np.asarray(table["is_for_training"], dtype=bool)
            else:
                eligible = np.ones(len(episodes), dtype=bool)
            mask = eligible & np.asarray([parse_annotation(label) is not None for label in labels], dtype=bool)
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
            row_offset += len(episodes)
        self.train_mask = np.concatenate(masks)
        if allowed_starts is not None:
            if self.train_mask.shape != allowed_starts.shape:
                raise ValueError("Training-start mask does not align with raw data")
            self.train_mask &= allowed_starts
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
        time_s = float(sample["timestamp"])
        if key not in self.timelines:
            raise ValueError('This EP has no verified summary labels; prepare its cache before training')
        clean=self.timelines[key].at(time_s)
        # The instruction is this frame's actual annotation, independent of memory corruption.
        fields=parse_annotation(sample['subtask'])
        if fields is None:raise ValueError('Sample has no annotated current task')
        from openpi.shared.completed_step_memory import normalize_subtask
        task=normalize_subtask(fields[1],return_context=self.timelines[key].context_at(time_s))
        clean=dataclasses.replace(clean,bottle_description=fields[0] or clean.bottle_description,current_task=task)
        clean,memory,augmentation=memory_augmentation(self.timelines[key],time_s,self.settings,training=True,rng=random,clean=clean)
        sample['long_memory_before_augmentation']=encode_memory(clean)
        sample['memory_augmentation']=augmentation
        from openpi.shared.completed_step_memory import parse_completed_memory
        parse_completed_memory(memory.memory)
        sample["long_memory"] = encode_memory(memory)
        return sample
