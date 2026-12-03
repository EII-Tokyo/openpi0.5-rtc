"""Join annotation-derived causal memory to the returned dataset sample."""

import random
import dataclasses
import json
from pathlib import Path

import numpy as np

from openpi.shared.long_memory import MemoryTimeline, condition_at, encode_memory, episode_split, parse_annotation, memory_augmentation


class LongMemoryDataset:
    def __init__(self, dataset, *, raw_dataset, settings, legacy_start_mask=None):
        self._dataset = dataset
        self._legacy_reader = legacy_start_mask is not None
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
        if self._legacy_reader and len(legacy_start_mask) != len(raw_dataset):
            raise ValueError("Legacy start mask must align with every weighted source row")
        for dataset_index, base in enumerate(bases):
            table = base.hf_dataset
            episodes = np.asarray(table["episode_index"], dtype=np.int64)
            mask = np.ones(len(episodes), dtype=bool)
            if self._legacy_reader:
                stop = row_offset + len(episodes)
                mask &= legacy_start_mask[row_offset:stop]
                mask &= np.asarray([parse_annotation(label) is not None for label in table["subtask"]], dtype=bool)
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
        fields = parse_annotation(sample["subtask"])
        if fields is None:
            if self._legacy_reader:
                raise ValueError("Sample has no annotated current task")
            clean = dataclasses.replace(clean, current_task="")
        else:
            from openpi.shared.completed_step_memory import normalize_subtask

            description, subtask = fields
            task = normalize_subtask(subtask, return_context=self.timelines[key].context_at(time_s))
            clean = dataclasses.replace(clean, bottle_description=description or clean.bottle_description,
                                        current_task=task)
        clean,memory,augmentation=memory_augmentation(self.timelines[key],time_s,self.settings,training=True,rng=random,clean=clean)
        sample['long_memory_before_augmentation']=encode_memory(clean)
        sample['memory_augmentation']=augmentation
        from openpi.shared.completed_step_memory import parse_completed_memory
        parse_completed_memory(memory.memory)
        sample["long_memory"] = encode_memory(memory)
        return sample
