"""Per-action supervision boundaries, independent of prompt dropout and raw actions."""
import numpy as np


def segment_ends(episodes, stages):
    """Return exclusive EP and contiguous-subtask ends for every source row."""
    episodes = np.asarray(episodes)
    if len(episodes) != len(stages):
        raise ValueError('Episode and subtask columns must align')
    n = len(episodes)
    episode_end = np.empty(n, dtype=np.int64)
    stage_end = np.empty(n, dtype=np.int64)
    for i in range(n - 1, -1, -1):
        new_episode = i == n - 1 or episodes[i] != episodes[i + 1]
        episode_end[i] = i + 1 if new_episode else episode_end[i + 1]
        new_stage = new_episode or stages[i] != stages[i + 1]
        stage_end[i] = i + 1 if new_stage else stage_end[i + 1]
    return episode_end, stage_end


def action_loss_mask(index, horizon, episode_end, stage_end, *, train_on_padding):
    """True means train this action; a stage's final transition action is excluded."""
    if not 0 <= index < episode_end or not index < stage_end <= episode_end or horizon <= 0:
        raise ValueError('Invalid action-mask boundaries')
    offsets = np.arange(horizon)
    padded = index + offsets >= episode_end
    valid = np.ones(horizon, dtype=bool) if train_on_padding else ~padded
    if stage_end < episode_end:
        # Last frame -> 0 valid actions; 25th from last -> 24 valid actions.
        valid &= offsets < stage_end - index - 1
    return valid, padded


class ActionLossMaskDataset:
    """Join masks to the actual returned provenance, after all index redirection."""
    def __init__(self, dataset, raw_dataset, horizon, *, mask_subtask_boundaries, train_on_padding):
        from openpi.shared.long_memory import parse_annotation
        self.dataset = dataset
        self.horizon = horizon
        self.train_on_padding = train_on_padding
        self.tables = []
        self.known_stages = []
        cache = {}
        for base in raw_dataset._datasets:
            offsets = getattr(base, "delta_indices", {}).get("action")
            if offsets is not None and list(offsets) != list(range(horizon)):
                raise ValueError("Action masking requires consecutive native action offsets")
            if base.repo_id not in cache:
                table = base.hf_dataset
                indices = np.asarray(table['index'], dtype=np.int64)
                if not np.array_equal(indices, np.arange(len(indices))):
                    raise ValueError('Action masking requires dense verified source indices')
                if mask_subtask_boundaries:
                    stages = []
                    known = []
                    for label in table['subtask']:
                        fields = parse_annotation(label)
                        known.append(fields is not None)
                        stages.append(fields[1] if fields is not None else None)
                else:
                    stages = [''] * len(indices)
                    known = [True] * len(indices)
                cache[base.repo_id] = (*segment_ends(table['episode_index'], stages), np.asarray(known, dtype=bool))
            self.tables.append(cache[base.repo_id][:2])
            self.known_stages.append(cache[base.repo_id][2])

    def __len__(self):
        return len(self.dataset)

    def __getitem__(self, index):
        sample = dict(self.dataset[index])
        dataset_index = int(sample['dataset_index'])
        source_index = int(sample['index'])
        if not 0 <= dataset_index < len(self.tables):
            raise ValueError("Returned sample has an invalid dataset index")
        if not 0 <= source_index < len(self.known_stages[dataset_index]):
            raise ValueError("Returned sample has an invalid source index")
        if not self.known_stages[dataset_index][source_index]:
            raise ValueError("Returned training sample has no annotated subtask")
        episode_ends, stage_ends = self.tables[dataset_index]
        valid, padded = action_loss_mask(source_index, self.horizon,
            int(episode_ends[source_index]), int(stage_ends[source_index]),
            train_on_padding=self.train_on_padding)
        actual_padding = np.asarray(sample['action_is_pad'], dtype=bool)
        if actual_padding.shape != padded.shape or not np.array_equal(actual_padding, padded):
            raise ValueError('LeRobot action padding differs from verified episode boundaries')
        sample['action_loss_mask'] = valid
        return sample
