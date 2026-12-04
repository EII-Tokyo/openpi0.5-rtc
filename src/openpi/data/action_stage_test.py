import numpy as np

from openpi.data.action_loss_mask import action_loss_mask
from openpi.data.action_stage import action_stage_bounds, action_stage_text, normalize_mistake


def test_mistake_changes_end_stage_with_the_current_frame_supervised():
    stages, ends, _ = action_stage_bounds(
        [0] * 160,
        ["Unscrew"] * 120 + ["Dispose"] * 40,
        ["false"] * 60 + ["Failed grasp"] * 60 + ["false"] * 40,
    )
    assert stages[59] != stages[60] and ends[59] == 60 and ends[60] == 120
    for index in range(160):
        valid, padded = action_loss_mask(index, 50, 160, ends[index], mask_padded_actions=True)
        np.testing.assert_array_equal(valid, index + np.arange(50) < ends[index])
        assert padded.sum() == max(index + 50 - 160, 0)


def test_reviewed_no_mistake_and_unknown_are_distinct_and_respect_ep_boundaries():
    stages, ends, _ = action_stage_bounds([0, 0, 0, 1, 1], ["Unscrew"] * 5, ["", "false", "false", "false", ""])
    assert stages[0] == "Unscrew" and stages[1] == "Unscrew [Mistake: false]"
    np.testing.assert_array_equal(ends, [1, 3, 3, 4, 5])
    valid, _ = action_loss_mask(3, 50, 4, ends[3], mask_padded_actions=False)
    assert valid.all()


def test_simultaneous_mistakes_are_order_independent_and_keep_one_task_line():
    assert normalize_mistake("Twisted; Missed; Twisted") == normalize_mistake("Missed; Twisted") == "Missed + Twisted"
    assert normalize_mistake(None) == ""
    assert normalize_mistake(False) == "false"
    assert action_stage_text("Unscrew.", "Missed + Twisted") == "Unscrew [Mistake: Missed + Twisted]"
    _, ends, _ = action_stage_bounds([0, 0], ["Unscrew.", "Unscrew"], ["false", "false"])
    np.testing.assert_array_equal(ends, [1, 2])


def test_failed_unscrew_return_stays_separate_and_disposal_return_still_merges():
    from openpi.data.merge_return_stages import merge_return_stages

    return_label = "One bottle has been processed: Return to initial pose"
    labels, merges = merge_return_stages(
        [0,0,1,1], ["Unscrew cap", return_label, "Bottle to left trash bin", return_label],
        keep_unpaired_returns=True,
    )
    assert labels[:2] == ["Unscrew cap", return_label]
    assert labels[2] == labels[3] == "Bottle to left trash bin. Return to initial pose."
    assert len(merges) == 1
    _, ends, _ = action_stage_bounds([0,0,1,1],labels,["false"]*4)
    np.testing.assert_array_equal(ends,[1,2,4,4])


def test_reads_explicit_and_legacy_mistakes_in_parquet(tmp_path):
    import json

    import pyarrow as pa
    import pyarrow.parquet as pq

    from openpi.data.parquet_dataset import read_shards

    directory = tmp_path / "data"
    directory.mkdir()
    labels = ["normal", "good action", "bad action", "good action", "bad action"]
    payloads = [json.dumps({"subtask": "Unscrew", "good_bad_action": label}) for label in labels]
    pq.write_table(pa.table({"subtask": payloads[:3]}), directory / "0.parquet")
    pq.write_table(
        pa.table({"subtask": payloads[3:], "mistake": ["Missed grasp", "false"]}),
        directory / "1.parquet",
    )

    rows = read_shards(tmp_path, "data", ["subtask"], include_mistakes=True)
    stages, ends, _ = action_stage_bounds([0] * 5, ["Unscrew"] * 5, rows["mistake"].to_pylist())
    assert stages == [
        "Unscrew",
        "Unscrew [Mistake: false]",
        "Unscrew [Mistake: Mistake recorded without a description]",
        "Unscrew [Mistake: Missed grasp]",
        "Unscrew [Mistake: false]",
    ]
    np.testing.assert_array_equal(ends, [1, 2, 3, 4, 5])
