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
