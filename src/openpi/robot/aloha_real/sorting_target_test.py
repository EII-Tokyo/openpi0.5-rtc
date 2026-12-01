from concurrent.futures import Future
import io
import json
from unittest.mock import Mock

import numpy as np
import pytest

from openpi.robot.aloha_real import sorting_target
from openpi.robot.aloha_real.sorting_target import CAMERAS, PROPERTIES, SolSortingBackend, SortingCycle, parse_decision
from openpi.serving.high_level_archive import reconstruct_request


def payload(decision, **kwargs):
    return {**dict.fromkeys(PROPERTIES, ""), "decision": decision, "requires_two_arms": False, **kwargs}


def selection(description="The green labeled bottle beside the clear bottle", *, decision="select", **overrides):
    return payload(decision, **({
        "target_description": description, "target_description_zh": "透明瓶旁边带绿色标签的塑料瓶",
        "object_class": "pet_cap_or_label",
        "destination_bin": "left", "pickup_arm": "right",
    } | overrides))


def frame(stamp):
    return dict.fromkeys(CAMERAS), dict.fromkeys(CAMERAS, stamp)


def cycle_fixture():
    backend = Mock()
    cycle = SortingCycle(backend)
    tasks = []
    cycle.executor.shutdown()

    def queue(_, **kwargs):
        pending = Future()
        tasks.append((pending, kwargs))
        return pending

    cycle.executor = Mock()
    cycle.executor.submit.side_effect = queue
    return cycle, tasks


def reply(task, data):
    decision, selected = parse_decision(data)
    task[0].set_result((decision, selected, "archive", 3000.0))


@pytest.mark.parametrize(("kind", "bin_name"), [
    ("pet_cap_or_label", "left"), ("pet_no_cap_no_label", "middle"), ("drink_can", "right"),
])
def test_destination_and_training_prompt(kind, bin_name):
    _, target = parse_decision(selection(object_class=kind, destination_bin=bin_name))
    task, description, process = target.prompt().splitlines()
    assert task.endswith(";") and description.startswith("Target container: ") and description.endswith(";")
    assert process.startswith("Process: ") and f"{bin_name} bin" in process
    with pytest.raises(ValueError):
        parse_decision(selection(object_class=kind, destination_bin="middle" if bin_name == "left" else "left"))


def test_two_arm_relay_requires_valid_protocol():
    with pytest.raises(ValueError):
        parse_decision(selection(requires_two_arms=True))
    _, target = parse_decision(selection(requires_two_arms=True, relay_mode="table"))
    assert "pick it up with the left arm" in target.process


def test_chinese_description_is_required_and_only_used_for_display():
    _, target = parse_decision(selection())
    assert target.description_zh == "透明瓶旁边带绿色标签的塑料瓶"
    assert target.description in target.prompt()
    assert target.description_zh not in target.prompt()
    with pytest.raises(ValueError, match="Chinese"):
        parse_decision(selection(target_description_zh=""))
    with pytest.raises(ValueError):
        parse_decision(payload("continue", target_description_zh="旧目标"))


def test_lock_confirm_then_select_next_on_fresh_frame():
    cycle, tasks = cycle_fixture()
    assert cycle.observe(lambda: frame(10), now=0) is None
    reply(tasks[0], selection())
    initial = cycle.observe(lambda: frame(11), now=3)
    assert initial.description.startswith("The green")
    assert len(tasks[1][1]["frames"]) == 2
    reply(tasks[1], payload("placed", evidence="The labeled bottle is in the left bin, clear of both grippers."))
    assert cycle.observe(lambda: frame(11), now=4) is None
    assert cycle.previous == initial and cycle.target is None and len(tasks) == 2
    assert cycle.observe(lambda: frame(12), now=4.2) is None
    assert tasks[2][1]["previous"] == initial and tasks[2][1]["target"] is None
    reply(tasks[2], selection("The silver can near the right edge", object_class="drink_can", destination_bin="right"))
    assert cycle.observe(lambda: frame(13), now=10).destination_bin == "right"


def test_uncertain_keeps_identity_and_stale_reply_cannot_select():
    cycle, tasks = cycle_fixture()
    cycle.observe(lambda: frame(10), now=0)
    cycle.reset()
    reply(tasks[0], selection())
    assert cycle.observe(lambda: frame(11), now=3) is None
    assert cycle.backend.outcome.call_args.args[1] is False
    reply(tasks[1], selection())
    target = cycle.observe(lambda: frame(12), now=6)
    generation = cycle.generation
    reply(tasks[2], payload("uncertain"))
    assert cycle.observe(lambda: frame(13), now=9) == target
    assert cycle.generation == generation
    tasks[3][0].set_exception(TimeoutError())
    assert cycle.observe(lambda: frame(14), now=12) == target
    assert cycle.generation == generation
    with pytest.raises(ValueError):
        parse_decision(payload("placed"))


def test_route_different_held_object_and_then_choose_next_target():
    cycle, tasks = cycle_fixture()
    cycle.observe(lambda: frame(10), now=0)
    reply(tasks[0], selection())
    initial = cycle.observe(lambda: frame(11), now=3)
    assert initial.destination_bin == "left"
    generation = cycle.generation
    held_can = selection(
        "The silver can held by the right gripper", decision="route",
        target_description_zh="右夹爪夹住的银色易拉罐",
        object_class="drink_can", destination_bin="right",
        evidence="The right wrist view shows the gripper closed around a silver drink can.",
    )
    with pytest.raises(ValueError, match="visible evidence"):
        parse_decision({**held_can, "evidence": ""})
    reply(tasks[1], held_can)
    routed = cycle.observe(lambda: frame(12), now=6)
    assert routed.destination_bin == "right"
    assert routed.process == "Release the container into the right bin with the right arm."
    assert cycle.generation == generation + 1 and cycle.previous is None
    reply(tasks[2], payload("placed", evidence="The silver can dropped from the right gripper into the right bin."))
    assert cycle.observe(lambda: frame(13), now=7) is None
    assert tasks[3][1]["previous"] == routed


def test_camera_failure_can_still_hold_an_active_target():
    cycle, tasks = cycle_fixture()
    cycle.observe(lambda: frame(10), now=0)
    reply(tasks[0], selection())
    assert cycle.observe(lambda: frame(11), now=3) is not None
    reply(tasks[1], payload("continue"))
    assert cycle.observe(lambda: ({}, {}), now=6) is None
    assert not cycle.allowed


def test_sol_request_can_be_reconstructed_before_dispatch(tmp_path, monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "test-key")
    monkeypatch.setenv("OPENPI_HIGH_LEVEL_DATASET_DIR", str(tmp_path))
    backend = SolSortingBackend()
    directory = backend.archive.directory / "e0001-r00000001"
    prediction = selection()

    def respond(request, *, timeout):
        wire = json.loads(request.data)
        assert reconstruct_request(tmp_path, directory) == wire
        images = [item for item in wire["input"][1]["content"] if item["type"] == "input_image"]
        assert len(images) == 4
        assert "test-key" not in (directory / "request.json").read_text()
        response = {"status": "completed", "usage": {"input_tokens": 20}, "output": [
            {"content": [{"type": "output_text", "text": json.dumps(prediction)}]}
        ]}
        return io.BytesIO(json.dumps(response).encode())

    monkeypatch.setattr(sorting_target, "urlopen", respond)
    images = {camera: np.full((8, 8, 3), i, dtype=np.uint8) for i, camera in enumerate(CAMERAS)}
    decision, selected, archive_dir, _ = backend(
        target=None, previous=None, frames=[(images, dict.fromkeys(CAMERAS, 1.0))], epoch=1, seq=1,
    )
    assert decision == "select" and selected.destination_bin == "left"
    backend.outcome(archive_dir, True, decision)
    assert json.loads((directory / "result.json").read_text())["prediction"] == prediction
    assert json.loads((directory / "application.json").read_text())["applied"] is True
