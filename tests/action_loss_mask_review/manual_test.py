from types import SimpleNamespace
import json

import numpy as np
import pytest

from openpi.data.reviewed_mistakes import apply_review


def fixture(tmp_path):
    (tmp_path / ".platform-dataset.json").write_text(json.dumps(dict(repo="example",revision="abc")))
    repo = SimpleNamespace(
        root=tmp_path, mistake_only=True, mistakes=["false", "error", "error", "error", "error", "false"],
        episodes={1:dict(dataset_from_index=1, length=5, source_episode_id="source")},
        hf_dataset={"episode_index":np.array([0,1,1,1,1,1])})
    item = dict(revision="abc",spans=[["source",1,0,4,3]],retained=1)
    return repo, item


def run(tmp_path, repo, item):
    p=tmp_path / "boundaries.json"
    p.write_text(json.dumps(dict(schema=1,label="error",repos={"example":item})))
    apply_review({"example":repo},p)


def test_first_failed_action_cuts_before_indexing(tmp_path):
    repo,item=fixture(tmp_path)
    run(tmp_path,repo,item)
    assert repo.mistakes==["false"]*4+["error","false"]
    assert repo.stage_end.tolist()==[1,4,4,4,5,6]


@pytest.mark.parametrize("case",["wrong_source","overlap","wrong_commit","past_end","erases_all","omitted","wrong_original"])
def test_fail_closed(tmp_path,case):
    repo,item=fixture(tmp_path)
    if case=="wrong_source": item["spans"][0][0]="other"
    if case=="overlap": item["spans"]*=2
    if case=="wrong_commit": item["revision"]="xyz"
    if case=="past_end": item["spans"][0][3]=6
    if case=="erases_all": item["spans"][0][4]=4
    if case=="omitted": item["spans"]=[]
    if case=="wrong_original": repo.mistakes[2]="false"
    with pytest.raises(ValueError):
        run(tmp_path,repo,item)
