import types
import numpy as np
import pytest
import jax
import jax.numpy as jnp
from openpi.data.action_loss_mask import segment_ends, action_loss_mask, ActionLossMaskDataset
from openpi.models.model import Observation
from openpi.models.pi0 import Pi0
from openpi.data.transforms import AlohaInputs, RepackTransform


def test_boundary_examples():
    episodes, stages = segment_ends([0] * 104, ["unscrew"] * 100 + ["dispose"] * 4)
    for index in range(100):
        for mask_padding in (False, True):
            valid, padded = action_loss_mask(
                index, 50, int(episodes[index]), int(stages[index]), mask_padded_actions=mask_padding,
            )
            targets = index + np.arange(50)
            np.testing.assert_array_equal(valid, targets < 100)
            np.testing.assert_array_equal(padded, targets >= 104)


@pytest.mark.parametrize('learn_static',[False,True])
def test_every_ep_tail_frame(learn_static):
    for i in range(50,100):
        valid,pad=action_loss_mask(i,50,100,100,mask_padded_actions=not learn_static)
        assert pad.sum()==max(0,i+50-100)
        assert valid.sum()==(50 if learn_static else 100-i)


def test_no_crossing_back_to_same_label_or_next_episode():
    ep,stage=segment_ends([0]*6+[1]*4,['a','a','b','b','a','a','a','a','a','a'])
    assert stage.tolist()==[2,2,4,4,6,6,10,10,10,10]
    valid,pad=action_loss_mask(1,5,int(ep[1]),int(stage[1]),mask_padded_actions=False)
    assert valid.tolist() == [True, False, False, False, False]
    assert ep[5]==6


@pytest.mark.parametrize("mask_padding", [True, False])
def test_actual_returned_source_index_and_padding_guard(mask_padding):
    table = {'index': list(range(6)), 'episode_index': [0] * 6}
    meta = types.SimpleNamespace(info={'mask_padded_actions': mask_padding})
    class Redirect:
        def __len__(self):return 6
        def __getitem__(self,i):
            source_index = 5 - i
            return {'dataset_index': 0, 'index': source_index, 'action_is_pad': np.arange(3) + source_index >= 6}
    raw = types.SimpleNamespace(_datasets=[types.SimpleNamespace(repo_id='fixture', hf_dataset=table, meta=meta)])
    ds = ActionLossMaskDataset(Redirect(), raw, 3, mask_subtask_boundaries=False)
    from torch.utils.data import DataLoader
    batch = next(iter(DataLoader(ds, batch_size=2)))
    assert batch['index'].tolist() == [5, 4]
    assert batch['action_loss_mask'].tolist() == (
        [[True, False, False], [True, True, False]] if mask_padding else [[True] * 3] * 2
    )
    class WrongPadding(Redirect):
        def __getitem__(self,i):
            return {'dataset_index':0,'index':5,'action_is_pad':np.array([False,False,False])}
    ds.dataset=WrongPadding()
    with pytest.raises(ValueError,match='padding differs'):
        ds[0]


@pytest.mark.parametrize("value", [True, False])
def test_repo_padding_policy_for_current_and_uniform_legacy_exports(value):
    import pyarrow as pa
    from openpi.data.parquet_schema import repo_padding_policy

    assert repo_padding_policy({"mask_padded_actions": value}, {}, "fixture") is value
    legacy = pa.table({"mask_padded_actions": [value] * 3})
    assert repo_padding_policy({"action_mask_schema": {"version": 1}}, legacy, "fixture") is value


@pytest.mark.parametrize("info, values, message", [
    ({}, [True, True], "missing"),
    ({"action_mask_schema": {"version": 2}}, [True, True], "missing"),
    ({"mask_padded_actions": None}, [True, True], "must be a boolean"),
    ({"mask_padded_actions": "false"}, [True, True], "must be a boolean"),
    ({"action_mask_schema": {"version": 1}}, [True, False], "single non-null"),
    ({"action_mask_schema": {"version": 1}}, [True, None], "single non-null"),
])
def test_repo_padding_policy_rejects_ambiguous_or_absent_settings(info, values, message):
    import pyarrow as pa
    from openpi.data.parquet_schema import repo_padding_policy

    with pytest.raises(ValueError, match=message):
        repo_padding_policy(info, pa.table({"mask_padded_actions": values}), "fixture")


def make_observation(mask):
    return Observation(images={},image_masks={},state=jnp.zeros((1,4)),action_loss_mask=mask)


def loss_fixture(rtc):
    # Invoke the real Pi0.compute_loss with a tiny, deterministic suffix predictor.
    class Tiny:
        use_mrope = False
        action_horizon=50
        video_flow_cameras=()
        compute_loss_with_metrics=Pi0.compute_loss_with_metrics
        compute_loss_components=Pi0.compute_loss_components
        training_time_rtc=rtc
        rtc_max_delay=10
        def embed_prefix(self,obs):return jnp.zeros((1,1,4)),jnp.ones((1,1),bool),jnp.zeros((1,),bool)
        def embed_suffix(self,obs,x,t):return x,jnp.ones((1,50),bool),jnp.zeros((50,),bool),None
        def action_out_proj(self,x):return x
    tiny=Tiny()
    def llm(tokens,**kwargs):return (None,jnp.zeros((1,50,4))),None
    tiny.PaliGemma=types.SimpleNamespace(llm=llm)
    return tiny


@pytest.mark.parametrize('rtc',[False,True])
def test_real_model_loss_mask_gradient_and_zero_safe(rtc):
    tiny=loss_fixture(rtc)
    rng=jax.random.key(7)
    valid=jnp.arange(50)[None,:]<24
    obs=make_observation(valid)
    fn=lambda a:jnp.mean(Pi0.compute_loss(tiny,rng,obs,a,train=True))
    actions=jnp.ones((1,50,4))
    grad=jax.grad(fn)(actions)
    assert np.isfinite(np.asarray(grad)).all()
    assert np.array_equal(np.asarray(grad[:,24:]),np.zeros((1,26,4)))
    assert np.any(np.asarray(grad[:,:24])!=0)
    loss=Pi0.compute_loss(tiny,rng,make_observation(jnp.zeros((1,50),bool)),actions,train=True)
    assert np.array_equal(np.asarray(loss),np.zeros((1,50)))
    old=Pi0.compute_loss(tiny,rng,make_observation(None),actions,train=True)
    assert np.isfinite(np.asarray(old)).all()


@pytest.mark.parametrize("rtc", [False, True])
@pytest.mark.parametrize("use_action_mask", [False, True])
def test_rtc_clean_prefix_and_union_of_excluded_loss_positions(rtc, use_action_mask):
    tiny = loss_fixture(rtc)
    embed_suffix = tiny.embed_suffix
    seen = {}

    def capture_suffix(observation, actions, timestep):
        seen.update(actions=np.asarray(actions), timestep=np.asarray(timestep))
        return embed_suffix(observation, actions, timestep)

    tiny.embed_suffix = capture_suffix
    rng = next(
        jax.random.key(seed)
        for seed in range(100)
        if int(jax.random.randint(jax.random.fold_in(jax.random.key(seed), 0), (), 0, 11)) == 10
    )
    actions = jnp.ones((1, 50, 4))
    action_valid = jnp.ones((1, 50), dtype=bool).at[0, jnp.array([5, 14])].set(False)
    observation = make_observation(action_valid if use_action_mask else None)
    loss = Pi0.compute_loss(tiny, rng, observation, actions, train=True)
    expected_valid = np.ones((1, 50), dtype=bool)
    if rtc:
        expected_valid[:, :10] = False
        np.testing.assert_array_equal(seen["timestep"][0, :10], np.zeros(10))
        np.testing.assert_array_equal(seen["actions"][0, :10], actions[0, :10])
        assert np.all(seen["timestep"][0, 10:] > 0)
        assert not np.array_equal(seen["actions"][0, 10:], actions[0, 10:])
    if use_action_mask:
        expected_valid[0, [5, 14]] = False
    _, noise_rng, _ = jax.random.split(rng, 3)
    base_loss = np.asarray(jnp.mean((jax.random.normal(noise_rng, actions.shape) - actions) ** 2, axis=-1))
    np.testing.assert_allclose(loss, np.where(expected_valid, base_loss, 0.0) * (50 / expected_valid.sum()), rtol=1e-6)


def test_repack_and_aloha_preserve_full_vector():
    mask=np.arange(50)<24
    out=RepackTransform({'state':'state'},optional_keys=('action_loss_mask',))({'state':np.zeros(14),'action_loss_mask':mask})
    assert np.array_equal(out['action_loss_mask'],mask)
    sample={'state':np.zeros(14),'actions':np.zeros((50,14)),'images':{'cam_high':np.zeros((480,640,3),np.uint8)},'action_loss_mask':mask}
    result=AlohaInputs(image_keys=('cam_high',))(sample)
    assert np.array_equal(result['action_loss_mask'],mask)
    batch={'image':{'cam_high':np.zeros((1,480,640,3),np.uint8)},'image_mask':{'cam_high':np.ones(1,bool)},'state':np.zeros((1,14)),'action_loss_mask':mask[None]}
    assert np.array_equal(Observation.from_dict(batch).action_loss_mask,mask[None])


def test_long_memory_keeps_unlabeled_and_tail_starts_in_training_episodes(tmp_path):
    import json
    from openpi.data.long_memory import LongMemoryDataset
    from openpi.shared.long_memory import episode_split
    from openpi.shared.completed_memory_labels import TASK_CATALOG_VERSION
    repo='fixture'
    train_ep=next(i for i in range(100) if episode_split(repo,i,20261119)=='train')
    heldout_ep=next(i for i in range(100) if episode_split(repo,i,20261119)!='train')
    class Table(dict):
        @property
        def column_names(self):return list(self.keys())
        def __len__(self):return len(self['episode_index'])
    table=Table(episode_index=[train_ep]*10+[heldout_ep]*10,timestamp=list(range(20)),
        subtask=[json.dumps({'bottle_description':'bottle','subtask':'Unscrew the bottle cap.'})]*20,
        is_for_training=[False]*20)
    table['subtask'][9]=json.dumps({'subtask':''})
    cache = tmp_path / "cache.json"
    state = {"bottle_description": "bottle", "memory": "", "current_task": "Unscrew the bottle cap."}
    cache.write_text(json.dumps({
        "schema_version": 2,
        "task_catalog_version": TASK_CATALOG_VERSION,
        "episodes": {repo: {str(train_ep): [
            {"observed_through_s": 0, "state": state, "completed_records": []},
        ]}},
    }))
    settings = types.SimpleNamespace(
        summary_cache_path=str(cache), split_seed=20261119, task_only=False, six_task_catalog=False, separate_mistake_line=False,
        memory_dropout_probability=0., subtask_dropout_probability=0., bottle_description_dropout_probability=0.,
    )
    samples = [{key: values[i] for key, values in table.items()} | {"index": i} for i in range(20)]
    class RawDataset(list):
        pass

    raw = RawDataset(samples)
    raw._datasets = [types.SimpleNamespace(repo_id=repo, hf_dataset=table)]
    ds = LongMemoryDataset(samples, raw_dataset=raw, settings=settings)
    assert ds.train_mask.tolist() == [True] * 10 + [False] * 10
    result = ds[9]
    assert result["index"] == 9
    assert json.loads(result["long_memory"]) == state | {"current_task": ""}


@pytest.mark.parametrize("mask_padding", [True, False])
def test_unlabeled_starts_supervise_only_their_action_segment(mask_padding):
    from openpi.data.parquet_dataset import ParquetRepo
    from openpi.data.parquet_schema import subtask_bounds

    repo = object.__new__(ParquetRepo)
    repo.action_stages = None
    repo.labels = ["unscrew"] * 3 + [""] * 3 + ["dispose"] * 3 + [""] * 3
    repo.hf_dataset = dict(episode_index=np.zeros(12, dtype=int), frame_index=np.arange(12),
                           timestamp=np.arange(12), subtask=repo.labels, task_index=np.zeros(12, dtype=int))
    repo.episodes = {0: {"dataset_to_index": 12}}
    repo.stage_end, _ = subtask_bounds(repo.hf_dataset["episode_index"], repo.labels)
    has_subtask = np.asarray(repo.labels, dtype=bool)
    repo.next_unlabeled = np.minimum.accumulate(np.where(has_subtask, 12, np.arange(12))[::-1])[::-1]
    repo.mask_padding = mask_padding
    repo.tasks = {0: "Twist off the bottle cap."}
    repo.position = ""
    repo.actions = repo.states = np.arange(12)[:, None]
    repo.cameras = ()
    expected = {0: 3, 2: 1, 3: 3, 5: 1, 6: 3, 8: 1, 10: 2 if mask_padding else 5, 11: 1 if mask_padding else 5}
    for index, count in expected.items():
        sample = repo.sample(index, 5, mask_subtask_boundaries=True)
        assert sample["index"] == index
        assert sample["action_loss_mask"].tolist() == [True] * count + [False] * (5 - count)
        assert sample["action"].ravel().tolist() == [min(i, 11) for i in range(index, index + 5)]


def test_split_masks_hide_excluded_targets_and_average_valid_actions():
    import dataclasses
    tiny = loss_fixture(False)
    original = tiny.embed_suffix
    seen = []
    def record(obs, x, t):
        seen.append(np.asarray(x))
        return original(obs, x, t)
    tiny.embed_suffix = record
    rng = jax.random.key(12)
    a = jnp.ones((1, 50, 4))
    mask = jnp.arange(50)[None, :] == 0
    def loss(actions, valid):
        obs = dataclasses.replace(make_observation(valid), split_window_scale=jnp.array([1.1]))
        return Pi0.compute_loss(tiny, rng, obs, actions, train=True)
    first = loss(a, mask)
    second = loss(a.at[:, 1:].set(123), mask)
    np.testing.assert_array_equal(first, second)
    np.testing.assert_array_equal(seen[0], seen[1])
    full = loss(a, mask | ~mask)
    for n in range(51):
        selected = jnp.arange(50)[None, :] < n
        y = loss(a, selected)
        np.testing.assert_allclose(y.mean(), full[:, :n].mean() if n else 0., rtol=2e-6)
        np.testing.assert_array_equal(y[:, n:], 0.)
    # Changing the number of active actions must also change the gradient denominator.
    for n in (0, 1, 20, 49, 50):
        valid = jnp.arange(50)[None, :] < n
        def objective(x):
            return loss(x, valid).mean()
        tiny.embed_suffix = original
        grad = jax.grad(objective)(a)
        ref = jax.grad(lambda x: loss(x, mask | ~mask).mean())(a)
        np.testing.assert_allclose(grad, jnp.where(valid[..., None], ref * (50 / max(n, 1)), 0), rtol=2e-6)
