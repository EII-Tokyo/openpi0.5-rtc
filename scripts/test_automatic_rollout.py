"""No devices, no model, no external services. Run with PYTHONPATH=src."""
import os, json, time, tempfile
from pathlib import Path
from types import SimpleNamespace as NS
from zipfile import ZipFile
import numpy as np
from openpi.robot.aloha_real import auto_rollout as ar
from openpi.robot.aloha_real.chunked_policy import ChunkedPolicy

class Client:
    def infer(self, obs, **kwargs):
        return dict(actions=np.arange(700).reshape(50,14)+obs['state'][0],
                    model_actions=np.zeros((50,32)),origin_actions=np.zeros((50,32)),state=obs['state'],inference_prompt='test')

def test_archive():
    with tempfile.TemporaryDirectory() as tmp:
        previous=os.environ.get('ALOHA_ACTION_ARCHIVE')
        try:
            os.environ['ALOHA_ACTION_ARCHIVE']=tmp
            check(Path(tmp))
        finally:
            if previous is None:
                del os.environ['ALOHA_ACTION_ARCHIVE']
            else:
                os.environ['ALOHA_ACTION_ARCHIVE']=previous

def check(directory):
    c=ChunkedPolicy.__new__(ChunkedPolicy)
    c._policy=Client()
    c._chunking_mode='inference_time'
    c._last_results=None
    c._rtc_replan_start_step=2
    c._rtc_handoff_delay_steps=1
    c._background_running=False
    import threading
    c._reset_lock=threading.RLock()
    c._background_done=threading.Event()
    c._background_requested=threading.Event()
    c._background_waiting=False
    c._rlt_actor_enabled=False
    c._chunk_index=0
    env=NS()
    runtime=NS(_policy=c,_environment=NS(_env=env),_current_task={'task_name':'test'})
    t=time.monotonic()
    obs=dict(state=np.zeros(14),qpos=np.zeros(14),qvel=np.zeros(14),effort=np.zeros(14),
        images={k:np.zeros((480,640,3),np.uint8) for k in ar.CAMERAS},
        recording_camera_frames={k:dict(receive_id=1,ros_sequence=1,received_monotonic=t,
            ros_stamp_seconds=123,encoding="bgr8") for k in ar.CAMERAS})
    try:
        for i in range(4):
            if i==2:
                c._background_done.set()
                c._background_running=False
                c._background_results=ar.infer(c,dict(state=np.full(14,1000)),chunking_mode="inference_time")
            act=c.infer(obs)
            env._rollout_dispatch=dict(after_publish_monotonic=time.monotonic(),after_publish_unix_ns=time.time_ns(),
                                       right_arm_joint_radians=np.full(6,-1))
            ar.record(runtime,obs,act)
        ar.record(runtime,obs,dict(actions=np.zeros(14)),hold=True)
        writer=runtime._action_archive
    finally:
        ar.finish(runtime,wait=True)
    assert writer.snapshot()['frames']==5,writer.snapshot()
    with ZipFile(next(directory.glob('*-0000000000.zip'))) as z:
        rows=[json.loads(l) for l in z.read('steps.jsonl').splitlines()]
        assert len([n for n in z.namelist() if n.endswith('.jpg')])==4
        assert [r['policy_action'][0] for r in rows]==[0,14,28,1014,0]
        assert [r['dispatch']['action_index'] for r in rows]==[0,1,2,1,None]
        assert rows[2]['dispatch']['prediction_id']==rows[0]['dispatch']['prediction_id']
        assert rows[3]['dispatch']['prediction']['input_state'][0]==1000
        assert rows[3]['dispatch']['right_arm_joint_radians']==[-1]*6
        assert rows[4]['dispatch']['kind']=='hold'
    assert not list(directory.glob('*.partial'))

if __name__=='__main__':
    test_archive()
    print('PASS')
