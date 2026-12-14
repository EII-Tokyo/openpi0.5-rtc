from pathlib import Path
import re,sys
root=Path.cwd()
prefix='src/openpi/robot/aloha_real/'
files=[prefix+x+'.py' for x in ['runtime','chunked_policy','real_env','robot_utils']]
def patch(data):
    rt,cp,env,utils=(data[x] for x in files)
    imp='from openpi.robot.aloha_real import auto_rollout\n'
    def addimp(s,imp):
        return re.sub(r'(?m)^(?=import |from (?!__future__))',imp,s,count=1)
    assert 'auto_rollout.record(' not in rt
    rt=addimp(rt,imp)
    rt=rt.replace('            self._stop_redis_listener()', '            auto_rollout.finish(self, wait=True)\n            self._stop_redis_listener()')
    rt=re.sub(r'(?m)^( +)self._policy.reset\(\)',r'\1auto_rollout.finish(self)\n\g<0>',rt)
    def tick(m):
        fn=rt[:m.start()].rsplit('    def ',1)[1].split('(')[0]
        if fn=='_apply_policy_action':return m[0]
        assert fn in ('_step','_advance_home_cycle'),fn
        return m[0]+'\n'+m[1]+'auto_rollout.record(self, observation, action'+(', hold=True' if fn!='_step' else '')+')'
    rt=re.sub(r'(?m)^( +)self\._(?:environment.apply_action\(action\)|apply_policy_action\(observation, action\))$',tick,rt)
    assert rt.count('auto_rollout.record(self, observation, action)')==1
    cp=addimp(cp,imp)
    cp=re.sub(r'(?m)^( +(?:self\.\w+ = |full_results = |return ))self\._policy\.infer\(',r'\1auto_rollout.infer(self,',cp).replace('auto_rollout.infer(self,obs','auto_rollout.infer(self, obs')
    cp=re.sub(r'(?m)^( +)self\._cur_step \+= 1',r'\1auto_rollout.select(self)\n\g<0>',cp)
    assert cp.count('auto_rollout.infer(')>=2
    old='self._received_at = {}' not in utils
    if 'recording_frames' not in utils:
        if old:
            utils=addimp(utils,'import threading\nimport time\n')
            utils=utils.replace('        self.cam_last_timestamps =','        self.cam_last_timestamps =')
            utils=utils.replace('class ImageRecorder:', 'class ImageRecorder:')
            pos=utils.index('        self.',utils.index('def __init__',utils.index('class ImageRecorder')))
            utils=utils[:pos]+'        self._image_lock = threading.RLock()\n        self._received_at = {}\n'+utils[pos:]
            a=utils.index('        setattr(',utils.index('    def image_cb('))
            b=utils.index('        if self.is_debug',a)
            from textwrap import indent
            utils=utils[:a]+'        with self._image_lock:\n'+indent(utils[a:b],'    ')+'            self._received_at[cam_name] = time.monotonic()\n'+utils[b:]
        utils=utils.replace('self._received_at = {}','self._received_at = {}\n        self.recording_frames = {}')
        utils=utils.replace('self._received_at[cam_name] = time.monotonic()', '''self._received_at[cam_name] = time.monotonic()
            previous = self.recording_frames.get(cam_name)
            self.recording_frames[cam_name] = {
                "receive_id": 0 if previous is None else previous["receive_id"] + 1,
                "ros_sequence": int(getattr(data.header, "seq", 0)),
                "ros_stamp_seconds": timestamp,
                "received_monotonic": self._received_at[cam_name],
                "encoding": getattr(data.images[0], "encoding", "unknown"),
            }''')
        assert 'self.recording_frames[cam_name]' in utils
        env=re.sub(r'(?m)^        obs\["images"\] = self.get_images\(\)',r'        with self.image_recorder._image_lock:\n    \g<0>',env)
        env=env.replace('            obs["images"] = self.get_images()', '''            obs["images"] = self.get_images()
            obs["recording_camera_frames"] = dict(self.image_recorder.recording_frames)''')
        env=env.replace('        obs["effort"] = self.get_effort()', '        obs["effort"] = self.get_effort()\n        obs["joint_snapshot_monotonic"] = time.monotonic()')
    if '\nimport time\n' not in env:env=addimp(env,'import time\n')
    if 'on_dispatch({' in env:
        a=env.index('        if on_dispatch is not None:\n            on_dispatch({')
        b=env.index('            })',a)+14
        env=env[:a]+'        self._rollout_dispatch = '+env[env.index('{',a):b-1]+'\n        if on_dispatch is not None:\n            on_dispatch(dict(self._rollout_dispatch))'+env[b:]
        env=env.replace('before_publish = time.monotonic() if on_dispatch is not None else None','before_publish = time.monotonic()')
    else:
        env=env.replace('        self.puppet_bot_right.gripper.core.pub_single.publish(self.gripper_command)','        self.puppet_bot_right.gripper.core.pub_single.publish(self.gripper_command)\n        self._published_grippers = (left_gripper_desired_joint, right_gripper_desired_joint)')
        for side in ['left','right']:
            env=env.replace('            self.puppet_bot_'+side+'.arm.set_joint_positions('+side+'_arm_positions','            '+side+'_accepted = self.puppet_bot_'+side+'.arm.set_joint_positions('+side+'_arm_positions')
            assert side+'_accepted =' in env
        env=env.replace('        left_arm_positions = robot_utils.clip_arm_joint_positions(', '        left_accepted = right_accepted = None\n        self._published_grippers = (None, None)\n        left_arm_positions = robot_utils.clip_arm_joint_positions(')
        env=env.replace('        self.set_gripper_pose(left_action[-1], right_action[-1])','''        self.set_gripper_pose(left_action[-1], right_action[-1])
        self._rollout_dispatch = {
            "after_publish_monotonic": time.monotonic(),
            "after_publish_unix_ns": time.time_ns(),
            "left_arm_joint_radians": left_arm_positions,
            "right_arm_joint_radians": right_arm_positions,
            "arm_sdk_accepted": [left_accepted, right_accepted],
            "left_gripper_joint": self._published_grippers[0],
            "right_gripper_joint": self._published_grippers[1],
        }''')
    assert '_rollout_dispatch =' in env and 'recording_camera_frames' in env
    out=dict(zip(files,[rt,cp,env,utils]))
    out[prefix+'auto_rollout.py']=(Path(__file__).resolve().parents[1]/prefix/'auto_rollout.py').read_text()
    for f,s in out.items():compile(s,f,'exec')
    if 'docker-compose.yml' in data and '/collection-data' not in data['docker-compose.yml']:
        out['docker-compose.yml']=data['docker-compose.yml'].replace('    volumes:\n','    volumes:\n      - /home/eii/aloha-2.0/aloha_data/aloha_stationary:/collection-data\n',1)
    return out

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Backport automatic rollouts to an idle ALOHA checkout")
    parser.add_argument("checkout", type=Path)
    parser.add_argument("--write", action="store_true")
    args = parser.parse_args()
    d = args.checkout.resolve()
    names = files + (["docker-compose.yml"] if (d / "docker-compose.yml").is_file() else [])
    originals = {n: (d/n).read_text() for n in names}
    if (d/prefix/"auto_rollout.py").exists():
        sys.exit("Recorder already present. Check its version manually.")
    for n, content in patch(originals).items():
        if originals.get(n) != content:
            print(n)
            if args.write:
                (d/n).write_text(content)
