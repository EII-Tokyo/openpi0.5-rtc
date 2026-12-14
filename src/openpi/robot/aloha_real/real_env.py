# Ignore lint errors because this file is mostly copied from ACT (https://github.com/tonyzhaozh/act).
# ruff: noqa
import collections
import copy
import os
import time
from typing import Optional, List
import dm_env
from interbotix_xs_modules.arm import InterbotixManipulatorXS
from interbotix_xs_msgs.msg import JointSingleCommand
import numpy as np

from openpi.robot.aloha_real import constants
from openpi.robot.aloha_real import robot_utils
import logging

# This is the reset position that is used by the standard Aloha runtime.
DEFAULT_RESET_POSITION = [0, -0.96, 1.16, 0, -0.3, 0]
_DEFAULT_ACTION_UNWRAPPER = robot_utils.BimanualJointPositionUnwrapper()


class RealEnv:
    """
    Environment for real robot bi-manual manipulation
    Action space:      [left_arm_qpos (6),             # absolute joint position
                        left_gripper_positions (1),    # normalized gripper position (0: close, 1: open)
                        right_arm_qpos (6),            # absolute joint position
                        right_gripper_positions (1),]  # normalized gripper position (0: close, 1: open)

    Observation space: {"qpos": Concat[ left_arm_qpos (6),          # absolute joint position
                                        left_gripper_position (1),  # normalized gripper position (0: close, 1: open)
                                        right_arm_qpos (6),         # absolute joint position
                                        right_gripper_qpos (1)]     # normalized gripper position (0: close, 1: open)
                        "qvel": Concat[ left_arm_qvel (6),         # absolute joint velocity (rad)
                                        left_gripper_velocity (1),  # normalized gripper velocity (pos: opening, neg: closing)
                                        right_arm_qvel (6),         # absolute joint velocity (rad)
                                        right_gripper_qvel (1)]     # normalized gripper velocity (pos: opening, neg: closing)
                        "images": {"cam_high": (480x640x3),        # h, w, c, dtype='uint8'
                                   "cam_low": (480x640x3),         # h, w, c, dtype='uint8'
                                   "cam_left_wrist": (480x640x3),  # h, w, c, dtype='uint8'
                                   "cam_right_wrist": (480x640x3)} # h, w, c, dtype='uint8'
    """

    def __init__(
        self,
        init_node,
        *,
        reset_position: Optional[List[List[float]]] = None,
        gripper_current_limits: Optional[List[int]] = None,
        setup_robots: bool = True,
        video_memory_num_frames: int = 1,
        video_memory_stride_seconds: float = 1.0,
        continuous_roll_joints: bool = True,
    ):
        # reset_position = START_ARM_POSE[:6]
        # self._reset_position = reset_position[:6] if reset_position else DEFAULT_RESET_POSITION

        self._reset_position = reset_position
        self._gripper_current_limits = gripper_current_limits
        self._continuous_roll_joints = continuous_roll_joints
        self.puppet_bot_left = InterbotixManipulatorXS(
            robot_model="vx300s",
            group_name="arm",
            gripper_name="gripper",
            robot_name="puppet_left",
            init_node=init_node,
        )
        self.puppet_bot_right = InterbotixManipulatorXS(
            robot_model="vx300s", group_name="arm", gripper_name="gripper", robot_name="puppet_right", init_node=False
        )
        self.master_bot_left = InterbotixManipulatorXS(
            robot_model="wx250s", group_name="arm", gripper_name="gripper", robot_name="master_left", init_node=False
        )
        self.master_bot_right = InterbotixManipulatorXS(
            robot_model="wx250s", group_name="arm", gripper_name="gripper", robot_name="master_right", init_node=False
        )
        if setup_robots:
            self.setup_robots()

        self.recorder_left = robot_utils.Recorder("left", init_node=False)
        self.recorder_right = robot_utils.Recorder("right", init_node=False)
        self.image_recorder = robot_utils.ImageRecorder(
            init_node=False,
            history_num_frames=video_memory_num_frames,
            history_stride_seconds=video_memory_stride_seconds,
        )
        self.gripper_command = JointSingleCommand(name="gripper")
        self.last_left_gripper_error = [0]
        self.last_right_gripper_error = [0]
        self.last_left_gripper_desired_pos_normalized = 0.0
        self.last_right_gripper_desired_pos_normalized = 0.0

    def setup_robots(self):
        robot_utils.setup_puppet_bot(
            self.puppet_bot_left,
            current_limit=self._gripper_current_limits[0],
            continuous_roll_joints=self._continuous_roll_joints,
        )
        robot_utils.setup_puppet_bot(
            self.puppet_bot_right,
            current_limit=self._gripper_current_limits[1],
            continuous_roll_joints=self._continuous_roll_joints,
        )
        robot_utils.setup_master_bot(
            self.master_bot_left,
            continuous_roll_joints=self._continuous_roll_joints,
        )
        robot_utils.setup_master_bot(
            self.master_bot_right,
            continuous_roll_joints=self._continuous_roll_joints,
        )
        
    def get_qpos(self):
        left_qpos_raw = self.recorder_left.qpos
        right_qpos_raw = self.recorder_right.qpos
        left_arm_qpos = left_qpos_raw[:6]
        right_arm_qpos = right_qpos_raw[:6]
        # print(left_qpos_raw[7], right_qpos_raw[7])
        
        left_gripper_qpos = [
            constants.PUPPET_GRIPPER_JOINT_NORMALIZE_FN(left_qpos_raw[6])
            # constants.PUPPET_GRIPPER_POSITION_NORMALIZE_FN(left_qpos_raw[7])
        ]  # this is position not joint
        right_gripper_qpos = [
            # constants.PUPPET_GRIPPER_POSITION_NORMALIZE_FN(right_qpos_raw[7])
            constants.PUPPET_GRIPPER_JOINT_NORMALIZE_FN(right_qpos_raw[6])
        ]  # this is position not joint
        return np.concatenate([left_arm_qpos, left_gripper_qpos, right_arm_qpos, right_gripper_qpos])

    def get_qvel(self):
        left_qvel_raw = self.recorder_left.qvel
        right_qvel_raw = self.recorder_right.qvel
        left_arm_qvel = left_qvel_raw[:6]
        right_arm_qvel = right_qvel_raw[:6]
        left_gripper_qvel = [constants.PUPPET_GRIPPER_VELOCITY_NORMALIZE_FN(left_qvel_raw[7])]
        right_gripper_qvel = [constants.PUPPET_GRIPPER_VELOCITY_NORMALIZE_FN(right_qvel_raw[7])]
        return np.concatenate([left_arm_qvel, left_gripper_qvel, right_arm_qvel, right_gripper_qvel])

    def get_effort(self):
        left_effort_raw = self.recorder_left.effort
        right_effort_raw = self.recorder_right.effort
        left_robot_effort = left_effort_raw[:7]
        right_robot_effort = right_effort_raw[:7]
        return np.concatenate([left_robot_effort, right_robot_effort])

    def get_images(self):
        return self.image_recorder.get_images()

    def set_gripper_pose(self, left_gripper_desired_pos_normalized, right_gripper_desired_pos_normalized):
        left_gripper_desired_joint = constants.PUPPET_GRIPPER_JOINT_UNNORMALIZE_FN(left_gripper_desired_pos_normalized)
        self.gripper_command.cmd = left_gripper_desired_joint
        self.puppet_bot_left.gripper.core.pub_single.publish(self.gripper_command)

        right_gripper_desired_joint = constants.PUPPET_GRIPPER_JOINT_UNNORMALIZE_FN(
            right_gripper_desired_pos_normalized
        )
        self.gripper_command.cmd = right_gripper_desired_joint
        self.puppet_bot_right.gripper.core.pub_single.publish(self.gripper_command)
        # left_gripper_error = self.puppet_bot_left.dxl.robot_get_motor_registers(
        #     "single",
        #     "gripper",
        #     "Hardware_Error_Status"
        # )
        # right_gripper_error = self.puppet_bot_right.dxl.robot_get_motor_registers(
        #     "single",
        #     "gripper",
        #     "Present_Current"
        # )
        # print(f"right gripper present current: {right_gripper_error}")
        # if left_gripper_error.values[0] != 0 :
        #     print("left gripper error occured")
        #     print(f"left gripper error: {left_gripper_error}")
        #     print(f"last left gripper command: {self.last_left_gripper_desired_pos_normalized}")           
        #     print(f"current left gripper command: {left_gripper_desired_pos_normalized}")
        #     # robot_utils.setup_puppet_bot(self.puppet_bot_left, current_limit=self._gripper_current_limits[0])
        #     # time.sleep(0.5)
        #     robot_utils.restart_puppet_bot_gripper(self.puppet_bot_left, current_limit=self._gripper_current_limits[0])
        #     self.gripper_command.cmd = constants.PUPPET_GRIPPER_JOINT_OPEN
        #     self.puppet_bot_left.gripper.core.pub_single.publish(self.gripper_command)
        #     print("left gripper motor rebooted")
        # if right_gripper_error.values[0] != 0:
        #     print("right gripper error occured")
        #     print(f"right gripper error: {right_gripper_error}")
        #     print(f"last right gripper command: {self.last_right_gripper_desired_pos_normalized}")
        #     print(f"current right gripper command: {right_gripper_desired_pos_normalized}")
        #     # robot_utils.setup_puppet_bot(self.puppet_bot_right, current_limit=self._gripper_current_limits[1])
        #     # time.sleep(0.5)
        #     robot_utils.restart_puppet_bot_gripper(self.puppet_bot_right, current_limit=self._gripper_current_limits[1])
        #     self.gripper_command.cmd = constants.PUPPET_GRIPPER_JOINT_OPEN
        #     self.puppet_bot_right.gripper.core.pub_single.publish(self.gripper_command)
        #     print("right gripper motor rebooted")

        # if abs(left_gripper_desired_pos_normalized - self.last_left_gripper_desired_pos_normalized) > 0.2:
        #     print("left gripper command changed larger than 0.2")
        #     print(f"last left gripper command: {self.last_left_gripper_desired_pos_normalized}")
        #     print(f"left gripper command changed: {left_gripper_desired_pos_normalized}")
        # if abs(right_gripper_desired_pos_normalized - self.last_right_gripper_desired_pos_normalized) > 0.2:
        #     print("right gripper command changed larger than 0.2")
        #     print(f"last right gripper command: {self.last_right_gripper_desired_pos_normalized}")
        #     print(f"right gripper command changed: {right_gripper_desired_pos_normalized}")
        # self.last_left_gripper_error = left_gripper_error
        # self.last_right_gripper_error = right_gripper_error
        # self.last_left_gripper_desired_pos_normalized = left_gripper_desired_pos_normalized
        # self.last_right_gripper_desired_pos_normalized = right_gripper_desired_pos_normalized
        return left_gripper_desired_joint, right_gripper_desired_joint


    def _reset_joints(self):
        robot_utils.move_arms(
            [self.puppet_bot_left, self.puppet_bot_right],
            self._reset_position,
            move_time=1,
            continuous_roll_joints=self._continuous_roll_joints,
        )

    def _reset_gripper(self):
        """Set to position mode and do position resets: first close then open. Then change back to PWM mode

        NOTE: This diverges from the original Aloha code which first opens then closes the gripper. Pi internal aloha data
        was collected with the gripper starting in the open position. Leaving the grippers fully closed was also found to
        increase the frequency of motor faults.
        """
        robot_utils.move_grippers(
            [self.puppet_bot_left, self.puppet_bot_right], [constants.PUPPET_GRIPPER_JOINT_CLOSE] * 2, move_time=1
        )
        robot_utils.move_grippers(
            [self.puppet_bot_left, self.puppet_bot_right], [constants.PUPPET_GRIPPER_JOINT_OPEN] * 2, move_time=0.5
        )

    def get_observation(self):
        obs = collections.OrderedDict()
        record_photos = os.getenv("ALOHA_ROLLOUT_FORMAT") == "jpeg_chunks"
        obs["qpos"] = self.get_qpos()
        obs["qvel"] = self.get_qvel()
        obs["effort"] = self.get_effort()
        if record_photos:
            obs["joint_snapshot_monotonic"] = time.monotonic()
        with self.image_recorder._image_lock:
            obs["images"] = self.get_images()
            if record_photos:
                obs["recording_camera_frames"] = dict(self.image_recorder.recording_frames)
        return obs

    def get_reward(self):
        return 0

    def reset(self):
        # Reboot puppet robot gripper motors
        self.puppet_bot_left.dxl.robot_reboot_motors("single", "gripper", True)
        self.puppet_bot_right.dxl.robot_reboot_motors("single", "gripper", True)
        self._reset_joints()
        self._reset_gripper()
        return dm_env.TimeStep(
            step_type=dm_env.StepType.FIRST, reward=self.get_reward(), discount=None, observation=self.get_observation()
        )

    def stop(self):
        robot_utils.move_arms(
            [self.puppet_bot_left, self.puppet_bot_right],
            self._reset_position,
            move_time=1,
            continuous_roll_joints=self._continuous_roll_joints,
        )
        robot_utils.move_grippers(
            [self.puppet_bot_left, self.puppet_bot_right], [constants.PUPPET_GRIPPER_JOINT_OPEN] * 2, move_time=0.5
        )
        return dm_env.TimeStep(
            step_type=dm_env.StepType.MID, reward=self.get_reward(), discount=None, observation=self.get_observation()
        )

    def sleep_arms(self):
        robot_utils.torque_on(self.master_bot_left)
        robot_utils.torque_on(self.master_bot_right)
        robot_utils.move_arms(
            [self.puppet_bot_left, self.puppet_bot_right],
            [[0.0, -1.8399999952316284, 1.600000023841858, 0.0, -1.600000023841858, 0.0]] * 2,
            move_time=1,
            continuous_roll_joints=self._continuous_roll_joints,
        )
        robot_utils.move_arms(
            [self.master_bot_left, self.master_bot_right],
            [[0.0, -1.8399999952316284, 1.600000023841858, 0.0, -1.600000023841858, 0.0]] * 2,
            move_time=1,
            continuous_roll_joints=self._continuous_roll_joints,
        )
        robot_utils.move_grippers(
            [self.puppet_bot_left, self.puppet_bot_right], [constants.PUPPET_GRIPPER_JOINT_OPEN] * 2, move_time=1
        )
        robot_utils.move_grippers(
            [self.master_bot_left, self.master_bot_right], [constants.MASTER_GRIPPER_JOINT_OPEN] * 2, move_time=1
        )
        return dm_env.TimeStep(
            step_type=dm_env.StepType.MID, reward=self.get_reward(), discount=None, observation=self.get_observation()
        )
        
    def step(self, action, *, on_dispatch=None):
        joint_limits_lower = np.asarray(self.puppet_bot_left.arm.group_info.joint_lower_limits, dtype=float)
        joint_limits_upper = np.asarray(self.puppet_bot_left.arm.group_info.joint_upper_limits, dtype=float)
        state_len = int(len(action) / 2)
        left_action = action[:state_len]
        right_action = action[state_len:]

        left_arm_positions = robot_utils.clip_arm_joint_positions(
            left_action[:6],
            joint_limits_lower,
            joint_limits_upper,
            continuous_roll_joints=self._continuous_roll_joints,
        )
        right_arm_positions = robot_utils.clip_arm_joint_positions(
            right_action[:6],
            joint_limits_lower,
            joint_limits_upper,
            continuous_roll_joints=self._continuous_roll_joints,
        )
        before_publish = time.monotonic()
        if self._continuous_roll_joints:
            robot_utils.publish_arm_positions(self.puppet_bot_left, left_arm_positions)
            robot_utils.publish_arm_positions(self.puppet_bot_right, right_arm_positions)
        else:
            left_accepted = self.puppet_bot_left.arm.set_joint_positions(left_arm_positions, blocking=False)
            right_accepted = self.puppet_bot_right.arm.set_joint_positions(right_arm_positions, blocking=False)
        left_gripper, right_gripper = self.set_gripper_pose(left_action[-1], right_action[-1])
        self._rollout_dispatch = {
                "before_publish_monotonic": before_publish,
                "after_publish_monotonic": time.monotonic(),
                "after_publish_unix_ns": time.time_ns(),
                "left_arm_joint_radians": left_arm_positions.tolist(),
                "right_arm_joint_radians": right_arm_positions.tolist(),
                # The continuous path publishes directly to ROS without an SDK acceptance result.
                "arm_sdk_accepted": None if self._continuous_roll_joints else [bool(left_accepted), bool(right_accepted)],
                "left_gripper_joint": float(left_gripper),
                "right_gripper_joint": float(right_gripper),
            }
        if on_dispatch is not None:
            on_dispatch(dict(self._rollout_dispatch))
        return dm_env.TimeStep(
            step_type=dm_env.StepType.MID, reward=self.get_reward(), discount=None, observation=self.get_observation()
        )



class AlohaRealEnvironment:
    """An environment for an Aloha robot on real hardware."""

    def __init__(
        self,
        reset_position: list[list[float]] | None = None,
        gripper_current_limits: list[int] | None = None,
        render_height: int = 224,
        render_width: int = 224,
        video_memory_num_frames: int = 1,
        video_memory_stride_seconds: float = 1.0,
        continuous_roll_joints: bool = True,
        joint_position_history: dict | None = None,
    ) -> None:
        from openpi.data.joint_position_history import JointPositionHistoryConfig, PositionHistoryBuffer
        self._joint_history = (PositionHistoryBuffer(JointPositionHistoryConfig(**joint_position_history))
                               if joint_position_history is not None else None)
        self._env = make_real_env(
            init_node=True,
            reset_position=reset_position,
            gripper_current_limits=gripper_current_limits,
            video_memory_num_frames=video_memory_num_frames,
            video_memory_stride_seconds=video_memory_stride_seconds,
            continuous_roll_joints=continuous_roll_joints,
        )
        self._render_height = render_height
        self._render_width = render_width

        self._ts = None

    def reset(self) -> None:
        if self._joint_history is not None:
            self._joint_history.reset()
        self._ts = self._env.reset()
        self._capture_joint_position()

    def _capture_joint_position(self):
        """Capture actual measured positions at control rate, never commanded actions."""
        if self._joint_history is not None:
            self._joint_history.append(time.monotonic(), self._ts.observation["qpos"])

    def get_joint_feedback(self) -> dict:
        """Read current subscriber feedback even while no policy steps are running."""
        return {"qpos": self._env.get_qpos(), "qvel": self._env.get_qvel()}

    def is_episode_complete(self) -> bool:
        return False

    def refresh_observation(self) -> dict:
        """Capture current cameras and joints without issuing a motor command."""
        if self._ts is None:
            raise RuntimeError("Call reset before refreshing observation")
        self._ts = self._ts._replace(observation=self._env.get_observation())
        self._capture_joint_position()
        return self.get_observation()

    def get_observation(self) -> dict:
        if self._ts is None:
            raise RuntimeError("Timestep is not set. Call reset() first.")
        origin_observation = copy.deepcopy(self._ts.observation)
        obs = self._ts.observation
        for k in list(obs["images"].keys()):
            if "_depth" in k:
                del obs["images"][k]

        return {
            "state": obs["qpos"],
            "qpos": obs["qpos"],
            "qvel": obs["qvel"],
            "effort": obs["effort"],
            "images": obs["images"],
            "origin_observation": origin_observation,
            **({"joint_position_history": self._joint_history.sample()} if self._joint_history is not None else {}),
        }

    def apply_action(self, action: dict, *, on_dispatch=None) -> None:
        self._ts = self._env.step(action["actions"], on_dispatch=on_dispatch)
        self._capture_joint_position()

    def stop(self) -> None:
        """Stop the environment."""
        self._ts = self._env.stop()

    def sleep_arms(self) -> None:
        """Sleep the arms."""
        self._ts = self._env.sleep_arms()

def get_action(master_bot_left, master_bot_right, *, joint_unwrapper=None, use_continuous_joints=True):
    action = np.zeros(14)  # 6 joint + 1 gripper, for two arms
    # Arm actions
    left_arm = np.asarray(master_bot_left.dxl.joint_states.position[:6], dtype=float)
    right_arm = np.asarray(master_bot_right.dxl.joint_states.position[:6], dtype=float)
    if use_continuous_joints:
        joint_unwrapper = joint_unwrapper or _DEFAULT_ACTION_UNWRAPPER
        left_arm, right_arm = joint_unwrapper.unwrap(left_arm, right_arm)
    action[:6] = left_arm
    action[7 : 7 + 6] = right_arm
    # Gripper actions
    action[6] = constants.MASTER_GRIPPER_JOINT_NORMALIZE_FN(master_bot_left.dxl.joint_states.position[6])
    action[7 + 6] = constants.MASTER_GRIPPER_JOINT_NORMALIZE_FN(master_bot_right.dxl.joint_states.position[6])

    return action


def make_real_env(
    init_node,
    *,
    reset_position: Optional[List[List[float]]] = None,
    gripper_current_limits: Optional[List[int]] = None,
    setup_robots: bool = True,
    video_memory_num_frames: int = 1,
    video_memory_stride_seconds: float = 1.0,
    continuous_roll_joints: bool = True,
) -> RealEnv:
    return RealEnv(
        init_node,
        reset_position=reset_position,
        gripper_current_limits=gripper_current_limits,
        setup_robots=setup_robots,
        video_memory_num_frames=video_memory_num_frames,
        video_memory_stride_seconds=video_memory_stride_seconds,
        continuous_roll_joints=continuous_roll_joints,
    )
