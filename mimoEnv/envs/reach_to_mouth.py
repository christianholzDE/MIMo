"""
MIMo reaches for a ball and brings it to his mouth.
Ball becomes "sticky" on first contact — attaches to the hand.
"""
import os
import numpy as np
import copy

from mimoEnv.envs.mimo_env import MIMoEnv, SCENE_DIRECTORY, DEFAULT_PROPRIOCEPTION_PARAMS
from mimoActuation.actuation import SpringDamperModel
import mimoEnv.utils as mimo_utils

REACH_XML = os.path.join(SCENE_DIRECTORY, "reach_scene.xml")


class MIMoReachToMouthEnv(MIMoEnv):

    def __init__(self,
                 model_path=REACH_XML,
                 proprio_params=DEFAULT_PROPRIOCEPTION_PARAMS,
                 touch_params=None,
                 vision_params=None,
                 vestibular_params=None,
                 actuation_model=SpringDamperModel,
                 goals_in_observation=False,
                 done_active=True,
                 mouth_threshold=0.08,
                 **kwargs):

        self.mouth_threshold = mouth_threshold
        self.has_grasped = False

        super().__init__(model_path=model_path,
                         proprio_params=proprio_params,
                         touch_params=touch_params,
                         vision_params=vision_params,
                         vestibular_params=vestibular_params,
                         actuation_model=actuation_model,
                         goals_in_observation=goals_in_observation,
                         done_active=done_active,
                         **kwargs)

        self.target_init_pos = copy.deepcopy(self.data.body('target').xpos)
        # Get the qpos address for the target free joint so we can move it
        self.target_qpos_adr = mimo_utils.get_joint_qpos_addr(
            self.model, self.model.joint("target_joint").id)

    def _attach_ball_to_hand(self):
        """Teleport ball to finger position each step once grasped."""
        fingers_pos = self.data.body('right_fingers').xpos.copy()
        # Set the ball's position (first 3 elements of its free joint qpos)
        self.data.qpos[self.target_qpos_adr[0]] = fingers_pos[0]
        self.data.qpos[self.target_qpos_adr[1]] = fingers_pos[1]
        self.data.qpos[self.target_qpos_adr[2]] = fingers_pos[2]
        # Zero out ball velocity so it doesn't fly off
        target_qvel_adr = mimo_utils.get_joint_qvel_addr(
            self.model, self.model.joint("target_joint").id)
        self.data.qvel[target_qvel_adr[0]:target_qvel_adr[1]] = 0

    def compute_reward(self, achieved_goal, desired_goal, info):
        fingers_pos = self.data.body('right_fingers').xpos
        target_pos = self.data.body('target').xpos
        head_pos = self.data.body('head').xpos

        dist_hand_ball = np.linalg.norm(fingers_pos - target_pos)
        dist_ball_head = np.linalg.norm(target_pos - head_pos)

        if not self.has_grasped:
            # Phase 1: reach for the ball
            reward = -dist_hand_ball
            # Detect contact: ball moved from its initial position
            ball_moved = np.linalg.norm(target_pos - self.target_init_pos) > 0.01
            if ball_moved or dist_hand_ball < 0.03:
                self.has_grasped = True
                reward += 50
        else:
            # Phase 2: bring ball (stuck to hand) toward head
            reward = -dist_ball_head * 3
            if dist_ball_head < self.mouth_threshold:
                reward += 200
            elif dist_ball_head < 0.15:
                reward += 20

        return reward

    def is_success(self, achieved_goal, desired_goal):
        target_pos = self.data.body('target').xpos
        head_pos = self.data.body('head').xpos
        return np.linalg.norm(target_pos - head_pos) < self.mouth_threshold

    def is_failure(self, achieved_goal, desired_goal):
        return False

    def is_truncated(self):
        return False

    def sample_goal(self):
        return np.zeros((0,))

    def get_achieved_goal(self):
        return np.zeros((0,))

    def step(self, action):
        """Override step to attach ball to hand after grasp."""
        obs, reward, terminated, truncated, info = super().step(action)
        if self.has_grasped:
            self._attach_ball_to_hand()
        return obs, reward, terminated, truncated, info

    def reset_model(self):
        self.set_state(self.init_qpos, self.init_qvel)
        self.has_grasped = False

        for _ in range(10):
            action = self.action_space.sample()
            self._set_action(action)
            self._single_mujoco_step()
            self._step_callback()

        self.data.qpos[self.target_qpos_adr[0]] = self.init_qpos[self.target_qpos_adr[0]] + self.np_random.uniform(-0.1, 0.0)
        self.data.qpos[self.target_qpos_adr[1]] = self.init_qpos[self.target_qpos_adr[1]] + self.np_random.uniform(-0.2, 0.1)
        self.data.qpos[self.target_qpos_adr[2]] = self.init_qpos[self.target_qpos_adr[2]] + self.np_random.uniform(-0.1, 0.0)

        qvel = np.zeros(self.data.qvel.shape)
        self.set_state(self.data.qpos.copy(), qvel)
        self.target_init_pos = copy.deepcopy(self.data.body('target').xpos)
        return self._get_obs()

    def _step_callback(self):
        target_pos = self.data.body("target").xpos.copy()
        head_pos = self.data.body("head").xpos.copy()

        head_target_dif = target_pos - head_pos
        head_target_dif[2] -= 0.067375

        half_eyes_dist = 0.0245
        eyes_target_dist = np.linalg.norm(head_target_dif) - 0.07

        head_horizontal = np.arctan2(head_target_dif[1], head_target_dif[0])
        head_vertical = np.arctan2(-head_target_dif[2], head_target_dif[0])
        eye_horizontal = np.arctan2(-half_eyes_dist, eyes_target_dist)

        self.data.qpos[mimo_utils.get_joint_qpos_addr(self.model, self.model.joint("robot:head_swivel").id)] = head_horizontal
        self.data.qpos[mimo_utils.get_joint_qpos_addr(self.model, self.model.joint("robot:head_tilt").id)] = head_vertical
        self.data.qpos[mimo_utils.get_joint_qpos_addr(self.model, self.model.joint("robot:head_tilt_side").id)] = 0.0
        self.data.qpos[mimo_utils.get_joint_qpos_addr(self.model, self.model.joint("robot:left_eye_horizontal").id)] = eye_horizontal
        self.data.qpos[mimo_utils.get_joint_qpos_addr(self.model, self.model.joint("robot:left_eye_vertical").id)] = 0.0
        self.data.qpos[mimo_utils.get_joint_qpos_addr(self.model, self.model.joint("robot:left_eye_torsional").id)] = 0.0
        self.data.qpos[mimo_utils.get_joint_qpos_addr(self.model, self.model.joint("robot:right_eye_horizontal").id)] = eye_horizontal
        self.data.qpos[mimo_utils.get_joint_qpos_addr(self.model, self.model.joint("robot:right_eye_horizontal").id)] = 0.0
        self.data.qpos[mimo_utils.get_joint_qpos_addr(self.model, self.model.joint("robot:right_eye_horizontal").id)] = 0.0
