"""
MIMo reaches for a ball while learning to track it with head and eyes.

Key differences from reach.py:
  - Head and eyes are NOT cheated via _step_callback — MIMo controls them
  - Action space: 8 (arm) + 2 (head) + 4 (eyes) = 14 DOF
  - Reward combines gaze centering + hand reaching
  - Gaze is computed geometrically (no vision rendering during training)
  - After ball is knocked away, MIMo can still track it
"""
import os
import numpy as np
import copy

from mimoEnv.envs.mimo_env import MIMoEnv, SCENE_DIRECTORY, DEFAULT_PROPRIOCEPTION_PARAMS
from mimoActuation.actuation import SpringDamperModel
import mimoEnv.utils as mimo_utils

GAZE_REACH_XML = os.path.join(SCENE_DIRECTORY, "gaze_reach_scene.xml")


class MIMoGazeReachEnv(MIMoEnv):
    """MIMo reaches for a ball while learning to track it with his gaze.

    The gaze reward is computed geometrically: we calculate the angle between
    each eye's forward direction and the vector from eye to ball. Smaller
    angle = more centered in the visual field = higher reward.

    No vision rendering is needed during training — this is purely geometric.
    Vision can be enabled for visualization/analysis after training.
    """

    def __init__(self,
                 model_path=GAZE_REACH_XML,
                 proprio_params=DEFAULT_PROPRIOCEPTION_PARAMS,
                 touch_params=None,
                 vision_params=None,
                 vestibular_params=None,
                 actuation_model=SpringDamperModel,
                 goals_in_observation=False,
                 done_active=True,
                 fov_degrees=60,
                 gaze_weight=1.0,
                 reach_weight=1.0,
                 **kwargs):

        self.fov_rad = np.radians(fov_degrees) / 2  # half-angle
        self.gaze_weight = gaze_weight
        self.reach_weight = reach_weight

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

        # Camera IDs for geometric gaze computation
        self.left_eye_cam_id = self.model.cam('eye_left').id
        self.right_eye_cam_id = self.model.cam('eye_right').id

    def _get_gaze_angle(self, cam_id):
        """Compute angle between camera forward direction and camera-to-ball vector.

        In MuJoCo, camera looks along -z in its local frame.
        cam.xmat is the 3x3 rotation matrix (flattened to 9) mapping
        local frame to world frame. The third column (indices 6,7,8)
        is the local z-axis in world coords. Negate it for forward direction.

        Returns:
            float: Angle in radians (0 = perfectly centered, pi = behind)
        """
        # Camera position and orientation in world frame
        cam_pos = self.data.cam(cam_id).xpos
        cam_xmat = self.data.cam(cam_id).xmat.reshape(3, 3)

        # Forward direction = -z column of rotation matrix
        forward = -cam_xmat[:, 2]

        # Vector from camera to ball
        ball_pos = self.data.body('target').xpos
        to_ball = ball_pos - cam_pos
        dist = np.linalg.norm(to_ball)
        if dist < 1e-6:
            return 0.0
        to_ball_normalized = to_ball / dist

        # Angle between forward and to_ball
        cos_angle = np.clip(np.dot(forward, to_ball_normalized), -1.0, 1.0)
        angle = np.arccos(cos_angle)
        return angle

    def _ball_in_fov(self, cam_id):
        """Check if ball is within the camera's field of view."""
        return self._get_gaze_angle(cam_id) < self.fov_rad

    def compute_reward(self, achieved_goal, desired_goal, info):
        """Two-component reward: gaze centering + reaching.

        Gaze reward: based on how centered the ball is in the visual field.
          - Ball centered (angle=0): reward = 0
          - Ball at edge of FOV (angle=30°): reward ≈ -0.52
          - Ball outside FOV: reward = -angle (can be up to -pi)

        Reach reward: negative distance from fingers to ball + contact bonus.

        Both are weighted and summed.
        """
        # Gaze component — average of both eyes
        angle_left = self._get_gaze_angle(self.left_eye_cam_id)
        angle_right = self._get_gaze_angle(self.right_eye_cam_id)
        gaze_angle = (angle_left + angle_right) / 2

        # Bonus for keeping ball in FOV
        in_fov = (angle_left < self.fov_rad) and (angle_right < self.fov_rad)
        gaze_reward = -gaze_angle + (0.5 if in_fov else 0.0)

        # Reach component — same as original reach.py
        fingers_pos = self.data.body('right_fingers').xpos
        target_pos = self.data.body('target').xpos
        dist_hand_ball = np.linalg.norm(fingers_pos - target_pos)

        contact = self.is_success(achieved_goal, desired_goal)
        reach_reward = -dist_hand_ball + 100 * contact

        reward = (self.gaze_weight * gaze_reward +
                  self.reach_weight * reach_reward)
        return reward

    def is_success(self, achieved_goal, desired_goal):
        target_pos = self.data.body('target').xpos
        return np.linalg.norm(target_pos - self.target_init_pos) > 0.01

    def is_failure(self, achieved_goal, desired_goal):
        return False

    def is_truncated(self):
        return False

    def sample_goal(self):
        return np.zeros((0,))

    def get_achieved_goal(self):
        return np.zeros((0,))

    def reset_model(self):
        self.set_state(self.init_qpos, self.init_qvel)

        # Small random arm movements (same as reach.py)
        for _ in range(10):
            action = self.action_space.sample()
            self._set_action(action)
            self._single_mujoco_step()

        # Randomize ball position
        target_qpos_adr = mimo_utils.get_joint_qpos_addr(
            self.model, self.model.joint("target_joint").id)
        self.data.qpos[target_qpos_adr[0]] = (
            self.init_qpos[target_qpos_adr[0]] + self.np_random.uniform(-0.1, 0.0))
        self.data.qpos[target_qpos_adr[1]] = (
            self.init_qpos[target_qpos_adr[1]] + self.np_random.uniform(-0.2, 0.1))
        self.data.qpos[target_qpos_adr[2]] = (
            self.init_qpos[target_qpos_adr[2]] + self.np_random.uniform(-0.1, 0.0))

        qvel = np.zeros(self.data.qvel.shape)
        self.set_state(self.data.qpos.copy(), qvel)
        self.target_init_pos = copy.deepcopy(self.data.body('target').xpos)
        return self._get_obs()

    def _step_callback(self):
        """No cheating — head and eyes are controlled by the policy."""
        pass
