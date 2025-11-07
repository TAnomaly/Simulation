#!/usr/bin/env python3
"""
PyBullet Humanoid Walking Environment
Beautiful 3D rendering with real physics!
"""

import numpy as np
import pybullet as p
import pybullet_data
import time
from typing import Tuple, Optional
import gymnasium as gym
from gymnasium import spaces


class HumanoidEnv(gym.Env):
    """Humanoid walking environment with PyBullet physics"""

    metadata = {'render_modes': ['human', 'rgb_array'], 'render_fps': 60}

    def __init__(self, render_mode: Optional[str] = 'human'):
        super().__init__()

        self.render_mode = render_mode
        self.timestep = 1.0 / 240.0  # 240 Hz physics

        # Connect to PyBullet
        if render_mode == 'human':
            self.client = p.connect(p.GUI)
            # Better camera angle
            p.resetDebugVisualizerCamera(
                cameraDistance=3.0,
                cameraYaw=50,
                cameraPitch=-20,
                cameraTargetPosition=[0, 0, 1.0]
            )
            # Hide debug panels
            p.configureDebugVisualizer(p.COV_ENABLE_GUI, 0)
            p.configureDebugVisualizer(p.COV_ENABLE_SHADOWS, 1)
        else:
            self.client = p.connect(p.DIRECT)

        p.setAdditionalSearchPath(pybullet_data.getDataPath())
        p.setGravity(0, 0, -9.81)
        p.setTimeStep(self.timestep)

        # Load plane
        self.plane_id = p.loadURDF("plane.urdf")

        # Load humanoid
        self.humanoid_id = None

        # Joint control
        self.joint_indices = []
        self.num_joints = 0

        # Action space: [left_hip, left_knee, right_hip, right_knee, left_shoulder, right_shoulder]
        self.action_space = spaces.Box(low=-1.0, high=1.0, shape=(6,), dtype=np.float32)

        # Observation space
        obs_dim = 50  # Will adjust based on actual state
        self.observation_space = spaces.Box(low=-np.inf, high=np.inf, shape=(obs_dim,), dtype=np.float32)

        self.episode_steps = 0
        self.max_episode_steps = 1000

        # For tracking
        self.initial_pos = None

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)

        # Remove old humanoid
        if self.humanoid_id is not None:
            p.removeBody(self.humanoid_id)

        # Load humanoid at standing position
        start_pos = [0, 0, 1.0]
        start_orientation = p.getQuaternionFromEuler([0, 0, 0])
        self.humanoid_id = p.loadURDF(
            "humanoid.urdf",
            start_pos,
            start_orientation,
            useFixedBase=False
        )

        # Get controllable joints
        self.joint_indices = []
        self.num_joints = p.getNumJoints(self.humanoid_id)

        for i in range(self.num_joints):
            joint_info = p.getJointInfo(self.humanoid_id, i)
            joint_type = joint_info[2]
            if joint_type == p.JOINT_REVOLUTE:
                self.joint_indices.append(i)

        # Enable joint motors with low friction
        for joint_idx in self.joint_indices:
            p.setJointMotorControl2(
                self.humanoid_id,
                joint_idx,
                p.VELOCITY_CONTROL,
                force=0
            )

        # Set initial joint positions (standing pose)
        initial_angles = {
            'left_hip': 0.0,
            'left_knee': 0.0,
            'right_hip': 0.0,
            'right_knee': 0.0,
            'left_shoulder': -0.2,
            'right_shoulder': -0.2,
        }

        for joint_idx in self.joint_indices:
            joint_name = p.getJointInfo(self.humanoid_id, joint_idx)[1].decode('utf-8')
            if joint_name in initial_angles:
                p.resetJointState(self.humanoid_id, joint_idx, initial_angles[joint_name])

        self.initial_pos = start_pos
        self.episode_steps = 0

        # Let physics settle
        for _ in range(50):
            p.stepSimulation()

        obs = self._get_observation()
        info = {}

        return obs, info

    def step(self, action: np.ndarray) -> Tuple[np.ndarray, float, bool, bool, dict]:
        # Scale actions to joint limits
        action = np.clip(action, -1.0, 1.0)

        # Map actions to joints
        joint_targets = {
            'left_hip': action[0] * 1.2,      # -1.2 to +1.2 rad
            'left_knee': action[1] * 1.5,     # -1.5 to +1.5 rad (allow negative for swing)
            'right_hip': action[2] * 1.2,
            'right_knee': action[3] * 1.5,
            'left_shoulder': action[4] * 0.8,
            'right_shoulder': action[5] * 0.8,
        }

        # Apply torques
        for joint_idx in self.joint_indices:
            joint_name = p.getJointInfo(self.humanoid_id, joint_idx)[1].decode('utf-8')
            if joint_name in joint_targets:
                p.setJointMotorControl2(
                    self.humanoid_id,
                    joint_idx,
                    p.POSITION_CONTROL,
                    targetPosition=joint_targets[joint_name],
                    force=100,  # Max torque
                    maxVelocity=10
                )

        # Step physics
        p.stepSimulation()

        # Get observation and reward
        obs = self._get_observation()
        reward = self._compute_reward()

        # Check termination
        terminated = self._is_fallen()
        truncated = self.episode_steps >= self.max_episode_steps

        self.episode_steps += 1

        info = {
            'distance': self._get_distance_traveled(),
            'height': obs[2],  # pelvis height
            'fallen': terminated
        }

        if self.render_mode == 'human':
            time.sleep(self.timestep)

        return obs, reward, terminated, truncated, info

    def _get_observation(self) -> np.ndarray:
        """Get robot state"""
        # Base position and orientation
        pos, orn = p.getBasePositionAndOrientation(self.humanoid_id)
        vel, ang_vel = p.getBaseVelocity(self.humanoid_id)

        # Joint states
        joint_positions = []
        joint_velocities = []

        for joint_idx in self.joint_indices:
            joint_state = p.getJointState(self.humanoid_id, joint_idx)
            joint_positions.append(joint_state[0])
            joint_velocities.append(joint_state[1])

        # Combine into observation
        obs = np.concatenate([
            pos,                    # 3: x, y, z
            orn,                    # 4: quaternion
            vel,                    # 3: linear velocity
            ang_vel,                # 3: angular velocity
            joint_positions,        # N: joint angles
            joint_velocities,       # N: joint velocities
        ])

        return obs.astype(np.float32)

    def _compute_reward(self) -> float:
        """Reward function for walking"""
        pos, orn = p.getBasePositionAndOrientation(self.humanoid_id)
        vel, ang_vel = p.getBaseVelocity(self.humanoid_id)

        # Forward velocity reward
        forward_vel = vel[0]
        reward = forward_vel * 5.0

        # Height reward (stay upright)
        height = pos[2]
        target_height = 1.0
        height_reward = 1.0 - abs(height - target_height)
        reward += height_reward * 2.0

        # Orientation reward (stay upright)
        euler = p.getEulerFromQuaternion(orn)
        tilt = abs(euler[0]) + abs(euler[1])  # Roll and pitch
        reward -= tilt * 5.0

        # Energy penalty (smooth movements)
        energy = sum(v**2 for v in ang_vel)
        reward -= energy * 0.01

        # Alive bonus
        reward += 0.1

        return reward

    def _is_fallen(self) -> bool:
        """Check if humanoid has fallen"""
        pos, orn = p.getBasePositionAndOrientation(self.humanoid_id)

        # Check height
        if pos[2] < 0.4:
            return True

        # Check orientation
        euler = p.getEulerFromQuaternion(orn)
        if abs(euler[0]) > 0.8 or abs(euler[1]) > 0.8:  # Too much tilt
            return True

        return False

    def _get_distance_traveled(self) -> float:
        """Get forward distance traveled"""
        if self.initial_pos is None:
            return 0.0
        pos, _ = p.getBasePositionAndOrientation(self.humanoid_id)
        return pos[0] - self.initial_pos[0]

    def render(self):
        """Rendering is handled by PyBullet GUI"""
        if self.render_mode == 'human':
            # Update camera to follow humanoid
            pos, _ = p.getBasePositionAndOrientation(self.humanoid_id)
            p.resetDebugVisualizerCamera(
                cameraDistance=3.0,
                cameraYaw=50,
                cameraPitch=-20,
                cameraTargetPosition=[pos[0], pos[1], 1.0]
            )
        return None

    def close(self):
        p.disconnect()


def test_environment():
    """Test the environment with random actions"""
    print("🤖 Testing PyBullet Humanoid Environment")
    print("=" * 50)

    env = HumanoidEnv(render_mode='human')

    for episode in range(5):
        obs, info = env.reset()
        episode_reward = 0

        print(f"\n📊 Episode {episode + 1}")

        for step in range(1000):
            # Random actions
            action = np.random.uniform(-1, 1, size=6)

            obs, reward, terminated, truncated, info = env.step(action)
            episode_reward += reward

            if terminated or truncated:
                print(f"  ✅ Steps: {step+1}")
                print(f"  📏 Distance: {info['distance']:.2f}m")
                print(f"  🏆 Reward: {episode_reward:.2f}")
                print(f"  {'❌ Fallen!' if info['fallen'] else '✅ Completed!'}")
                break

    env.close()
    print("\n✅ Test completed!")


if __name__ == '__main__':
    test_environment()
