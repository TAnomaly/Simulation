#!/usr/bin/env python3
"""
Multi-Agent PyBullet Environment
Multiple humanoids training in parallel!
"""

import numpy as np
import pybullet as p
import pybullet_data
from typing import List, Tuple, Optional
import gymnasium as gym
from gymnasium import spaces


class MultiAgentHumanoidEnv:
    """Multiple humanoids training together"""

    def __init__(self, num_agents: int = 3, render_mode: Optional[str] = 'human'):
        self.render_mode = render_mode
        self.timestep = 1.0 / 240.0
        self.num_agents = num_agents

        # Connect to PyBullet
        if render_mode == 'human':
            self.client = p.connect(p.GUI)
            p.resetDebugVisualizerCamera(
                cameraDistance=8.0,
                cameraYaw=50,
                cameraPitch=-30,
                cameraTargetPosition=[num_agents * 1.5, 0, 1.0]
            )
            p.configureDebugVisualizer(p.COV_ENABLE_GUI, 0)
            p.configureDebugVisualizer(p.COV_ENABLE_SHADOWS, 1)
        else:
            self.client = p.connect(p.DIRECT)

        p.setAdditionalSearchPath(pybullet_data.getDataPath())
        p.setGravity(0, 0, -9.81)
        p.setTimeStep(self.timestep)

        # Load plane
        self.plane_id = p.loadURDF("plane.urdf")

        # Agent management
        self.agents = []
        self.agent_colors = [
            [0.3, 0.6, 0.9, 1.0],   # Blue
            [0.9, 0.3, 0.3, 1.0],   # Red
            [0.3, 0.9, 0.3, 1.0],   # Green
            [0.9, 0.9, 0.3, 1.0],   # Yellow
            [0.9, 0.3, 0.9, 1.0],   # Magenta
            [0.3, 0.9, 0.9, 1.0],   # Cyan
        ]

        # Discrete actions (8 walking patterns)
        self.discrete_actions = [
            [0.5, 0.8, -0.5, 0.2, -0.3, 0.3],   # Left step
            [-0.5, 0.2, 0.5, 0.8, 0.3, -0.3],   # Right step
            [0.0, 0.0, 0.0, 0.0, 0.0, 0.0],     # Stand
            [0.3, 0.5, -0.3, 0.5, 0.0, 0.0],    # Small forward
            [-0.3, 0.5, 0.3, 0.5, 0.0, 0.0],    # Balance
            [0.2, 0.3, -0.2, 0.3, -0.2, 0.2],   # Micro step
            [0.6, 1.0, -0.6, 0.4, -0.4, 0.4],   # Big left
            [-0.6, 0.4, 0.6, 1.0, 0.4, -0.4],   # Big right
        ]

        self.n_actions = len(self.discrete_actions)

        # Spawn initial agents
        for i in range(num_agents):
            self.spawn_agent(i)

        # Observation space (per agent)
        self.observation_space = spaces.Box(
            low=-np.inf, high=np.inf, shape=(50,), dtype=np.float32
        )

    def spawn_agent(self, agent_id: int):
        """Spawn a new agent"""
        # Position agents in a line with spacing
        spacing = 3.0
        start_pos = [agent_id * spacing, 0, 1.0]
        start_orientation = p.getQuaternionFromEuler([0, 0, 0])

        humanoid_id = p.loadURDF(
            "humanoid.urdf",
            start_pos,
            start_orientation,
            useFixedBase=False
        )

        # Set color
        color = self.agent_colors[agent_id % len(self.agent_colors)]
        for link_idx in range(-1, p.getNumJoints(humanoid_id)):
            p.changeVisualShape(humanoid_id, link_idx, rgbaColor=color)

        # Get controllable joints
        joint_indices = []
        for i in range(p.getNumJoints(humanoid_id)):
            joint_info = p.getJointInfo(humanoid_id, i)
            if joint_info[2] == p.JOINT_REVOLUTE:
                joint_indices.append(i)
                p.setJointMotorControl2(
                    humanoid_id, i, p.VELOCITY_CONTROL, force=0
                )

        # Initialize joints
        initial_angles = {
            'left_hip': 0.0, 'left_knee': 0.0,
            'right_hip': 0.0, 'right_knee': 0.0,
            'left_shoulder': -0.2, 'right_shoulder': -0.2,
        }

        for joint_idx in joint_indices:
            joint_name = p.getJointInfo(humanoid_id, joint_idx)[1].decode('utf-8')
            if joint_name in initial_angles:
                p.resetJointState(humanoid_id, joint_idx, initial_angles[joint_name])

        self.agents.append({
            'id': humanoid_id,
            'agent_id': agent_id,
            'joint_indices': joint_indices,
            'initial_pos': start_pos,
            'episode_steps': 0,
            'total_reward': 0.0,
            'active': True,
        })

    def remove_agent(self, agent_id: int):
        """Remove an agent"""
        for i, agent in enumerate(self.agents):
            if agent['agent_id'] == agent_id:
                p.removeBody(agent['id'])
                self.agents.pop(i)
                break

    def reset_all(self):
        """Reset all agents"""
        observations = []
        for agent in self.agents:
            if agent['active']:
                # Reset to initial position
                p.resetBasePositionAndOrientation(
                    agent['id'],
                    agent['initial_pos'],
                    p.getQuaternionFromEuler([0, 0, 0])
                )

                # Reset joints
                for joint_idx in agent['joint_indices']:
                    p.resetJointState(agent['id'], joint_idx, 0.0)

                agent['episode_steps'] = 0
                agent['total_reward'] = 0.0
                agent['active'] = True

        # Let physics settle
        for _ in range(50):
            p.stepSimulation()

        # Get observations
        for agent in self.agents:
            obs = self._get_observation(agent)
            observations.append(obs)

        return observations

    def step_all(self, actions: List[int]) -> List[Tuple]:
        """Step all agents with their respective actions"""
        results = []

        for i, agent in enumerate(self.agents):
            if not agent['active']:
                continue

            action = actions[i]
            continuous_action = np.array(self.discrete_actions[action], dtype=np.float32)

            # Apply action
            joint_targets = {
                'left_hip': continuous_action[0] * 1.2,
                'left_knee': continuous_action[1] * 1.5,
                'right_hip': continuous_action[2] * 1.2,
                'right_knee': continuous_action[3] * 1.5,
                'left_shoulder': continuous_action[4] * 0.8,
                'right_shoulder': continuous_action[5] * 0.8,
            }

            for joint_idx in agent['joint_indices']:
                joint_name = p.getJointInfo(agent['id'], joint_idx)[1].decode('utf-8')
                if joint_name in joint_targets:
                    p.setJointMotorControl2(
                        agent['id'], joint_idx, p.POSITION_CONTROL,
                        targetPosition=joint_targets[joint_name],
                        force=100, maxVelocity=10
                    )

        # Single physics step (all agents move together)
        p.stepSimulation()

        # Get results for each agent
        for agent in self.agents:
            if not agent['active']:
                continue

            obs = self._get_observation(agent)
            reward = self._compute_reward(agent)
            terminated = self._is_fallen(agent)

            agent['episode_steps'] += 1
            agent['total_reward'] += reward

            info = {
                'distance': self._get_distance(agent),
                'height': obs[2],
                'fallen': terminated,
                'agent_id': agent['agent_id']
            }

            results.append((obs, reward, terminated, False, info))

        return results

    def _get_observation(self, agent) -> np.ndarray:
        """Get observation for one agent"""
        pos, orn = p.getBasePositionAndOrientation(agent['id'])
        vel, ang_vel = p.getBaseVelocity(agent['id'])

        joint_positions = []
        joint_velocities = []

        for joint_idx in agent['joint_indices']:
            joint_state = p.getJointState(agent['id'], joint_idx)
            joint_positions.append(joint_state[0])
            joint_velocities.append(joint_state[1])

        obs = np.concatenate([
            pos, orn, vel, ang_vel, joint_positions, joint_velocities
        ])

        return obs.astype(np.float32)

    def _compute_reward(self, agent) -> float:
        """Compute reward for one agent"""
        pos, orn = p.getBasePositionAndOrientation(agent['id'])
        vel, ang_vel = p.getBaseVelocity(agent['id'])

        # Forward velocity (primary goal)
        forward_vel = vel[0]
        reward = forward_vel * 10.0

        # Height reward (stay upright)
        height = pos[2]
        target_height = 1.0
        height_reward = 1.0 - abs(height - target_height)
        reward += height_reward * 3.0

        # Orientation reward
        euler = p.getEulerFromQuaternion(orn)
        tilt = abs(euler[0]) + abs(euler[1])
        reward -= tilt * 8.0

        # Energy penalty
        energy = sum(v**2 for v in ang_vel)
        reward -= energy * 0.02

        # Alive bonus
        reward += 0.2

        return reward

    def _is_fallen(self, agent) -> bool:
        """Check if agent has fallen"""
        pos, orn = p.getBasePositionAndOrientation(agent['id'])

        if pos[2] < 0.4:
            return True

        euler = p.getEulerFromQuaternion(orn)
        if abs(euler[0]) > 0.8 or abs(euler[1]) > 0.8:
            return True

        return False

    def _get_distance(self, agent) -> float:
        """Get forward distance traveled"""
        pos, _ = p.getBasePositionAndOrientation(agent['id'])
        return pos[0] - agent['initial_pos'][0]

    def render(self):
        """Update camera to follow agents"""
        if self.render_mode == 'human' and len(self.agents) > 0:
            # Follow center of all agents
            avg_x = np.mean([
                p.getBasePositionAndOrientation(a['id'])[0][0]
                for a in self.agents if a['active']
            ])

            p.resetDebugVisualizerCamera(
                cameraDistance=8.0,
                cameraYaw=50,
                cameraPitch=-30,
                cameraTargetPosition=[avg_x, 0, 1.0]
            )

    def close(self):
        p.disconnect()

    def get_num_agents(self) -> int:
        return len([a for a in self.agents if a['active']])
