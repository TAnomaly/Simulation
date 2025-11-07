#!/usr/bin/env python3
"""
Enhanced Multi-Agent PyBullet Environment
Features:
- Real-time stats overlay
- Grid system with checkpoints
- Agent trail visualization
- Interactive agent spawn/remove
- Competitive/cooperative modes
- 3D environment objects
"""

import numpy as np
import pybullet as p
import pybullet_data
from typing import List, Tuple, Optional, Dict
import gymnasium as gym
from gymnasium import spaces
from collections import deque
import os


class EnhancedMultiAgentEnv:
    """Enhanced multi-agent humanoid environment with advanced visualization"""

    def __init__(self, num_agents: int = 3, render_mode: Optional[str] = 'human',
                 mode: str = 'cooperative'):
        """
        Args:
            num_agents: Initial number of agents
            render_mode: 'human' for GUI, None for headless
            mode: 'cooperative', 'competitive', or 'individual'
        """
        self.render_mode = render_mode
        self.timestep = 1.0 / 480.0  # 2x FASTER physics!
        self.num_agents = num_agents
        self.mode = mode

        # Camera state for arrow key controls
        self.camera_distance = 10.0
        self.camera_yaw = 45.0
        self.camera_pitch = -30.0
        self.camera_target = [num_agents * 1.5, 0, 1.0]
        self.camera_speed = 3.0  # Degrees per key press
        self.zoom_speed = 0.5

        # Connect to PyBullet with proper GUI
        if render_mode == 'human':
            self.client = p.connect(p.GUI)

            # Setup camera - dynamic view
            p.resetDebugVisualizerCamera(
                cameraDistance=self.camera_distance,
                cameraYaw=self.camera_yaw,
                cameraPitch=self.camera_pitch,
                cameraTargetPosition=self.camera_target
            )

            # Enable ALL visual features!
            p.configureDebugVisualizer(p.COV_ENABLE_GUI, 1)
            p.configureDebugVisualizer(p.COV_ENABLE_SHADOWS, 1)  # Shadows ON!
            p.configureDebugVisualizer(p.COV_ENABLE_KEYBOARD_SHORTCUTS, 1)
            p.configureDebugVisualizer(p.COV_ENABLE_MOUSE_PICKING, 1)
            p.configureDebugVisualizer(p.COV_ENABLE_RENDERING, 1)
            p.configureDebugVisualizer(p.COV_ENABLE_TINY_RENDERER, 0)  # Better rendering
            p.configureDebugVisualizer(p.COV_ENABLE_RGB_BUFFER_PREVIEW, 0)
            p.configureDebugVisualizer(p.COV_ENABLE_DEPTH_BUFFER_PREVIEW, 0)
            p.configureDebugVisualizer(p.COV_ENABLE_SEGMENTATION_MARK_PREVIEW, 0)
        else:
            self.client = p.connect(p.DIRECT)

        p.setAdditionalSearchPath(pybullet_data.getDataPath())
        p.setGravity(0, 0, -9.81)
        p.setTimeStep(self.timestep)

        # Load plane
        self.plane_id = p.loadURDF("plane.urdf")

        # Visual enhancements
        self._setup_environment()

        # Agent management
        self.agents = []
        self.next_agent_id = 0
        # 🎨 SUPER VIBRANT NEON COLORS!
        self.agent_colors = [
            [0.0, 0.5, 1.0, 1.0],   # Electric Blue
            [1.0, 0.0, 0.2, 1.0],   # Hot Red
            [0.0, 1.0, 0.3, 1.0],   # Neon Green
            [1.0, 1.0, 0.0, 1.0],   # Bright Yellow
            [1.0, 0.0, 1.0, 1.0],   # Hot Magenta
            [0.0, 1.0, 1.0, 1.0],   # Cyan Glow
            [1.0, 0.5, 0.0, 1.0],   # Bright Orange
            [0.6, 0.0, 1.0, 1.0],   # Deep Purple
            [1.0, 0.8, 0.0, 1.0],   # Gold
            [0.0, 1.0, 0.5, 1.0],   # Mint
            [1.0, 0.2, 0.6, 1.0],   # Hot Pink
            [0.3, 0.0, 1.0, 1.0],   # Indigo
        ]

        # Trail visualization
        self.agent_trails = {}  # agent_id -> deque of positions
        self.trail_length = 50
        self.trail_lines = {}  # agent_id -> list of line IDs

        # Stats overlay
        self.stats_text_ids = {}
        self.episode_start_time = 0

        # Checkpoints
        self.checkpoints = []
        self.checkpoint_spacing = 5.0
        self._setup_checkpoints()

        # Enhanced walking patterns (more dynamic for actual walking)
        # Format: [left_hip, left_knee, right_hip, right_knee, left_shoulder, right_shoulder]
        self.discrete_actions = [
            # Basic walking cycle
            [0.6, 1.0, -0.3, 0.2, -0.5, 0.5],   # 0: Left leg forward
            [-0.3, 0.2, 0.6, 1.0, 0.5, -0.5],   # 1: Right leg forward
            [0.8, 1.3, -0.5, 0.3, -0.6, 0.6],   # 2: Big left step
            [-0.5, 0.3, 0.8, 1.3, 0.6, -0.6],   # 3: Big right step

            # Balance and stance
            [0.0, 0.4, 0.0, 0.4, 0.0, 0.0],     # 4: Neutral stance (slight knee bend)
            [0.2, 0.6, -0.2, 0.6, 0.0, 0.0],    # 5: Forward lean
            [-0.2, 0.6, 0.2, 0.6, 0.0, 0.0],    # 6: Backward lean

            # Advanced movements
            [1.0, 1.5, -0.8, 0.4, -0.8, 0.8],   # 7: Power stride left
            [-0.8, 0.4, 1.0, 1.5, 0.8, -0.8],   # 8: Power stride right
            [0.4, 0.8, -0.4, 0.8, -0.3, 0.3],   # 9: Controlled step
            [-0.4, 0.8, 0.4, 0.8, 0.3, -0.3],   # 10: Controlled step reversed
        ]
        self.n_actions = len(self.discrete_actions)

        # Spawn initial agents
        for i in range(num_agents):
            self.spawn_agent()

        # Observation space (per agent)
        self.observation_space = spaces.Box(
            low=-np.inf, high=np.inf, shape=(60,), dtype=np.float32
        )

        # Global stats
        self.global_step = 0

    def _setup_environment(self):
        """Setup visual grid and environment objects with ENHANCED graphics"""
        # Skip debug visualization if not rendering
        if self.render_mode != 'human':
            return

        try:
            # 🌟 COLORFUL VIBRANT GRID with better contrast
            grid_size = 15  # Bigger grid!
            grid_spacing = 2.0

            # Main grid - cyan/blue tint
            main_grid_color = [0.2, 0.6, 0.8]  # Cyan
            # Accent lines every 5th - bright
            accent_color = [0.0, 1.0, 1.0]  # Bright cyan

            for i in range(-grid_size, grid_size + 1):
                # Use bright accent every 5th line
                if i % 5 == 0:
                    color = accent_color
                    width = 2.0
                else:
                    color = main_grid_color
                    width = 1.0

                # X-axis lines
                p.addUserDebugLine(
                    [i * grid_spacing, -grid_size * grid_spacing, 0.01],
                    [i * grid_spacing, grid_size * grid_spacing, 0.01],
                    lineColorRGB=color,
                    lineWidth=width
                )
                # Y-axis lines
                p.addUserDebugLine(
                    [-grid_size * grid_spacing, i * grid_spacing, 0.01],
                    [grid_size * grid_spacing, i * grid_spacing, 0.01],
                    lineColorRGB=color,
                    lineWidth=width
                )

            # 🎯 STARTING LINE - bright green
            p.addUserDebugLine(
                [0, -10, 0],
                [0, 10, 3],
                lineColorRGB=[0.0, 1.0, 0.0],
                lineWidth=5
            )

            # 🏁 FINISH LINE - bright red (far away)
            p.addUserDebugLine(
                [100, -10, 0],
                [100, 10, 3],
                lineColorRGB=[1.0, 0.0, 0.0],
                lineWidth=5
            )

            # ✨ FANCY: Add directional arrows on ground
            for x in range(10, 100, 10):
                # Arrow body
                p.addUserDebugLine(
                    [x, 0, 0.05],
                    [x + 3, 0, 0.05],
                    lineColorRGB=[1.0, 0.8, 0.0],  # Gold
                    lineWidth=3
                )
                # Arrow head
                p.addUserDebugLine(
                    [x + 3, 0, 0.05],
                    [x + 2.5, 0.5, 0.05],
                    lineColorRGB=[1.0, 0.8, 0.0],
                    lineWidth=3
                )
                p.addUserDebugLine(
                    [x + 3, 0, 0.05],
                    [x + 2.5, -0.5, 0.05],
                    lineColorRGB=[1.0, 0.8, 0.0],
                    lineWidth=3
                )

        except Exception as e:
            print(f"⚠️  Debug visualization failed: {e}")

        # Change plane color to darker for better contrast
        try:
            p.changeVisualShape(self.plane_id, -1, rgbaColor=[0.15, 0.15, 0.2, 1.0])
        except:
            pass

    def _setup_checkpoints(self):
        """Create visual checkpoints along the path"""
        if self.render_mode != 'human':
            # Create checkpoints without visualization
            num_checkpoints = 20
            for i in range(num_checkpoints):
                x = i * self.checkpoint_spacing
                self.checkpoints.append({
                    'x': x,
                    'line_id': None,
                    'passed_by': set()
                })
            return

        try:
            num_checkpoints = 20
            for i in range(num_checkpoints):
                x = i * self.checkpoint_spacing
                # Create checkpoint markers
                checkpoint_id = p.addUserDebugLine(
                    [x, -2, 0],
                    [x, 2, 2],
                    lineColorRGB=[0.0, 1.0, 0.0],
                    lineWidth=3
                )
                self.checkpoints.append({
                    'x': x,
                    'line_id': checkpoint_id,
                    'passed_by': set()
                })
        except Exception as e:
            print(f"⚠️  Checkpoint visualization failed: {e}")

    def spawn_agent(self, position: Optional[List[float]] = None) -> int:
        """Spawn a new agent"""
        agent_id = self.next_agent_id
        self.next_agent_id += 1

        # Position agents in a line with spacing
        if position is None:
            spacing = 3.0
            start_pos = [len(self.agents) * spacing, 0, 1.0]
        else:
            start_pos = position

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

        agent_data = {
            'id': humanoid_id,
            'agent_id': agent_id,
            'joint_indices': joint_indices,
            'initial_pos': start_pos.copy(),
            'episode_steps': 0,
            'total_reward': 0.0,
            'active': True,
            'color': color,
            'max_distance': 0.0,
            'checkpoints_passed': 0,
            'avg_speed': 0.0,
            'fall_count': 0,
        }

        self.agents.append(agent_data)

        # Initialize trail
        self.agent_trails[agent_id] = deque(maxlen=self.trail_length)
        self.trail_lines[agent_id] = []

        print(f"✅ Agent {agent_id} spawned at {start_pos} (color: {color[:3]})")
        return agent_id

    def remove_agent(self, agent_id: int):
        """Remove an agent"""
        for i, agent in enumerate(self.agents):
            if agent['agent_id'] == agent_id:
                p.removeBody(agent['id'])

                # Clean up trails
                if agent_id in self.trail_lines:
                    for line_id in self.trail_lines[agent_id]:
                        try:
                            p.removeUserDebugItem(line_id)
                        except:
                            pass
                    del self.trail_lines[agent_id]
                    del self.agent_trails[agent_id]

                # Clean up stats text
                if agent_id in self.stats_text_ids:
                    try:
                        p.removeUserDebugItem(self.stats_text_ids[agent_id])
                    except:
                        pass
                    del self.stats_text_ids[agent_id]

                self.agents.pop(i)
                print(f"❌ Agent {agent_id} removed")
                break

    def reset_all(self):
        """Reset all agents"""
        observations = []
        self.global_step = 0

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
                agent['max_distance'] = 0.0
                agent['checkpoints_passed'] = 0
                agent['fall_count'] = 0

                # Clear trail
                agent_id = agent['agent_id']
                if agent_id in self.agent_trails:
                    self.agent_trails[agent_id].clear()

        # Reset checkpoints
        for checkpoint in self.checkpoints:
            checkpoint['passed_by'].clear()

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

        # Apply actions
        for i, agent in enumerate(self.agents):
            if not agent['active']:
                continue

            action = actions[i]
            continuous_action = np.array(self.discrete_actions[action], dtype=np.float32)

            # Apply action with stronger motors for actual movement
            joint_targets = {
                'left_hip': continuous_action[0] * 1.5,      # Increased range
                'left_knee': continuous_action[1] * 2.0,     # More knee flexion
                'right_hip': continuous_action[2] * 1.5,
                'right_knee': continuous_action[3] * 2.0,
                'left_shoulder': continuous_action[4] * 1.0,
                'right_shoulder': continuous_action[5] * 1.0,
            }

            for joint_idx in agent['joint_indices']:
                joint_name = p.getJointInfo(agent['id'], joint_idx)[1].decode('utf-8')
                if joint_name in joint_targets:
                    p.setJointMotorControl2(
                        agent['id'], joint_idx, p.POSITION_CONTROL,
                        targetPosition=joint_targets[joint_name],
                        force=300,        # 3x stronger motors!
                        maxVelocity=15    # Faster movement
                    )

        # Single physics step
        p.stepSimulation()
        self.global_step += 1

        # Update trails and get results
        for agent in self.agents:
            if not agent['active']:
                continue

            # Update trail
            pos, _ = p.getBasePositionAndOrientation(agent['id'])
            agent_id = agent['agent_id']
            self.agent_trails[agent_id].append(pos)

            # Get observation and reward
            obs = self._get_observation(agent)
            reward = self._compute_reward(agent)
            terminated = self._is_fallen(agent)

            if terminated:
                agent['fall_count'] += 1

            agent['episode_steps'] += 1
            agent['total_reward'] += reward

            # Update distance
            distance = self._get_distance(agent)
            agent['max_distance'] = max(agent['max_distance'], distance)

            # Check checkpoints
            self._check_checkpoints(agent)

            info = {
                'distance': distance,
                'height': obs[2],
                'fallen': terminated,
                'agent_id': agent['agent_id'],
                'checkpoints': agent['checkpoints_passed'],
                'total_reward': agent['total_reward'],
            }

            results.append((obs, reward, terminated, False, info))

        return results

    def _get_observation(self, agent) -> np.ndarray:
        """Get observation for one agent (enhanced)"""
        pos, orn = p.getBasePositionAndOrientation(agent['id'])
        vel, ang_vel = p.getBaseVelocity(agent['id'])

        joint_positions = []
        joint_velocities = []

        for joint_idx in agent['joint_indices']:
            joint_state = p.getJointState(agent['id'], joint_idx)
            joint_positions.append(joint_state[0])
            joint_velocities.append(joint_state[1])

        # Add nearest checkpoint info
        nearest_checkpoint_dist = self._get_nearest_checkpoint_dist(agent)

        # Add other agents' relative positions (for multi-agent awareness)
        relative_positions = []
        for other_agent in self.agents:
            if other_agent['agent_id'] != agent['agent_id'] and other_agent['active']:
                other_pos, _ = p.getBasePositionAndOrientation(other_agent['id'])
                rel_x = other_pos[0] - pos[0]
                rel_y = other_pos[1] - pos[1]
                relative_positions.extend([rel_x, rel_y])

        # Pad to fixed size (max 2 other agents)
        while len(relative_positions) < 4:
            relative_positions.extend([0.0, 0.0])
        relative_positions = relative_positions[:4]

        obs = np.concatenate([
            pos,                    # 3
            orn,                    # 4
            vel,                    # 3
            ang_vel,                # 3
            joint_positions,        # ~14
            joint_velocities,       # ~14
            [nearest_checkpoint_dist],  # 1
            relative_positions,     # 4
        ])

        # Pad to 60 if needed
        if len(obs) < 60:
            obs = np.pad(obs, (0, 60 - len(obs)), 'constant')

        return obs[:60].astype(np.float32)

    def _compute_reward(self, agent) -> float:
        """Compute reward (mode-dependent)"""
        pos, orn = p.getBasePositionAndOrientation(agent['id'])
        vel, ang_vel = p.getBaseVelocity(agent['id'])

        # MAIN GOAL: Forward movement (heavily reward forward velocity)
        forward_vel = vel[0]
        reward = forward_vel * 20.0  # 2x stronger reward for moving forward!

        # Distance bonus (reward cumulative progress)
        distance = pos[0] - agent['initial_pos'][0]
        reward += distance * 0.5  # Bonus for being far from start

        # Height reward (stay upright)
        height = pos[2]
        target_height = 1.0
        height_reward = 1.0 - abs(height - target_height)
        reward += height_reward * 5.0  # Increased from 3.0

        # Orientation reward (stay balanced)
        euler = p.getEulerFromQuaternion(orn)
        tilt = abs(euler[0]) + abs(euler[1])
        reward -= tilt * 5.0  # Reduced penalty (was 8.0)

        # Energy penalty (smooth movements)
        energy = sum(v**2 for v in ang_vel)
        reward -= energy * 0.01  # Reduced penalty

        # Alive bonus (encourage survival)
        reward += 0.5  # Increased from 0.2

        # Mode-specific rewards
        if self.mode == 'competitive':
            # Bonus for being ahead of others
            my_x = pos[0]
            ahead_count = sum(1 for a in self.agents
                            if a['active'] and a['agent_id'] != agent['agent_id']
                            and p.getBasePositionAndOrientation(a['id'])[0][0] < my_x)
            reward += ahead_count * 0.5

        elif self.mode == 'cooperative':
            # Bonus for staying together
            my_x = pos[0]
            avg_x = np.mean([p.getBasePositionAndOrientation(a['id'])[0][0]
                           for a in self.agents if a['active']])
            distance_from_group = abs(my_x - avg_x)
            reward -= distance_from_group * 0.1

        # Checkpoint bonus
        reward += agent['checkpoints_passed'] * 2.0

        return reward

    def _is_fallen(self, agent) -> bool:
        """Check if agent has fallen"""
        pos, orn = p.getBasePositionAndOrientation(agent['id'])

        # More lenient falling detection (let them learn!)
        if pos[2] < 0.2:  # Was 0.4, now much lower
            return True

        euler = p.getEulerFromQuaternion(orn)
        # Allow more tilt (1.2 rad = ~70 degrees)
        if abs(euler[0]) > 1.2 or abs(euler[1]) > 1.2:  # Was 0.8
            return True

        return False

    def _get_distance(self, agent) -> float:
        """Get forward distance traveled"""
        pos, _ = p.getBasePositionAndOrientation(agent['id'])
        return pos[0] - agent['initial_pos'][0]

    def _get_nearest_checkpoint_dist(self, agent) -> float:
        """Get distance to nearest unvisited checkpoint"""
        pos, _ = p.getBasePositionAndOrientation(agent['id'])
        agent_id = agent['agent_id']

        min_dist = 999.0
        for checkpoint in self.checkpoints:
            if agent_id not in checkpoint['passed_by']:
                dist = abs(pos[0] - checkpoint['x'])
                min_dist = min(min_dist, dist)

        return min_dist

    def _check_checkpoints(self, agent):
        """Check if agent passed any checkpoints"""
        pos, _ = p.getBasePositionAndOrientation(agent['id'])
        agent_id = agent['agent_id']

        for checkpoint in self.checkpoints:
            if agent_id not in checkpoint['passed_by']:
                if abs(pos[0] - checkpoint['x']) < 1.0:  # Within 1m
                    checkpoint['passed_by'].add(agent_id)
                    agent['checkpoints_passed'] += 1

    def render(self):
        """Update visualization"""
        if self.render_mode != 'human':
            return

        # Update camera to follow agents
        if len(self.agents) > 0:
            active_agents = [a for a in self.agents if a['active']]
            if active_agents:
                avg_x = np.mean([
                    p.getBasePositionAndOrientation(a['id'])[0][0]
                    for a in active_agents
                ])

                p.resetDebugVisualizerCamera(
                    cameraDistance=12.0,
                    cameraYaw=50,
                    cameraPitch=-35,
                    cameraTargetPosition=[avg_x, 0, 1.0]
                )

        # Update trails
        self._update_trails()

        # Update stats overlay
        self._update_stats_overlay()

    def _update_trails(self):
        """Update agent trail visualization"""
        for agent in self.agents:
            if not agent['active']:
                continue

            agent_id = agent['agent_id']
            trail = self.agent_trails[agent_id]

            # Remove old lines
            for line_id in self.trail_lines[agent_id]:
                try:
                    p.removeUserDebugItem(line_id)
                except:
                    pass
            self.trail_lines[agent_id].clear()

            # Draw new lines
            if len(trail) > 1:
                color = agent['color'][:3]
                for i in range(len(trail) - 1):
                    alpha = (i + 1) / len(trail)  # Fade effect
                    line_color = [c * alpha for c in color]
                    line_id = p.addUserDebugLine(
                        trail[i],
                        trail[i + 1],
                        lineColorRGB=line_color,
                        lineWidth=2,
                        lifeTime=0
                    )
                    self.trail_lines[agent_id].append(line_id)

    def _update_stats_overlay(self):
        """Update real-time stats display"""
        for agent in self.agents:
            if not agent['active']:
                continue

            agent_id = agent['agent_id']
            pos, _ = p.getBasePositionAndOrientation(agent['id'])

            # Build stats text
            distance = self._get_distance(agent)
            stats_text = (
                f"Agent {agent_id}\n"
                f"Dist: {distance:.1f}m\n"
                f"Reward: {agent['total_reward']:.1f}\n"
                f"Checkpoints: {agent['checkpoints_passed']}\n"
                f"Falls: {agent['fall_count']}"
            )

            # Position above agent
            text_pos = [pos[0], pos[1], pos[2] + 2.0]

            # Remove old text
            if agent_id in self.stats_text_ids:
                try:
                    p.removeUserDebugItem(self.stats_text_ids[agent_id])
                except:
                    pass

            # Add new text
            text_id = p.addUserDebugText(
                stats_text,
                text_pos,
                textColorRGB=agent['color'][:3],
                textSize=0.8,
                lifeTime=0
            )
            self.stats_text_ids[agent_id] = text_id

    def handle_keyboard_input(self):
        """Handle keyboard input for interactive control + ARROW KEY CAMERA!"""
        keys = p.getKeyboardEvents()

        # 🎥 ARROW KEY CAMERA CONTROLS
        camera_updated = False

        # LEFT ARROW - Rotate camera left (decrease yaw)
        if p.B3G_LEFT_ARROW in keys and keys[p.B3G_LEFT_ARROW] & p.KEY_IS_DOWN:
            self.camera_yaw -= self.camera_speed
            camera_updated = True

        # RIGHT ARROW - Rotate camera right (increase yaw)
        if p.B3G_RIGHT_ARROW in keys and keys[p.B3G_RIGHT_ARROW] & p.KEY_IS_DOWN:
            self.camera_yaw += self.camera_speed
            camera_updated = True

        # UP ARROW - Tilt camera up (increase pitch)
        if p.B3G_UP_ARROW in keys and keys[p.B3G_UP_ARROW] & p.KEY_IS_DOWN:
            self.camera_pitch = min(-5, self.camera_pitch + self.camera_speed)
            camera_updated = True

        # DOWN ARROW - Tilt camera down (decrease pitch)
        if p.B3G_DOWN_ARROW in keys and keys[p.B3G_DOWN_ARROW] & p.KEY_IS_DOWN:
            self.camera_pitch = max(-89, self.camera_pitch - self.camera_speed)
            camera_updated = True

        # PAGE UP / '+' - Zoom in
        if (ord('+') in keys and keys[ord('+')] & p.KEY_IS_DOWN) or \
           (ord('=') in keys and keys[ord('=')] & p.KEY_IS_DOWN):
            self.camera_distance = max(2.0, self.camera_distance - self.zoom_speed)
            camera_updated = True

        # PAGE DOWN / '-' - Zoom out
        if ord('-') in keys and keys[ord('-')] & p.KEY_IS_DOWN:
            self.camera_distance = min(50.0, self.camera_distance + self.zoom_speed)
            camera_updated = True

        # Update camera if changed
        if camera_updated and self.render_mode == 'human':
            p.resetDebugVisualizerCamera(
                cameraDistance=self.camera_distance,
                cameraYaw=self.camera_yaw,
                cameraPitch=self.camera_pitch,
                cameraTargetPosition=self.camera_target
            )

        # 'A' key - spawn new agent
        if ord('a') in keys and keys[ord('a')] & p.KEY_WAS_TRIGGERED:
            self.spawn_agent()

        # 'R' key - remove last agent
        if ord('r') in keys and keys[ord('r')] & p.KEY_WAS_TRIGGERED:
            if len(self.agents) > 0:
                self.remove_agent(self.agents[-1]['agent_id'])

        # 'M' key - cycle mode
        if ord('m') in keys and keys[ord('m')] & p.KEY_WAS_TRIGGERED:
            modes = ['individual', 'cooperative', 'competitive']
            current_idx = modes.index(self.mode)
            self.mode = modes[(current_idx + 1) % len(modes)]
            print(f"🎮 Mode changed to: {self.mode}")

        # 'F' key - Follow leader (auto camera tracking)
        if ord('f') in keys and keys[ord('f')] & p.KEY_WAS_TRIGGERED:
            if self.agents:
                # Find leading agent
                max_dist = -999
                leader = None
                for agent in self.agents:
                    if agent['active']:
                        dist = self._get_distance(agent)
                        if dist > max_dist:
                            max_dist = dist
                            leader = agent

                if leader:
                    pos, _ = p.getBasePositionAndOrientation(leader['id'])
                    self.camera_target = [pos[0], pos[1], 1.0]
                    p.resetDebugVisualizerCamera(
                        cameraDistance=self.camera_distance,
                        cameraYaw=self.camera_yaw,
                        cameraPitch=self.camera_pitch,
                        cameraTargetPosition=self.camera_target
                    )
                    print(f"📹 Following Agent {leader['agent_id']} at {pos[0]:.1f}m")

    def get_leaderboard(self) -> List[Dict]:
        """Get agent ranking (for competitive mode)"""
        leaderboard = []
        for agent in self.agents:
            if agent['active']:
                pos, _ = p.getBasePositionAndOrientation(agent['id'])
                leaderboard.append({
                    'agent_id': agent['agent_id'],
                    'distance': self._get_distance(agent),
                    'position': pos,
                    'reward': agent['total_reward'],
                    'checkpoints': agent['checkpoints_passed'],
                })

        # Sort by distance
        leaderboard.sort(key=lambda x: x['distance'], reverse=True)
        return leaderboard

    def close(self):
        p.disconnect()

    def get_num_agents(self) -> int:
        return len([a for a in self.agents if a['active']])


if __name__ == '__main__':
    print("🎮 Enhanced Multi-Agent Environment Demo")
    print("=" * 60)
    print("Controls:")
    print("  A - Spawn new agent")
    print("  R - Remove last agent")
    print("  M - Cycle mode (individual/cooperative/competitive)")
    print("=" * 60)

    env = EnhancedMultiAgentEnv(num_agents=3, mode='competitive')

    # Demo loop
    env.reset_all()

    for step in range(5000):
        env.handle_keyboard_input()

        # Random actions for demo
        actions = [np.random.randint(0, env.n_actions) for _ in range(env.get_num_agents())]
        results = env.step_all(actions)

        env.render()

        # Print leaderboard every 100 steps
        if step % 100 == 0:
            leaderboard = env.get_leaderboard()
            print(f"\n📊 Step {step} - Leaderboard:")
            for i, entry in enumerate(leaderboard[:5]):
                print(f"  {i+1}. Agent {entry['agent_id']}: "
                      f"{entry['distance']:.1f}m, "
                      f"CP: {entry['checkpoints']}, "
                      f"R: {entry['reward']:.1f}")

        # Reset if all fallen
        active_count = sum(1 for a in env.agents if a['active'])
        if active_count == 0:
            print("\n🔄 All agents fallen, resetting...")
            env.reset_all()

    env.close()
    print("\n✅ Demo completed!")
