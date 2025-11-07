#!/usr/bin/env python3
"""
🚶 SIMPLE WALKER - Terminal Version (No Pygame)
================================================
Basit ama etkili 2D walker - terminal output ile!
"""

import numpy as np
from typing import Tuple
from collections import deque


class SimpleBipedalWalker:
    """Basit 2D bipedal walker"""

    def __init__(self):
        # Robot parametreleri
        self.body_x = 5.0
        self.body_y = 2.0
        self.body_vx = 0.0
        self.body_vy = 0.0
        self.body_angle = 0.0
        self.body_angular_vel = 0.0

        # Bacak açıları
        self.left_hip = 0.0
        self.left_knee = 0.5
        self.right_hip = 0.0
        self.right_knee = 0.5

        # Physics
        self.gravity = 9.81
        self.dt = 0.02
        self.ground_y = 0.5

        # Contact
        self.left_foot_contact = False
        self.right_foot_contact = False

        # Stats
        self.steps = 0
        self.start_x = self.body_x

        # Dimensions
        self.body_width = 0.3
        self.body_height = 0.6
        self.thigh_length = 0.5
        self.shin_length = 0.5

    def get_left_foot_pos(self) -> Tuple[float, float]:
        """Calculate left foot position"""
        hip_x = self.body_x - self.body_width * 0.15
        hip_y = self.body_y - self.body_height * 0.5
        knee_x = hip_x + self.thigh_length * np.sin(self.body_angle + self.left_hip)
        knee_y = hip_y - self.thigh_length * np.cos(self.body_angle + self.left_hip)
        foot_x = knee_x + self.shin_length * np.sin(self.body_angle + self.left_hip + self.left_knee)
        foot_y = knee_y - self.shin_length * np.cos(self.body_angle + self.left_hip + self.left_knee)
        return foot_x, foot_y

    def get_right_foot_pos(self) -> Tuple[float, float]:
        """Calculate right foot position"""
        hip_x = self.body_x + self.body_width * 0.15
        hip_y = self.body_y - self.body_height * 0.5
        knee_x = hip_x + self.thigh_length * np.sin(self.body_angle + self.right_hip)
        knee_y = hip_y - self.thigh_length * np.cos(self.body_angle + self.right_hip)
        foot_x = knee_x + self.shin_length * np.sin(self.body_angle + self.right_hip + self.right_knee)
        foot_y = knee_y - self.shin_length * np.cos(self.body_angle + self.right_hip + self.right_knee)
        return foot_x, foot_y

    def apply_action(self, action: np.ndarray):
        """Apply torques to joints"""
        self.left_hip += action[0] * self.dt
        self.left_knee += action[1] * self.dt
        self.right_hip += action[2] * self.dt
        self.right_knee += action[3] * self.dt

        # Joint limits
        self.left_hip = np.clip(self.left_hip, -1.0, 1.0)
        self.left_knee = np.clip(self.left_knee, -0.1, 1.5)
        self.right_hip = np.clip(self.right_hip, -1.0, 1.0)
        self.right_knee = np.clip(self.right_knee, -0.1, 1.5)

    def step_physics(self):
        """Simple physics step"""
        # Gravity
        self.body_vy -= self.gravity * self.dt

        # Update position
        self.body_x += self.body_vx * self.dt
        self.body_y += self.body_vy * self.dt
        self.body_angle += self.body_angular_vel * self.dt

        # Ground collision
        left_foot_x, left_foot_y = self.get_left_foot_pos()
        right_foot_x, right_foot_y = self.get_right_foot_pos()

        self.left_foot_contact = False
        self.right_foot_contact = False

        if left_foot_y <= self.ground_y:
            self.left_foot_contact = True
            if self.body_vy < 0:
                self.body_vy *= -0.3
            push_force = -self.left_knee * 0.5
            self.body_vx += push_force * self.dt

        if right_foot_y <= self.ground_y:
            self.right_foot_contact = True
            if self.body_vy < 0:
                self.body_vy *= -0.3
            push_force = -self.right_knee * 0.5
            self.body_vx += push_force * self.dt

        if self.body_y - self.body_height * 0.5 <= self.ground_y:
            self.body_y = self.ground_y + self.body_height * 0.5
            self.body_vy = 0

        # Air resistance
        self.body_vx *= 0.99
        self.body_angular_vel *= 0.95

        # Torque from legs
        left_foot_x, _ = self.get_left_foot_pos()
        right_foot_x, _ = self.get_right_foot_pos()
        if self.left_foot_contact or self.right_foot_contact:
            foot_center = (left_foot_x + right_foot_x) * 0.5
            torque = (foot_center - self.body_x) * 0.1
            self.body_angular_vel += torque * self.dt

        self.steps += 1

    def get_state(self) -> np.ndarray:
        """Get state vector"""
        left_foot_x, left_foot_y = self.get_left_foot_pos()
        right_foot_x, right_foot_y = self.get_right_foot_pos()

        return np.array([
            self.body_x / 10.0,
            self.body_y / 5.0,
            self.body_vx / 5.0,
            self.body_vy / 5.0,
            self.body_angle / np.pi,
            self.body_angular_vel / 5.0,
            self.left_hip / 1.0,
            self.left_knee / 1.5,
            self.right_hip / 1.0,
            self.right_knee / 1.5,
            float(self.left_foot_contact),
            float(self.right_foot_contact),
            (left_foot_y - self.ground_y) / 2.0,
            (right_foot_y - self.ground_y) / 2.0,
        ], dtype=np.float32)

    def reset(self):
        """Reset to initial state"""
        self.body_x = 5.0
        self.body_y = 2.0
        self.body_vx = 0.0
        self.body_vy = 0.0
        self.body_angle = 0.0
        self.body_angular_vel = 0.0
        self.left_hip = 0.0
        self.left_knee = 0.5
        self.right_hip = 0.0
        self.right_knee = 0.5
        self.steps = 0
        self.start_x = self.body_x
        return self.get_state()

    def is_fallen(self) -> bool:
        """Check if walker has fallen"""
        if self.body_y < 1.0:
            return True
        if abs(self.body_angle) > 0.8:
            return True
        return False


class WalkerEnv:
    """Gymnasium-style environment"""

    def __init__(self):
        self.walker = SimpleBipedalWalker()

        # Discrete actions for DQN
        self.discrete_actions = [
            [2.0, 3.0, -1.0, 0.5],   # Left step forward
            [-1.0, 0.5, 2.0, 3.0],   # Right step forward
            [1.5, 2.5, -0.5, 1.0],   # Left stride
            [-0.5, 1.0, 1.5, 2.5],   # Right stride
            [0.0, 1.5, 0.0, 1.5],    # Both legs push
            [1.0, 2.0, 1.0, 2.0],    # Crouch
            [0.5, 1.0, -0.5, 1.0],   # Balanced step
            [-0.5, 1.0, 0.5, 1.0],   # Balanced step reversed
        ]
        self.n_actions = len(self.discrete_actions)

        # Stats
        self.episode_rewards = deque(maxlen=100)
        self.episode_distances = deque(maxlen=100)
        self.episode = 0

    def reset(self):
        """Reset environment"""
        self.episode += 1
        return self.walker.reset()

    def step(self, action_idx: int) -> Tuple:
        """Take a step"""
        action = np.array(self.discrete_actions[action_idx])
        self.walker.apply_action(action)

        old_x = self.walker.body_x
        self.walker.step_physics()
        new_x = self.walker.body_x

        # Shaped reward
        reward = 0.0

        # Forward movement (MAIN)
        forward_progress = new_x - old_x
        reward += forward_progress * 10.0

        # Stay upright
        reward += (2.0 - abs(self.walker.body_y - 2.0)) * 0.5

        # Penalize tilting
        reward -= abs(self.walker.body_angle) * 0.5

        # Reward foot contact
        if self.walker.left_foot_contact or self.walker.right_foot_contact:
            reward += 0.1

        # Alternating steps
        if self.walker.left_foot_contact and not self.walker.right_foot_contact:
            reward += 0.05
        elif self.walker.right_foot_contact and not self.walker.left_foot_contact:
            reward += 0.05

        # Energy penalty
        reward -= np.sum(np.abs(action)) * 0.01

        # Alive bonus
        reward += 0.05

        # Termination
        done = self.walker.is_fallen() or self.walker.steps > 1000

        if done:
            distance = self.walker.body_x - self.walker.start_x
            self.episode_distances.append(distance)

        obs = self.walker.get_state()
        info = {
            'distance': self.walker.body_x - self.walker.start_x,
            'steps': self.walker.steps
        }

        return obs, reward, done, False, info

    def render_ascii(self):
        """ASCII art rendering"""
        w = self.walker
        # Simple ASCII visualization
        bar_width = 50
        pos_bar = int((w.body_x / 100.0) * bar_width)
        pos_bar = max(0, min(bar_width - 1, pos_bar))

        status = "🚶 WALKING" if not w.is_fallen() else "💥 FALLEN"
        contact = f"L:{'✓' if w.left_foot_contact else '✗'} R:{'✓' if w.right_foot_contact else '✗'}"

        print(f"\r{status} | Dist:{w.body_x-w.start_x:5.1f}m | Speed:{w.body_vx:4.2f} | {contact} | [{'='*pos_bar}>{'.'*(bar_width-pos_bar-1)}]", end='', flush=True)


# Demo
if __name__ == '__main__':
    print("🚶 Simple Walker - Terminal Demo")
    print("=" * 60)

    env = WalkerEnv()

    for episode in range(20):
        obs = env.reset()
        done = False
        episode_reward = 0.0

        while not done:
            action = np.random.randint(0, env.n_actions)
            obs, reward, done, _, info = env.step(action)
            episode_reward += reward
            env.render_ascii()

        print(f"\nEpisode {episode + 1}: Distance={info['distance']:.2f}m, Reward={episode_reward:.2f}")
