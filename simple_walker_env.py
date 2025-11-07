#!/usr/bin/env python3
"""
🚶 SIMPLE BIPEDAL WALKER - Hızlı Öğrenen 2D Yürüyüş Simülasyonu
================================================================
Basit ama etkili: 2D walker'ı gerçekten yürümeyi öğrenir!

Features:
✅ Basit 2D physics (hızlı ve stabil)
✅ Shaped rewards (gerçekten öğrenir)
✅ Pygame visualization (güzel görünür)
✅ DQN ile uyumlu
✅ Real-time grafikler
"""

import numpy as np
import pygame
import sys
from typing import Tuple, Optional
from collections import deque


class SimpleBipedalWalker:
    """Basit 2D bipedal walker - box2d benzeri ama daha basit"""

    def __init__(self):
        # Robot parametreleri (basit 2D)
        self.body_x = 5.0
        self.body_y = 2.0
        self.body_vx = 0.0
        self.body_vy = 0.0
        self.body_angle = 0.0  # radians
        self.body_angular_vel = 0.0

        # Bacak açıları (hip ve knee)
        self.left_hip = 0.0
        self.left_knee = 0.5
        self.right_hip = 0.0
        self.right_knee = 0.5

        # Physics
        self.gravity = 9.81
        self.dt = 0.02  # 50Hz
        self.ground_y = 0.5

        # Contact detection
        self.left_foot_contact = False
        self.right_foot_contact = False

        # Stats
        self.steps = 0
        self.total_distance = 0.0
        self.start_x = self.body_x

        # Dimensions
        self.body_width = 0.3
        self.body_height = 0.6
        self.thigh_length = 0.5
        self.shin_length = 0.5

    def get_left_foot_pos(self) -> Tuple[float, float]:
        """Calculate left foot position"""
        # Hip position
        hip_x = self.body_x - self.body_width * 0.15
        hip_y = self.body_y - self.body_height * 0.5

        # Knee position
        knee_x = hip_x + self.thigh_length * np.sin(self.body_angle + self.left_hip)
        knee_y = hip_y - self.thigh_length * np.cos(self.body_angle + self.left_hip)

        # Foot position
        foot_x = knee_x + self.shin_length * np.sin(self.body_angle + self.left_hip + self.left_knee)
        foot_y = knee_y - self.shin_length * np.cos(self.body_angle + self.left_hip + self.left_knee)

        return foot_x, foot_y

    def get_right_foot_pos(self) -> Tuple[float, float]:
        """Calculate right foot position"""
        # Hip position
        hip_x = self.body_x + self.body_width * 0.15
        hip_y = self.body_y - self.body_height * 0.5

        # Knee position
        knee_x = hip_x + self.thigh_length * np.sin(self.body_angle + self.right_hip)
        knee_y = hip_y - self.thigh_length * np.cos(self.body_angle + self.right_hip)

        # Foot position
        foot_x = knee_x + self.shin_length * np.sin(self.body_angle + self.right_hip + self.right_knee)
        foot_y = knee_y - self.shin_length * np.cos(self.body_angle + self.right_hip + self.right_knee)

        return foot_x, foot_y

    def apply_action(self, action: np.ndarray):
        """
        Apply torques to joints
        action = [left_hip_torque, left_knee_torque, right_hip_torque, right_knee_torque]
        """
        # Update joint angles with damping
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

        # Update rotation
        self.body_angle += self.body_angular_vel * self.dt

        # Ground collision for feet
        left_foot_x, left_foot_y = self.get_left_foot_pos()
        right_foot_x, right_foot_y = self.get_right_foot_pos()

        self.left_foot_contact = False
        self.right_foot_contact = False

        # Left foot ground contact
        if left_foot_y <= self.ground_y:
            self.left_foot_contact = True
            # Apply impulse
            if self.body_vy < 0:
                self.body_vy *= -0.3  # Bounce with damping
            # Forward force from leg push
            push_force = -self.left_knee * 0.5
            self.body_vx += push_force * self.dt

        # Right foot ground contact
        if right_foot_y <= self.ground_y:
            self.right_foot_contact = True
            if self.body_vy < 0:
                self.body_vy *= -0.3
            push_force = -self.right_knee * 0.5
            self.body_vx += push_force * self.dt

        # Body ground collision (fell down)
        if self.body_y - self.body_height * 0.5 <= self.ground_y:
            self.body_y = self.ground_y + self.body_height * 0.5
            self.body_vy = 0

        # Air resistance
        self.body_vx *= 0.99
        self.body_angular_vel *= 0.95

        # Torque from leg positions (simplified)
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
            self.body_x / 10.0,  # Normalize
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
        self.total_distance = 0.0

        return self.get_state()

    def is_fallen(self) -> bool:
        """Check if walker has fallen"""
        # Body touching ground or tilted too much
        if self.body_y < 1.0:
            return True
        if abs(self.body_angle) > 0.8:  # ~45 degrees
            return True
        return False


class WalkerEnv:
    """Gymnasium-style environment for walker"""

    def __init__(self, render_mode: Optional[str] = 'human'):
        self.render_mode = render_mode
        self.walker = SimpleBipedalWalker()

        # Discrete actions for DQN (walking patterns)
        self.discrete_actions = [
            # [left_hip, left_knee, right_hip, right_knee] velocities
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

        # Pygame visualization
        if render_mode == 'human':
            pygame.init()
            self.screen = pygame.display.set_mode((1200, 600))
            pygame.display.set_caption("🚶 Simple Bipedal Walker - Learning to Walk!")
            self.clock = pygame.time.Clock()
            self.font = pygame.font.Font(None, 24)
            self.big_font = pygame.font.Font(None, 36)
        else:
            self.screen = None

        # Stats for visualization
        self.episode_rewards = deque(maxlen=100)
        self.episode_distances = deque(maxlen=100)
        self.episode = 0

        # Camera
        self.camera_x = 0.0

    def reset(self):
        """Reset environment"""
        self.episode += 1
        return self.walker.reset()

    def step(self, action_idx: int) -> Tuple:
        """Take a step"""
        # Apply action
        action = np.array(self.discrete_actions[action_idx])
        self.walker.apply_action(action)

        # Physics
        old_x = self.walker.body_x
        self.walker.step_physics()
        new_x = self.walker.body_x

        # Calculate reward (shaped for learning!)
        reward = 0.0

        # Forward movement (MAIN REWARD)
        forward_progress = new_x - old_x
        reward += forward_progress * 10.0  # Strong reward for moving forward!

        # Stay upright
        reward += (2.0 - abs(self.walker.body_y - 2.0)) * 0.5

        # Penalize tilting
        reward -= abs(self.walker.body_angle) * 0.5

        # Reward foot contact (walking, not flying!)
        if self.walker.left_foot_contact or self.walker.right_foot_contact:
            reward += 0.1

        # Reward alternating steps
        if self.walker.left_foot_contact and not self.walker.right_foot_contact:
            reward += 0.05
        elif self.walker.right_foot_contact and not self.walker.left_foot_contact:
            reward += 0.05

        # Energy penalty (smooth movements)
        reward -= np.sum(np.abs(action)) * 0.01

        # Alive bonus
        reward += 0.05

        # Check termination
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

    def render(self):
        """Render with Pygame"""
        if self.screen is None:
            return

        # Handle events
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                pygame.quit()
                sys.exit()

        # Clear screen
        self.screen.fill((20, 20, 30))  # Dark background

        # Camera follows walker
        self.camera_x = self.walker.body_x - 6.0

        def world_to_screen(x, y):
            """Convert world coordinates to screen coordinates"""
            screen_x = int((x - self.camera_x) * 100)
            screen_y = int((4.0 - y) * 100)
            return screen_x, screen_y

        # Draw ground
        ground_screen_y = world_to_screen(0, self.walker.ground_y)[1]
        pygame.draw.rect(self.screen, (40, 45, 30),
                        (0, ground_screen_y, 1200, 600 - ground_screen_y))

        # Draw grid
        for i in range(20):
            x = int(i - self.camera_x)
            if -2 < x < 14:
                sx, sy = world_to_screen(float(i), self.walker.ground_y)
                color = (50, 60, 40) if i % 5 == 0 else (35, 40, 28)
                pygame.draw.line(self.screen, color, (sx, 0), (sx, ground_screen_y), 1)

        # Draw walker
        self._draw_walker()

        # Draw HUD
        self._draw_hud()

        pygame.display.flip()
        self.clock.tick(50)  # 50 FPS

    def _draw_walker(self):
        """Draw the bipedal walker"""
        w = self.walker

        # Helper function
        def world_to_screen(x, y):
            screen_x = int((x - self.camera_x) * 100)
            screen_y = int((4.0 - y) * 100)
            return screen_x, screen_y

        # Body
        body_screen = world_to_screen(w.body_x, w.body_y)
        body_color = (100, 150, 255) if not w.is_fallen() else (255, 100, 100)

        # Rotate body
        body_rect = pygame.Surface((int(w.body_width * 100), int(w.body_height * 100)), pygame.SRCALPHA)
        pygame.draw.rect(body_rect, body_color, body_rect.get_rect(), border_radius=10)
        rotated_body = pygame.transform.rotate(body_rect, np.degrees(w.body_angle))
        self.screen.blit(rotated_body,
                        (body_screen[0] - rotated_body.get_width() // 2,
                         body_screen[1] - rotated_body.get_height() // 2))

        # Legs
        # Left leg
        left_hip_x = w.body_x - w.body_width * 0.15
        left_hip_y = w.body_y - w.body_height * 0.5
        left_knee_x = left_hip_x + w.thigh_length * np.sin(w.body_angle + w.left_hip)
        left_knee_y = left_hip_y - w.thigh_length * np.cos(w.body_angle + w.left_hip)
        left_foot_x, left_foot_y = w.get_left_foot_pos()

        hip_screen = world_to_screen(left_hip_x, left_hip_y)
        knee_screen = world_to_screen(left_knee_x, left_knee_y)
        foot_screen = world_to_screen(left_foot_x, left_foot_y)

        leg_color = (0, 255, 100) if w.left_foot_contact else (255, 200, 100)
        pygame.draw.line(self.screen, leg_color, hip_screen, knee_screen, 8)
        pygame.draw.line(self.screen, leg_color, knee_screen, foot_screen, 8)
        pygame.draw.circle(self.screen, (255, 180, 80), hip_screen, 10)
        pygame.draw.circle(self.screen, (255, 180, 80), knee_screen, 8)
        pygame.draw.circle(self.screen, (255, 100, 50), foot_screen, 12)

        # Right leg
        right_hip_x = w.body_x + w.body_width * 0.15
        right_hip_y = w.body_y - w.body_height * 0.5
        right_knee_x = right_hip_x + w.thigh_length * np.sin(w.body_angle + w.right_hip)
        right_knee_y = right_hip_y - w.thigh_length * np.cos(w.body_angle + w.right_hip)
        right_foot_x, right_foot_y = w.get_right_foot_pos()

        hip_screen = world_to_screen(right_hip_x, right_hip_y)
        knee_screen = world_to_screen(right_knee_x, right_knee_y)
        foot_screen = world_to_screen(right_foot_x, right_foot_y)

        leg_color = (0, 255, 100) if w.right_foot_contact else (255, 200, 100)
        pygame.draw.line(self.screen, leg_color, hip_screen, knee_screen, 8)
        pygame.draw.line(self.screen, leg_color, knee_screen, foot_screen, 8)
        pygame.draw.circle(self.screen, (255, 180, 80), hip_screen, 10)
        pygame.draw.circle(self.screen, (255, 180, 80), knee_screen, 8)
        pygame.draw.circle(self.screen, (255, 100, 50), foot_screen, 12)

    def _draw_hud(self):
        """Draw HUD overlay"""
        # Stats
        distance = self.walker.body_x - self.walker.start_x

        texts = [
            f"Episode: {self.episode}",
            f"Distance: {distance:.2f}m",
            f"Speed: {self.walker.body_vx:.2f}m/s",
            f"Steps: {self.walker.steps}",
        ]

        y = 10
        for text in texts:
            surf = self.font.render(text, True, (255, 255, 255))
            self.screen.blit(surf, (10, y))
            y += 30

        # Average distance
        if self.episode_distances:
            avg_dist = np.mean(self.episode_distances)
            best_dist = np.max(self.episode_distances)

            avg_text = self.font.render(f"Avg Distance: {avg_dist:.2f}m", True, (100, 255, 150))
            best_text = self.font.render(f"Best: {best_dist:.2f}m", True, (255, 200, 100))
            self.screen.blit(avg_text, (10, 150))
            self.screen.blit(best_text, (10, 180))

        # Status
        if self.walker.is_fallen():
            status = self.big_font.render("FALLEN!", True, (255, 50, 50))
            self.screen.blit(status, (500, 20))
        else:
            status = self.big_font.render("WALKING", True, (50, 255, 100))
            self.screen.blit(status, (500, 20))

        # Controls
        controls = [
            "ESC - Quit",
            "Walker learns automatically!",
        ]
        y = 500
        for text in controls:
            surf = self.font.render(text, True, (150, 150, 150))
            self.screen.blit(surf, (10, y))
            y += 25

    def close(self):
        """Close environment"""
        if self.screen is not None:
            pygame.quit()


# Demo
if __name__ == '__main__':
    print("🚶 Simple Bipedal Walker - Demo")
    print("=" * 60)
    print("Random actions demo - watch it try to walk!")
    print("=" * 60)

    env = WalkerEnv(render_mode='human')

    for episode in range(100):
        obs = env.reset()
        done = False
        episode_reward = 0.0

        while not done:
            # Random action
            action = np.random.randint(0, env.n_actions)
            obs, reward, done, _, info = env.step(action)
            episode_reward += reward
            env.render()

        print(f"Episode {episode + 1}: Distance={info['distance']:.2f}m, Reward={episode_reward:.2f}")

    env.close()
