#!/usr/bin/env python3
"""
Hybrid Training: PyBullet (Render & Physics) + C++ DQN (Brain)
"""

import numpy as np
import sys
sys.path.append('/home/tugmirk/Desktop/hayat')

try:
    import dqn_cpp
    print("✅ C++ DQN module loaded successfully!")
except ImportError as e:
    print(f"❌ Failed to import C++ DQN: {e}")
    print("Make sure you've built the dqn_cpp module")
    sys.exit(1)

from pybullet_humanoid import HumanoidEnv
import time


# Simple discrete action wrapper
class DiscreteActionHumanoid:
    """Wraps continuous PyBullet env with discrete actions for DQN"""

    def __init__(self, render_mode='human'):
        self.env = HumanoidEnv(render_mode=render_mode)

        # 8 discrete walking actions
        self.actions = [
            # [left_hip, left_knee, right_hip, right_knee, left_shoulder, right_shoulder]
            [0.5, 0.8, -0.5, 0.2, -0.3, 0.3],   # 0: Left step forward
            [-0.5, 0.2, 0.5, 0.8, 0.3, -0.3],   # 1: Right step forward
            [0.0, 0.0, 0.0, 0.0, 0.0, 0.0],     # 2: Stand still
            [0.3, 0.5, -0.3, 0.5, 0.0, 0.0],    # 3: Small forward
            [-0.3, 0.5, 0.3, 0.5, 0.0, 0.0],    # 4: Balance left
            [0.2, 0.3, -0.2, 0.3, -0.2, 0.2],   # 5: Micro step
            [0.6, 1.0, -0.6, 0.4, -0.4, 0.4],   # 6: Big left step
            [-0.6, 0.4, 0.6, 1.0, 0.4, -0.4],   # 7: Big right step
        ]

        self.n_actions = len(self.actions)

    def reset(self):
        obs, info = self.env.reset()
        return obs, info

    def step(self, discrete_action):
        """Convert discrete action to continuous and step"""
        continuous_action = np.array(self.actions[discrete_action], dtype=np.float32)
        return self.env.step(continuous_action)

    @property
    def observation_space(self):
        return self.env.observation_space

    def close(self):
        self.env.close()


def train_hybrid_dqn(episodes=100, render=True):
    """
    Train using:
    - PyBullet: Physics simulation and rendering
    - C++ DQN: Neural network and learning algorithm
    """
    print("=" * 60)
    print("🤖 HYBRID TRAINING: PyBullet + C++ DQN")
    print("=" * 60)

    # Initialize environment
    env = DiscreteActionHumanoid(render_mode='human' if render else None)

    # Get dimensions
    state_dim = env.observation_space.shape[0]
    action_dim = env.n_actions

    print(f"\n📊 Environment Info:")
    print(f"   State dim: {state_dim}")
    print(f"   Action dim: {action_dim} (discrete)")
    print(f"   Actions: {action_dim} walking patterns")

    # Initialize C++ DQN agent
    print(f"\n🧠 Initializing C++ DQN Agent...")
    agent = dqn_cpp.DQNAgent(state_dim, action_dim)

    print(f"\n🎮 Starting Training...")
    print(f"   Episodes: {episodes}")
    print(f"   Epsilon decay: 0.995 per episode")
    print()

    epsilon_start = 1.0
    epsilon_end = 0.01
    epsilon_decay = 0.995

    total_steps = 0
    best_reward = -float('inf')

    for episode in range(episodes):
        obs, info = env.reset()
        episode_reward = 0
        episode_loss = 0
        steps = 0

        # Set epsilon (decay over time)
        epsilon = max(epsilon_end, epsilon_start * (epsilon_decay ** episode))
        agent.set_epsilon(epsilon)

        done = False
        while not done:
            # C++ DQN selects action
            action = agent.act(obs.tolist())

            # PyBullet executes action
            next_obs, reward, terminated, truncated, info = env.step(action)
            done = terminated or truncated

            # C++ DQN stores experience
            agent.remember(obs.tolist(), action, reward, next_obs.tolist(), done)

            # C++ DQN trains
            if total_steps % 4 == 0:  # Train every 4 steps
                loss = agent.train_step()
                episode_loss += loss

            obs = next_obs
            episode_reward += reward
            steps += 1
            total_steps += 1

        # Track best
        if episode_reward > best_reward:
            best_reward = episode_reward
            agent.save("best_humanoid.bin")

        # Print progress
        avg_loss = episode_loss / max(steps, 1)
        print(f"Episode {episode+1:3d} | "
              f"Steps: {steps:3d} | "
              f"Reward: {episode_reward:7.2f} | "
              f"Best: {best_reward:7.2f} | "
              f"ε: {epsilon:.3f} | "
              f"Loss: {avg_loss:.4f} | "
              f"Dist: {info.get('distance', 0):.2f}m")

        # Save periodically
        if (episode + 1) % 20 == 0:
            agent.save(f"checkpoint_{episode+1}.bin")
            print(f"   💾 Checkpoint saved!")

    print(f"\n✅ Training completed!")
    print(f"   Total steps: {total_steps}")
    print(f"   Best reward: {best_reward:.2f}")
    print(f"   Model saved: best_humanoid.bin")

    env.close()


if __name__ == '__main__':
    import argparse

    parser = argparse.ArgumentParser(description='Train humanoid with hybrid C++/Python')
    parser.add_argument('--episodes', type=int, default=100, help='Number of episodes')
    parser.add_argument('--no-render', action='store_true', help='Disable rendering')

    args = parser.parse_args()

    train_hybrid_dqn(episodes=args.episodes, render=not args.no_render)
