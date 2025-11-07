#!/usr/bin/env python3
"""
🚀 ULTRA PRO TRAINING - Professional Training Script
====================================================
Advanced training with enhanced visualization and DQN agent.

Features:
✨ Ultra Pro Environment with dashboard
✨ DQN agent integration
✨ Real-time training metrics
✨ Particle effects
✨ Agent comparison
✨ Auto-save best models
"""

import numpy as np
import time
import argparse
import os

# Import our enhanced environment
from ultra_pro_env import UltraProEnv

# Try to import C++ DQN agent if available
try:
    import dqn_cpp
    HAS_DQN = True
except ImportError:
    HAS_DQN = False
    print("⚠️  C++ DQN module not found. Running in demo mode.")
    print("   To train with DQN: ./build.sh first!")


class TrainingSession:
    """Manages a training session with enhanced visualization"""

    def __init__(self, num_agents: int = 3, mode: str = 'competitive',
                 enable_dashboard: bool = True,
                 enable_particles: bool = True,
                 use_dqn: bool = True,
                 max_episodes: int = 1000):

        self.num_agents = num_agents
        self.mode = mode
        self.max_episodes = max_episodes
        self.use_dqn = use_dqn and HAS_DQN

        # Create environment
        print("🌍 Creating Ultra Pro Environment...")
        self.env = UltraProEnv(
            num_agents=num_agents,
            mode=mode,
            enable_dashboard=enable_dashboard,
            enable_particles=enable_particles,
            enable_comparison_panel=True
        )

        # Create DQN agents if available
        self.agents = []
        if self.use_dqn:
            print(f"🤖 Creating {num_agents} DQN agents...")
            for i in range(num_agents):
                agent = dqn_cpp.DQNAgent(
                    state_dim=60,  # Observation space
                    n_actions=self.env.n_actions,
                    learning_rate=0.0003,
                    gamma=0.99,
                    epsilon=1.0,
                    epsilon_decay=0.9995,
                    epsilon_min=0.05
                )
                self.agents.append(agent)
            print(f"✅ {num_agents} DQN agents created!")
        else:
            print("🎮 Running in DEMO mode (random actions)")

        # Training stats
        self.episode = 0
        self.best_distance = 0.0
        self.best_agent_id = -1
        self.episode_rewards = []
        self.episode_distances = []

        # Auto-save configuration
        self.save_dir = "models"
        os.makedirs(self.save_dir, exist_ok=True)
        self.save_interval = 50  # Save every 50 episodes

    def train_episode(self):
        """Run one training episode"""
        self.episode += 1
        observations = self.env.reset_all()

        episode_rewards = [0.0] * self.num_agents
        episode_steps = 0
        max_steps = 2000

        while episode_steps < max_steps:
            # Handle keyboard input
            self.env.handle_keyboard_input()

            # Get actions from agents
            actions = []
            for i, agent in enumerate(self.agents if self.use_dqn else range(self.num_agents)):
                if self.use_dqn:
                    # DQN agent action
                    action = agent.act(observations[i])
                else:
                    # Random action for demo
                    action = np.random.randint(0, self.env.n_actions)
                actions.append(action)

            # Step environment
            results = self.env.step_all(actions)

            # Process results
            new_observations = []
            for i, (obs, reward, terminated, truncated, info) in enumerate(results):
                episode_rewards[i] += reward
                new_observations.append(obs)

                # Train DQN agent
                if self.use_dqn and len(observations) > i:
                    self.agents[i].remember(
                        observations[i], actions[i], reward, obs, terminated
                    )
                    if episode_steps % 4 == 0:  # Train every 4 steps
                        self.agents[i].replay(batch_size=32)

            observations = new_observations
            episode_steps += 1

            # Render
            self.env.render()

        # Episode finished
        leaderboard = self.env.get_leaderboard()
        if leaderboard:
            leader = leaderboard[0]
            max_distance = leader['distance']
            max_reward = leader['reward']

            # Track best performance
            if max_distance > self.best_distance:
                self.best_distance = max_distance
                self.best_agent_id = leader['agent_id']

                # Save best model
                if self.use_dqn and self.best_agent_id < len(self.agents):
                    model_path = os.path.join(
                        self.save_dir,
                        f"best_agent_{self.best_agent_id}.bin"
                    )
                    self.agents[self.best_agent_id].save(model_path)
                    print(f"💾 New best model saved! Distance: {max_distance:.2f}m")

            # Print episode summary
            print(f"\n{'='*70}")
            print(f"📊 Episode {self.episode} Summary")
            print(f"{'='*70}")
            print(f"   🏆 Leader: Agent {leader['agent_id']}")
            print(f"   📏 Distance: {max_distance:.2f}m (Best: {self.best_distance:.2f}m)")
            print(f"   💰 Reward: {max_reward:.2f}")
            print(f"   ✅ Checkpoints: {leader['checkpoints']}")
            print(f"   📊 Steps: {episode_steps}")
            print(f"   ⚡ FPS: {self.env.get_fps():.1f}")

            if self.use_dqn:
                avg_epsilon = np.mean([agent.epsilon for agent in self.agents])
                print(f"   🎲 Epsilon: {avg_epsilon:.4f}")

            # Show top 3
            print(f"\n   Top 3 Agents:")
            for rank, entry in enumerate(leaderboard[:3], 1):
                print(f"      {rank}. Agent {entry['agent_id']}: "
                      f"{entry['distance']:.1f}m, "
                      f"R:{entry['reward']:.1f}, "
                      f"CP:{entry['checkpoints']}")
            print(f"{'='*70}\n")

            # Store episode stats
            self.episode_rewards.append(max_reward)
            self.episode_distances.append(max_distance)

        # Auto-save checkpoint
        if self.use_dqn and self.episode % self.save_interval == 0:
            for i, agent in enumerate(self.agents):
                checkpoint_path = os.path.join(
                    self.save_dir,
                    f"checkpoint_ep{self.episode}_agent{i}.bin"
                )
                agent.save(checkpoint_path)
            print(f"💾 Checkpoint saved at episode {self.episode}")

    def run(self):
        """Run full training session"""
        print("\n" + "="*70)
        print("🚀 ULTRA PRO TRAINING SESSION STARTED")
        print("="*70)
        print(f"   Agents: {self.num_agents}")
        print(f"   Mode: {self.mode}")
        print(f"   Max Episodes: {self.max_episodes}")
        print(f"   DQN: {'✅ ENABLED' if self.use_dqn else '❌ DISABLED (Demo mode)'}")
        print("="*70)
        print("\nControls:")
        print("  D - Toggle dashboard")
        print("  P - Toggle particles")
        print("  C - Toggle comparison panel")
        print("  V - Cycle camera modes")
        print("  T - Toggle trails")
        print("  H - Toggle HUD")
        print("  A - Spawn agent")
        print("  R - Remove agent")
        print("="*70 + "\n")

        try:
            for ep in range(self.max_episodes):
                self.train_episode()

                # Early stopping if agent masters the task
                if self.best_distance >= 95.0:
                    print("\n🎉 TASK MASTERED! Agent reached 95m+")
                    break

        except KeyboardInterrupt:
            print("\n\n⏸️  Training interrupted by user")

        finally:
            # Final summary
            print("\n" + "="*70)
            print("🏁 TRAINING SESSION COMPLETED")
            print("="*70)
            print(f"   Episodes: {self.episode}")
            print(f"   Best Distance: {self.best_distance:.2f}m")
            print(f"   Best Agent: {self.best_agent_id}")
            if self.episode_distances:
                print(f"   Average Distance: {np.mean(self.episode_distances):.2f}m")
                print(f"   Average Reward: {np.mean(self.episode_rewards):.2f}")
            print("="*70 + "\n")

            # Save final models
            if self.use_dqn:
                for i, agent in enumerate(self.agents):
                    final_path = os.path.join(self.save_dir, f"final_agent_{i}.bin")
                    agent.save(final_path)
                print(f"💾 Final models saved to {self.save_dir}/")

            self.env.close()
            print("✅ Environment closed successfully")


def main():
    parser = argparse.ArgumentParser(
        description='🚀 Ultra Pro Training - Professional RL Training with Enhanced Visualization'
    )

    parser.add_argument('--agents', type=int, default=3,
                       help='Number of agents (default: 3)')
    parser.add_argument('--mode', type=str, default='competitive',
                       choices=['competitive', 'cooperative', 'individual'],
                       help='Training mode (default: competitive)')
    parser.add_argument('--episodes', type=int, default=1000,
                       help='Maximum episodes (default: 1000)')
    parser.add_argument('--no-dashboard', action='store_true',
                       help='Disable training dashboard')
    parser.add_argument('--no-particles', action='store_true',
                       help='Disable particle effects')
    parser.add_argument('--demo', action='store_true',
                       help='Demo mode (random actions, no training)')

    args = parser.parse_args()

    # Create and run training session
    session = TrainingSession(
        num_agents=args.agents,
        mode=args.mode,
        enable_dashboard=not args.no_dashboard,
        enable_particles=not args.no_particles,
        use_dqn=not args.demo,
        max_episodes=args.episodes
    )

    session.run()


if __name__ == '__main__':
    main()
