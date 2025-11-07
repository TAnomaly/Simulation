#!/usr/bin/env python3
"""
🚀 ULTIMATE TRAINING SCRIPT 🚀
Combines all advanced features:
- Enhanced Multi-Agent Environment (stats, trails, grid)
- Curriculum Learning
- Multiple DQN variants (Standard, Noisy, C51)
- Curiosity-Driven Exploration (ICM)
- Interactive Controls
- Competitive/Cooperative modes
- Real-time Visualization
"""

import numpy as np
import sys
import time
import argparse
from pathlib import Path

# Import custom modules
sys.path.append(str(Path(__file__).parent))

try:
    import dqn_cpp
    import advanced_dqn_cpp
    print("✅ C++ DQN modules loaded successfully")
    print("   - Standard DQN (Dueling + Double + PER + N-step)")
    print("   - Noisy DQN (Noisy Networks)")
    print("   - C51 (Distributional RL)")
    print("   - ICM-DQN (Curiosity-driven)")
except ImportError as e:
    print(f"❌ C++ modules not found: {e}")
    print("Please build the C++ modules first:")
    print("  cd /home/tugmirk/Desktop/hayat")
    print("  cmake -S . -B build -DCMAKE_BUILD_TYPE=Release")
    print("  cmake --build build -j$(nproc)")
    sys.exit(1)

from enhanced_multi_agent_env import EnhancedMultiAgentEnv
from curriculum_learning import CurriculumManager


class UltimateTrainer:
    """Ultimate training system with all features"""

    def __init__(self, config: dict):
        self.config = config

        print("=" * 80)
        print("🚀 ULTIMATE HUMANOID TRAINING")
        print("=" * 80)

        # Initialize environment
        print("\n🌍 Initializing Enhanced Multi-Agent Environment...")
        self.env = EnhancedMultiAgentEnv(
            num_agents=config['num_agents'],
            render_mode='human' if config['render'] else None,
            mode=config['mode']
        )

        # Initialize curriculum
        if config['curriculum']:
            print("\n🎓 Initializing Curriculum Learning...")
            self.curriculum = CurriculumManager()
        else:
            self.curriculum = None

        # Get dimensions
        self.state_dim = self.env.observation_space.shape[0]
        self.action_dim = self.env.n_actions

        print(f"\n📊 Environment Info:")
        print(f"   State dim: {self.state_dim}")
        print(f"   Action dim: {self.action_dim}")
        print(f"   Num agents: {config['num_agents']}")
        print(f"   Mode: {config['mode']}")

        # Initialize agents based on type
        self.agents = []
        print(f"\n🧠 Initializing {config['num_agents']} DQN Agents...")
        print(f"   Algorithm: {config['algorithm']}")

        for i in range(config['num_agents']):
            if config['algorithm'] == 'standard':
                agent = dqn_cpp.DQNAgent(self.state_dim, self.action_dim)
                print(f"   Agent {i}: Standard DQN (Dueling + Double + PER + N-step)")

            elif config['algorithm'] == 'noisy':
                agent = advanced_dqn_cpp.NoisyDQNAgent(self.state_dim, self.action_dim)
                print(f"   Agent {i}: Noisy DQN (parameter space exploration)")

            elif config['algorithm'] == 'c51':
                agent = advanced_dqn_cpp.C51Agent(self.state_dim, self.action_dim)
                print(f"   Agent {i}: C51 (Distributional RL, 51 atoms)")

            elif config['algorithm'] == 'icm':
                agent = advanced_dqn_cpp.ICMDQNAgent(
                    self.state_dim,
                    self.action_dim,
                    config['curiosity_weight']
                )
                print(f"   Agent {i}: ICM-DQN (Curiosity-driven exploration)")

            else:
                agent = dqn_cpp.DQNAgent(self.state_dim, self.action_dim)
                print(f"   Agent {i}: Standard DQN (default)")

            self.agents.append(agent)

        # Training parameters
        self.epsilon_start = config['epsilon_start']
        self.epsilon_end = config['epsilon_end']
        self.epsilon_decay = config['epsilon_decay']

        # Statistics
        self.episode = 0
        self.total_steps = 0
        self.best_reward = -float('inf')
        self.episode_rewards = []
        self.episode_distances = []

        # Curiosity
        self.use_curiosity = config['curiosity']
        self.curiosity_weight = config['curiosity_weight']

        print(f"\n⚙️  Training Parameters:")
        print(f"   Episodes: {config['episodes']}")
        print(f"   Epsilon: {self.epsilon_start} → {self.epsilon_end} (decay: {self.epsilon_decay})")
        print(f"   Curriculum: {config['curriculum']}")
        print(f"   Curiosity: {self.use_curiosity}")
        if self.use_curiosity:
            print(f"   Curiosity weight: {self.curiosity_weight}")

    def train(self):
        """Main training loop"""
        print("\n" + "=" * 80)
        print("🎮 TRAINING START")
        print("=" * 80)
        print("\n💡 Controls:")
        print("   A - Spawn new agent")
        print("   R - Remove agent")
        print("   M - Cycle mode (individual/cooperative/competitive)")
        print("   S - Save checkpoint")
        print("   Q - Quit training\n")

        config = self.config

        try:
            for episode in range(config['episodes']):
                self.episode = episode
                episode_start_time = time.time()

                # Get curriculum level if enabled
                if self.curriculum:
                    level = self.curriculum.get_current_level()
                    max_steps = level.max_steps
                else:
                    max_steps = 1000

                # Reset environment
                observations = self.env.reset_all()

                # Episode tracking
                episode_rewards = [0.0] * len(self.agents)
                episode_distances = [0.0] * len(self.agents)
                episode_losses = [0.0] * len(self.agents)
                steps = 0

                # Set epsilon
                epsilon = max(self.epsilon_end,
                            self.epsilon_start * (self.epsilon_decay ** episode))
                for agent in self.agents:
                    agent.set_epsilon(epsilon)

                done = False
                while not done and steps < max_steps:
                    # Handle keyboard input
                    if config['render']:
                        self.env.handle_keyboard_input()

                    # All agents select actions
                    actions = []
                    for i, agent in enumerate(self.agents):
                        if i < len(observations):
                            action = agent.act(observations[i].tolist())
                            actions.append(action)

                    # Environment step
                    results = self.env.step_all(actions)

                    # Process results for each agent
                    all_done = True
                    for i, (obs, reward, terminated, truncated, info) in enumerate(results):
                        if i >= len(self.agents):
                            break

                        # Curiosity bonus (simplified - would need ICM module)
                        if self.use_curiosity:
                            curiosity_bonus = np.random.uniform(0, 0.1)  # Placeholder
                            reward += self.curiosity_weight * curiosity_bonus

                        # Store experience
                        self.agents[i].remember(
                            observations[i].tolist(),
                            actions[i],
                            reward,
                            obs.tolist(),
                            terminated
                        )

                        # Train
                        if self.total_steps % 4 == 0:
                            loss = self.agents[i].train_step()
                            episode_losses[i] += loss

                        # Track metrics
                        episode_rewards[i] += reward
                        episode_distances[i] = info['distance']

                        observations[i] = obs

                        if not terminated:
                            all_done = False

                    if all_done:
                        done = True

                    steps += 1
                    self.total_steps += 1

                    # Render
                    if config['render']:
                        self.env.render()

                # Episode complete
                episode_time = time.time() - episode_start_time
                avg_reward = np.mean(episode_rewards)
                avg_distance = np.mean(episode_distances)
                avg_loss = np.mean([l / max(steps, 1) for l in episode_losses])

                self.episode_rewards.append(avg_reward)
                self.episode_distances.append(avg_distance)

                # Update curriculum
                if self.curriculum:
                    level = self.curriculum.get_current_level()
                    completed = avg_distance >= level.success_distance
                    self.curriculum.record_episode(avg_distance, avg_reward, completed)

                # Save best model
                if avg_reward > self.best_reward:
                    self.best_reward = avg_reward
                    for i, agent in enumerate(self.agents):
                        agent.save(f"best_agent_{i}.bin")

                # Print progress
                self._print_episode_stats(
                    episode, steps, avg_reward, avg_distance,
                    epsilon, avg_loss, episode_time
                )

                # Periodic saves
                if (episode + 1) % config['save_interval'] == 0:
                    self._save_checkpoint(episode)

                # Curriculum progress
                if self.curriculum and (episode + 1) % 10 == 0:
                    print()
                    self.curriculum.print_progress()

        except KeyboardInterrupt:
            print("\n\n⚠️  Training interrupted by user")

        finally:
            self._training_complete()

    def _print_episode_stats(self, episode, steps, reward, distance,
                            epsilon, loss, time_taken):
        """Print episode statistics"""
        # Color coding based on performance
        if reward > self.best_reward * 0.9:
            color = '\033[92m'  # Green
        elif reward > self.best_reward * 0.7:
            color = '\033[93m'  # Yellow
        else:
            color = '\033[0m'   # Default

        stats = (
            f"{color}Episode {episode+1:4d}{'\033[0m'} │ "
            f"Steps: {steps:4d} │ "
            f"Reward: {reward:8.2f} │ "
            f"Distance: {distance:6.2f}m │ "
            f"Best: {self.best_reward:8.2f} │ "
            f"ε: {epsilon:.3f} │ "
            f"Loss: {loss:.4f} │ "
            f"Time: {time_taken:.1f}s"
        )

        # Add curriculum level if enabled
        if self.curriculum:
            level = self.curriculum.get_current_level()
            stats += f" │ Level: {self.curriculum.current_level} ({level.name})"

        # Add leaderboard for competitive mode
        if self.env.mode == 'competitive':
            leaderboard = self.env.get_leaderboard()
            if leaderboard:
                leader = leaderboard[0]
                stats += f" │ 🏆 Agent {leader['agent_id']}: {leader['distance']:.1f}m"

        print(stats)

    def _save_checkpoint(self, episode):
        """Save training checkpoint"""
        print(f"\n💾 Saving checkpoint at episode {episode+1}...")

        # Save agents
        for i, agent in enumerate(self.agents):
            agent.save(f"checkpoint_ep{episode+1}_agent{i}.bin")

        # Save curriculum
        if self.curriculum:
            self.curriculum.save(f"checkpoint_ep{episode+1}_curriculum.json")

        # Save training stats
        import json
        stats = {
            'episode': episode + 1,
            'total_steps': self.total_steps,
            'best_reward': self.best_reward,
            'episode_rewards': self.episode_rewards[-100:],  # Last 100
            'episode_distances': self.episode_distances[-100:],
        }

        with open(f"checkpoint_ep{episode+1}_stats.json", 'w') as f:
            json.dump(stats, f, indent=2)

        print(f"✅ Checkpoint saved!")

    def _training_complete(self):
        """Training completion summary"""
        print("\n" + "=" * 80)
        print("✅ TRAINING COMPLETE")
        print("=" * 80)

        print(f"\n📊 Final Statistics:")
        print(f"   Total episodes: {self.episode + 1}")
        print(f"   Total steps: {self.total_steps}")
        print(f"   Best reward: {self.best_reward:.2f}")

        if len(self.episode_rewards) > 0:
            print(f"   Avg reward (last 100): {np.mean(self.episode_rewards[-100:]):.2f}")
            print(f"   Avg distance (last 100): {np.mean(self.episode_distances[-100:]):.2f}m")

        if self.curriculum:
            print(f"\n🎓 Curriculum Progress:")
            print(f"   Final level: {self.curriculum.current_level}/{len(self.curriculum.levels)-1}")
            print(f"   Level transitions: {len(self.curriculum.level_transitions)}")

        # Final leaderboard
        if self.env.mode == 'competitive':
            print(f"\n🏆 Final Leaderboard:")
            leaderboard = self.env.get_leaderboard()
            for i, entry in enumerate(leaderboard[:5]):
                print(f"   {i+1}. Agent {entry['agent_id']}: "
                      f"{entry['distance']:.2f}m, "
                      f"Reward: {entry['reward']:.1f}")

        # Save final models
        print(f"\n💾 Saving final models...")
        for i, agent in enumerate(self.agents):
            agent.save(f"final_agent_{i}.bin")

        if self.curriculum:
            self.curriculum.save("final_curriculum.json")

        self.env.close()
        print("\n✨ All done! Happy training! ✨\n")


def main():
    parser = argparse.ArgumentParser(
        description='🚀 Ultimate Humanoid Training with all features'
    )

    # Environment
    parser.add_argument('--num-agents', type=int, default=3,
                       help='Number of agents (default: 3)')
    parser.add_argument('--mode', type=str, default='competitive',
                       choices=['individual', 'cooperative', 'competitive'],
                       help='Training mode (default: competitive)')
    parser.add_argument('--no-render', action='store_true',
                       help='Disable rendering (faster training)')

    # Training
    parser.add_argument('--episodes', type=int, default=500,
                       help='Number of episodes (default: 500)')
    parser.add_argument('--algorithm', type=str, default='standard',
                       choices=['standard', 'noisy', 'c51', 'icm'],
                       help='DQN algorithm variant: '
                            'standard=Dueling+Double+PER+N-step, '
                            'noisy=Noisy Networks, '
                            'c51=Distributional RL, '
                            'icm=Curiosity-driven (default: standard)')

    # Curriculum
    parser.add_argument('--curriculum', action='store_true',
                       help='Enable curriculum learning')

    # Curiosity
    parser.add_argument('--curiosity', action='store_true',
                       help='Enable curiosity-driven exploration')
    parser.add_argument('--curiosity-weight', type=float, default=0.01,
                       help='Curiosity reward weight (default: 0.01)')

    # Exploration
    parser.add_argument('--epsilon-start', type=float, default=1.0,
                       help='Starting epsilon (default: 1.0)')
    parser.add_argument('--epsilon-end', type=float, default=0.01,
                       help='Final epsilon (default: 0.01)')
    parser.add_argument('--epsilon-decay', type=float, default=0.995,
                       help='Epsilon decay rate (default: 0.995)')

    # Saving
    parser.add_argument('--save-interval', type=int, default=50,
                       help='Save checkpoint every N episodes (default: 50)')

    args = parser.parse_args()

    # Build config
    config = {
        'num_agents': args.num_agents,
        'mode': args.mode,
        'render': not args.no_render,
        'episodes': args.episodes,
        'algorithm': args.algorithm,
        'curriculum': args.curriculum,
        'curiosity': args.curiosity,
        'curiosity_weight': args.curiosity_weight,
        'epsilon_start': args.epsilon_start,
        'epsilon_end': args.epsilon_end,
        'epsilon_decay': args.epsilon_decay,
        'save_interval': args.save_interval,
    }

    # Print configuration
    print("\n🔧 Configuration:")
    for key, value in config.items():
        print(f"   {key}: {value}")
    print()

    # Create trainer and start training
    trainer = UltimateTrainer(config)
    trainer.train()


if __name__ == '__main__':
    main()
