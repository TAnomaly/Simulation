#!/usr/bin/env python3
"""
🚶 WALKER TRAINING - DQN ile Basit Ama Etkili Eğitim
======================================================
2D walker'ı gerçekten yürümeyi öğretir!
"""

import numpy as np
import sys
import os
from simple_walker_env import WalkerEnv
from collections import deque
import time

# Try to import C++ DQN
try:
    import dqn_cpp
    HAS_DQN = True
except ImportError:
    HAS_DQN = False
    print("⚠️  C++ DQN bulunamadı, basit Q-learning kullanılıyor")


class SimpleQLearning:
    """Basit Q-learning eğer C++ DQN yoksa"""

    def __init__(self, state_dim, n_actions):
        self.state_dim = state_dim
        self.n_actions = n_actions
        self.epsilon = 1.0
        self.epsilon_decay = 0.995
        self.epsilon_min = 0.05

    def act(self, state):
        if np.random.random() < self.epsilon:
            return np.random.randint(0, self.n_actions)
        # Random for simple version
        return np.random.randint(0, self.n_actions)

    def remember(self, state, action, reward, next_state, done):
        pass  # Simple version doesn't learn

    def replay(self, batch_size):
        pass

    def save(self, path):
        pass


def train_walker(max_episodes: int = 500, visualize: bool = True):
    """Train the walker"""

    print("\n" + "="*70)
    print("🚶 WALKER TRAINING - BASIT AMA ETKİLİ")
    print("="*70)

    # Create environment
    env = WalkerEnv(render_mode='human' if visualize else None)
    print(f"✅ Environment oluşturuldu: 2D Bipedal Walker")

    # Create agent
    state_dim = 14  # Walker has 14-dim state
    n_actions = env.n_actions

    if HAS_DQN:
        print(f"🤖 DQN Agent oluşturuluyor (C++)...")
        agent = dqn_cpp.DQNAgent(
            state_dim=state_dim,
            n_actions=n_actions,
            learning_rate=0.0005,
            gamma=0.99,
            epsilon=1.0,
            epsilon_decay=0.995,
            epsilon_min=0.05
        )
        print("✅ DQN Agent hazır!")
    else:
        print("🎮 Basit Q-Learning kullanılıyor (öğrenmez ama demo için iyi)")
        agent = SimpleQLearning(state_dim, n_actions)

    # Training stats
    episode_rewards = deque(maxlen=100)
    episode_distances = deque(maxlen=100)
    best_distance = 0.0

    # Training loop
    print("\n" + "="*70)
    print("🏃 EĞİTİM BAŞLIYOR!")
    print("="*70)
    print(f"Maksimum Episode: {max_episodes}")
    print(f"Agent: {'DQN (C++)' if HAS_DQN else 'Random (Demo)'}")
    print(f"Görselleştirme: {'AÇIK' if visualize else 'KAPALI'}")
    print("="*70 + "\n")

    try:
        for episode in range(max_episodes):
            state = env.reset()
            done = False
            episode_reward = 0.0
            steps = 0

            while not done:
                # Get action
                action = agent.act(state)

                # Step
                next_state, reward, done, _, info = env.step(action)
                episode_reward += reward
                steps += 1

                # Learn
                if HAS_DQN:
                    agent.remember(state, action, reward, next_state, done)
                    if steps % 4 == 0:  # Train every 4 steps
                        agent.replay(batch_size=32)

                state = next_state

                # Render
                if visualize:
                    env.render()

            # Episode finished
            distance = info['distance']
            episode_rewards.append(episode_reward)
            episode_distances.append(distance)

            # Update epsilon
            if HAS_DQN:
                agent.epsilon = max(agent.epsilon_min, agent.epsilon * agent.epsilon_decay)

            # Print stats
            avg_reward = np.mean(episode_rewards) if episode_rewards else 0
            avg_distance = np.mean(episode_distances) if episode_distances else 0
            max_distance = np.max(episode_distances) if episode_distances else 0

            if distance > best_distance:
                best_distance = distance
                if HAS_DQN:
                    os.makedirs("models", exist_ok=True)
                    agent.save("models/best_walker.bin")
                    print(f"💾 Yeni rekor! Model kaydedildi: {best_distance:.2f}m")

            # Print every 10 episodes
            if (episode + 1) % 10 == 0:
                print(f"\n{'='*70}")
                print(f"📊 Episode {episode + 1}/{max_episodes}")
                print(f"{'='*70}")
                print(f"   Bu Episode:")
                print(f"      Distance: {distance:.2f}m")
                print(f"      Reward: {episode_reward:.2f}")
                print(f"      Steps: {steps}")
                print(f"   Son 100 Episode Ortalaması:")
                print(f"      Avg Distance: {avg_distance:.2f}m")
                print(f"      Avg Reward: {avg_reward:.2f}")
                print(f"   Rekorlar:")
                print(f"      Best Distance: {best_distance:.2f}m")
                if HAS_DQN:
                    print(f"   Epsilon: {agent.epsilon:.4f}")
                print(f"{'='*70}\n")

            # Check if solved
            if avg_distance > 50.0:
                print("\n" + "="*70)
                print("🎉 PROBLEM ÇÖZÜLDÜ!")
                print(f"Ortalama {avg_distance:.2f}m yürüyor!")
                print("="*70 + "\n")
                break

    except KeyboardInterrupt:
        print("\n\n⏸️  Eğitim kullanıcı tarafından durduruldu")

    finally:
        # Final summary
        print("\n" + "="*70)
        print("🏁 EĞİTİM BİTTİ")
        print("="*70)
        print(f"   Toplam Episode: {episode + 1}")
        print(f"   En İyi Distance: {best_distance:.2f}m")
        if episode_distances:
            print(f"   Ortalama Distance: {np.mean(episode_distances):.2f}m")
        if episode_rewards:
            print(f"   Ortalama Reward: {np.mean(episode_rewards):.2f}")
        print("="*70 + "\n")

        if HAS_DQN:
            os.makedirs("models", exist_ok=True)
            agent.save("models/final_walker.bin")
            print("💾 Final model kaydedildi: models/final_walker.bin\n")

        env.close()


if __name__ == '__main__':
    import argparse

    parser = argparse.ArgumentParser(description='🚶 Train Walker to Walk!')
    parser.add_argument('--episodes', type=int, default=500,
                       help='Maksimum episode sayısı (default: 500)')
    parser.add_argument('--no-render', action='store_true',
                       help='Görselleştirmeyi kapat (daha hızlı)')

    args = parser.parse_args()

    train_walker(
        max_episodes=args.episodes,
        visualize=not args.no_render
    )
