#!/usr/bin/env python3
"""
🚶 WALKER TRAINING - Hızlı Terminal Versiyonu
===============================================
DQN ile gerçekten yürümeyi öğrenir!
"""

import numpy as np
import os
from simple_walker_terminal import WalkerEnv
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
        # Simple version: random
        return np.random.randint(0, self.n_actions)

    def remember(self, state, action, reward, next_state, done):
        pass

    def replay(self, batch_size):
        pass

    def save(self, path):
        pass


def train_walker(max_episodes: int = 500):
    """Train the walker - FAST!"""

    print("\n" + "="*80)
    print("🚶 WALKER TRAINING - HIZLI VE ETKİLİ")
    print("="*80)

    # Create environment
    env = WalkerEnv()
    print(f"✅ Environment: 2D Bipedal Walker (Terminal mode)")

    # Create agent
    state_dim = 14
    n_actions = env.n_actions

    if HAS_DQN:
        print(f"🤖 DQN Agent (C++) oluşturuluyor...")
        agent = dqn_cpp.DQNAgent(
            state_dim=state_dim,
            n_actions=n_actions,
            learning_rate=0.0005,
            gamma=0.99,
            epsilon=1.0,
            epsilon_decay=0.995,
            epsilon_min=0.05
        )
        print("✅ DQN Agent hazır! Gerçekten öğrenecek!")
    else:
        print("🎮 Random Agent kullanılıyor (öğrenmez ama demo için iyi)")
        agent = SimpleQLearning(state_dim, n_actions)

    # Training stats
    episode_rewards = deque(maxlen=100)
    episode_distances = deque(maxlen=100)
    best_distance = 0.0
    start_time = time.time()

    print("\n" + "="*80)
    print("🏃 EĞİTİM BAŞLIYOR!")
    print("="*80)
    print(f"Maksimum Episode: {max_episodes}")
    print(f"Agent: {'DQN (C++) - Öğrenir!' if HAS_DQN else 'Random - Sadece Demo'}")
    print("="*80 + "\n")

    try:
        for episode in range(max_episodes):
            state = env.reset()
            done = False
            episode_reward = 0.0
            steps = 0

            # Episode loop
            while not done:
                action = agent.act(state)
                next_state, reward, done, _, info = env.step(action)
                episode_reward += reward
                steps += 1

                # Learn
                if HAS_DQN:
                    agent.remember(state, action, reward, next_state, done)
                    if steps % 4 == 0:
                        agent.replay(batch_size=32)

                state = next_state

                # ASCII render every 10 steps
                if steps % 10 == 0:
                    env.render_ascii()

            # Episode finished
            print()  # New line after ASCII art
            distance = info['distance']
            episode_rewards.append(episode_reward)
            episode_distances.append(distance)

            # Update epsilon
            if HAS_DQN:
                agent.epsilon = max(agent.epsilon_min, agent.epsilon * agent.epsilon_decay)

            # Stats
            avg_reward = np.mean(episode_rewards) if episode_rewards else 0
            avg_distance = np.mean(episode_distances) if episode_distances else 0
            max_distance = np.max(episode_distances) if episode_distances else 0

            # Save best model
            if distance > best_distance:
                best_distance = distance
                if HAS_DQN:
                    os.makedirs("models", exist_ok=True)
                    agent.save("models/best_walker.bin")
                    print(f"💾 YENİ REKOR! {best_distance:.2f}m - Model kaydedildi")

            # Print stats every episode
            elapsed = time.time() - start_time
            eps_per_sec = (episode + 1) / elapsed

            status_icon = "🚶" if distance > 1.0 else "💥"
            print(f"{status_icon} Ep {episode+1:3d}/{max_episodes} | "
                  f"Dist: {distance:5.2f}m | "
                  f"Reward: {episode_reward:6.1f} | "
                  f"Steps: {steps:3d} | "
                  f"Avg(100): {avg_distance:5.2f}m | "
                  f"Best: {best_distance:5.2f}m | "
                  f"Speed: {eps_per_sec:.1f}ep/s" +
                  (f" | ε:{agent.epsilon:.3f}" if HAS_DQN else ""))

            # Milestone messages
            if avg_distance > 5.0 and (episode > 100):
                if not hasattr(train_walker, 'milestone_5'):
                    train_walker.milestone_5 = True
                    print("\n🎉 İLERLEME! Ortalama 5m+ yürüyor!\n")

            if avg_distance > 10.0:
                if not hasattr(train_walker, 'milestone_10'):
                    train_walker.milestone_10 = True
                    print("\n🎉 HARIKA! Ortalama 10m+ yürüyor!\n")

            if avg_distance > 20.0:
                if not hasattr(train_walker, 'milestone_20'):
                    train_walker.milestone_20 = True
                    print("\n🎉 MÜKEMMEl! Ortalama 20m+ yürüyor!\n")

            # Check if solved
            if avg_distance > 30.0:
                print("\n" + "="*80)
                print("🏆 PROBLEM ÇÖZÜLDÜ! Walker yürümeyi öğrendi!")
                print(f"Ortalama {avg_distance:.2f}m yürüyor!")
                print("="*80 + "\n")
                break

    except KeyboardInterrupt:
        print("\n\n⏸️  Eğitim kullanıcı tarafından durduruldu")

    finally:
        # Final summary
        elapsed = time.time() - start_time
        print("\n" + "="*80)
        print("🏁 EĞİTİM SONUÇLARI")
        print("="*80)
        print(f"   Toplam Episode: {episode + 1}")
        print(f"   Toplam Süre: {elapsed/60:.1f} dakika")
        print(f"   Hız: {(episode+1)/elapsed:.2f} episode/saniye")
        print(f"\n   En İyi Distance: {best_distance:.2f}m")
        if episode_distances:
            print(f"   Ortalama Distance (son 100): {np.mean(episode_distances):.2f}m")
            print(f"   Max Distance: {max(episode_distances):.2f}m")
        if episode_rewards:
            print(f"   Ortalama Reward (son 100): {np.mean(episode_rewards):.2f}")
        print("="*80 + "\n")

        if HAS_DQN:
            os.makedirs("models", exist_ok=True)
            agent.save("models/final_walker.bin")
            print("💾 Final model kaydedildi: models/final_walker.bin\n")


if __name__ == '__main__':
    import argparse

    parser = argparse.ArgumentParser(description='🚶 Train Walker - Hızlı!')
    parser.add_argument('--episodes', type=int, default=500,
                       help='Episode sayısı (default: 500)')

    args = parser.parse_args()

    train_walker(max_episodes=args.episodes)
