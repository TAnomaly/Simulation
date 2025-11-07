#!/usr/bin/env python3
"""
🎮 Interactive Multi-Agent Training
Features:
- Press 'A' to spawn new agent during training
- Press 'R' to remove last agent
- Press 'M' to cycle training mode
- Real-time console output
- Watch humanoids learn to walk!
"""

import sys
import numpy as np
import time

print("=" * 70)
print("🎮 INTERACTIVE MULTI-AGENT TRAINING")
print("=" * 70)

# Load modules
print("\n📦 Loading C++ DQN modules...")
import dqn_cpp
print("✅ DQN loaded!")

print("\n🌍 Loading environment...")
from enhanced_multi_agent_env import EnhancedMultiAgentEnv
print("✅ Environment loaded!")

# Create environment
print("\n🎮 Creating environment...")
env = EnhancedMultiAgentEnv(
    num_agents=2,
    render_mode='human',
    mode='competitive'
)
print(f"✅ Environment created!")
print(f"   Agents: {env.get_num_agents()}")
print(f"   Mode: {env.mode}")

# Get dimensions
state_dim = env.observation_space.shape[0]
action_dim = env.n_actions

print(f"\n📊 Environment Info:")
print(f"   State dimension: {state_dim}")
print(f"   Action dimension: {action_dim}")

# Create agents
print(f"\n🧠 Creating DQN Agents...")
agents = []
for i in range(2):
    agent = dqn_cpp.DQNAgent(state_dim, action_dim)
    agents.append(agent)
print(f"✅ {len(agents)} agents created!")

print("\n" + "=" * 70)
print("🎯 CONTROLS:")
print("=" * 70)
print("  🔹 A - Spawn new agent")
print("  🔹 R - Remove last agent")
print("  🔹 M - Cycle mode (competitive/cooperative/individual)")
print("  🔹 ESC - Quit training")
print("=" * 70)

print("\n🚀 Starting Training...")
print("   Watch the PyBullet window!")
print("   Humanoids will learn to walk over time.\n")

# Training parameters
epsilon = 1.0
epsilon_decay = 0.995
epsilon_min = 0.01
episode = 0
max_episodes = 1000

try:
    while episode < max_episodes:
        episode += 1

        # Check for keyboard input (spawn/remove agents)
        env.handle_keyboard_input()

        # Update agents list if changed
        current_num_agents = env.get_num_agents()
        while len(agents) < current_num_agents:
            # Need more agents
            agent = dqn_cpp.DQNAgent(state_dim, action_dim)
            agent.set_epsilon(epsilon)
            agents.append(agent)
            print(f"✨ New agent #{len(agents)} spawned!")

        while len(agents) > current_num_agents:
            # Remove excess agents
            agents.pop()
            print(f"❌ Agent removed. Now {len(agents)} agents.")

        # Reset environment
        observations = env.reset_all()

        # Episode stats
        episode_rewards = [0.0] * len(agents)
        episode_distances = [0.0] * len(agents)
        steps = 0
        max_steps = 1000

        # Set epsilon for all agents
        for agent in agents:
            agent.set_epsilon(epsilon)

        # Episode loop
        done = False
        while not done and steps < max_steps:
            # Check for keyboard during episode
            env.handle_keyboard_input()

            # Check if agent count changed
            current_num_agents = env.get_num_agents()
            if len(observations) != current_num_agents:
                # Agent list changed, reset episode
                break

            # Select actions (make sure we have enough actions)
            actions = []
            for i in range(min(len(agents), len(observations))):
                action = agents[i].act(observations[i].tolist())
                actions.append(action)

            # Step environment
            try:
                results = env.step_all(actions)
            except Exception as e:
                print(f"\n⚠️  Step error: {e}")
                break

            # Process results
            all_done = True
            for i, (obs, reward, terminated, truncated, info) in enumerate(results):
                if i >= len(agents):
                    break

                # Store experience
                agents[i].remember(
                    observations[i].tolist(),
                    actions[i],
                    reward,
                    obs.tolist(),
                    terminated
                )

                # Train every 4 steps
                if steps % 4 == 0:
                    agents[i].train_step()

                # Update stats
                episode_rewards[i] += reward
                episode_distances[i] = info['distance']
                observations[i] = obs

                if not terminated:
                    all_done = False

            if all_done:
                done = True

            steps += 1

            # Render
            env.render()

        # Episode complete
        avg_reward = np.mean(episode_rewards) if episode_rewards else 0.0
        avg_distance = np.mean(episode_distances) if episode_distances else 0.0
        max_distance = max(episode_distances) if episode_distances else 0.0

        # Get leaderboard
        leaderboard = env.get_leaderboard()
        winner_id = leaderboard[0]['agent_id'] if leaderboard else 0
        winner_dist = leaderboard[0]['distance'] if leaderboard else 0.0

        # Print episode summary
        print(f"\r📍 Ep {episode:4d} │ "
              f"Agents: {len(agents)} │ "
              f"Steps: {steps:4d} │ "
              f"Avg Reward: {avg_reward:7.2f} │ "
              f"Avg Dist: {avg_distance:5.2f}m │ "
              f"Max Dist: {max_distance:5.2f}m │ "
              f"🏆 Agent {winner_id}: {winner_dist:.2f}m │ "
              f"ε: {epsilon:.3f} │ "
              f"Mode: {env.mode[:4]}", end="")

        # Detailed stats every 10 episodes
        if episode % 10 == 0:
            print()  # New line
            print(f"   📊 Detailed Stats:")
            for i, (reward, dist) in enumerate(zip(episode_rewards, episode_distances)):
                print(f"      Agent {i}: Reward={reward:7.2f}, Distance={dist:5.2f}m")
            print()

        # Decay epsilon
        epsilon = max(epsilon_min, epsilon * epsilon_decay)

        # Save best agents every 50 episodes
        if episode % 50 == 0:
            print(f"\n💾 Saving checkpoint at episode {episode}...")
            for i, agent in enumerate(agents):
                agent.save(f"agent_{i}_ep{episode}.bin")
            print(f"✅ Saved!")

except KeyboardInterrupt:
    print("\n\n⚠️  Training interrupted by user")

finally:
    print("\n\n" + "=" * 70)
    print("✅ Training Complete!")
    print("=" * 70)

    print(f"\n📊 Final Stats:")
    print(f"   Episodes trained: {episode}")
    print(f"   Final agents: {len(agents)}")
    print(f"   Final mode: {env.mode}")

    # Final leaderboard
    leaderboard = env.get_leaderboard()
    if leaderboard:
        print(f"\n🏆 Final Leaderboard:")
        for i, entry in enumerate(leaderboard[:5]):
            print(f"   {i+1}. Agent {entry['agent_id']}: "
                  f"{entry['distance']:.2f}m "
                  f"(Reward: {entry['reward']:.1f})")

    # Save final models
    print(f"\n💾 Saving final models...")
    for i, agent in enumerate(agents):
        agent.save(f"final_agent_{i}.bin")
    print("✅ Saved!")

    env.close()
    print("\n🎉 Thanks for training! See you next time! 🚀\n")
