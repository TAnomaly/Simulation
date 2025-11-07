#!/usr/bin/env python3
"""Simple training test to verify everything works"""

import sys
import numpy as np

print("=" * 60)
print("🚀 Simple Training Test")
print("=" * 60)

# Import C++ modules
print("\n📦 Loading C++ modules...")
import dqn_cpp
import advanced_dqn_cpp
print("✅ C++ modules loaded!")

# Import environment
print("\n🌍 Loading environment...")
from enhanced_multi_agent_env import EnhancedMultiAgentEnv
print("✅ Environment loaded!")

# Create environment
print("\n🎮 Creating environment...")
env = EnhancedMultiAgentEnv(num_agents=2, render_mode='human', mode='competitive')
print(f"✅ Environment created! {env.get_num_agents()} agents")

# Create agents
print("\n🧠 Creating DQN agents...")
state_dim = env.observation_space.shape[0]
action_dim = env.n_actions
print(f"   State dim: {state_dim}, Action dim: {action_dim}")

agents = []
for i in range(2):
    agent = dqn_cpp.DQNAgent(state_dim, action_dim)
    agents.append(agent)
    print(f"   Agent {i} created!")

# Training loop
print("\n" + "=" * 60)
print("🎯 Starting Training (3 episodes)")
print("=" * 60)

for episode in range(3):
    print(f"\n📍 Episode {episode + 1}/3")

    # Reset
    observations = env.reset_all()
    print(f"   Environment reset, {len(observations)} observations")

    episode_rewards = [0.0, 0.0]
    steps = 0
    max_steps = 500

    # Episode loop
    done = False
    while not done and steps < max_steps:
        # Select actions
        actions = []
        for i, agent in enumerate(agents):
            action = agent.act(observations[i].tolist())
            actions.append(action)

        # Step environment
        results = env.step_all(actions)

        # Process results
        all_done = True
        for i, (obs, reward, terminated, truncated, info) in enumerate(results):
            # Store experience
            agents[i].remember(
                observations[i].tolist(),
                actions[i],
                reward,
                obs.tolist(),
                terminated
            )

            # Train
            if steps % 4 == 0:
                agents[i].train_step()

            episode_rewards[i] += reward
            observations[i] = obs

            if not terminated:
                all_done = False

        if all_done:
            done = True

        steps += 1

        # Render
        env.render()

    # Episode summary
    avg_reward = np.mean(episode_rewards)
    print(f"   ✅ Episode complete!")
    print(f"      Steps: {steps}")
    print(f"      Avg Reward: {avg_reward:.2f}")
    print(f"      Agent 0: {episode_rewards[0]:.2f}")
    print(f"      Agent 1: {episode_rewards[1]:.2f}")

print("\n" + "=" * 60)
print("✅ Training Test Complete!")
print("=" * 60)

env.close()
print("\n🎉 All systems working!")
