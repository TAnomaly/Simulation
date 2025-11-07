#!/usr/bin/env python3
"""
🎬 REAL-TIME Interactive Training
Watch humanoids move in real-time!

Controls:
- Mouse: Left-click + drag to rotate camera
- Mouse Wheel: Zoom in/out
- A: Spawn new humanoid
- R: Remove last humanoid
- M: Change mode
- SPACE: Pause/Resume
"""

import sys
import numpy as np
import time

print("=" * 70)
print("🎬 REAL-TIME HUMANOID TRAINING")
print("=" * 70)

# Load modules
print("\n📦 Loading modules...")
import dqn_cpp
from enhanced_multi_agent_env import EnhancedMultiAgentEnv
print("✅ Modules loaded!")

# Create environment
print("\n🎮 Creating environment...")
env = EnhancedMultiAgentEnv(
    num_agents=2,
    render_mode='human',
    mode='competitive'
)
print(f"✅ Environment ready!")

# Camera info
print("\n📷 Camera Controls:")
print("   🖱️  Left Click + Drag = Rotate camera")
print("   🖱️  Mouse Wheel = Zoom in/out")
print("   ⌨️  A = Spawn new humanoid")
print("   ⌨️  R = Remove last humanoid")
print("   ⌨️  M = Change mode")
print("=" * 70)

# Get dimensions
state_dim = env.observation_space.shape[0]
action_dim = env.n_actions

# Create agents
agents = []
for i in range(2):
    agent = dqn_cpp.DQNAgent(state_dim, action_dim)
    agents.append(agent)

print(f"\n🧠 {len(agents)} DQN agents created!")
print(f"\n🚀 Starting training...\n")

# Training parameters
epsilon = 1.0
epsilon_decay = 0.998
epsilon_min = 0.05
episode = 0
max_episodes = 1000
paused = False

try:
    while episode < max_episodes:
        episode += 1

        # Handle keyboard
        env.handle_keyboard_input()

        # Update agents list if changed
        current_num_agents = env.get_num_agents()
        while len(agents) < current_num_agents:
            agent = dqn_cpp.DQNAgent(state_dim, action_dim)
            agent.set_epsilon(epsilon)
            agents.append(agent)
            print(f"\n✨ Agent #{len(agents)} spawned!")

        while len(agents) > current_num_agents:
            agents.pop()
            print(f"\n❌ Agent removed. Now {len(agents)} agents.")

        # Reset environment
        observations = env.reset_all()

        # Episode stats
        episode_rewards = [0.0] * len(agents)
        steps = 0
        max_steps = 2000  # Longer episodes

        # Set epsilon
        for agent in agents:
            agent.set_epsilon(epsilon)

        # Episode loop
        done = False
        while not done and steps < max_steps:
            # Keyboard input
            env.handle_keyboard_input()

            # Check agent count change
            if len(observations) != env.get_num_agents():
                break

            # Select actions
            actions = []
            for i in range(min(len(agents), len(observations))):
                action = agents[i].act(observations[i].tolist())
                actions.append(action)

            # Step environment MULTIPLE TIMES per action (smoother movement)
            for _ in range(5):  # Apply same action 5 times
                try:
                    results = env.step_all(actions)

                    # Render EVERY frame for smooth visualization
                    env.render()

                    # Small delay for real-time viewing
                    time.sleep(0.001)  # 1ms delay = smooth 60+ FPS

                except Exception as e:
                    print(f"\n⚠️  Error: {e}")
                    done = True
                    break

                if done:
                    break

            # Process results (only once per action)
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

                # Train every 10 steps
                if steps % 10 == 0:
                    agents[i].train_step()

                # Update stats
                episode_rewards[i] += reward
                observations[i] = obs

                if not terminated:
                    all_done = False

            if all_done:
                done = True

            steps += 1

        # Episode summary
        avg_reward = np.mean(episode_rewards) if episode_rewards else 0.0

        # Get leaderboard
        leaderboard = env.get_leaderboard()

        # Print one-line status
        if leaderboard:
            leader = leaderboard[0]
            print(f"\r📍 Ep {episode:4d} │ "
                  f"Agents: {len(agents)} │ "
                  f"Steps: {steps:4d} │ "
                  f"🏆 Agent {leader['agent_id']}: {leader['distance']:.2f}m │ "
                  f"Reward: {avg_reward:7.2f} │ "
                  f"ε: {epsilon:.3f} │ "
                  f"Mode: {env.mode}", end="", flush=True)

        # Detailed stats every 20 episodes
        if episode % 20 == 0:
            print()  # New line
            print(f"\n   📊 Episode {episode} Stats:")
            for entry in leaderboard[:5]:
                print(f"      Agent {entry['agent_id']}: "
                      f"{entry['distance']:.2f}m, "
                      f"Reward: {entry['reward']:.1f}, "
                      f"Checkpoints: {entry['checkpoints']}")
            print()

        # Decay epsilon
        epsilon = max(epsilon_min, epsilon * epsilon_decay)

        # Save every 100 episodes
        if episode % 100 == 0:
            print(f"\n💾 Checkpoint at episode {episode}...")
            for i, agent in enumerate(agents):
                agent.save(f"agent_{i}_ep{episode}.bin")

except KeyboardInterrupt:
    print("\n\n⚠️  Training interrupted")

finally:
    print("\n\n" + "=" * 70)
    print("✅ Training Complete!")
    print("=" * 70)

    leaderboard = env.get_leaderboard()
    if leaderboard:
        print(f"\n🏆 Final Leaderboard:")
        for i, entry in enumerate(leaderboard[:5]):
            print(f"   {i+1}. Agent {entry['agent_id']}: "
                  f"{entry['distance']:.2f}m "
                  f"(Reward: {entry['reward']:.1f})")

    print(f"\n💾 Saving models...")
    for i, agent in enumerate(agents):
        agent.save(f"final_agent_{i}.bin")

    env.close()
    print("\n🎉 Thanks for training! 🚀\n")
