#!/usr/bin/env python3
"""
👁️ VISUAL Training - See Every Movement!
Watch humanoids move, fall, learn in REAL-TIME!

Camera Controls (IN PYBULLET WINDOW):
🖱️ Right Mouse Button + Drag = Rotate camera
🖱️ Mouse Wheel = Zoom in/out
🖱️ Middle Mouse Button + Drag = Pan camera
🖱️ Ctrl + Left Mouse = Zoom

Keyboard:
⌨️ A = Spawn humanoid
⌨️ R = Remove humanoid
⌨️ M = Change mode
"""

import sys
import numpy as np
import time

print("=" * 70)
print("👁️ VISUAL HUMANOID TRAINING")
print("=" * 70)

# Load modules
print("\n📦 Loading...")
import dqn_cpp
from enhanced_multi_agent_env import EnhancedMultiAgentEnv
print("✅ Ready!")

# Create environment
env = EnhancedMultiAgentEnv(
    num_agents=2,
    render_mode='human',
    mode='competitive'
)

print("\n📷 CAMERA CONTROLS (in PyBullet window):")
print("   🖱️ RIGHT MOUSE + Drag = Rotate")
print("   🖱️ WHEEL = Zoom")
print("   🖱️ MIDDLE MOUSE + Drag = Pan")
print("\n⌨️ KEYBOARD:")
print("   A = Spawn agent")
print("   R = Remove agent")
print("   M = Change mode")
print("=" * 70)

# Get dimensions
state_dim = 60
action_dim = 11

# Create agents
agents = []
for i in range(2):
    agent = dqn_cpp.DQNAgent(state_dim, action_dim)
    agents.append(agent)

print(f"\n🚀 Training started!\n")

# Parameters
epsilon = 1.0
episode = 0

try:
    while True:
        episode += 1

        # Update agent list
        current_num = env.get_num_agents()
        while len(agents) < current_num:
            agent = dqn_cpp.DQNAgent(state_dim, action_dim)
            agent.set_epsilon(epsilon)
            agents.append(agent)
            print(f"\n✨ Agent #{len(agents)} added!")

        while len(agents) > current_num:
            agents.pop()
            print(f"\n❌ Agent removed")

        # Reset
        observations = env.reset_all()

        episode_rewards = [0.0] * len(agents)
        steps = 0
        max_steps = 3000  # Longer episodes

        # Set epsilon
        for agent in agents:
            agent.set_epsilon(epsilon)

        # Episode loop
        done = False
        any_fallen = False

        while not done and steps < max_steps:
            # Keyboard
            env.handle_keyboard_input()

            # Check agent count
            if len(observations) != env.get_num_agents():
                break

            # Actions
            actions = []
            for i in range(min(len(agents), len(observations))):
                action = agents[i].act(observations[i].tolist())
                actions.append(action)

            # Apply action MULTIPLE times for smooth visualization
            for micro_step in range(8):  # 8 physics steps per action
                try:
                    results = env.step_all(actions)

                    # Render EVERY frame
                    env.render()

                    # SLOWER for better visibility
                    time.sleep(0.005)  # 5ms = ~120 FPS but smooth

                    # Check if any agent fell THIS frame
                    for i, (obs, reward, terminated, truncated, info) in enumerate(results):
                        if terminated and not any_fallen:
                            any_fallen = True
                            print(f"\n💥 Agent {info['agent_id']} fell at step {steps}! (Height: {info['height']:.2f}m)")

                except Exception as e:
                    done = True
                    break

            # If someone fell, PAUSE briefly so you can see it
            if any_fallen:
                print("⏸️  Pausing 1 second to show fall...")
                for _ in range(20):  # 1 second pause
                    env.render()
                    time.sleep(0.05)
                any_fallen = False  # Reset for next fall

            # Process results (once per action)
            all_done = True
            for i, (obs, reward, terminated, truncated, info) in enumerate(results):
                if i >= len(agents):
                    break

                # Store
                agents[i].remember(
                    observations[i].tolist(),
                    actions[i],
                    reward,
                    obs.tolist(),
                    terminated
                )

                # Train every 20 steps
                if steps % 20 == 0:
                    agents[i].train_step()

                episode_rewards[i] += reward
                observations[i] = obs

                if not terminated:
                    all_done = False

            if all_done:
                done = True

            steps += 1

        # Episode summary
        leaderboard = env.get_leaderboard()

        if leaderboard:
            leader = leaderboard[0]
            avg_reward = np.mean(episode_rewards) if episode_rewards else 0

            print(f"\r📍 Episode {episode:4d} │ "
                  f"Agents: {len(agents)} │ "
                  f"Steps: {steps:4d} │ "
                  f"🏆 #{leader['agent_id']}: {leader['distance']:.2f}m │ "
                  f"Reward: {avg_reward:6.1f} │ "
                  f"ε: {epsilon:.3f}", flush=True)

        # Detailed stats every 10 episodes
        if episode % 10 == 0:
            print(f"\n   📊 Episode {episode} Stats:")
            for entry in leaderboard[:5]:
                print(f"      Agent {entry['agent_id']}: "
                      f"Dist={entry['distance']:.2f}m, "
                      f"Reward={entry['reward']:.1f}, "
                      f"CP={entry['checkpoints']}")
            print()

        # Decay epsilon slowly
        epsilon = max(0.05, epsilon * 0.998)

        # Save periodically
        if episode % 50 == 0:
            print(f"\n💾 Saving checkpoint...")
            for i, agent in enumerate(agents):
                agent.save(f"visual_agent_{i}_ep{episode}.bin")

except KeyboardInterrupt:
    print("\n\n⚠️ Training stopped by user")

finally:
    print("\n" + "=" * 70)
    print("✅ Training Complete!")
    print("=" * 70)

    leaderboard = env.get_leaderboard()
    if leaderboard:
        print(f"\n🏆 Final Leaderboard:")
        for i, entry in enumerate(leaderboard[:5]):
            print(f"   {i+1}. Agent {entry['agent_id']}: "
                  f"{entry['distance']:.2f}m "
                  f"(Reward: {entry['reward']:.1f})")

    print(f"\n💾 Saving final models...")
    for i, agent in enumerate(agents):
        agent.save(f"visual_final_agent_{i}.bin")

    env.close()
    print("\n🎉 Thanks for watching! 🚀\n")
