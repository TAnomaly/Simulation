#!/usr/bin/env python3
"""
⚡ FAST TRAINING - Enhanced Visuals + Arrow Key Camera!

🎮 CONTROLS:
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
📷 Camera (Arrow Keys):
   ⬅️➡️  = Rotate camera
   ⬆️⬇️  = Tilt camera
   + -   = Zoom in/out

🤖 Agents:
   A = Spawn new agent
   R = Remove agent
   M = Change mode
   F = Follow leader

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

Features:
✅ 2x FASTER physics (480 Hz)
✅ VIBRANT neon colors
✅ Arrow key camera controls
✅ Smooth movements
✅ Real-time stats
✅ Beautiful grid and markers
"""

import sys
import numpy as np
import time

print("=" * 70)
print("⚡ FAST TRAINING - Enhanced Visuals!")
print("=" * 70)

# Load modules
print("\n📦 Loading...")
import dqn_cpp
from enhanced_multi_agent_env import EnhancedMultiAgentEnv
print("✅ Ready!")

# Create environment with FAST settings
env = EnhancedMultiAgentEnv(
    num_agents=3,
    render_mode='human',
    mode='competitive'
)

print("\n🎮 CONTROLS:")
print("=" * 70)
print("📷 Camera:")
print("   ⬅️➡️⬆️⬇️  = Rotate/Tilt camera")
print("   + -      = Zoom in/out")
print("\n🤖 Agents:")
print("   A = Spawn agent")
print("   R = Remove agent")
print("   M = Change mode (competitive/cooperative/individual)")
print("   F = Follow leader")
print("=" * 70)

# Get dimensions
state_dim = 60
action_dim = 11

# Create agents
agents = []
for i in range(3):
    agent = dqn_cpp.DQNAgent(state_dim, action_dim)
    agents.append(agent)

print(f"\n🚀 Starting FAST training!\n")
print("💡 TIP: Use arrow keys to adjust camera while training!")
print("📖 Full keymap: see KEYMAPS.md\n")

# Parameters
epsilon = 1.0
episode = 0

try:
    while True:
        episode += 1

        # Handle keyboard (including camera controls!)
        env.handle_keyboard_input()

        # Update agent list
        current_num = env.get_num_agents()
        while len(agents) < current_num:
            agent = dqn_cpp.DQNAgent(state_dim, action_dim)
            agent.set_epsilon(epsilon)
            agents.append(agent)
            print(f"\n✨ Agent #{len(agents)} spawned!")

        while len(agents) > current_num:
            agents.pop()
            print(f"\n❌ Agent removed")

        # Reset
        observations = env.reset_all()

        episode_rewards = [0.0] * len(agents)
        steps = 0
        max_steps = 2000

        # Set epsilon
        for agent in agents:
            agent.set_epsilon(epsilon)

        # Episode loop
        done = False

        while not done and steps < max_steps:
            # ALWAYS handle keyboard for camera controls!
            env.handle_keyboard_input()

            # Check agent count
            if len(observations) != env.get_num_agents():
                break

            # Actions
            actions = []
            for i in range(min(len(agents), len(observations))):
                action = agents[i].act(observations[i].tolist())
                actions.append(action)

            # FAST: Apply action 3 times for smooth but quick movement
            for micro_step in range(3):
                try:
                    results = env.step_all(actions)

                    # Render every frame
                    env.render()

                    # Small delay for visibility (1ms = very fast but visible)
                    time.sleep(0.001)

                except Exception as e:
                    done = True
                    break

            # Process results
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

                # Train frequently
                if steps % 10 == 0:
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

            print(f"\r📍 Ep {episode:4d} │ "
                  f"Agents: {len(agents)} │ "
                  f"Steps: {steps:4d} │ "
                  f"🏆 #{leader['agent_id']}: {leader['distance']:.2f}m │ "
                  f"Reward: {avg_reward:6.1f} │ "
                  f"ε: {epsilon:.3f} │ "
                  f"Mode: {env.mode}", flush=True)

        # Detailed stats every 20 episodes
        if episode % 20 == 0:
            print(f"\n   📊 Episode {episode} Stats:")
            for entry in leaderboard[:5]:
                print(f"      Agent {entry['agent_id']}: "
                      f"Dist={entry['distance']:.2f}m, "
                      f"Reward={entry['reward']:.1f}, "
                      f"CP={entry['checkpoints']}")
            print()

        # Decay epsilon
        epsilon = max(0.05, epsilon * 0.998)

        # Save periodically
        if episode % 100 == 0:
            print(f"\n💾 Saving checkpoint...")
            for i, agent in enumerate(agents):
                agent.save(f"fast_agent_{i}_ep{episode}.bin")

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
        agent.save(f"fast_final_agent_{i}.bin")

    env.close()
    print("\n🎉 Thanks for training! 🚀\n")
    print("💡 Check KEYMAPS.md for full control reference!")
