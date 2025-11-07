#include "editor_renderer.h"
#include "humanoid_env.h"
#include "dqn_agent.h"
#include <algorithm>
#include <chrono>
#include <iostream>
#include <iomanip>
#include <random>
#include <vector>
#include <cmath>

// Action discretization: map discrete action index to continuous actions
// Each joint has 3 options: {-1, 0, +1}
// Total discrete actions: 3^8 = 6561
class ActionMapper {
public:
  static constexpr int NUM_JOINTS = 8;
  static constexpr int BINS_PER_JOINT = 3;
  static constexpr int TOTAL_ACTIONS = 6561; // 3^8

  // Convert discrete action index to continuous joint actions
  static std::vector<float> index_to_actions(int action_index) {
    std::vector<float> actions(NUM_JOINTS);
    const float bins[BINS_PER_JOINT] = {-1.0f, 0.0f, 1.0f};

    int idx = action_index;
    for (int i = 0; i < NUM_JOINTS; ++i) {
      int bin = idx % BINS_PER_JOINT;
      actions[i] = bins[bin];
      idx /= BINS_PER_JOINT;
    }

    return actions;
  }
};

int main() {
  editor::EditorRenderer renderer;

  if (!renderer.init()) {
    std::cerr << "Failed to initialize renderer" << std::endl;
    return 1;
  }

  std::cout << "=== Hayat AI - Unity-Style Humanoid DQN Training ===" << std::endl;
  std::cout << "Controls:" << std::endl;
  std::cout << "  - Spawn Agent: Click button in editor panel" << std::endl;
  std::cout << "  - Clear All: Remove all agents" << std::endl;
  std::cout << "  - Pause/Resume: Control simulation" << std::endl;
  std::cout << "  - Right-Click + Drag: Orbit camera" << std::endl;
  std::cout << "  - Mouse Wheel: Zoom" << std::endl;
  std::cout << "  - Press 'S': Save model" << std::endl;
  std::cout << "  - Press 'L': Load model" << std::endl;
  std::cout << "=======================================" << std::endl;

  // Create shared DQN agent (all robots train same network)
  HumanoidEnv temp_env;
  int state_dim = temp_env.state_dim();
  int action_dim = ActionMapper::TOTAL_ACTIONS;

  std::cout << "Initializing DQN Agent..." << std::endl;
  std::cout << "  State dimension: " << state_dim << std::endl;
  std::cout << "  Action space: " << action_dim << " (3^8 discretized)" << std::endl;

  // Larger network for complex humanoid control
  DQNAgent dqn_agent(state_dim, action_dim,
                     {512, 512, 256},  // shared layers
                     {256, 128});       // stream layers

  std::cout << "  Network parameters: " << dqn_agent.policy_net.num_parameters() << std::endl;
  std::cout << "Ready to train!" << std::endl << std::endl;

  // Try loading existing model
  if (dqn_agent.load("best_humanoid.bin")) {
    std::cout << "✓ Loaded pre-trained model: best_humanoid.bin" << std::endl;
    std::cout << "  Epsilon: " << dqn_agent.epsilon << std::endl << std::endl;
  }

  // Training stats
  editor::TrainingStats stats;
  int total_episodes = 0;
  int total_steps = 0;
  float episode_reward_sum = 0.0f;
  int training_steps = 0;
  float total_loss = 0.0f;

  auto last_print = std::chrono::steady_clock::now();
  auto last_save = std::chrono::steady_clock::now();
  int frame_count = 0;

  // Main loop
  while (!renderer.should_close()) {
    renderer.poll_events();
    frame_count++;

    // Manual save/load
    if (IsKeyPressed(KEY_S)) {
      dqn_agent.save("best_humanoid.bin");
      std::cout << "✓ Model saved to best_humanoid.bin (Epsilon: "
                << dqn_agent.epsilon << ")" << std::endl;
    }
    if (IsKeyPressed(KEY_L)) {
      if (dqn_agent.load("best_humanoid.bin")) {
        std::cout << "✓ Model loaded from best_humanoid.bin" << std::endl;
      } else {
        std::cout << "✗ Failed to load model" << std::endl;
      }
    }

    // Simulation step (if not paused)
    if (!renderer.is_paused()) {
      float sim_speed = renderer.sim_speed();
      int steps_per_frame = static_cast<int>(sim_speed);

      for (int step = 0; step < steps_per_frame; ++step) {
        auto& agents = renderer.agents();

        // PARALLEL TRAINING: All agents use shared DQN
        for (auto& agent : agents) {
          if (!agent.is_active) continue;

          // DQN selects action (epsilon-greedy)
          int discrete_action = dqn_agent.act(agent.current_state);
          auto continuous_actions = ActionMapper::index_to_actions(discrete_action);

          // Step environment
          auto [next_state, reward, done] = agent.env.step(continuous_actions);

          // Store experience in replay buffer
          dqn_agent.remember(agent.current_state, discrete_action, reward, next_state, done);

          agent.current_state = next_state;
          agent.total_reward += reward;
          total_steps++;

          // Train DQN (if enough samples)
          if (dqn_agent.replay_buffer.can_sample(dqn_agent.batch_size)) {
            float loss = dqn_agent.train_step();
            total_loss += loss;
            training_steps++;
          }

          // Handle episode completion
          if (done) {
            episode_reward_sum += agent.total_reward;
            total_episodes++;

            stats.total_episodes = total_episodes;
            stats.total_steps = total_steps;
            stats.avg_reward = episode_reward_sum / total_episodes;
            stats.best_reward = std::max(stats.best_reward, agent.total_reward);
            stats.reward_history.push_back(agent.total_reward);

            // Keep history bounded
            if (stats.reward_history.size() > 1000) {
              stats.reward_history.erase(stats.reward_history.begin());
            }

            // Print stats periodically
            auto now = std::chrono::steady_clock::now();
            if (now - last_print > std::chrono::seconds(1)) {
              float avg_loss = training_steps > 0 ? total_loss / training_steps : 0.0f;
              std::cout << "Agent #" << agent.id
                        << " Ep " << agent.episode
                        << " | Reward: " << std::fixed << std::setprecision(1)
                        << agent.total_reward
                        << " | Dist: " << std::setprecision(2)
                        << agent.env.distance_traveled()
                        << "m | Steps: " << agent.env.steps()
                        << " | Avg: " << std::setprecision(2) << stats.avg_reward
                        << " | ε: " << std::setprecision(3) << dqn_agent.epsilon
                        << " | Loss: " << std::setprecision(4) << avg_loss
                        << std::endl;
              last_print = now;
              total_loss = 0.0f;
              training_steps = 0;
            }

            // Auto-save best model every 30 seconds
            if (now - last_save > std::chrono::seconds(30)) {
              if (agent.total_reward >= stats.best_reward * 0.9f) {
                dqn_agent.save("best_humanoid.bin");
                std::cout << "✓ Auto-saved model (Best: " << stats.best_reward << ")" << std::endl;
              }
              last_save = now;
            }

            // Decay epsilon after each episode
            dqn_agent.decay_epsilon();

            // Reset agent
            agent.episode++;
            agent.total_reward = 0.0f;
            agent.current_state = agent.env.reset();
          }
        }
      }
    }

    // Update renderer stats
    renderer.update_stats(stats);

    // Render
    renderer.begin_frame();
    renderer.draw_scene();
    renderer.end_frame();
  }

  renderer.shutdown();

  // Final save
  dqn_agent.save("best_humanoid.bin");

  std::cout << "\n=== Training Summary ===" << std::endl;
  std::cout << "  Total Episodes: " << total_episodes << std::endl;
  std::cout << "  Total Steps: " << total_steps << std::endl;
  std::cout << "  Average Reward: " << std::fixed << std::setprecision(2)
            << stats.avg_reward << std::endl;
  std::cout << "  Best Reward: " << std::setprecision(2)
            << stats.best_reward << std::endl;
  std::cout << "  Final Epsilon: " << std::setprecision(3)
            << dqn_agent.epsilon << std::endl;
  std::cout << "  Model saved to: best_humanoid.bin" << std::endl;

  return 0;
}
