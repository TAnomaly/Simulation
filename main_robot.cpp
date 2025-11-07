#include "dqn_agent.h"
#include "robot_env.h"
#include "robot_renderer.h"
#include "stats.h"
#include <algorithm>
#include <cerrno>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <deque>
#include <filesystem>
#include <iomanip>
#include <iostream>
#include <limits>

int main() {
  robot_renderer::RobotRenderer renderer;
  if (!renderer.init()) {
    std::cerr << "Failed to initialise renderer" << std::endl;
    return 1;
  }

  int max_frames_headless = 512;
  if (const char *env_limit = std::getenv("HAYAT_HEADLESS_MAX_FRAMES")) {
    errno = 0;
    char *end = nullptr;
    long parsed = std::strtol(env_limit, &end, 10);
    if (end != env_limit && errno == 0) {
      if (parsed <= 0) {
        max_frames_headless = std::numeric_limits<int>::max();
      } else {
        parsed = std::clamp(parsed, 1l,
                            static_cast<long>(std::numeric_limits<int>::max()));
        max_frames_headless = static_cast<int>(parsed);
      }
    } else {
      std::cerr << "Ignoring invalid HAYAT_HEADLESS_MAX_FRAMES value: "
                << env_limit << std::endl;
    }
  }

  if (renderer.headless) {
    if (max_frames_headless == std::numeric_limits<int>::max()) {
      std::cout << "Renderer running in headless mode; no frame limit."
                << std::endl;
    } else {
      std::cout << "Renderer running in headless mode; limiting execution to "
                << max_frames_headless << " frames." << std::endl;
    }
  }

  RobotWalkingEnv env;

  // Frame stacking for better temporal information
  constexpr int history_len = 4;
  std::vector<float> zero_state(env.state_dim(), 0.0f);
  std::deque<std::vector<float>> state_history;

  auto make_stacked = [&](const std::deque<std::vector<float>> &hist) {
    std::vector<float> stacked;
    stacked.reserve(env.state_dim() * history_len);
    for (const auto &h : hist)
      stacked.insert(stacked.end(), h.begin(), h.end());
    return stacked;
  };

  auto reset_history = [&](const std::vector<float> &first_state) {
    state_history.clear();
    for (int i = 0; i < history_len - 1; ++i)
      state_history.push_back(zero_state);
    state_history.push_back(first_state);
  };

  auto raw_state = env.reset();
  reset_history(raw_state);
  auto state = make_stacked(state_history);

  // Create DQN agent for robot walking
  DQNAgent agent(static_cast<int>(state.size()), env.action_space());
  RunningStats stats;
  float episode_reward = 0.0f;
  int episode_steps = 0;
  int episode = 1;
  float best_checkpoint_reward = -1e9f;

  const std::filesystem::path checkpointDir = "build/checkpoints";
  const std::filesystem::path checkpointPath =
      checkpointDir / "dqn_robot_walking.bin";
  std::error_code ec;
  std::filesystem::create_directories(checkpointDir, ec);

  if (std::filesystem::exists(checkpointPath)) {
    if (agent.load(checkpointPath.string().c_str())) {
      std::cout << "Loaded checkpoint from " << checkpointPath << std::endl;
    } else {
      std::cout << "Failed to load checkpoint, starting fresh." << std::endl;
    }
  }

  const int warmup_steps = 5000;
  std::cout << "Starting warmup loop with " << warmup_steps << " steps..."
            << std::endl;

  // Render during warmup so user sees something immediately
  renderer.poll_events();

  for (int i = 0; i < warmup_steps; ++i) {
    int action = std::rand() % env.action_space();
    auto [next_raw, reward, done] = env.step(action);
    state_history.push_back(next_raw);
    if (state_history.size() > static_cast<size_t>(history_len))
      state_history.pop_front();
    auto next_state = make_stacked(state_history);

    agent.remember(state, action, reward, next_state, done);
    state = std::move(next_state);
    if (done) {
      raw_state = env.reset();
      reset_history(raw_state);
      state = make_stacked(state_history);
    }

    // Render every 30 steps during warmup
    if (!renderer.headless && i % 30 == 0) {
      renderer.begin_frame();
      renderer.draw_scene(env);
      renderer.end_frame();
      renderer.poll_events();
      if (renderer.should_close()) {
        break;
      }
    }

    if ((i + 1) % 1000 == 0) {
      std::cout << "Warmup progress: " << (i + 1) << "/" << warmup_steps
                << std::endl;
    }
  }

  std::cout << "Warmup completed!" << std::endl;
  agent.flush_n_step_buffer();
  raw_state = env.reset();
  reset_history(raw_state);
  state = make_stacked(state_history);
  auto last_print = std::chrono::steady_clock::now();
  int frame_count = 0;

  std::cout << "Starting main render loop..." << std::endl;

  while (!renderer.should_close()) {
    if (renderer.headless && frame_count >= max_frames_headless)
      break;

    renderer.poll_events();

    const int steps_per_frame = renderer.headless ? 20 : 1;
    const int train_passes = renderer.headless ? 10 : 2;

    for (int i = 0; i < steps_per_frame; ++i) {
      int action = agent.act(state);
      auto [next_raw, reward, done] = env.step(action);

      state_history.push_back(next_raw);
      if (state_history.size() > static_cast<size_t>(history_len))
        state_history.pop_front();
      auto next_state = make_stacked(state_history);

      agent.remember(state, action, reward, next_state, done);
      for (int t = 0; t < train_passes; ++t)
        agent.train_step();
      agent.decay_epsilon();

      state = next_state;
      episode_reward += reward;
      episode_steps++;

      renderer.update_hud(robot_renderer::HUDStats{
          episode, episode_reward, env.distance_to_goal(),
          agent.epsilon, stats.avg_reward(), env.robot().energy,
          episode_steps});

      if (done) {
        stats.add(episode_reward, env.distance_to_goal());
        agent.flush_n_step_buffer();

        if (episode_reward > best_checkpoint_reward) {
          best_checkpoint_reward = episode_reward;
          if (agent.save(checkpointPath.string().c_str())) {
            std::cout << "Saved checkpoint after episode " << episode
                      << " (reward " << std::fixed << std::setprecision(2)
                      << episode_reward << ")" << std::endl;
          }
        }

        auto now = std::chrono::steady_clock::now();
        if (now - last_print > std::chrono::seconds(1)) {
          std::cout << "Episode " << std::setw(4) << episode << " | Reward "
                    << std::setw(8) << std::fixed << std::setprecision(2)
                    << episode_reward << " | Steps " << std::setw(4)
                    << episode_steps << " | Distance " << std::setw(6)
                    << std::setprecision(2) << env.distance_to_goal()
                    << " | Goal: " << (env.is_goal_reached() ? "YES" : "NO ")
                    << " | AvgReward " << std::setw(7)
                    << std::setprecision(2) << stats.avg_reward() << " | Eps "
                    << std::setprecision(3) << agent.epsilon << std::endl;
          last_print = now;
        }

        episode++;
        episode_reward = 0.0f;
        episode_steps = 0;
        raw_state = env.reset();
        reset_history(raw_state);
        state = make_stacked(state_history);
        break;
      }
    }

    renderer.begin_frame();
    renderer.draw_scene(env);
    renderer.end_frame();
    ++frame_count;
  }

  const bool was_headless = renderer.headless;
  agent.flush_n_step_buffer();
  renderer.shutdown();

  if (was_headless) {
    std::cout << "Headless run completed after " << frame_count << " frames."
              << std::endl;
  }

  return 0;
}
