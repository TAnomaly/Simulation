#pragma once

#include "humanoid_env.h"
#include <raylib.h>
#include <vector>
#include <memory>

// Forward declare raygui (implementation in raygui.cpp)
extern "C" {
#include "raygui.h"
}

namespace editor {

struct AgentInstance {
  int id;
  HumanoidEnv env;
  std::vector<float> current_state;
  float total_reward{0.0f};
  int episode{1};
  bool is_active{true};
  Color color{255, 255, 255, 255};

  AgentInstance(int agent_id) : id(agent_id), env() {
    current_state = env.reset();
    // Random color for each agent
    color = Color{
      static_cast<unsigned char>(100 + rand() % 156),
      static_cast<unsigned char>(100 + rand() % 156),
      static_cast<unsigned char>(100 + rand() % 156),
      255
    };
  }
};

struct TrainingStats {
  float avg_reward{0.0f};
  float best_reward{-1e9f};
  int total_episodes{0};
  int total_steps{0};
  std::vector<float> reward_history;
};

class EditorRenderer {
public:
  bool headless{false};

  bool init();
  void shutdown();
  void poll_events();
  bool should_close() const;
  void begin_frame();
  void end_frame();
  void draw_scene();
  void update_camera();

  // Agent management (Unity-like)
  void spawn_agent();
  void remove_agent(int id);
  void clear_all_agents();
  int agent_count() const { return static_cast<int>(agents_.size()); }
  std::vector<AgentInstance>& agents() { return agents_; }

  // UI state
  void update_stats(const TrainingStats& stats);

  // Editor controls
  bool is_paused() const { return is_paused_; }
  void toggle_pause() { is_paused_ = !is_paused_; }
  float sim_speed() const { return sim_speed_; }

private:
  static constexpr int screen_width = 1600;
  static constexpr int screen_height = 900;

  Camera3D camera_{};
  std::vector<AgentInstance> agents_;
  TrainingStats stats_;

  // UI state
  bool show_editor_panel_{true};
  bool show_stats_panel_{true};
  bool is_paused_{false};
  float sim_speed_{1.0f};
  int selected_agent_{-1};

  // Camera controls
  float camera_distance_{12.0f};
  float camera_angle_{0.0f};
  float camera_height_{6.0f};
  Vector3 camera_target_{0.0f, 1.0f, 0.0f};

  // UI methods
  void draw_editor_panel();
  void draw_stats_panel();
  void draw_humanoid(const AgentInstance& agent, const Vector3& offset);
  void draw_ground_grid();
  void draw_skeleton_line(Vector3 start, Vector3 end, Color color);
};

} // namespace editor
