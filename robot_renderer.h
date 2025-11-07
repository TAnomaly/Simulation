#pragma once

#include "robot_env.h"
#include <raylib.h>
#include <vector>

namespace robot_renderer {

struct HUDStats {
  int episode{0};
  float reward{0.0f};
  float distance_to_goal{0.0f};
  float epsilon{0.0f};
  float avg_reward{0.0f};
  float energy{100.0f};
  int steps{0};
};

class RobotRenderer {
public:
  bool headless{false};

  bool init();
  void shutdown();
  void poll_events();
  bool should_close() const;
  void begin_frame();
  void end_frame();
  void draw_scene(const RobotWalkingEnv &env);
  void update_hud(const HUDStats &stats);
  void update_camera(const RobotWalkingEnv &env);

private:
  static constexpr int screen_width = 1280;
  static constexpr int screen_height = 720;

  Camera3D camera_{};
  Model robot_model_{};
  Model tree_model_{};
  bool models_loaded_{false};

  HUDStats hud_stats_{};
  double last_title_update_{0.0};
  float delta_time_{0.016f};
  float camera_distance_{15.0f};
  float camera_angle_{0.0f};

  void load_models();
  void draw_grid(const RobotWalkingEnv &env);
  void draw_robot(const RobotWalkingEnv &env);
  void draw_goal(const RobotWalkingEnv &env);
  void draw_obstacles(const RobotWalkingEnv &env);
  void draw_hud();
  void setup_lighting();
};

} // namespace robot_renderer
