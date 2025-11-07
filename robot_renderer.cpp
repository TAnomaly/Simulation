#include "robot_renderer.h"
#include <raymath.h>
#include <cmath>
#include <iomanip>
#include <sstream>

namespace robot_renderer {

bool RobotRenderer::init() {
  SetConfigFlags(FLAG_WINDOW_RESIZABLE | FLAG_VSYNC_HINT | FLAG_MSAA_4X_HINT);
  InitWindow(screen_width, screen_height, "Robot Walking AI - DQN Training");

  if (!IsWindowReady()) {
    headless = true;
    CloseWindow();
    return true;
  }

  SetTargetFPS(60);

  // Setup 3D camera
  camera_.position = Vector3{15.0f, 12.0f, 15.0f};
  camera_.target = Vector3{10.0f, 0.0f, 10.0f};
  camera_.up = Vector3{0.0f, 1.0f, 0.0f};
  camera_.fovy = 45.0f;
  camera_.projection = CAMERA_PERSPECTIVE;

  load_models();
  last_title_update_ = GetTime();

  return true;
}

void RobotRenderer::load_models() {
  // Try to load robot model
  if (FileExists("buster_drone.glb")) {
    robot_model_ = LoadModel("buster_drone.glb");
    models_loaded_ = true;
  } else if (FileExists("../buster_drone.glb")) {
    robot_model_ = LoadModel("../buster_drone.glb");
    models_loaded_ = true;
  }

  // Try to load tree model for obstacles
  if (FileExists("maple_tree.glb")) {
    tree_model_ = LoadModel("maple_tree.glb");
  } else if (FileExists("../maple_tree.glb")) {
    tree_model_ = LoadModel("../maple_tree.glb");
  }
}

void RobotRenderer::shutdown() {
  if (models_loaded_) {
    UnloadModel(robot_model_);
    UnloadModel(tree_model_);
  }
  if (!headless)
    CloseWindow();
  headless = true;
}

void RobotRenderer::poll_events() {
  if (!headless)
    PollInputEvents();
}

bool RobotRenderer::should_close() const {
  if (headless)
    return false;
  return WindowShouldClose();
}

void RobotRenderer::begin_frame() {
  if (headless) {
    delta_time_ = 1.0f / 60.0f;
    return;
  }

  delta_time_ = GetFrameTime();
  BeginDrawing();

  // Sky gradient
  ClearBackground(Color{135, 206, 235, 255});  // Sky blue
}

void RobotRenderer::end_frame() {
  if (!headless)
    EndDrawing();
}

void RobotRenderer::setup_lighting() {
  // Raylib uses shader-based lighting
  // We'll use basic lighting with DrawModel
}

void RobotRenderer::update_camera(const RobotWalkingEnv &env) {
  if (headless)
    return;

  const auto &robot = env.robot();

  // Smooth camera follow
  float target_x = robot.position.x;
  float target_z = robot.position.z;

  camera_.target.x = Lerp(camera_.target.x, target_x, 0.1f);
  camera_.target.y = 0.0f;
  camera_.target.z = Lerp(camera_.target.z, target_z, 0.1f);

  // Orbit camera
  camera_angle_ += 0.002f;
  camera_.position.x = camera_.target.x + camera_distance_ * cosf(camera_angle_);
  camera_.position.z = camera_.target.z + camera_distance_ * sinf(camera_angle_);
  camera_.position.y = 12.0f;
}

void RobotRenderer::draw_scene(const RobotWalkingEnv &env) {
  if (headless)
    return;

  update_camera(env);

  BeginMode3D(camera_);

  setup_lighting();
  draw_grid(env);
  draw_obstacles(env);
  draw_goal(env);
  draw_robot(env);

  EndMode3D();

  draw_hud();

  // Update window title
  double now = GetTime();
  if (now - last_title_update_ > 0.5) {
    std::ostringstream title;
    title << "Robot Walking AI | Episode " << hud_stats_.episode
          << " | Steps " << hud_stats_.steps
          << " | Reward " << std::fixed << std::setprecision(1) << hud_stats_.reward
          << " | Distance " << std::setprecision(1) << hud_stats_.distance_to_goal
          << " | ε=" << std::setprecision(3) << hud_stats_.epsilon;
    SetWindowTitle(title.str().c_str());
    last_title_update_ = now;
  }
}

void RobotRenderer::draw_grid(const RobotWalkingEnv &env) {
  // Draw floor grid
  const float cell_size = RobotWalkingEnv::cell_size;
  const int width = RobotWalkingEnv::grid_width;
  const int height = RobotWalkingEnv::grid_height;

  // Draw ground plane
  DrawPlane(
    Vector3{width / 2.0f, -0.01f, height / 2.0f},
    Vector2{static_cast<float>(width), static_cast<float>(height)},
    Color{40, 40, 45, 255}
  );

  // Draw grid lines
  for (int x = 0; x <= width; ++x) {
    DrawLine3D(
      Vector3{static_cast<float>(x) * cell_size, 0.0f, 0.0f},
      Vector3{static_cast<float>(x) * cell_size, 0.0f, height * cell_size},
      Color{60, 60, 70, 255}
    );
  }

  for (int z = 0; z <= height; ++z) {
    DrawLine3D(
      Vector3{0.0f, 0.0f, static_cast<float>(z) * cell_size},
      Vector3{width * cell_size, 0.0f, static_cast<float>(z) * cell_size},
      Color{60, 60, 70, 255}
    );
  }
}

void RobotRenderer::draw_obstacles(const RobotWalkingEnv &env) {
  const auto &grid = env.grid();
  const float cell_size = RobotWalkingEnv::cell_size;

  for (int z = 0; z < RobotWalkingEnv::grid_height; ++z) {
    for (int x = 0; x < RobotWalkingEnv::grid_width; ++x) {
      int cell = grid[z * RobotWalkingEnv::grid_width + x];

      Vector3 pos{
        x * cell_size + cell_size * 0.5f,
        0.0f,
        z * cell_size + cell_size * 0.5f
      };

      if (cell == RobotWalkingEnv::Obstacle) {
        // Draw obstacle (wall)
        DrawCube(pos, cell_size * 0.8f, cell_size * 2.0f, cell_size * 0.8f,
                 Color{100, 100, 120, 255});
        DrawCubeWires(pos, cell_size * 0.8f, cell_size * 2.0f, cell_size * 0.8f,
                      Color{150, 150, 170, 255});
      } else if (cell == RobotWalkingEnv::Danger) {
        // Draw danger zone (lava/hole)
        pos.y = -0.2f;
        DrawCube(pos, cell_size * 0.9f, 0.1f, cell_size * 0.9f,
                 Color{255, 50, 50, 255});

        // Glowing effect
        DrawCubeWires(pos, cell_size * 0.9f, 0.1f, cell_size * 0.9f,
                      Color{255, 100, 0, 255});
      }
    }
  }
}

void RobotRenderer::draw_robot(const RobotWalkingEnv &env) {
  const auto &robot = env.robot();

  Vector3 pos{robot.position.x, robot.position.y, robot.position.z};

  if (models_loaded_ && robot_model_.meshCount > 0) {
    // Draw glTF model
    Matrix transform = MatrixIdentity();
    transform = MatrixMultiply(transform, MatrixRotateY(robot.rotation));
    transform = MatrixMultiply(transform, MatrixTranslate(pos.x, pos.y + 0.5f, pos.z));
    transform = MatrixMultiply(transform, MatrixScale(0.3f, 0.3f, 0.3f));

    DrawMesh(robot_model_.meshes[0], robot_model_.materials[0], transform);
  } else {
    // Fallback: Draw simple robot representation
    // Body
    DrawCube(pos, 0.6f, 0.8f, 0.4f, Color{80, 150, 255, 255});
    DrawCubeWires(pos, 0.6f, 0.8f, 0.4f, Color{100, 170, 255, 255});

    // Head
    Vector3 head_pos = pos;
    head_pos.y += 0.5f;
    DrawSphere(head_pos, 0.25f, Color{100, 180, 255, 255});

    // Direction indicator
    Vector3 forward{
      pos.x + cosf(robot.rotation) * 0.5f,
      pos.y,
      pos.z + sinf(robot.rotation) * 0.5f
    };
    DrawLine3D(pos, forward, Color{255, 255, 0, 255});
  }

  // Energy bar above robot
  Vector3 bar_pos = pos;
  bar_pos.y += 1.5f;
  float energy_width = 0.8f * (robot.energy / 100.0f);

  // Background
  DrawCube(bar_pos, 0.8f, 0.1f, 0.05f, Color{50, 50, 50, 200});
  // Energy fill
  Vector3 fill_pos = bar_pos;
  fill_pos.x -= (0.8f - energy_width) * 0.5f;
  Color energy_color = robot.energy > 50.0f ? Color{50, 255, 50, 255} :
                       robot.energy > 20.0f ? Color{255, 200, 50, 255} :
                       Color{255, 50, 50, 255};
  DrawCube(fill_pos, energy_width, 0.1f, 0.05f, energy_color);
}

void RobotRenderer::draw_goal(const RobotWalkingEnv &env) {
  const auto &goal = env.goal_position();

  Vector3 goal_pos{goal.x, 0.0f, goal.z};

  // Animated glowing goal marker
  float glow = (sinf(GetTime() * 3.0f) + 1.0f) * 0.5f;

  // Pillar of light
  DrawCylinder(goal_pos, 0.5f, 0.3f, 3.0f, 16, Color{50, 255, 50,
    static_cast<unsigned char>(100 + glow * 155)});

  // Rotating ring
  float rotation = GetTime() * 2.0f;
  DrawCircle3D(goal_pos, 1.0f, Vector3{1.0f, 0.0f, 0.0f}, 90.0f + rotation * 10.0f,
               Color{100, 255, 100, 255});

  // Ground marker
  goal_pos.y = 0.05f;
  DrawCube(goal_pos, 1.5f, 0.1f, 1.5f, Color{50, 200, 50,
    static_cast<unsigned char>(150 + glow * 105)});
}

void RobotRenderer::draw_hud() {
  // HUD Panel
  int panel_x = 20;
  int panel_y = 20;
  int panel_w = 280;
  int panel_h = 320;

  // Panel background with transparency
  DrawRectangle(panel_x, panel_y, panel_w, panel_h, Color{20, 20, 30, 220});
  DrawRectangleLinesEx(Rectangle{
    static_cast<float>(panel_x),
    static_cast<float>(panel_y),
    static_cast<float>(panel_w),
    static_cast<float>(panel_h)
  }, 2, Color{100, 150, 255, 255});

  int y = panel_y + 15;

  DrawText("ROBOT TRAINING", panel_x + 15, y, 24, Color{100, 200, 255, 255});
  y += 35;

  auto draw_stat = [&](const char *label, const char *value, Color color = WHITE) {
    DrawText(label, panel_x + 15, y, 16, Color{150, 150, 150, 255});
    y += 22;
    DrawText(value, panel_x + 15, y, 20, color);
    y += 30;
  };

  char buffer[64];

  snprintf(buffer, sizeof(buffer), "%d", hud_stats_.episode);
  draw_stat("Episode:", buffer);

  snprintf(buffer, sizeof(buffer), "%d", hud_stats_.steps);
  draw_stat("Steps:", buffer);

  snprintf(buffer, sizeof(buffer), "%.1f", hud_stats_.reward);
  Color reward_color = hud_stats_.reward > 0 ? Color{50, 255, 100, 255} :
                                               Color{255, 100, 100, 255};
  draw_stat("Reward:", buffer, reward_color);

  snprintf(buffer, sizeof(buffer), "%.2f", hud_stats_.avg_reward);
  draw_stat("Avg Reward:", buffer);

  snprintf(buffer, sizeof(buffer), "%.1f", hud_stats_.distance_to_goal);
  draw_stat("Distance:", buffer, Color{255, 200, 100, 255});

  snprintf(buffer, sizeof(buffer), "%.1f%%", hud_stats_.energy);
  Color energy_color = hud_stats_.energy > 50.0f ? Color{50, 255, 100, 255} :
                       hud_stats_.energy > 20.0f ? Color{255, 200, 50, 255} :
                       Color{255, 50, 50, 255};
  draw_stat("Energy:", buffer, energy_color);

  // Epsilon with progress bar
  DrawText("Epsilon:", panel_x + 15, y, 16, Color{150, 150, 150, 255});
  y += 22;
  snprintf(buffer, sizeof(buffer), "%.3f", hud_stats_.epsilon);
  DrawText(buffer, panel_x + 15, y, 20, WHITE);
  y += 25;

  int bar_w = panel_w - 30;
  DrawRectangle(panel_x + 15, y, bar_w, 8, Color{40, 40, 50, 255});
  DrawRectangle(panel_x + 15, y,
                static_cast<int>(bar_w * hud_stats_.epsilon), 8,
                Color{100, 200, 255, 255});

  // Controls help
  y += 25;
  DrawText("Camera: Auto-Orbit", panel_x + 15, y, 14, Color{120, 120, 130, 255});
}

void RobotRenderer::update_hud(const HUDStats &stats) {
  hud_stats_ = stats;
}

} // namespace robot_renderer
