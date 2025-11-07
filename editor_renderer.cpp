#include "editor_renderer.h"
#include <raymath.h>
#include <cmath>
#include <sstream>
#include <iomanip>

namespace editor {

bool EditorRenderer::init() {
  SetConfigFlags(FLAG_WINDOW_RESIZABLE | FLAG_MSAA_4X_HINT);
  InitWindow(screen_width, screen_height, "Hayat AI - Humanoid Walking Training");

  if (!IsWindowReady()) {
    headless = true;
    CloseWindow();
    return true;
  }

  SetTargetFPS(60);

  // Setup camera
  camera_.position = Vector3{0.0f, 3.0f, 10.0f};
  camera_.target = Vector3{0.0f, 1.0f, 0.0f};
  camera_.up = Vector3{0.0f, 1.0f, 0.0f};
  camera_.fovy = 45.0f;
  camera_.projection = CAMERA_PERSPECTIVE;

  // Spawn initial agent
  spawn_agent();

  return true;
}

void EditorRenderer::shutdown() {
  if (!headless)
    CloseWindow();
  headless = true;
}

void EditorRenderer::poll_events() {
  if (!headless)
    PollInputEvents();
}

bool EditorRenderer::should_close() const {
  if (headless)
    return false;
  return WindowShouldClose();
}

void EditorRenderer::begin_frame() {
  if (headless)
    return;

  BeginDrawing();

  // Draw sky gradient (Unity-like)
  int screen_height = GetScreenHeight();
  int screen_width = GetScreenWidth();

  // Top color (lighter blue-gray)
  Color sky_top = Color{70, 80, 100, 255};
  // Bottom color (darker blue-gray, near horizon)
  Color sky_bottom = Color{40, 45, 55, 255};

  // Draw vertical gradient
  DrawRectangleGradientV(0, 0, screen_width, screen_height,
                         sky_top, sky_bottom);
}

void EditorRenderer::end_frame() {
  if (!headless)
    EndDrawing();
}

void EditorRenderer::update_camera() {
  if (headless)
    return;

  // Camera controls
  if (IsMouseButtonDown(MOUSE_BUTTON_RIGHT)) {
    Vector2 delta = GetMouseDelta();
    camera_angle_ += delta.x * 0.5f;
    camera_height_ = Clamp(camera_height_ - delta.y * 0.02f, 1.0f, 15.0f);
  }

  float wheel = GetMouseWheelMove();
  camera_distance_ = Clamp(camera_distance_ - wheel, 3.0f, 30.0f);

  // Update camera position
  camera_.position.x = camera_target_.x + camera_distance_ * cosf(camera_angle_ * DEG2RAD);
  camera_.position.z = camera_target_.z + camera_distance_ * sinf(camera_angle_ * DEG2RAD);
  camera_.position.y = camera_target_.y + camera_height_;
  camera_.target = camera_target_;
}

void EditorRenderer::draw_scene() {
  if (headless)
    return;

  update_camera();

  // 3D scene with lighting
  BeginMode3D(camera_);

  // LIGHTING: Key light (sun-like directional)
  // Note: Raylib doesn't have built-in shadow mapping in basic mode,
  // but we can simulate it with darker ground colors

  draw_ground_grid();

  // Draw agents in a LINE (not grid)
  for (size_t i = 0; i < agents_.size(); ++i) {
    if (!agents_[i].is_active) continue;

    // Each agent spawns 3 units to the right
    Vector3 offset{static_cast<float>(i) * 3.0f, 0.0f, 0.0f};
    draw_humanoid(agents_[i], offset);

    // Draw simple shadow (fake shadow plane)
    DrawCircle3D(Vector3{offset.x, 0.01f, offset.z}, 0.8f,
                 Vector3{1, 0, 0}, 90.0f, Color{0, 0, 0, 40});
  }

  EndMode3D();

  // 2D UI
  draw_editor_panel();
  draw_stats_panel();

  DrawText(TextFormat("FPS: %d", GetFPS()), 10, 10, 20, LIME);
}

void EditorRenderer::draw_ground_grid() {
  const int grid_size = 30;

  // Ground plane with gradient effect (darker at edges)
  DrawPlane(Vector3{0, 0, 0}, Vector2{grid_size * 2.0f, grid_size * 2.0f},
            Color{25, 30, 35, 255});

  // Grid lines with fade effect
  for (int i = -grid_size; i <= grid_size; i++) {
    float distance_from_center = std::abs(i) / static_cast<float>(grid_size);
    int alpha = static_cast<int>(80.0f * (1.0f - distance_from_center * 0.5f));

    Color color;
    if (i == 0) {
      // Center lines (origin) - brighter
      color = Color{100, 120, 150, static_cast<unsigned char>(alpha + 50)};
    } else if (i % 5 == 0) {
      // Every 5th line - medium brightness
      color = Color{60, 70, 85, static_cast<unsigned char>(alpha + 20)};
    } else {
      // Regular lines - subtle
      color = Color{40, 45, 55, static_cast<unsigned char>(alpha)};
    }

    DrawLine3D(Vector3{static_cast<float>(i), 0.01f, -grid_size},
               Vector3{static_cast<float>(i), 0.01f, grid_size}, color);
    DrawLine3D(Vector3{-grid_size, 0.01f, static_cast<float>(i)},
               Vector3{grid_size, 0.01f, static_cast<float>(i)}, color);
  }

  // Draw axis indicators
  // X-axis (red)
  DrawLine3D(Vector3{0, 0.02f, 0}, Vector3{2, 0.02f, 0}, RED);
  DrawSphere(Vector3{2, 0.02f, 0}, 0.1f, RED);

  // Z-axis (blue)
  DrawLine3D(Vector3{0, 0.02f, 0}, Vector3{0, 0.02f, 2}, BLUE);
  DrawSphere(Vector3{0, 0.02f, 2}, 0.1f, BLUE);

  // Y-axis (green) - pointing up
  DrawLine3D(Vector3{0, 0, 0}, Vector3{0, 1.5f, 0}, GREEN);
  DrawSphere(Vector3{0, 1.5f, 0}, 0.08f, GREEN);
}

void EditorRenderer::draw_skeleton_line(Vector3 start, Vector3 end, Color color) {
  // Calculate distance for thickness variation
  Vector3 diff = {end.x - start.x, end.y - start.y, end.z - start.z};
  float length = std::sqrt(diff.x * diff.x + diff.y * diff.y + diff.z * diff.z);

  // Limb segment (cylinder) with slight taper
  float radius_start = 0.07f;
  float radius_end = 0.05f;
  DrawCylinderEx(start, end, radius_start, radius_end, 12, color);

  // Add specular highlight by drawing a thinner bright cylinder
  Color highlight = Color{
    static_cast<unsigned char>(std::min(255, color.r + 80)),
    static_cast<unsigned char>(std::min(255, color.g + 80)),
    static_cast<unsigned char>(std::min(255, color.b + 80)),
    200
  };
  DrawCylinderEx(start, end, radius_start * 0.3f, radius_end * 0.3f, 8, highlight);

  // Joint spheres with metallic look
  Color joint_base = Color{220, 180, 120, 255};  // Warm metallic
  Color joint_highlight = Color{255, 240, 200, 180};

  DrawSphere(start, 0.09f, joint_base);
  DrawSphere(start, 0.05f, joint_highlight);  // Specular highlight

  DrawSphere(end, 0.09f, joint_base);
  DrawSphere(end, 0.05f, joint_highlight);
}

void EditorRenderer::draw_humanoid(const AgentInstance& agent, const Vector3& offset) {
  const auto& h = agent.env.humanoid();
  Color c = agent.color;

  auto off = [&](const HumanoidEnv::Vector3& pos) {
    return Vector3{pos.x + offset.x, pos.y + offset.y, pos.z + offset.z};
  };

  // TORSO (Box/Cube) with better shading
  Vector3 pelvis = off(h.joints[HumanoidEnv::Pelvis].position);
  Vector3 torso = off(h.joints[HumanoidEnv::Torso].position);
  Vector3 torso_center = Vector3{
    (pelvis.x + torso.x) * 0.5f,
    (pelvis.y + torso.y) * 0.5f,
    (pelvis.z + torso.z) * 0.5f
  };

  // Draw torso as rounded cube with gradient
  DrawCube(torso_center, 0.35f, 0.4f, 0.2f, c);

  // Add depth with darker outline
  Color outline = Color{
    static_cast<unsigned char>(c.r * 0.6f),
    static_cast<unsigned char>(c.g * 0.6f),
    static_cast<unsigned char>(c.b * 0.6f),
    255
  };
  DrawCubeWires(torso_center, 0.36f, 0.41f, 0.21f, outline);

  // Add specular highlight on top
  Color highlight = Color{
    static_cast<unsigned char>(std::min(255, c.r + 60)),
    static_cast<unsigned char>(std::min(255, c.g + 60)),
    static_cast<unsigned char>(std::min(255, c.b + 60)),
    180
  };
  DrawCube(Vector3{torso_center.x, torso_center.y + 0.15f, torso_center.z},
           0.25f, 0.08f, 0.15f, highlight);

  // Spine connection
  draw_skeleton_line(pelvis, torso, c);

  // LEFT LEG
  draw_skeleton_line(off(h.joints[HumanoidEnv::Pelvis].position),
                     off(h.joints[HumanoidEnv::LeftHip].position), c);
  draw_skeleton_line(off(h.joints[HumanoidEnv::LeftHip].position),
                     off(h.joints[HumanoidEnv::LeftKnee].position), c);
  draw_skeleton_line(off(h.joints[HumanoidEnv::LeftKnee].position),
                     off(h.joints[HumanoidEnv::LeftFoot].position), c);

  // RIGHT LEG
  draw_skeleton_line(off(h.joints[HumanoidEnv::Pelvis].position),
                     off(h.joints[HumanoidEnv::RightHip].position), c);
  draw_skeleton_line(off(h.joints[HumanoidEnv::RightHip].position),
                     off(h.joints[HumanoidEnv::RightKnee].position), c);
  draw_skeleton_line(off(h.joints[HumanoidEnv::RightKnee].position),
                     off(h.joints[HumanoidEnv::RightFoot].position), c);

  // LEFT ARM
  draw_skeleton_line(off(h.joints[HumanoidEnv::Torso].position),
                     off(h.joints[HumanoidEnv::LeftShoulder].position), c);
  draw_skeleton_line(off(h.joints[HumanoidEnv::LeftShoulder].position),
                     off(h.joints[HumanoidEnv::LeftHand].position), c);

  // RIGHT ARM
  draw_skeleton_line(off(h.joints[HumanoidEnv::Torso].position),
                     off(h.joints[HumanoidEnv::RightShoulder].position), c);
  draw_skeleton_line(off(h.joints[HumanoidEnv::RightShoulder].position),
                     off(h.joints[HumanoidEnv::RightHand].position), c);

  // HEAD (sphere) with better shading
  Vector3 head_pos = off(h.joints[HumanoidEnv::Head].position);

  // Base head (skin tone)
  DrawSphere(head_pos, 0.2f, Color{255, 220, 180, 255});

  // Face highlight (specular)
  DrawSphere(Vector3{head_pos.x - 0.05f, head_pos.y + 0.05f, head_pos.z + 0.15f},
             0.08f, Color{255, 240, 220, 200});

  // Eyes (simple dots)
  DrawSphere(Vector3{head_pos.x - 0.08f, head_pos.y + 0.02f, head_pos.z + 0.15f},
             0.025f, Color{20, 20, 20, 255});
  DrawSphere(Vector3{head_pos.x + 0.08f, head_pos.y + 0.02f, head_pos.z + 0.15f},
             0.025f, Color{20, 20, 20, 255});

  // Head outline
  DrawSphereWires(head_pos, 0.21f, 12, 12, Color{180, 160, 140, 200});

  // FEET (boxes) with better shading
  Vector3 left_foot = off(h.joints[HumanoidEnv::LeftFoot].position);
  Vector3 right_foot = off(h.joints[HumanoidEnv::RightFoot].position);

  Color shoe_color = Color{40, 40, 45, 255};
  Color shoe_highlight = Color{80, 80, 90, 255};

  // Left foot
  DrawCube(Vector3{left_foot.x, left_foot.y - 0.03f, left_foot.z},
           0.15f, 0.06f, 0.22f, shoe_color);
  DrawCube(Vector3{left_foot.x, left_foot.y - 0.01f, left_foot.z + 0.05f},
           0.12f, 0.02f, 0.08f, shoe_highlight);

  // Right foot
  DrawCube(Vector3{right_foot.x, right_foot.y - 0.03f, right_foot.z},
           0.15f, 0.06f, 0.22f, shoe_color);
  DrawCube(Vector3{right_foot.x, right_foot.y - 0.01f, right_foot.z + 0.05f},
           0.12f, 0.02f, 0.08f, shoe_highlight);

  // UI labels
  Vector2 screen_pos = GetWorldToScreen(head_pos, camera_);

  // Agent ID
  DrawText(TextFormat("#%d", agent.id),
           static_cast<int>(screen_pos.x) - 15,
           static_cast<int>(screen_pos.y) - 50,
           24, WHITE);

  // Balance indicator
  Color balance_color = h.balance > 0.7f ? GREEN : h.balance > 0.4f ? YELLOW : RED;
  DrawCircle(static_cast<int>(screen_pos.x),
             static_cast<int>(screen_pos.y) - 70,
             10, balance_color);

  // Status
  const char* status = h.is_fallen ? "FALLEN" : "WALKING";
  Color status_color = h.is_fallen ? RED : GREEN;
  DrawText(status,
           static_cast<int>(screen_pos.x) - 30,
           static_cast<int>(screen_pos.y) - 90,
           16, status_color);
}

void EditorRenderer::draw_editor_panel() {
  const int panel_x = 10;
  const int panel_y = 40;
  const int panel_w = 280;
  const int panel_h = 450;

  DrawRectangle(panel_x, panel_y, panel_w, panel_h, Color{20, 20, 30, 240});
  DrawRectangleLinesEx(Rectangle{
    static_cast<float>(panel_x),
    static_cast<float>(panel_y),
    static_cast<float>(panel_w),
    static_cast<float>(panel_h)
  }, 2, Color{0, 255, 128, 255});

  int y = panel_y + 15;

  DrawText("EDITOR", panel_x + 15, y, 26, Color{0, 255, 128, 255});
  y += 40;

  DrawText(TextFormat("Agents: %d", agent_count()), panel_x + 15, y, 20, WHITE);
  y += 35;

  // Spawn Agent button
  if (GuiButton(Rectangle{
    static_cast<float>(panel_x + 15),
    static_cast<float>(y),
    120, 35
  }, "Spawn Agent")) {
    spawn_agent();
  }

  // Clear All button
  if (GuiButton(Rectangle{
    static_cast<float>(panel_x + 145),
    static_cast<float>(y),
    120, 35
  }, "Clear All")) {
    clear_all_agents();
  }
  y += 45;

  // Pause/Resume
  const char* pause_text = is_paused_ ? "Resume" : "Pause";
  if (GuiButton(Rectangle{
    static_cast<float>(panel_x + 15),
    static_cast<float>(y),
    250, 35
  }, pause_text)) {
    toggle_pause();
  }
  y += 50;

  // Sim Speed
  DrawText("Simulation Speed:", panel_x + 15, y, 18, GRAY);
  y += 25;

  GuiSlider(Rectangle{
    static_cast<float>(panel_x + 15),
    static_cast<float>(y),
    250, 22
  }, "0.1x", "5.0x", &sim_speed_, 0.1f, 5.0f);
  y += 30;

  DrawText(TextFormat("Speed: %.1fx", sim_speed_), panel_x + 15, y, 20, LIME);
  y += 40;

  // Camera info
  DrawText("CAMERA", panel_x + 15, y, 20, Color{100, 200, 255, 255});
  y += 25;
  DrawText(TextFormat("Distance: %.1f", camera_distance_), panel_x + 15, y, 16, LIGHTGRAY);
  y += 22;
  DrawText(TextFormat("Angle: %.0f", camera_angle_), panel_x + 15, y, 16, LIGHTGRAY);
  y += 22;
  DrawText(TextFormat("Height: %.1f", camera_height_), panel_x + 15, y, 16, LIGHTGRAY);
  y += 35;

  DrawText("Right-Click: Rotate", panel_x + 15, y, 14, DARKGRAY);
  y += 20;
  DrawText("Mouse Wheel: Zoom", panel_x + 15, y, 14, DARKGRAY);
}

void EditorRenderer::draw_stats_panel() {
  const int panel_x = GetScreenWidth() - 330;
  const int panel_y = 40;
  const int panel_w = 320;
  const int panel_h = 400;

  DrawRectangle(panel_x, panel_y, panel_w, panel_h, Color{20, 20, 30, 240});
  DrawRectangleLinesEx(Rectangle{
    static_cast<float>(panel_x),
    static_cast<float>(panel_y),
    static_cast<float>(panel_w),
    static_cast<float>(panel_h)
  }, 2, Color{255, 128, 0, 255});

  int y = panel_y + 15;

  DrawText("TRAINING STATS", panel_x + 15, y, 26, Color{255, 128, 0, 255});
  y += 40;

  auto draw_stat = [&](const char* label, const char* value, Color color = WHITE) {
    DrawText(label, panel_x + 15, y, 16, GRAY);
    y += 22;
    DrawText(value, panel_x + 15, y, 22, color);
    y += 35;
  };

  draw_stat("Total Episodes:", TextFormat("%d", stats_.total_episodes));
  draw_stat("Total Steps:", TextFormat("%d", stats_.total_steps));
  draw_stat("Avg Reward:", TextFormat("%.2f", stats_.avg_reward),
            stats_.avg_reward > 0 ? LIME : ORANGE);
  draw_stat("Best Reward:", TextFormat("%.2f", stats_.best_reward), Color{0, 255, 128, 255});

  // Reward graph
  y += 10;
  DrawText("Reward History", panel_x + 15, y, 18, Color{100, 200, 255, 255});
  y += 28;

  const int graph_w = 290;
  const int graph_h = 100;
  DrawRectangle(panel_x + 15, y, graph_w, graph_h, Color{15, 15, 20, 255});

  if (stats_.reward_history.size() > 1) {
    float min_r = *std::min_element(stats_.reward_history.begin(), stats_.reward_history.end());
    float max_r = *std::max_element(stats_.reward_history.begin(), stats_.reward_history.end());
    float range = max_r - min_r;
    if (range < 1.0f) range = 1.0f;

    size_t history_size = std::min(stats_.reward_history.size(), static_cast<size_t>(graph_w));
    size_t start_idx = stats_.reward_history.size() > history_size ?
                       stats_.reward_history.size() - history_size : 0;

    for (size_t i = 0; i < history_size - 1; ++i) {
      size_t idx = start_idx + i;
      float r1 = (stats_.reward_history[idx] - min_r) / range;
      float r2 = (stats_.reward_history[idx + 1] - min_r) / range;

      Vector2 p1{
        panel_x + 15.0f + (i * graph_w) / static_cast<float>(history_size),
        y + graph_h - r1 * graph_h
      };
      Vector2 p2{
        panel_x + 15.0f + ((i + 1) * graph_w) / static_cast<float>(history_size),
        y + graph_h - r2 * graph_h
      };

      DrawLineV(p1, p2, Color{0, 255, 128, 255});
    }
  }
}

void EditorRenderer::spawn_agent() {
  int new_id = agents_.empty() ? 1 : agents_.back().id + 1;
  agents_.emplace_back(new_id);

  // Update camera target to center of all agents
  if (!agents_.empty()) {
    float avg_x = (agents_.size() - 1) * 3.0f / 2.0f;
    camera_target_.x = avg_x;
  }
}

void EditorRenderer::remove_agent(int id) {
  agents_.erase(
    std::remove_if(agents_.begin(), agents_.end(),
      [id](const AgentInstance& a) { return a.id == id; }),
    agents_.end()
  );
}

void EditorRenderer::clear_all_agents() {
  agents_.clear();
  spawn_agent();
  camera_target_ = {0, 1, 0};
}

void EditorRenderer::update_stats(const TrainingStats& stats) {
  stats_ = stats;
}

} // namespace editor
