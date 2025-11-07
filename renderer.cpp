#include "renderer.h"
#include <cmath>
#include <iomanip>
#include <sstream>
#include <vector>

namespace renderer {

namespace {

// PROFESSIONAL color palette - modern and sleek
Color piece_color(int type) {
  static const Color colors[] = {
      Color{64, 224, 208, 255},   // I - Cyan glow
      Color{255, 215, 0, 255},    // O - Gold
      Color{218, 112, 214, 255},  // T - Orchid
      Color{144, 238, 144, 255},  // S - Light green
      Color{240, 128, 128, 255},  // Z - Light coral
      Color{100, 149, 237, 255},  // J - Cornflower blue
      Color{255, 165, 0, 255},    // L - Orange
      Color{200, 200, 200, 255},  // Default
  };
  return colors[type % 8];
}

// Glow color for effects
Color glow_color(Color base, float intensity = 0.5f) {
  return Color{
      static_cast<unsigned char>(std::min(255.0f, base.r + 60.0f * intensity)),
      static_cast<unsigned char>(std::min(255.0f, base.g + 60.0f * intensity)),
      static_cast<unsigned char>(std::min(255.0f, base.b + 60.0f * intensity)),
      static_cast<unsigned char>(200.0f * intensity)
  };
}

struct Particle {
  Vector2 position;
  Vector2 velocity;
  Color color;
  float lifetime;
  float max_lifetime;
  float size;
};

static std::vector<Particle> particles;

void create_line_clear_particles(float x, float y, float width) {
  for (int i = 0; i < 50; ++i) {
    Particle p;
    p.position = Vector2{x + (float)GetRandomValue(0, (int)width), y};
    p.velocity = Vector2{
        (float)GetRandomValue(-100, 100) / 100.0f,
        (float)GetRandomValue(-200, -100) / 100.0f
    };
    p.color = Color{
        (unsigned char)GetRandomValue(100, 255),
        (unsigned char)GetRandomValue(100, 255),
        (unsigned char)GetRandomValue(200, 255),
        255
    };
    p.lifetime = 0.0f;
    p.max_lifetime = (float)GetRandomValue(50, 150) / 100.0f;
    p.size = (float)GetRandomValue(2, 6);
    particles.push_back(p);
  }
}

void update_particles(float delta) {
  for (auto it = particles.begin(); it != particles.end();) {
    it->lifetime += delta;
    if (it->lifetime >= it->max_lifetime) {
      it = particles.erase(it);
    } else {
      it->position.x += it->velocity.x * delta * 50.0f;
      it->position.y += it->velocity.y * delta * 50.0f;
      it->velocity.y += delta * 2.0f; // Gravity
      float alpha_factor = 1.0f - (it->lifetime / it->max_lifetime);
      it->color.a = (unsigned char)(255 * alpha_factor);
      ++it;
    }
  }
}

void draw_particles() {
  for (const auto &p : particles) {
    DrawCircleV(p.position, p.size, p.color);
  }
}

} // namespace

bool Renderer::init() {
  SetConfigFlags(FLAG_WINDOW_RESIZABLE | FLAG_VSYNC_HINT | FLAG_MSAA_4X_HINT);
  InitWindow(screen_width, screen_height, "PRO Tetris DQN - AI Training");

  if (!IsWindowReady()) {
    headless = true;
    CloseWindow();
    return true;
  }

  SetTargetFPS(60);
  last_title_update_ = GetTime();
  return true;
}

void Renderer::shutdown() {
  if (!headless)
    CloseWindow();
  headless = true;
}

void Renderer::poll_events() {
  if (!headless)
    PollInputEvents();
}

bool Renderer::should_close() const {
  if (headless)
    return false;
  return WindowShouldClose();
}

void Renderer::begin_frame() {
  if (headless) {
    delta_time_ = 1.0f / 60.0f;
    return;
  }
  delta_time_ = GetFrameTime();
  update_particles(delta_time_);

  BeginDrawing();

  // Professional gradient background
  DrawRectangleGradientV(0, 0, GetScreenWidth(), GetScreenHeight(),
                         Color{15, 15, 25, 255}, Color{30, 30, 45, 255});
}

void Renderer::end_frame() {
  if (!headless)
    EndDrawing();
}

void Renderer::resize() {
  if (headless)
    return;
  int sw = GetScreenWidth();
  int sh = GetScreenHeight();
  float board_w = board_rect_.width;
  float board_h = board_rect_.height;
  board_rect_.x = (sw - board_w) * 0.5f;
  board_rect_.y = (sh - board_h) * 0.5f;
}

void Renderer::update_camera(const TetrisEnv &, float) {}

void Renderer::draw_scene(const TetrisEnv &env) {
  if (headless)
    return;

  draw_board(env);
  draw_next_piece(env);
  draw_hud_panel();
  draw_particles();

  double now = GetTime();
  if (now - last_title_update_ > 0.5) {
    std::ostringstream title;
    title << "PRO Tetris DQN | Episode " << hud_stats_.episode
          << " | Lines " << env.total_lines()
          << " | Reward " << std::fixed << std::setprecision(1) << hud_stats_.reward
          << " | ε=" << std::setprecision(3) << hud_stats_.epsilon;
    SetWindowTitle(title.str().c_str());
    last_title_update_ = now;
  }
}

void Renderer::update_hud(const HUDStats &stats) {
  // Trigger particle effects for line clears
  if (stats.lines > hud_stats_.lines) {
    int lines_cleared = stats.lines - hud_stats_.lines;
    for (int i = 0; i < lines_cleared; ++i) {
      create_line_clear_particles(board_rect_.x,
                                  board_rect_.y + board_rect_.height * 0.5f,
                                  board_rect_.width);
    }
  }
  hud_stats_ = stats;
}

void Renderer::draw_board(const TetrisEnv &env) {
  const int cell_size = 32;

  // Draw shadow
  DrawRectangleRounded(Rectangle{board_rect_.x + 4, board_rect_.y + 4,
                                board_rect_.width, board_rect_.height},
                      0.04f, 6, Color{0, 0, 0, 80});

  // Draw board background with gradient
  DrawRectangleGradientV(board_rect_.x, board_rect_.y,
                        board_rect_.width, board_rect_.height,
                        Color{25, 28, 40, 255}, Color{35, 40, 55, 255});

  // Draw grid lines
  for (int y = 0; y <= TetrisEnv::board_height; ++y) {
    float py = board_rect_.y + y * cell_size;
    DrawLine(board_rect_.x, py,
            board_rect_.x + board_rect_.width, py,
            Color{50, 55, 70, 100});
  }
  for (int x = 0; x <= TetrisEnv::board_width; ++x) {
    float px = board_rect_.x + x * cell_size;
    DrawLine(px, board_rect_.y,
            px, board_rect_.y + board_rect_.height,
            Color{50, 55, 70, 100});
  }

  const auto &board = env.board();

  // Draw filled cells with glow
  for (int y = 0; y < TetrisEnv::board_height; ++y) {
    for (int x = 0; x < TetrisEnv::board_width; ++x) {
      int cell = board[y * TetrisEnv::board_width + x];
      if (cell) {
        Color c = piece_color((cell - 1 + 8) % 8);
        float px = board_rect_.x + x * cell_size;
        float py = board_rect_.y + y * cell_size;

        // Glow effect
        DrawRectangle(px, py, cell_size, cell_size, glow_color(c, 0.3f));

        // Main cell
        DrawRectangle(px + 3, py + 3, cell_size - 6, cell_size - 6, c);

        // Highlight
        DrawRectangle(px + 4, py + 4, cell_size - 8, 4,
                     Color{255, 255, 255, 80});
      }
    }
  }

  // Draw current piece with strong glow
  Color active_color = piece_color(env.current_piece_type());
  const auto &shape = env.current_shape();
  for (int cell : shape) {
    int px = cell % 4;
    int py = cell / 4;
    int x = env.current_x() + px;
    int y = env.current_y() + py;
    if (x < 0 || x >= TetrisEnv::board_width || y < 0 ||
        y >= TetrisEnv::board_height)
      continue;
    float draw_x = board_rect_.x + x * cell_size;
    float draw_y = board_rect_.y + y * cell_size;

    // Strong glow
    DrawRectangle(draw_x - 2, draw_y - 2, cell_size + 4, cell_size + 4,
                 glow_color(active_color, 0.6f));

    // Main piece
    DrawRectangle(draw_x + 3, draw_y + 3, cell_size - 6, cell_size - 6,
                  active_color);

    // Highlight
    DrawRectangle(draw_x + 4, draw_y + 4, cell_size - 8, 4,
                 Color{255, 255, 255, 120});
  }

  // Border
  DrawRectangleLinesEx(board_rect_, 3.0f, Color{100, 110, 130, 255});
}

void Renderer::draw_next_piece(const TetrisEnv &env) {
  int type = env.next_piece_type();
  Color c = piece_color(type);
  const auto &shape = TetrisEnv::shape(type, 0);
  Vector2 origin{board_rect_.x + board_rect_.width + 60.0f,
                 board_rect_.y + 80.0f};

  // Panel background
  DrawRectangleRounded(Rectangle{origin.x - 20, origin.y - 60, 140, 160},
                      0.1f, 6, Color{35, 40, 55, 255});

  DrawText("NEXT", static_cast<int>(origin.x - 5),
           static_cast<int>(origin.y - 40.0f), 24,
           Color{100, 200, 255, 255});

  const int cell_size = 28;
  for (int cell : shape) {
    int px = cell % 4;
    int py = cell / 4;
    float draw_x = origin.x + px * cell_size;
    float draw_y = origin.y + py * cell_size;

    // Glow
    DrawRectangle(draw_x - 2, draw_y - 2, cell_size + 4, cell_size + 4,
                 glow_color(c, 0.4f));

    DrawRectangle(draw_x, draw_y, cell_size - 2, cell_size - 2, c);

    // Highlight
    DrawRectangle(draw_x + 2, draw_y + 2, cell_size - 6, 3,
                 Color{255, 255, 255, 100});
  }
}

void Renderer::draw_hud_panel() {
  float panel_x = board_rect_.x - 180.0f;
  float panel_y = board_rect_.y;
  float panel_w = 150.0f;
  float panel_h = 400.0f;

  // Shadow
  DrawRectangleRounded(Rectangle{panel_x + 3, panel_y + 3, panel_w, panel_h},
                      0.08f, 6, Color{0, 0, 0, 60});

  // Panel background
  DrawRectangleRounded(Rectangle{panel_x, panel_y, panel_w, panel_h},
                      0.08f, 6, Color{35, 40, 55, 255});

  int y = static_cast<int>(panel_y) + 20;
  auto draw_title = [&](const std::string &text) {
    DrawText(text.c_str(), static_cast<int>(panel_x) + 15, y, 16,
             Color{140, 160, 180, 255});
    y += 20;
  };

  auto draw_value = [&](const std::string &text, Color color = Color{100, 220, 255, 255}) {
    DrawText(text.c_str(), static_cast<int>(panel_x) + 15, y, 22, color);
    y += 35;
  };

  DrawText("TRAINING", static_cast<int>(panel_x) + 15, y, 24,
           Color{100, 200, 255, 255});
  y += 35;

  draw_title("Episode");
  draw_value(std::to_string(hud_stats_.episode));

  draw_title("Lines Cleared");
  Color line_color = hud_stats_.lines > 0 ? Color{50, 255, 100, 255} :
                                           Color{100, 220, 255, 255};
  draw_value(std::to_string(hud_stats_.lines), line_color);

  draw_title("Reward");
  char buffer[32];
  std::snprintf(buffer, sizeof(buffer), "%.1f", hud_stats_.reward);
  Color reward_color = hud_stats_.reward > 0 ? Color{50, 255, 100, 255} :
                                               Color{255, 100, 100, 255};
  draw_value(buffer, reward_color);

  draw_title("Avg Reward");
  std::snprintf(buffer, sizeof(buffer), "%.2f", hud_stats_.avg_reward);
  draw_value(buffer);

  draw_title("Epsilon");
  std::snprintf(buffer, sizeof(buffer), "%.3f", hud_stats_.epsilon);
  Color eps_color = hud_stats_.epsilon < 0.2f ? Color{255, 200, 50, 255} :
                                                Color{100, 220, 255, 255};
  draw_value(buffer, eps_color);

  // Progress bar for epsilon
  float bar_w = panel_w - 30;
  float bar_x = panel_x + 15;
  DrawRectangle(bar_x, y, bar_w, 8, Color{50, 55, 70, 255});
  DrawRectangle(bar_x, y, bar_w * hud_stats_.epsilon, 8,
               Color{100, 200, 255, 255});
}

} // namespace renderer
