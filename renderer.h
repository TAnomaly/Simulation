#pragma once

#include "env.h"
#include <raylib.h>
#include <vector>

namespace renderer {

struct HUDStats {
  int episode{0};
  float reward{0.0f};
  int lines{0};
  float epsilon{0.0f};
  float avg_reward{0.0f};
};

class Renderer {
public:
  bool headless{false};

  bool init();
  void shutdown();
  void poll_events();
  bool should_close() const;
  void begin_frame();
  void end_frame();
  void resize();
  void update_camera(const TetrisEnv &, float);
  void draw_scene(const TetrisEnv &env);

  void update_hud(const HUDStats &stats);

private:
  static constexpr int screen_width = 900;
  static constexpr int screen_height = 960;
  static constexpr int board_pixel_width = 10 * 32;
  static constexpr int board_pixel_height = 20 * 32;

  HUDStats hud_stats_{};
  double last_title_update_{0.0};
  float delta_time_{0.016f};

  Rectangle board_rect_{150.0f, 60.0f, static_cast<float>(board_pixel_width),
                        static_cast<float>(board_pixel_height)};

  void draw_board(const TetrisEnv &env);
  void draw_piece(int type, int rotation, int x, int y, Color color);
  void draw_next_piece(const TetrisEnv &env);
  void draw_hud_panel();
};

} // namespace renderer

