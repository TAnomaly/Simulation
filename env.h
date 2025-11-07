#pragma once

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <random>
#include <vector>

class TetrisEnv {
public:
  static constexpr int board_width = 10;
  static constexpr int board_height = 20;
  static constexpr int board_size = board_width * board_height;
  static constexpr int piece_type_count = 7;

  enum Action : int {
    None = 0,
    MoveLeft,
    MoveRight,
    RotateCW,
    SoftDrop,
    HardDrop,
    Hold,
    ActionCount
  };

  // For direct placement: (column, rotation) pairs
  static constexpr int PlacementActionCount = board_width * 4;  // 10 columns × 4 rotations = 40 actions

  TetrisEnv(unsigned seed = std::random_device{}())
      : rng_(seed), dist_piece_(0, piece_type_count - 1) {
    board_.assign(board_size, 0);
    reset();
  }

  std::vector<float> reset(bool regen = true) {
    (void)regen;
    std::fill(board_.begin(), board_.end(), 0);
    score_ = 0;
    lines_cleared_ = 0;
    episode_steps_ = 0;
    game_over_ = false;
    hold_piece_type_ = -1;
    can_hold_ = true;

    current_piece_ = random_piece();
    next_piece_type_ = dist_piece_(rng_);
    spawn_piece(current_piece_);
    encode_state();
    return state_;
  }

  std::tuple<std::vector<float>, float, bool> step(int action_index) {
    if (game_over_)
      return {state_, -100.0f, true};

    // Store previous state metrics
    int prev_holes = count_holes();
    int prev_agg_height = compute_aggregate_height();
    int prev_bumpiness = compute_bumpiness();
    int prev_wells = count_wells();
    int prev_row_transitions = count_row_transitions();
    int prev_col_transitions = count_col_transitions();

    Action action =
        static_cast<Action>(std::clamp(action_index, 0, ActionCount - 1));
    float reward = 0.0f;
    bool dropped = false;

    switch (action) {
    case MoveLeft:
      translate_piece(-1, 0);
      break;
    case MoveRight:
      translate_piece(1, 0);
      break;
    case RotateCW:
      rotate_piece();
      break;
    case SoftDrop:
      dropped = drop_one();
      break;
    case HardDrop:
      reward += hard_drop() * 0.1f;
      dropped = true;
      break;
    case Hold:
      if (can_hold_) {
        hold_piece();
        can_hold_ = false;
      }
      break;
    default:
      break;
    }

    gravity_timer_ += gravity_step_;
    if (gravity_timer_ >= 1.0f) {
      bool moved = drop_one();
      gravity_timer_ = 0.0f;
      if (!moved)
        dropped = true;
    }

    if (dropped) {
      lock_piece();
      int cleared = clear_lines();

      // Calculate new state metrics
      int new_holes = count_holes();
      int new_agg_height = compute_aggregate_height();
      int new_bumpiness = compute_bumpiness();
      int new_wells = count_wells();
      int new_row_transitions = count_row_transitions();
      int new_col_transitions = count_col_transitions();

      // Advanced heuristic-based reward (based on Tetris AI research)
      // These weights are tuned based on competitive Tetris AI
      float heuristic_score = 0.0f;

      // Line clears are EXTREMELY important
      if (cleared > 0) {
        lines_cleared_ += cleared;
        // Exponential rewards for combos
        const float line_rewards[] = {0.0f, 10.0f, 30.0f, 60.0f, 100.0f};
        heuristic_score += line_rewards[std::min(cleared, 4)];
      }

      // Holes are very bad (each hole makes game much harder)
      heuristic_score -= (new_holes - prev_holes) * 5.0f;
      heuristic_score -= new_holes * 2.0f;  // Penalize total holes too

      // Height penalties (tall stacks = danger)
      heuristic_score -= (new_agg_height - prev_agg_height) * 0.5f;
      int max_height = 0;
      auto heights = compute_column_heights();
      for (int h : heights) max_height = std::max(max_height, h);
      heuristic_score -= max_height * 0.3f;  // Penalize max column height

      // Bumpiness is bad (makes placing pieces harder)
      heuristic_score -= (new_bumpiness - prev_bumpiness) * 1.0f;
      heuristic_score -= new_bumpiness * 0.2f;

      // Wells can be good or bad depending on depth
      int well_depth_change = new_wells - prev_wells;
      if (well_depth_change > 3) {
        heuristic_score -= well_depth_change * 0.5f;  // Deep wells are bad
      }

      // Transitions (more transitions = more surface roughness)
      heuristic_score -= (new_row_transitions - prev_row_transitions) * 0.1f;
      heuristic_score -= (new_col_transitions - prev_col_transitions) * 0.1f;

      // Reward for keeping board low and clean
      if (new_agg_height < 80) {
        heuristic_score += 1.0f;  // Bonus for low board
      }

      // Complete line bonus (filled lines ready to clear)
      int complete_lines = count_complete_lines();
      heuristic_score += complete_lines * 3.0f;

      reward += heuristic_score;
      spawn_next_piece();
    }

    episode_steps_++;

    encode_state();
    return {state_, reward, game_over_};
  }

  [[nodiscard]] int state_dim() const { return static_cast<int>(state_.size()); }
  [[nodiscard]] int action_space() const { return ActionCount; }
  [[nodiscard]] int placement_action_space() const { return PlacementActionCount; }

  // REVOLUTIONARY: Direct placement - agent chooses WHERE to place piece
  std::tuple<std::vector<float>, float, bool> step_placement(int placement_action) {
    if (game_over_)
      return {state_, -100.0f, true};

    // Decode action: column (0-9) and rotation (0-3)
    int target_column = placement_action % board_width;
    int target_rotation = placement_action / board_width;

    // Store metrics before placement
    int prev_holes = count_holes();
    int prev_agg_height = compute_aggregate_height();
    int prev_bumpiness = compute_bumpiness();

    // Set piece to target rotation
    current_piece_.rotation = target_rotation;

    // Try to place at target column (find valid x position)
    current_piece_.x = target_column;
    current_piece_.y = 0;

    // Adjust position if it collides with walls
    while (current_piece_.x > 0 && collides(current_piece_)) {
      current_piece_.x--;
    }
    while (current_piece_.x < board_width - 4 && collides(current_piece_)) {
      current_piece_.x++;
    }

    // If still colliding at top, game over
    if (collides(current_piece_)) {
      game_over_ = true;
      encode_state();
      return {state_, -100.0f, true};
    }

    // Drop piece to final position
    while (!collides_below()) {
      current_piece_.y++;
    }

    // Lock piece
    lock_piece();
    int cleared = clear_lines();

    // Calculate heuristic reward IMMEDIATELY
    float reward = calculate_placement_reward(prev_holes, prev_agg_height,
                                               prev_bumpiness, cleared);

    // Spawn next piece
    spawn_next_piece();
    episode_steps_++;

    encode_state();
    return {state_, reward, game_over_};
  }

private:
  bool collides_below() const {
    Piece test = current_piece_;
    test.y += 1;
    return collides(test);
  }

  // PRO-LEVEL normalized reward function
  float calculate_placement_reward(int prev_holes, int prev_agg_height,
                                    int prev_bumpiness, int cleared) {
    float reward = 0.0f;

    // LINE CLEARS - Primary objective! (BOOSTED 10x)
    if (cleared > 0) {
      const float line_rewards[] = {0.0f, 10.0f, 30.0f, 60.0f, 120.0f};
      reward += line_rewards[std::min(cleared, 4)];
    }

    // Get new metrics
    int new_holes = count_holes();
    int new_agg_height = compute_aggregate_height();
    int new_bumpiness = compute_bumpiness();
    auto heights = compute_column_heights();

    // Max height
    int max_height = 0;
    for (int h : heights) max_height = std::max(max_height, h);

    // Normalized penalties (keep reward scale reasonable)
    float hole_penalty = (new_holes - prev_holes) * 0.5f + new_holes * 0.1f;
    float height_penalty = max_height / 20.0f;  // Normalize by board height
    float bumpiness_penalty = new_bumpiness / 40.0f;  // Normalize

    reward -= hole_penalty;
    reward -= height_penalty;
    reward -= bumpiness_penalty;

    // Bonuses for good states
    if (max_height < 10) reward += 0.5f;
    if (max_height < 5) reward += 1.0f;
    if (new_holes == 0) reward += 0.3f;  // Bonus for no holes

    // Complete lines (about to clear)
    int complete_lines = count_complete_lines();
    reward += complete_lines * 0.5f;

    // Survival bonus
    reward += 0.1f;

    return reward;
  }

public:
  [[nodiscard]] int total_lines() const { return lines_cleared_; }
  [[nodiscard]] int score() const { return score_; }
  [[nodiscard]] const std::vector<int> &board() const { return board_; }
  [[nodiscard]] int current_piece_type() const { return current_piece_.type; }
  [[nodiscard]] const std::array<int, 4> &current_shape() const {
    return shapes_[current_piece_.type][current_piece_.rotation];
  }
  [[nodiscard]] int current_x() const { return current_piece_.x; }
  [[nodiscard]] int current_y() const { return current_piece_.y; }
  [[nodiscard]] int next_piece_type() const { return next_piece_type_; }
  [[nodiscard]] int hold_piece_type() const { return hold_piece_type_; }
  [[nodiscard]] bool can_hold() const { return can_hold_; }

  static const std::array<int, 4> &shape(int type, int rotation) {
    return shapes_[type][rotation];
  }

private:
  struct Piece {
    int type{0};
    int rotation{0};
    int x{0};
    int y{0};
  };

  std::vector<int> board_;
  std::vector<float> state_;
  Piece current_piece_{};
  int next_piece_type_{0};
  int hold_piece_type_{-1};
  bool can_hold_{true};
  int score_{0};
  int lines_cleared_{0};
  int episode_steps_{0};
  bool game_over_{false};
  float gravity_step_{0.016f};
  float gravity_timer_{0.0f};

  std::mt19937 rng_;
  std::uniform_int_distribution<int> dist_piece_;

  static constexpr std::array<std::array<std::array<int, 4>, 4>, piece_type_count>
      shapes_ = {{
          // I
          {{{{0, 0, 0, 0}}, {{1, 5, 9, 13}}, {{4, 5, 6, 7}}, {{2, 6, 10, 14}}}},
          // O
          {{{{1, 2, 5, 6}}, {{1, 2, 5, 6}}, {{1, 2, 5, 6}}, {{1, 2, 5, 6}}}},
          // T
          {{{{1, 4, 5, 6}}, {{1, 5, 6, 9}}, {{4, 5, 6, 9}}, {{1, 4, 5, 9}}}},
          // S
          {{{{1, 2, 4, 5}}, {{1, 5, 6, 10}}, {{5, 6, 8, 9}}, {{0, 4, 5, 9}}}},
          // Z
          {{{{0, 1, 5, 6}}, {{2, 5, 6, 9}}, {{4, 5, 9, 10}}, {{1, 4, 5, 8}}}},
          // J
          {{{{0, 4, 5, 6}}, {{1, 2, 5, 9}}, {{4, 5, 6, 10}}, {{1, 5, 8, 9}}}},
          // L
          {{{{2, 4, 5, 6}}, {{1, 5, 9, 10}}, {{4, 5, 6, 8}}, {{0, 1, 5, 9}}}},
      }};

  Piece random_piece() {
    Piece p;
    p.type = dist_piece_(rng_);
    p.rotation = 0;
    p.x = board_width / 2 - 2;
    p.y = 0;
    return p;
  }

  void spawn_piece(Piece &piece) {
    piece.rotation = 0;
    piece.x = board_width / 2 - 2;
    piece.y = 0;
    if (collides(piece)) {
      game_over_ = true;
    }
  }

  void spawn_next_piece() {
    current_piece_.type = next_piece_type_;
    next_piece_type_ = dist_piece_(rng_);
    current_piece_.rotation = 0;
    current_piece_.x = board_width / 2 - 2;
    current_piece_.y = 0;
    gravity_timer_ = 0.0f;
    can_hold_ = true;  // Reset hold ability when new piece spawns
    if (collides(current_piece_)) {
      game_over_ = true;
    }
  }

  void hold_piece() {
    if (hold_piece_type_ == -1) {
      // First time holding - store current piece and spawn next
      hold_piece_type_ = current_piece_.type;
      current_piece_.type = next_piece_type_;
      next_piece_type_ = dist_piece_(rng_);
    } else {
      // Swap current piece with hold piece
      int temp = current_piece_.type;
      current_piece_.type = hold_piece_type_;
      hold_piece_type_ = temp;
    }
    // Reset piece position
    current_piece_.rotation = 0;
    current_piece_.x = board_width / 2 - 2;
    current_piece_.y = 0;
    gravity_timer_ = 0.0f;

    if (collides(current_piece_)) {
      game_over_ = true;
    }
  }

  bool collides(const Piece &piece) const {
    const auto &shape = shapes_[piece.type][piece.rotation];
    for (int cell : shape) {
      int px = cell % 4;
      int py = cell / 4;
      int x = piece.x + px;
      int y = piece.y + py;
      if (x < 0 || x >= board_width)
        return true;
      if (y >= board_height)
        return true;
      if (y >= 0 && board_[y * board_width + x] != 0)
        return true;
    }
    return false;
  }

  void translate_piece(int dx, int dy) {
    Piece moved = current_piece_;
    moved.x += dx;
    moved.y += dy;
    if (!collides(moved))
      current_piece_ = moved;
  }

  void rotate_piece() {
    Piece rotated = current_piece_;
    rotated.rotation = (rotated.rotation + 1) % 4;
    if (!collides(rotated))
      current_piece_ = rotated;
  }

  bool drop_one() {
    Piece moved = current_piece_;
    moved.y += 1;
    if (!collides(moved)) {
      current_piece_ = moved;
      return true;
    }
    return false;
  }

  float hard_drop() {
    float distance = 0.0f;
    while (drop_one())
      distance += 0.05f;
    return distance;
  }

  void lock_piece() {
    const auto &shape = shapes_[current_piece_.type][current_piece_.rotation];
    for (int cell : shape) {
      int px = cell % 4;
      int py = cell / 4;
      int x = current_piece_.x + px;
      int y = current_piece_.y + py;
      if (x >= 0 && x < board_width && y >= 0 && y < board_height) {
        board_[y * board_width + x] = current_piece_.type + 1;
      }
    }
  }

  int clear_lines() {
    int cleared = 0;
    for (int y = board_height - 1; y >= 0; --y) {
      bool full = true;
      for (int x = 0; x < board_width; ++x) {
        if (!board_[y * board_width + x]) {
          full = false;
          break;
        }
      }
      if (full) {
        cleared++;
        for (int yy = y; yy > 0; --yy) {
          for (int x = 0; x < board_width; ++x) {
            board_[yy * board_width + x] = board_[(yy - 1) * board_width + x];
          }
        }
        for (int x = 0; x < board_width; ++x)
          board_[x] = 0;
        y++;
      }
    }
    if (cleared > 0) {
      score_ += 10 * cleared * cleared;
      gravity_step_ = std::max(0.01f, gravity_step_ - cleared * 0.001f);
    }
    return cleared;
  }

  std::array<int, board_width> compute_column_heights() const {
    std::array<int, board_width> heights{};
    for (int x = 0; x < board_width; ++x) {
      for (int y = 0; y < board_height; ++y) {
        if (board_[y * board_width + x] != 0) {
          heights[x] = board_height - y;
          break;
        }
      }
    }
    return heights;
  }

  int count_holes() const {
    int holes = 0;
    for (int x = 0; x < board_width; ++x) {
      bool found_block = false;
      for (int y = 0; y < board_height; ++y) {
        if (board_[y * board_width + x] != 0) {
          found_block = true;
        } else if (found_block) {
          holes++;
        }
      }
    }
    return holes;
  }

  int compute_bumpiness() const {
    auto heights = compute_column_heights();
    int bumpiness = 0;
    for (int x = 0; x < board_width - 1; ++x) {
      bumpiness += std::abs(heights[x] - heights[x + 1]);
    }
    return bumpiness;
  }

  int compute_aggregate_height() const {
    auto heights = compute_column_heights();
    int total = 0;
    for (int h : heights)
      total += h;
    return total;
  }

  int count_wells() const {
    auto heights = compute_column_heights();
    int wells = 0;
    for (int x = 0; x < board_width; ++x) {
      int left_height = (x > 0) ? heights[x - 1] : board_height;
      int right_height = (x < board_width - 1) ? heights[x + 1] : board_height;
      int depth = std::min(left_height, right_height) - heights[x];
      if (depth > 0)
        wells += depth;
    }
    return wells;
  }

  int count_row_transitions() const {
    int transitions = 0;
    for (int y = 0; y < board_height; ++y) {
      for (int x = 0; x < board_width - 1; ++x) {
        bool current = board_[y * board_width + x] != 0;
        bool next = board_[y * board_width + x + 1] != 0;
        if (current != next) transitions++;
      }
      // Transitions at edges
      if (board_[y * board_width] == 0) transitions++;
      if (board_[y * board_width + board_width - 1] == 0) transitions++;
    }
    return transitions;
  }

  int count_col_transitions() const {
    int transitions = 0;
    for (int x = 0; x < board_width; ++x) {
      for (int y = 0; y < board_height - 1; ++y) {
        bool current = board_[y * board_width + x] != 0;
        bool next = board_[(y + 1) * board_width + x] != 0;
        if (current != next) transitions++;
      }
      // Transition at bottom
      if (board_[(board_height - 1) * board_width + x] == 0) transitions++;
    }
    return transitions;
  }

  int count_complete_lines() const {
    int complete = 0;
    for (int y = 0; y < board_height; ++y) {
      bool full = true;
      for (int x = 0; x < board_width; ++x) {
        if (board_[y * board_width + x] == 0) {
          full = false;
          break;
        }
      }
      if (full) complete++;
    }
    return complete;
  }

  void encode_state() {
    state_.clear();
    state_.reserve(board_size + 80);

    // Board representation (normalized)
    for (int cell : board_)
      state_.push_back(cell > 0 ? 1.0f : 0.0f);

    // Current piece info
    state_.push_back(static_cast<float>(current_piece_.x) /
                     static_cast<float>(board_width));
    state_.push_back(static_cast<float>(current_piece_.y) /
                     static_cast<float>(board_height));
    state_.push_back(static_cast<float>(current_piece_.rotation) / 3.0f);

    // Current piece type (one-hot)
    for (int i = 0; i < piece_type_count; ++i)
      state_.push_back(i == current_piece_.type ? 1.0f : 0.0f);

    // Next piece type (one-hot)
    for (int i = 0; i < piece_type_count; ++i)
      state_.push_back(i == next_piece_type_ ? 1.0f : 0.0f);

    // Hold piece type (one-hot)
    for (int i = 0; i < piece_type_count; ++i)
      state_.push_back(i == hold_piece_type_ ? 1.0f : 0.0f);

    // Can hold flag
    state_.push_back(can_hold_ ? 1.0f : 0.0f);

    // Engineered features
    auto heights = compute_column_heights();
    for (int h : heights)
      state_.push_back(static_cast<float>(h) / static_cast<float>(board_height));

    // Max and min heights
    int max_height = 0, min_height = board_height;
    for (int h : heights) {
      max_height = std::max(max_height, h);
      if (h > 0) min_height = std::min(min_height, h);
    }
    state_.push_back(static_cast<float>(max_height) / static_cast<float>(board_height));
    state_.push_back(static_cast<float>(min_height) / static_cast<float>(board_height));

    // Advanced metrics
    int holes = count_holes();
    int bumpiness = compute_bumpiness();
    int agg_height = compute_aggregate_height();
    int wells = count_wells();
    int row_trans = count_row_transitions();
    int col_trans = count_col_transitions();
    int complete_lines = count_complete_lines();

    state_.push_back(static_cast<float>(holes) / 20.0f);
    state_.push_back(static_cast<float>(bumpiness) / 50.0f);
    state_.push_back(static_cast<float>(agg_height) / 200.0f);
    state_.push_back(static_cast<float>(wells) / 30.0f);
    state_.push_back(static_cast<float>(row_trans) / 100.0f);
    state_.push_back(static_cast<float>(col_trans) / 100.0f);
    state_.push_back(static_cast<float>(complete_lines) / 4.0f);

    // Holes per column
    for (int x = 0; x < board_width; ++x) {
      int col_holes = 0;
      bool found_block = false;
      for (int y = 0; y < board_height; ++y) {
        if (board_[y * board_width + x] != 0) {
          found_block = true;
        } else if (found_block) {
          col_holes++;
        }
      }
      state_.push_back(static_cast<float>(col_holes) / 10.0f);
    }
  }
};
