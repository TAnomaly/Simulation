#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <random>
#include <vector>

// Grid-based 3D Walking Robot Environment
class RobotWalkingEnv {
public:
  static constexpr int grid_width = 20;
  static constexpr int grid_height = 20;
  static constexpr int grid_size = grid_width * grid_height;
  static constexpr float cell_size = 1.0f;

  // Grid cell types
  enum CellType : int {
    Empty = 0,
    Obstacle = 1,
    Goal = 2,
    Danger = 3  // Holes/lava
  };

  // Robot actions
  enum Action : int {
    None = 0,
    MoveForward,
    MoveBackward,
    TurnLeft,
    TurnRight,
    Jump,
    ActionCount
  };

  struct Vector3f {
    float x{0.0f}, y{0.0f}, z{0.0f};

    float length() const {
      return std::sqrt(x * x + y * y + z * z);
    }

    Vector3f operator-(const Vector3f& other) const {
      return {x - other.x, y - other.y, z - other.z};
    }
  };

  struct RobotState {
    Vector3f position{grid_width / 2.0f, 0.0f, grid_height / 2.0f};
    float rotation{0.0f};  // Yaw angle in radians
    Vector3f velocity{0.0f, 0.0f, 0.0f};
    bool is_jumping{false};
    float jump_timer{0.0f};
    float energy{100.0f};
  };

  RobotWalkingEnv(unsigned seed = std::random_device{}())
      : rng_(seed), dist_01_(0.0f, 1.0f) {
    grid_.assign(grid_size, Empty);
    reset();
  }

  std::vector<float> reset(bool randomize = true) {
    // Reset grid
    std::fill(grid_.begin(), grid_.end(), Empty);

    // Generate random obstacles
    if (randomize) {
      generate_obstacles();
    }

    // Reset robot state
    robot_.position = {grid_width / 2.0f, 0.0f, grid_height / 2.0f};
    robot_.rotation = dist_01_(rng_) * 2.0f * 3.14159f;
    robot_.velocity = {0.0f, 0.0f, 0.0f};
    robot_.is_jumping = false;
    robot_.jump_timer = 0.0f;
    robot_.energy = 100.0f;

    // Set goal position
    do {
      goal_pos_.x = static_cast<float>(std::rand() % grid_width);
      goal_pos_.z = static_cast<float>(std::rand() % grid_height);
    } while (distance_to_goal() < 5.0f);
    goal_pos_.y = 0.0f;

    episode_steps_ = 0;
    total_reward_ = 0.0f;
    game_over_ = false;
    reached_goal_ = false;

    return encode_state();
  }

  std::tuple<std::vector<float>, float, bool> step(int action_index) {
    if (game_over_)
      return {encode_state(), -10.0f, true};

    Action action = static_cast<Action>(std::clamp(action_index, 0, ActionCount - 1));

    float prev_distance = distance_to_goal();

    // Apply action
    apply_action(action);

    // Update physics
    update_physics(0.1f);  // Fixed timestep

    // Calculate reward
    float reward = calculate_reward(action, prev_distance);

    // Check termination conditions
    check_termination();

    episode_steps_++;
    total_reward_ += reward;

    return {encode_state(), reward, game_over_};
  }

  [[nodiscard]] int state_dim() const { return static_cast<int>(state_cache_.size()); }
  [[nodiscard]] int action_space() const { return ActionCount; }

  // Getters for rendering
  [[nodiscard]] const RobotState& robot() const { return robot_; }
  [[nodiscard]] const Vector3f& goal_position() const { return goal_pos_; }
  [[nodiscard]] const std::vector<int>& grid() const { return grid_; }
  [[nodiscard]] int episode_steps() const { return episode_steps_; }
  [[nodiscard]] float total_reward() const { return total_reward_; }
  [[nodiscard]] bool is_goal_reached() const { return reached_goal_; }
  [[nodiscard]] float distance_to_goal() const {
    return (robot_.position - goal_pos_).length();
  }

private:
  RobotState robot_;
  Vector3f goal_pos_;
  std::vector<int> grid_;
  std::vector<float> state_cache_;

  int episode_steps_{0};
  float total_reward_{0.0f};
  bool game_over_{false};
  bool reached_goal_{false};

  std::mt19937 rng_;
  std::uniform_real_distribution<float> dist_01_;

  void generate_obstacles() {
    // Generate random obstacles (walls)
    int num_obstacles = 20 + std::rand() % 30;
    for (int i = 0; i < num_obstacles; ++i) {
      int x = std::rand() % grid_width;
      int z = std::rand() % grid_height;

      // Don't place obstacles at center
      if (std::abs(x - grid_width / 2) < 3 && std::abs(z - grid_height / 2) < 3)
        continue;

      grid_[z * grid_width + x] = Obstacle;
    }

    // Generate some danger zones
    int num_dangers = 5 + std::rand() % 10;
    for (int i = 0; i < num_dangers; ++i) {
      int x = std::rand() % grid_width;
      int z = std::rand() % grid_height;

      if (std::abs(x - grid_width / 2) < 3 && std::abs(z - grid_height / 2) < 3)
        continue;

      grid_[z * grid_width + x] = Danger;
    }
  }

  void apply_action(Action action) {
    const float move_speed = 0.3f;
    const float turn_speed = 0.2f;
    const float energy_cost = 0.5f;

    switch (action) {
    case MoveForward:
      robot_.velocity.x = std::cos(robot_.rotation) * move_speed;
      robot_.velocity.z = std::sin(robot_.rotation) * move_speed;
      robot_.energy -= energy_cost;
      break;

    case MoveBackward:
      robot_.velocity.x = -std::cos(robot_.rotation) * move_speed * 0.5f;
      robot_.velocity.z = -std::sin(robot_.rotation) * move_speed * 0.5f;
      robot_.energy -= energy_cost * 0.7f;
      break;

    case TurnLeft:
      robot_.rotation -= turn_speed;
      robot_.energy -= energy_cost * 0.3f;
      break;

    case TurnRight:
      robot_.rotation += turn_speed;
      robot_.energy -= energy_cost * 0.3f;
      break;

    case Jump:
      if (!robot_.is_jumping) {
        robot_.velocity.y = 2.0f;
        robot_.is_jumping = true;
        robot_.jump_timer = 0.0f;
        robot_.energy -= energy_cost * 2.0f;
      }
      break;

    default:
      break;
    }

    // Normalize rotation
    while (robot_.rotation > 3.14159f) robot_.rotation -= 2.0f * 3.14159f;
    while (robot_.rotation < -3.14159f) robot_.rotation += 2.0f * 3.14159f;

    // Energy bounds
    robot_.energy = std::max(0.0f, std::min(100.0f, robot_.energy));
  }

  void update_physics(float dt) {
    // Update position
    Vector3f new_pos = robot_.position;
    new_pos.x += robot_.velocity.x;
    new_pos.z += robot_.velocity.z;

    // Check collision with obstacles
    if (is_valid_position(new_pos)) {
      robot_.position = new_pos;
    } else {
      // Collision - stop movement
      robot_.velocity.x = 0.0f;
      robot_.velocity.z = 0.0f;
    }

    // Apply friction
    robot_.velocity.x *= 0.8f;
    robot_.velocity.z *= 0.8f;

    // Jump physics
    if (robot_.is_jumping) {
      robot_.position.y += robot_.velocity.y * dt * 10.0f;
      robot_.velocity.y -= 9.8f * dt * 10.0f;  // Gravity
      robot_.jump_timer += dt;

      // Land
      if (robot_.position.y <= 0.0f) {
        robot_.position.y = 0.0f;
        robot_.velocity.y = 0.0f;
        robot_.is_jumping = false;
      }
    }

    // Regenerate energy slowly
    robot_.energy = std::min(100.0f, robot_.energy + 0.05f);
  }

  bool is_valid_position(const Vector3f& pos) const {
    // Check bounds
    if (pos.x < 0.0f || pos.x >= grid_width || pos.z < 0.0f || pos.z >= grid_height)
      return false;

    // Check grid collision
    int gx = static_cast<int>(pos.x);
    int gz = static_cast<int>(pos.z);

    if (gx >= 0 && gx < grid_width && gz >= 0 && gz < grid_height) {
      int cell = grid_[gz * grid_width + gx];
      if (cell == Obstacle)
        return false;
    }

    return true;
  }

  float calculate_reward(Action action, float prev_distance) {
    float reward = 0.0f;

    float current_distance = distance_to_goal();

    // Reward for moving closer to goal
    float distance_improvement = prev_distance - current_distance;
    reward += distance_improvement * 10.0f;

    // Big reward for reaching goal
    if (current_distance < 1.5f) {
      reward += 100.0f;
      reached_goal_ = true;
      game_over_ = true;
      return reward;
    }

    // Check if on danger cell
    int gx = static_cast<int>(robot_.position.x);
    int gz = static_cast<int>(robot_.position.z);
    if (gx >= 0 && gx < grid_width && gz >= 0 && gz < grid_height) {
      int cell = grid_[gz * grid_width + gx];
      if (cell == Danger) {
        reward -= 50.0f;
        game_over_ = true;
      }
    }

    // Small penalty for time (encourage efficiency)
    reward -= 0.1f;

    // Penalty for low energy
    if (robot_.energy < 10.0f) {
      reward -= 1.0f;
    }

    // Small penalty for standing still
    if (action == None) {
      reward -= 0.5f;
    }

    return reward;
  }

  void check_termination() {
    // Check if out of bounds
    if (robot_.position.x < 0.0f || robot_.position.x >= grid_width ||
        robot_.position.z < 0.0f || robot_.position.z >= grid_height) {
      game_over_ = true;
    }

    // Check max steps
    if (episode_steps_ >= 500) {
      game_over_ = true;
    }

    // Check if energy depleted
    if (robot_.energy <= 0.0f) {
      game_over_ = true;
    }
  }

  std::vector<float> encode_state() {
    state_cache_.clear();
    state_cache_.reserve(200);

    // Robot position (normalized)
    state_cache_.push_back(robot_.position.x / grid_width);
    state_cache_.push_back(robot_.position.y / 5.0f);  // Max jump height ~5
    state_cache_.push_back(robot_.position.z / grid_height);

    // Robot orientation
    state_cache_.push_back(std::cos(robot_.rotation));
    state_cache_.push_back(std::sin(robot_.rotation));

    // Robot velocity
    state_cache_.push_back(robot_.velocity.x);
    state_cache_.push_back(robot_.velocity.y);
    state_cache_.push_back(robot_.velocity.z);

    // Robot state flags
    state_cache_.push_back(robot_.is_jumping ? 1.0f : 0.0f);
    state_cache_.push_back(robot_.energy / 100.0f);

    // Goal direction (relative to robot)
    Vector3f to_goal = goal_pos_ - robot_.position;
    float dist = to_goal.length();
    state_cache_.push_back(to_goal.x / grid_width);
    state_cache_.push_back(to_goal.z / grid_height);
    state_cache_.push_back(dist / (grid_width + grid_height));

    // Angle to goal (relative to robot facing direction)
    float goal_angle = std::atan2(to_goal.z, to_goal.x);
    float relative_angle = goal_angle - robot_.rotation;
    while (relative_angle > 3.14159f) relative_angle -= 2.0f * 3.14159f;
    while (relative_angle < -3.14159f) relative_angle += 2.0f * 3.14159f;
    state_cache_.push_back(std::cos(relative_angle));
    state_cache_.push_back(std::sin(relative_angle));

    // Local grid observation (5x5 grid around robot)
    int rx = static_cast<int>(robot_.position.x);
    int rz = static_cast<int>(robot_.position.z);
    for (int dz = -2; dz <= 2; ++dz) {
      for (int dx = -2; dx <= 2; ++dx) {
        int x = rx + dx;
        int z = rz + dz;
        if (x >= 0 && x < grid_width && z >= 0 && z < grid_height) {
          int cell = grid_[z * grid_width + x];
          state_cache_.push_back(cell == Empty ? 0.0f : 1.0f);
          state_cache_.push_back(cell == Obstacle ? 1.0f : 0.0f);
          state_cache_.push_back(cell == Danger ? 1.0f : 0.0f);
        } else {
          state_cache_.push_back(1.0f);  // Out of bounds = obstacle
          state_cache_.push_back(0.0f);
          state_cache_.push_back(0.0f);
        }
      }
    }

    return state_cache_;
  }
};
