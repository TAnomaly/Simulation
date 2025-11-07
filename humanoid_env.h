#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <random>
#include <vector>

// Simplified humanoid walking environment - stable and visual
class HumanoidEnv {
public:
  enum Joint {
    Pelvis = 0,
    Torso,
    Head,
    LeftHip,
    LeftKnee,
    LeftFoot,
    RightHip,
    RightKnee,
    RightFoot,
    LeftShoulder,
    LeftHand,
    RightShoulder,
    RightHand,
    JointCount
  };

  struct Vector3 {
    float x{0.0f}, y{0.0f}, z{0.0f};
    Vector3 operator+(const Vector3& o) const { return {x + o.x, y + o.y, z + o.z}; }
    Vector3 operator-(const Vector3& o) const { return {x - o.x, y - o.y, z - o.z}; }
    Vector3 operator*(float s) const { return {x * s, y * s, z * s}; }
    float length() const { return std::sqrt(x * x + y * y + z * z); }
  };

  struct JointState {
    Vector3 position;
    Vector3 velocity;
    float angle{0.0f};
    float target_angle{0.0f};
  };

  struct HumanoidState {
    std::array<JointState, JointCount> joints;
    Vector3 velocity{0, 0, 0};
    float balance{1.0f};
    bool is_fallen{false};
  };

  HumanoidEnv(unsigned seed = std::random_device{}())
      : rng_(seed), dist_(-1.0f, 1.0f) {
    reset();
  }

  std::vector<float> reset() {
    // Simple standing pose - stable!
    const float BODY_HEIGHT = 1.6f;
    const float LEG_SPACE = 0.25f;

    // Core body
    humanoid_.joints[Pelvis].position = {0, 0.9f, 0};
    humanoid_.joints[Torso].position = {0, 1.2f, 0};
    humanoid_.joints[Head].position = {0, BODY_HEIGHT, 0};

    // Left leg
    humanoid_.joints[LeftHip].position = {-LEG_SPACE, 0.9f, 0};
    humanoid_.joints[LeftKnee].position = {-LEG_SPACE, 0.45f, 0};
    humanoid_.joints[LeftFoot].position = {-LEG_SPACE, 0.0f, 0};

    // Right leg
    humanoid_.joints[RightHip].position = {LEG_SPACE, 0.9f, 0};
    humanoid_.joints[RightKnee].position = {LEG_SPACE, 0.45f, 0};
    humanoid_.joints[RightFoot].position = {LEG_SPACE, 0.0f, 0};

    // Arms
    humanoid_.joints[LeftShoulder].position = {-0.3f, 1.15f, 0};
    humanoid_.joints[LeftHand].position = {-0.3f, 0.7f, 0};
    humanoid_.joints[RightShoulder].position = {0.3f, 1.15f, 0};
    humanoid_.joints[RightHand].position = {0.3f, 0.7f, 0};

    // Reset physics
    for (auto& j : humanoid_.joints) {
      j.velocity = {0, 0, 0};
      j.angle = 0;
      j.target_angle = 0;
    }

    humanoid_.velocity = {0, 0, 0};
    humanoid_.balance = 1.0f;
    humanoid_.is_fallen = false;

    distance_traveled_ = 0.0f;
    episode_steps_ = 0;
    total_reward_ = 0.0f;

    return encode_state();
  }

  std::tuple<std::vector<float>, float, bool> step(const std::vector<float>& actions) {
    if (humanoid_.is_fallen) {
      return {encode_state(), -100.0f, true};
    }

    const float dt = 0.02f;
    const float GRAVITY = -9.8f;

    // Apply actions to joint angles (8 DOF control)
    if (actions.size() >= 8) {
      humanoid_.joints[LeftHip].target_angle = std::clamp(actions[0], -1.5f, 1.5f);
      humanoid_.joints[LeftKnee].target_angle = std::clamp(actions[1], -0.1f, 2.0f);
      humanoid_.joints[RightHip].target_angle = std::clamp(actions[2], -1.5f, 1.5f);
      humanoid_.joints[RightKnee].target_angle = std::clamp(actions[3], -0.1f, 2.0f);
      humanoid_.joints[LeftShoulder].target_angle = std::clamp(actions[4], -1.0f, 1.0f);
      humanoid_.joints[RightShoulder].target_angle = std::clamp(actions[5], -1.0f, 1.0f);
    }

    // Smooth angle interpolation (muscle actuation)
    for (auto& j : humanoid_.joints) {
      j.angle = j.angle * 0.85f + j.target_angle * 0.15f;
    }

    // PHYSICS SIMULATION - Forward Kinematics
    // Update joint positions based on angles
    const float UPPER_LEG = 0.45f;
    const float LOWER_LEG = 0.45f;
    const float LEG_SPACE = 0.25f;

    // Pelvis is the root
    Vector3 pelvis_pos = humanoid_.joints[Pelvis].position;

    // Apply gravity to pelvis
    humanoid_.velocity.y += GRAVITY * dt;
    pelvis_pos.y += humanoid_.velocity.y * dt;

    // Ground collision
    bool left_foot_grounded = false;
    bool right_foot_grounded = false;

    // Left leg FK
    float left_hip_angle = humanoid_.joints[LeftHip].angle;
    float left_knee_angle = humanoid_.joints[LeftKnee].angle;

    humanoid_.joints[LeftHip].position = pelvis_pos + Vector3{-LEG_SPACE, 0, 0};

    Vector3 left_knee_dir{std::sin(left_hip_angle), -std::cos(left_hip_angle), 0};
    humanoid_.joints[LeftKnee].position = humanoid_.joints[LeftHip].position + left_knee_dir * UPPER_LEG;

    Vector3 left_foot_dir{std::sin(left_hip_angle + left_knee_angle), -std::cos(left_hip_angle + left_knee_angle), 0};
    humanoid_.joints[LeftFoot].position = humanoid_.joints[LeftKnee].position + left_foot_dir * LOWER_LEG;

    // Right leg FK
    float right_hip_angle = humanoid_.joints[RightHip].angle;
    float right_knee_angle = humanoid_.joints[RightKnee].angle;

    humanoid_.joints[RightHip].position = pelvis_pos + Vector3{LEG_SPACE, 0, 0};

    Vector3 right_knee_dir{std::sin(right_hip_angle), -std::cos(right_hip_angle), 0};
    humanoid_.joints[RightKnee].position = humanoid_.joints[RightHip].position + right_knee_dir * UPPER_LEG;

    Vector3 right_foot_dir{std::sin(right_hip_angle + right_knee_angle), -std::cos(right_hip_angle + right_knee_angle), 0};
    humanoid_.joints[RightFoot].position = humanoid_.joints[RightKnee].position + right_foot_dir * LOWER_LEG;

    // Foot ground contact
    if (humanoid_.joints[LeftFoot].position.y <= 0.05f) {
      humanoid_.joints[LeftFoot].position.y = 0.0f;
      left_foot_grounded = true;
    }
    if (humanoid_.joints[RightFoot].position.y <= 0.05f) {
      humanoid_.joints[RightFoot].position.y = 0.0f;
      right_foot_grounded = true;
    }

    // Ground support - if at least one foot touches ground
    if (left_foot_grounded || right_foot_grounded) {
      float target_height = 0.9f;
      float foot_avg_y = (humanoid_.joints[LeftFoot].position.y + humanoid_.joints[RightFoot].position.y) * 0.5f;

      humanoid_.joints[Pelvis].position.y = foot_avg_y + target_height;
      humanoid_.velocity.y *= 0.3f; // Damping
    }

    // Upper body FK
    humanoid_.joints[Torso].position = pelvis_pos + Vector3{0, 0.3f, 0};
    humanoid_.joints[Head].position = humanoid_.joints[Torso].position + Vector3{0, 0.4f, 0};

    // Arms FK
    float left_shoulder_angle = humanoid_.joints[LeftShoulder].angle;
    float right_shoulder_angle = humanoid_.joints[RightShoulder].angle;

    humanoid_.joints[LeftShoulder].position = humanoid_.joints[Torso].position + Vector3{-0.3f, 0.05f, 0};
    Vector3 left_arm_dir{std::sin(left_shoulder_angle), -std::cos(left_shoulder_angle), 0};
    humanoid_.joints[LeftHand].position = humanoid_.joints[LeftShoulder].position + left_arm_dir * 0.5f;

    humanoid_.joints[RightShoulder].position = humanoid_.joints[Torso].position + Vector3{0.3f, 0.05f, 0};
    Vector3 right_arm_dir{std::sin(right_shoulder_angle), -std::cos(right_shoulder_angle), 0};
    humanoid_.joints[RightHand].position = humanoid_.joints[RightShoulder].position + right_arm_dir * 0.5f;

    // Forward movement
    float forward_impulse = 0.0f;
    if (left_foot_grounded && std::abs(left_hip_angle) > 0.3f) {
      forward_impulse += left_hip_angle * 0.02f;
    }
    if (right_foot_grounded && std::abs(right_hip_angle) > 0.3f) {
      forward_impulse += right_hip_angle * 0.02f;
    }

    humanoid_.velocity.x = humanoid_.velocity.x * 0.98f + forward_impulse;

    // Move entire body forward
    for (auto& j : humanoid_.joints) {
      j.position.x += humanoid_.velocity.x * dt;
    }

    distance_traveled_ += humanoid_.velocity.x * dt;

    // Balance calculation
    float pelvis_height = humanoid_.joints[Pelvis].position.y;
    float tilt = std::abs(humanoid_.joints[Head].position.x - humanoid_.joints[Pelvis].position.x);

    humanoid_.balance = std::clamp((pelvis_height / 1.2f) * (1.0f - tilt * 0.5f), 0.0f, 1.0f);

    // Fall detection
    if (pelvis_height < 0.3f || humanoid_.balance < 0.2f || std::abs(tilt) > 1.0f) {
      humanoid_.is_fallen = true;
    }

    // Reward function
    float reward = 0.0f;
    reward += humanoid_.velocity.x * 100.0f;           // Forward velocity
    reward += humanoid_.balance * 1.0f;                // Stay upright
    reward += (left_foot_grounded || right_foot_grounded) ? 0.5f : -0.5f; // Ground contact
    reward += 0.1f;                                    // Alive bonus

    if (humanoid_.is_fallen) {
      reward -= 100.0f;
    }

    episode_steps_++;
    total_reward_ += reward;

    bool done = humanoid_.is_fallen || episode_steps_ >= 2000;

    return {encode_state(), reward, done};
  }

  [[nodiscard]] int state_dim() const { return JointCount * 7 + 5; }
  [[nodiscard]] int action_space() const { return 8; }
  [[nodiscard]] const HumanoidState& humanoid() const { return humanoid_; }
  [[nodiscard]] float distance_traveled() const { return distance_traveled_; }
  [[nodiscard]] int steps() const { return episode_steps_; }
  [[nodiscard]] float total_reward() const { return total_reward_; }

private:
  HumanoidState humanoid_;
  std::mt19937 rng_;
  std::uniform_real_distribution<float> dist_;
  float distance_traveled_{0.0f};
  int episode_steps_{0};
  float total_reward_{0.0f};

  std::vector<float> encode_state() {
    std::vector<float> state;
    state.reserve(state_dim());

    for (const auto& j : humanoid_.joints) {
      state.push_back(j.position.x / 10.0f);
      state.push_back(j.position.y / 2.0f);
      state.push_back(j.position.z / 10.0f);
      state.push_back(j.velocity.x);
      state.push_back(j.velocity.y);
      state.push_back(j.velocity.z);
      state.push_back(j.angle / 3.0f);
    }

    state.push_back(humanoid_.velocity.x);
    state.push_back(humanoid_.velocity.y);
    state.push_back(humanoid_.velocity.z);
    state.push_back(humanoid_.balance);
    state.push_back(distance_traveled_ / 10.0f);

    return state;
  }
};
