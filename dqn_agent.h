#pragma once
#include "neural_net.h"
#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <random>
#include <deque>
#include <vector>

struct Experience {
  std::vector<float> state;
  int action{0};
  float reward{0.0f};
  std::vector<float> next_state;
  bool done{false};
  float discount{1.0f};

  Experience() = default;
  Experience(const std::vector<float> &s, int a, float r,
             const std::vector<float> &ns, bool d, float dis)
      : state(s), action(a), reward(r), next_state(ns), done(d),
        discount(dis) {}
};

struct NStepTransition {
  std::vector<float> state;
  int action{0};
  float reward{0.0f};
  std::vector<float> next_state;
  bool done{false};
};



struct FenwickTree {
  std::vector<float> tree;

  void init(size_t size) {
    tree.assign(size + 1, 0.0f);
  }

  void reset() { std::fill(tree.begin(), tree.end(), 0.0f); }

  static size_t lsb(size_t i) { return i & (~i + 1); }

  void update(size_t index, float delta) {
    index += 1;
    while (index < tree.size()) {
      tree[index] += delta;
      index += lsb(index);
    }
  }

  float prefix_sum(size_t index) const {
    float result = 0.0f;
    index += 1;
    while (index > 0) {
      result += tree[index];
      index -= lsb(index);
    }
    return result;
  }

  float total() const {
    if (tree.size() <= 1)
      return 0.0f;
    return prefix_sum(tree.size() - 2);
  }

  size_t find_prefix(float value) const {
    if (tree.size() <= 1)
      return 0;
    size_t idx = 0;
    size_t bit = 1u;
    while (bit < tree.size())
      bit <<= 1u;
    for (bit >>= 1u; bit > 0; bit >>= 1u) {
      size_t next = idx + bit;
      if (next < tree.size() && value > tree[next]) {
        value -= tree[next];
        idx = next;
      }
    }
    return std::min(idx, tree.size() - 2);
  }
};

class ReplayBuffer {
public:
  size_t capacity;
  size_t size{0};
  size_t position{0};
  std::vector<Experience> buffer;
  std::vector<float> priorities;
  std::vector<float> priority_pow;
  FenwickTree tree;
  float alpha;
  float epsilon;
  float max_priority{1.0f};
  std::mt19937 rng;

  explicit ReplayBuffer(size_t cap, float alpha_ = 0.6f,
                        float epsilon_ = 0.01f)
      : capacity(cap), alpha(alpha_), epsilon(epsilon_) {
    buffer.reserve(capacity);
    priorities.assign(capacity, epsilon);
    priority_pow.assign(capacity, std::pow(epsilon, alpha));
    tree.init(capacity);
    std::random_device rd;
    rng.seed(rd());
  }

  inline void add(const std::vector<float> &state, int action, float reward,
                  const std::vector<float> &next_state, bool done,
                  float discount) {
    if (buffer.size() < capacity) {
      buffer.emplace_back(state, action, reward, next_state, done, discount);
      size++;
    } else {
      buffer[position] = Experience(state, action, reward, next_state, done,
                                    discount);
    }

    float priority_base = max_priority;
    float priority = std::pow(priority_base + epsilon, alpha);
    float delta = priority - priority_pow[position];
    priority_pow[position] = priority;
    priorities[position] = priority_base + epsilon;
    tree.update(position, delta);
    if (priorities[position] > max_priority)
      max_priority = priorities[position];

    position = (position + 1) % capacity;
    if (buffer.size() == capacity)
      size = capacity;
  }

  [[nodiscard]] inline bool can_sample(size_t batch_size) const noexcept {
    return size >= batch_size;
  }

  struct Sample {
    std::vector<size_t> indices;
    std::vector<float> weights;
  };

  [[nodiscard]] Sample sample(size_t batch_size, float beta) {
    Sample result;
    if (size == 0) {
      return result;
    }

    result.indices.resize(batch_size);
    result.weights.resize(batch_size, 1.0f);

    float total_priority = size > 0 ? tree.prefix_sum(size - 1) : 0.0f;
    const float min_total = 1e-6f;
    if (!std::isfinite(total_priority) || total_priority <= min_total) {
      std::uniform_int_distribution<size_t> dist(0, size - 1);
      for (auto &idx : result.indices)
        idx = dist(rng);
      return result;
    }

    std::uniform_real_distribution<float> dist(0.0f, total_priority);
    float max_weight = 0.0f;
    for (size_t i = 0; i < batch_size; ++i) {
      float sample_value = dist(rng);
      size_t idx = tree.find_prefix(sample_value);
      idx = std::min(idx, size - 1);
      result.indices[i] = idx;

      float probability = priority_pow[idx] / total_priority;
      probability = std::max(probability, 1e-6f);
      float weight = std::pow(probability * static_cast<float>(size), -beta);
      result.weights[i] = weight;
      if (weight > max_weight)
        max_weight = weight;
    }

    if (max_weight > 0.0f) {
      for (float &w : result.weights)
        w /= max_weight;
    }
    return result;
  }

  void update_priorities(const std::vector<size_t> &indices,
                         const std::vector<float> &td_errors) {
    for (size_t i = 0; i < indices.size(); ++i) {
      size_t idx = indices[i];
      float priority = std::pow(std::fabs(td_errors[i]) + epsilon, alpha);
      float delta = priority - priority_pow[idx];
      priority_pow[idx] = priority;
      priorities[idx] = std::fabs(td_errors[i]) + epsilon;
      tree.update(idx, delta);
      if (priorities[idx] > max_priority)
        max_priority = priorities[idx];
    }
  }

  inline void clear() noexcept {
    buffer.clear();
    size = 0;
    position = 0;
    max_priority = epsilon;
    tree.reset();
    std::fill(priorities.begin(), priorities.end(), epsilon);
    std::fill(priority_pow.begin(), priority_pow.end(), std::pow(epsilon, alpha));
  }
};

class DQNAgent {
public:
  int state_size;
  int action_size;

  DuelingNetwork policy_net;
  DuelingNetwork target_net;
  AdamOptimizer optimizer;

  ReplayBuffer replay_buffer;

  static constexpr float gamma = 0.99f;
  static constexpr float tau = 0.001f;
  static constexpr float eps_start = 1.0f;
  static constexpr float eps_end = 0.05f;
  static constexpr float eps_decay = 0.9995f;
  static constexpr size_t batch_size = 64;
  static constexpr size_t buffer_capacity = 100000;
  static constexpr int target_update_freq = 500;

  float epsilon{eps_start};
  int steps{0};
  bool use_double_dqn{true};
  float beta{0.4f};
  float beta_increment{1.0e-5f};

  std::vector<float> batch_states;
  std::vector<float> batch_next_states;
  std::vector<int> batch_actions;
  std::vector<float> batch_rewards;
  std::vector<bool> batch_dones;
  std::vector<float> batch_weights;
  std::vector<float> batch_td_errors;
  std::vector<float> batch_discounts;
  int n_step{5};
  std::deque<NStepTransition> n_step_buffer;

  DQNAgent(int state_dim, int action_dim,
           const std::vector<int> &shared_hidden = {512, 512, 256},
           const std::vector<int> &stream_hidden = {256, 128})
      : state_size(state_dim), action_size(action_dim),
        policy_net(state_dim, action_dim, shared_hidden, stream_hidden),
        target_net(state_dim, action_dim, shared_hidden, stream_hidden),
        optimizer(0.0001f, 0.9f, 0.999f, 1e-8f, 1e-6f),
        replay_buffer(buffer_capacity, 0.7f, 0.01f) {

    batch_states.resize(batch_size * state_size);
    batch_next_states.resize(batch_size * state_size);
    batch_actions.resize(batch_size);
    batch_rewards.resize(batch_size);
    batch_dones.resize(batch_size);
    batch_weights.resize(batch_size, 1.0f);
    batch_td_errors.resize(batch_size, 0.0f);
    batch_discounts.resize(batch_size, gamma);
    n_step_buffer.clear();

    target_net.copy_from(policy_net);
    optimizer.initialize(policy_net.get_all_layers());
  }

  [[nodiscard]] int act(const std::vector<float> &state) {
    if (static_cast<double>(rand()) / RAND_MAX < static_cast<double>(epsilon)) {
      return rand() % action_size;
    }
    const float *q_values = policy_net.predict(state.data());
    return std::distance(q_values,
                         std::max_element(q_values, q_values + action_size));
  }

  [[nodiscard]] int best_action(const std::vector<float> &state) {
    const float *q_values = policy_net.predict(state.data());
    return std::distance(q_values,
                         std::max_element(q_values, q_values + action_size));
  }

  inline void remember(const std::vector<float> &state, int action,
                       float reward, const std::vector<float> &next_state,
                       bool done) {
    n_step_buffer.push_back(NStepTransition{state, action, reward, next_state,
                                            done});
    if (n_step_buffer.size() >= static_cast<size_t>(n_step))
      produce_n_step_transition();
    if (done)
      flush_n_step_buffer();
  }

  inline float train_step() {
    if (!replay_buffer.can_sample(batch_size))
      return 0.0f;

    auto sample = replay_buffer.sample(batch_size, beta);
    if (sample.indices.empty())
      return 0.0f;
    const auto &indices = sample.indices;
    const auto &weights = sample.weights;

    for (size_t i = 0; i < batch_size; ++i) {
      const auto &exp = replay_buffer.buffer[indices[i]];
      std::memcpy(&batch_states[i * state_size], exp.state.data(),
                  state_size * sizeof(float));
      std::memcpy(&batch_next_states[i * state_size], exp.next_state.data(),
                  state_size * sizeof(float));
      batch_actions[i] = exp.action;
      batch_rewards[i] = exp.reward;
      batch_dones[i] = exp.done;
      batch_weights[i] = weights[i];
      batch_discounts[i] = exp.discount;
    }

    float total_loss = 0.0f;

    // Simplified gradient computation for Dueling DQN
    for (size_t i = 0; i < batch_size; ++i) {
      const float *q_current =
          policy_net.predict(&batch_states[i * state_size]);
      float q_value = q_current[batch_actions[i]];

      float target = batch_rewards[i];
      float discount = batch_discounts[i];
      if (!batch_dones[i]) {
        if (use_double_dqn) {
          const float *q_next_policy =
              policy_net.predict(&batch_next_states[i * state_size]);
          int best_action =
              std::distance(q_next_policy,
                            std::max_element(q_next_policy,
                                             q_next_policy + action_size));

          const float *q_next_target =
              target_net.predict(&batch_next_states[i * state_size]);
          target += discount * q_next_target[best_action];
        } else {
          const float *q_next =
              target_net.predict(&batch_next_states[i * state_size]);
          float max_q_next =
              *std::max_element(q_next, q_next + action_size);
          target += discount * max_q_next;
        }
      }

      float td_error = target - q_value;
      batch_td_errors[i] = std::fabs(td_error);
      total_loss += td_error * td_error * batch_weights[i];

      // Compute gradient for Q-value output
      float grad_scale =
          -2.0f * td_error * batch_weights[i] / static_cast<float>(batch_size);

      // Backprop through advantage stream
      auto &adv_output = policy_net.advantage_stream.back();
      int action = batch_actions[i];

      // Gradient for advantage: dL/dA(s,a) = dL/dQ * dQ/dA
      float mean_factor = 1.0f / static_cast<float>(action_size);
      for (int a = 0; a < action_size; ++a) {
        float dQ_dA = (a == action) ? (1.0f - mean_factor) : -mean_factor;
        adv_output.bias_gradients[a] += grad_scale * dQ_dA;

        const float *prev_activation = adv_output.input_cache.data();
        for (int j = 0; j < adv_output.input_size; ++j) {
          adv_output.weight_gradients[a * adv_output.input_size + j] +=
              grad_scale * dQ_dA * prev_activation[j];
        }
      }

      // Gradient for value: dL/dV = dL/dQ * dQ/dV = dL/dQ * 1
      auto &val_output = policy_net.value_stream.back();
      val_output.bias_gradients[0] += grad_scale;
      const float *val_prev = val_output.input_cache.data();
      for (int j = 0; j < val_output.input_size; ++j) {
        val_output.weight_gradients[j] += grad_scale * val_prev[j];
      }
    }

    // Update using Adam optimizer
    optimizer.step(policy_net.get_all_layers());

    replay_buffer.update_priorities(indices, batch_td_errors);

    if (steps % target_update_freq == 0) {
      target_net.copy_from(policy_net);
    } else {
      target_net.soft_update_from(policy_net, tau);
    }

    beta = std::min(1.0f, beta + beta_increment);
    steps++;
    return total_loss / static_cast<float>(batch_size);
  }

  inline void decay_epsilon() noexcept {
    epsilon = std::max(eps_end, epsilon * eps_decay);
  }

  void flush_n_step_buffer() {
    while (!n_step_buffer.empty())
      produce_n_step_transition(true);
  }

  bool save(const char *filename) const {
    std::ofstream out(filename, std::ios::binary);
    if (!out)
      return false;

    out.write(reinterpret_cast<const char *>(&state_size), sizeof(state_size));
    out.write(reinterpret_cast<const char *>(&action_size),
              sizeof(action_size));
    out.write(reinterpret_cast<const char *>(&epsilon), sizeof(epsilon));
    out.write(reinterpret_cast<const char *>(&steps), sizeof(steps));

    // Save shared layers
    for (const auto &layer : policy_net.shared_layers) {
      out.write(reinterpret_cast<const char *>(layer.weights.data()),
                layer.weights.size() * sizeof(float));
      out.write(reinterpret_cast<const char *>(layer.biases.data()),
                layer.biases.size() * sizeof(float));
    }

    // Save value stream
    for (const auto &layer : policy_net.value_stream) {
      out.write(reinterpret_cast<const char *>(layer.weights.data()),
                layer.weights.size() * sizeof(float));
      out.write(reinterpret_cast<const char *>(layer.biases.data()),
                layer.biases.size() * sizeof(float));
    }

    // Save advantage stream
    for (const auto &layer : policy_net.advantage_stream) {
      out.write(reinterpret_cast<const char *>(layer.weights.data()),
                layer.weights.size() * sizeof(float));
      out.write(reinterpret_cast<const char *>(layer.biases.data()),
                layer.biases.size() * sizeof(float));
    }

    return out.good();
  }

  bool load(const char *filename) {
    std::ifstream in(filename, std::ios::binary);
    if (!in)
      return false;

    int state_dim = 0;
    int action_dim = 0;
    in.read(reinterpret_cast<char *>(&state_dim), sizeof(state_dim));
    in.read(reinterpret_cast<char *>(&action_dim), sizeof(action_dim));

    if (state_dim != state_size || action_dim != action_size)
      return false;

    in.read(reinterpret_cast<char *>(&epsilon), sizeof(epsilon));
    in.read(reinterpret_cast<char *>(&steps), sizeof(steps));

    // Load shared layers
    for (auto &layer : policy_net.shared_layers) {
      in.read(reinterpret_cast<char *>(layer.weights.data()),
              layer.weights.size() * sizeof(float));
      in.read(reinterpret_cast<char *>(layer.biases.data()),
              layer.biases.size() * sizeof(float));
    }

    // Load value stream
    for (auto &layer : policy_net.value_stream) {
      in.read(reinterpret_cast<char *>(layer.weights.data()),
              layer.weights.size() * sizeof(float));
      in.read(reinterpret_cast<char *>(layer.biases.data()),
              layer.biases.size() * sizeof(float));
    }

    // Load advantage stream
    for (auto &layer : policy_net.advantage_stream) {
      in.read(reinterpret_cast<char *>(layer.weights.data()),
              layer.weights.size() * sizeof(float));
      in.read(reinterpret_cast<char *>(layer.biases.data()),
              layer.biases.size() * sizeof(float));
    }

    target_net.copy_from(policy_net);

    return in.good();
  }

private:
  void produce_n_step_transition(bool force = false) {
    if (n_step_buffer.empty())
      return;

    size_t available = n_step_buffer.size();
    if (!force && available < static_cast<size_t>(n_step))
      return;

    size_t max_steps = std::min(static_cast<size_t>(n_step), available);
    float discounted = 0.0f;
    float discount = 1.0f;
    bool terminal = false;
    std::vector<float> next_state_multi = n_step_buffer.front().next_state;
    for (size_t i = 0; i < max_steps; ++i) {
      const auto &trans = n_step_buffer[i];
      discounted += trans.reward * discount;
      discount *= gamma;
      next_state_multi = trans.next_state;
      if (trans.done) {
        terminal = true;
        break;
      }
    }

    float stored_discount = terminal ? 0.0f : discount;

    replay_buffer.add(n_step_buffer.front().state,
                      n_step_buffer.front().action, discounted,
                      next_state_multi, terminal, stored_discount);

    if (terminal) {
      n_step_buffer.clear();
    } else {
      n_step_buffer.pop_front();
      if (force && !n_step_buffer.empty())
        produce_n_step_transition(true);
    }
  }
};
