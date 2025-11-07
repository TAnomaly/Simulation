/**
 * C51 (Categorical DQN) - Distributional Reinforcement Learning
 * Paper: A Distributional Perspective on Reinforcement Learning (Bellemare et al. 2017)
 *
 * Instead of learning E[Z(s,a)] (expected return), learn the full distribution Z(s,a)
 * Discretizes return distribution into N atoms with support [V_min, V_max]
 */

#pragma once
#include "neural_net.h"
#include "noisy_neural_net.h"
#include <algorithm>
#include <cmath>
#include <cstring>
#include <fstream>
#include <random>
#include <deque>
#include <vector>

// C51 Network - outputs distribution over returns for each action
class C51Network {
public:
    std::vector<DenseLayer> shared_layers;
    std::vector<DenseLayer> output_layer;

    int state_size;
    int action_size;
    int num_atoms;
    float v_min;
    float v_max;
    float delta_z;

    std::vector<float> support;  // Atom values [V_min, ..., V_max]
    std::vector<float> output;   // action_size * num_atoms probabilities

    C51Network(int state_dim, int action_dim, int n_atoms = 51,
               float vmin = -10.0f, float vmax = 10.0f,
               const std::vector<int> &hidden_sizes = {512, 512, 256})
        : state_size(state_dim), action_size(action_dim),
          num_atoms(n_atoms), v_min(vmin), v_max(vmax) {

        // Compute support
        delta_z = (v_max - v_min) / (num_atoms - 1);
        support.resize(num_atoms);
        for (int i = 0; i < num_atoms; ++i) {
            support[i] = v_min + i * delta_z;
        }

        // Build shared layers
        int current_size = state_dim;
        for (int hidden_size : hidden_sizes) {
            shared_layers.emplace_back(current_size, hidden_size);
            current_size = hidden_size;
        }

        // Output layer: action_size * num_atoms
        output_layer.emplace_back(current_size, action_size * num_atoms);
        output.resize(action_size * num_atoms);
    }

    // Softmax over atoms for each action
    inline void softmax_atoms(float *logits, int action_idx) noexcept {
        float *action_logits = &logits[action_idx * num_atoms];

        // Find max for numerical stability
        float max_logit = action_logits[0];
        for (int i = 1; i < num_atoms; ++i) {
            max_logit = std::max(max_logit, action_logits[i]);
        }

        // Compute exp and sum
        float sum = 0.0f;
        for (int i = 0; i < num_atoms; ++i) {
            action_logits[i] = std::exp(action_logits[i] - max_logit);
            sum += action_logits[i];
        }

        // Normalize
        for (int i = 0; i < num_atoms; ++i) {
            action_logits[i] /= sum;
        }
    }

    [[nodiscard]] inline const float *predict(const float *input) noexcept {
        // Forward through shared layers
        const float *current = input;
        for (size_t i = 0; i < shared_layers.size(); ++i) {
            current = shared_layers[i].forward(current);
            shared_layers[i].apply_leaky_relu(0.01f);
        }

        // Output layer (no activation - will apply softmax)
        current = output_layer[0].forward(current);
        std::memcpy(output.data(), current, output.size() * sizeof(float));

        // Apply softmax over atoms for each action
        for (int a = 0; a < action_size; ++a) {
            softmax_atoms(output.data(), a);
        }

        return output.data();
    }

    // Get expected Q-value for action (for action selection)
    [[nodiscard]] inline float get_q_value(const float *distribution, int action) const noexcept {
        float q = 0.0f;
        const float *action_dist = &distribution[action * num_atoms];
        for (int i = 0; i < num_atoms; ++i) {
            q += action_dist[i] * support[i];
        }
        return q;
    }

    // Get all Q-values
    inline void get_all_q_values(const float *distribution, float *q_values) const noexcept {
        for (int a = 0; a < action_size; ++a) {
            q_values[a] = get_q_value(distribution, a);
        }
    }

    inline void copy_from(const C51Network &other) noexcept {
        for (size_t i = 0; i < shared_layers.size(); ++i) {
            shared_layers[i].copy_weights_from(other.shared_layers[i]);
        }
        output_layer[0].copy_weights_from(other.output_layer[0]);
    }

    inline void soft_update_from(const C51Network &other, float tau) noexcept {
        for (size_t i = 0; i < shared_layers.size(); ++i) {
            shared_layers[i].soft_update_from(other.shared_layers[i], tau);
        }
        output_layer[0].soft_update_from(other.output_layer[0], tau);
    }

    std::vector<DenseLayer*> get_all_layers() {
        std::vector<DenseLayer*> all_layers;
        for (auto &layer : shared_layers) all_layers.push_back(&layer);
        all_layers.push_back(&output_layer[0]);
        return all_layers;
    }
};

// C51 Agent with Distributional RL
class C51Agent {
public:
    int state_size;
    int action_size;
    int num_atoms;

    C51Network policy_net;
    C51Network target_net;
    AdamOptimizer optimizer;

    ReplayBuffer replay_buffer;

    static constexpr float gamma = 0.99f;
    static constexpr float tau = 0.001f;
    static constexpr size_t batch_size = 64;
    static constexpr size_t buffer_capacity = 100000;
    static constexpr int target_update_freq = 500;

    float epsilon{1.0f};
    int steps{0};
    float beta{0.4f};
    float beta_increment{1.0e-5f};

    std::vector<float> batch_states;
    std::vector<float> batch_next_states;
    std::vector<int> batch_actions;
    std::vector<float> batch_rewards;
    std::vector<bool> batch_dones;
    std::vector<float> batch_weights;
    std::vector<float> batch_td_errors;

    // For distributional update
    std::vector<float> m_probs;  // Projected target distribution

    C51Agent(int state_dim, int action_dim,
             const std::vector<int> &hidden = {512, 512, 256})
        : state_size(state_dim), action_size(action_dim), num_atoms(51),
          policy_net(state_dim, action_dim, 51, -10.0f, 10.0f, hidden),
          target_net(state_dim, action_dim, 51, -10.0f, 10.0f, hidden),
          optimizer(0.0001f, 0.9f, 0.999f, 1e-8f, 1e-6f),
          replay_buffer(buffer_capacity, 0.7f, 0.01f) {

        batch_states.resize(batch_size * state_size);
        batch_next_states.resize(batch_size * state_size);
        batch_actions.resize(batch_size);
        batch_rewards.resize(batch_size);
        batch_dones.resize(batch_size);
        batch_weights.resize(batch_size, 1.0f);
        batch_td_errors.resize(batch_size, 0.0f);
        m_probs.resize(batch_size * num_atoms);

        target_net.copy_from(policy_net);
        optimizer.initialize(policy_net.get_all_layers());
    }

    [[nodiscard]] int act(const std::vector<float> &state) {
        // Epsilon-greedy (can be replaced with Noisy Networks)
        if (static_cast<double>(rand()) / RAND_MAX < static_cast<double>(epsilon)) {
            return rand() % action_size;
        }

        const float *distribution = policy_net.predict(state.data());

        // Select action with highest expected Q-value
        float best_q = -1e9f;
        int best_action = 0;
        for (int a = 0; a < action_size; ++a) {
            float q = policy_net.get_q_value(distribution, a);
            if (q > best_q) {
                best_q = q;
                best_action = a;
            }
        }
        return best_action;
    }

    inline void remember(const std::vector<float> &state, int action,
                         float reward, const std::vector<float> &next_state,
                         bool done) {
        replay_buffer.add(state, action, reward, next_state, done, gamma);
    }

    inline float train_step() {
        if (!replay_buffer.can_sample(batch_size))
            return 0.0f;

        auto sample = replay_buffer.sample(batch_size, beta);
        if (sample.indices.empty())
            return 0.0f;

        const auto &indices = sample.indices;
        const auto &weights = sample.weights;

        // Prepare batch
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
        }

        float total_loss = 0.0f;

        // Compute target distributions
        for (size_t i = 0; i < batch_size; ++i) {
            const float *next_dist = target_net.predict(&batch_next_states[i * state_size]);

            // Select greedy action from policy net
            std::vector<float> q_values(action_size);
            policy_net.get_all_q_values(
                policy_net.predict(&batch_next_states[i * state_size]),
                q_values.data()
            );
            int best_action = std::distance(q_values.begin(),
                                           std::max_element(q_values.begin(), q_values.end()));

            // Get target distribution for best action
            const float *target_action_dist = &next_dist[best_action * num_atoms];

            // Compute projected distribution (Categorical Bellman operator)
            std::vector<float> m(num_atoms, 0.0f);

            for (int j = 0; j < num_atoms; ++j) {
                if (batch_dones[i]) {
                    // Terminal: distribution collapses to reward
                    float Tz = batch_rewards[i];
                    Tz = std::max(policy_net.v_min, std::min(policy_net.v_max, Tz));

                    float b = (Tz - policy_net.v_min) / policy_net.delta_z;
                    int l = static_cast<int>(std::floor(b));
                    int u = static_cast<int>(std::ceil(b));

                    if (l == u) {
                        m[l] += 1.0f;
                    } else {
                        m[l] += (u - b);
                        m[u] += (b - l);
                    }
                } else {
                    // Non-terminal: project through Bellman operator
                    float Tz = batch_rewards[i] + gamma * policy_net.support[j];
                    Tz = std::max(policy_net.v_min, std::min(policy_net.v_max, Tz));

                    float b = (Tz - policy_net.v_min) / policy_net.delta_z;
                    int l = static_cast<int>(std::floor(b));
                    int u = static_cast<int>(std::ceil(b));

                    if (l >= 0 && l < num_atoms) {
                        m[l] += target_action_dist[j] * (u - b);
                    }
                    if (u >= 0 && u < num_atoms && l != u) {
                        m[u] += target_action_dist[j] * (b - l);
                    }
                }
            }

            // Store projected distribution
            std::memcpy(&m_probs[i * num_atoms], m.data(), num_atoms * sizeof(float));
        }

        // Compute loss and gradients
        for (size_t i = 0; i < batch_size; ++i) {
            const float *current_dist = policy_net.predict(&batch_states[i * state_size]);
            const float *current_action_dist = &current_dist[batch_actions[i] * num_atoms];
            const float *target_dist = &m_probs[i * num_atoms];

            // Cross-entropy loss: -sum(m * log(p))
            float loss = 0.0f;
            for (int j = 0; j < num_atoms; ++j) {
                float p = std::max(1e-8f, current_action_dist[j]);
                loss -= target_dist[j] * std::log(p);
            }
            loss *= batch_weights[i];
            total_loss += loss;

            // Compute gradients (simplified - output layer only)
            auto &output_layer = policy_net.output_layer[0];
            int action = batch_actions[i];

            for (int j = 0; j < num_atoms; ++j) {
                int out_idx = action * num_atoms + j;
                float grad = (current_action_dist[j] - target_dist[j]) * batch_weights[i];

                output_layer.bias_gradients[out_idx] += grad / batch_size;

                const float *prev_activation = output_layer.input_cache.data();
                for (int k = 0; k < output_layer.input_size; ++k) {
                    output_layer.weight_gradients[out_idx * output_layer.input_size + k] +=
                        grad * prev_activation[k] / batch_size;
                }
            }

            // TD error for PER (use KL divergence as proxy)
            float kl_div = 0.0f;
            for (int j = 0; j < num_atoms; ++j) {
                if (target_dist[j] > 0.0f) {
                    kl_div += target_dist[j] * std::log(target_dist[j] / std::max(1e-8f, current_action_dist[j]));
                }
            }
            batch_td_errors[i] = std::abs(kl_div);
        }

        // Update networks
        optimizer.step(policy_net.get_all_layers());
        replay_buffer.update_priorities(indices, batch_td_errors);

        if (steps % target_update_freq == 0) {
            target_net.copy_from(policy_net);
        } else {
            target_net.soft_update_from(policy_net, tau);
        }

        beta = std::min(1.0f, beta + beta_increment);
        steps++;

        return total_loss / batch_size;
    }

    void set_epsilon(float eps) { epsilon = eps; }

    bool save(const char *filename) const {
        std::ofstream out(filename, std::ios::binary);
        if (!out) return false;

        out.write(reinterpret_cast<const char *>(&state_size), sizeof(state_size));
        out.write(reinterpret_cast<const char *>(&action_size), sizeof(action_size));
        out.write(reinterpret_cast<const char *>(&num_atoms), sizeof(num_atoms));
        out.write(reinterpret_cast<const char *>(&epsilon), sizeof(epsilon));
        out.write(reinterpret_cast<const char *>(&steps), sizeof(steps));

        // Save all layers
        for (const auto &layer : policy_net.shared_layers) {
            out.write(reinterpret_cast<const char *>(layer.weights.data()),
                     layer.weights.size() * sizeof(float));
            out.write(reinterpret_cast<const char *>(layer.biases.data()),
                     layer.biases.size() * sizeof(float));
        }

        const auto &output_layer = policy_net.output_layer[0];
        out.write(reinterpret_cast<const char *>(output_layer.weights.data()),
                 output_layer.weights.size() * sizeof(float));
        out.write(reinterpret_cast<const char *>(output_layer.biases.data()),
                 output_layer.biases.size() * sizeof(float));

        return out.good();
    }

    bool load(const char *filename) {
        std::ifstream in(filename, std::ios::binary);
        if (!in) return false;

        int state_dim, action_dim, n_atoms;
        in.read(reinterpret_cast<char *>(&state_dim), sizeof(state_dim));
        in.read(reinterpret_cast<char *>(&action_dim), sizeof(action_dim));
        in.read(reinterpret_cast<char *>(&n_atoms), sizeof(n_atoms));

        if (state_dim != state_size || action_dim != action_size || n_atoms != num_atoms)
            return false;

        in.read(reinterpret_cast<char *>(&epsilon), sizeof(epsilon));
        in.read(reinterpret_cast<char *>(&steps), sizeof(steps));

        // Load all layers
        for (auto &layer : policy_net.shared_layers) {
            in.read(reinterpret_cast<char *>(layer.weights.data()),
                   layer.weights.size() * sizeof(float));
            in.read(reinterpret_cast<char *>(layer.biases.data()),
                   layer.biases.size() * sizeof(float));
        }

        auto &output_layer = policy_net.output_layer[0];
        in.read(reinterpret_cast<char *>(output_layer.weights.data()),
               output_layer.weights.size() * sizeof(float));
        in.read(reinterpret_cast<char *>(output_layer.biases.data()),
               output_layer.biases.size() * sizeof(float));

        target_net.copy_from(policy_net);
        return in.good();
    }
};
