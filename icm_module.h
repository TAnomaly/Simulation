/**
 * Intrinsic Curiosity Module (ICM)
 * Paper: Curiosity-driven Exploration by Self-supervised Prediction (Pathak et al. 2017)
 *
 * Provides intrinsic reward based on prediction error
 * Components:
 * 1. Feature encoder: φ(s) - extract features from state
 * 2. Inverse model: predict action from φ(s), φ(s') - ensure good features
 * 3. Forward model: predict φ(s') from φ(s), a - curiosity signal
 *
 * Intrinsic reward: r_i = η/2 * ||φ(s') - φ̂(s')||²
 */

#pragma once
#include "neural_net.h"
#include <algorithm>
#include <cmath>
#include <cstring>
#include <vector>

class ICMModule {
public:
    int state_size;
    int action_size;
    int feature_size;

    // Feature encoder: state -> feature representation
    NeuralNetwork feature_encoder;

    // Inverse model: (φ(s), φ(s')) -> action (classification)
    NeuralNetwork inverse_model;

    // Forward model: (φ(s), action) -> φ(s')
    NeuralNetwork forward_model;

    AdamOptimizer feature_optimizer;
    AdamOptimizer inverse_optimizer;
    AdamOptimizer forward_optimizer;

    float eta;              // Intrinsic reward scaling
    float beta;             // Weight for inverse model loss (0.2 typical)
    float lambda_feature;   // Feature loss weight

    std::vector<float> current_features;
    std::vector<float> next_features;
    std::vector<float> predicted_next_features;
    std::vector<float> action_onehot;

    ICMModule(int state_dim, int action_dim, int feature_dim = 128,
              float eta_ = 0.01f, float beta_ = 0.2f, float lambda_ = 0.1f)
        : state_size(state_dim), action_size(action_dim),
          feature_size(feature_dim),
          feature_encoder({state_dim, 256, 256, feature_dim}),
          inverse_model({feature_dim * 2, 256, action_dim}),
          forward_model({feature_dim + action_dim, 256, feature_dim}),
          feature_optimizer(0.0001f),
          inverse_optimizer(0.0001f),
          forward_optimizer(0.0001f),
          eta(eta_), beta(beta_),
          lambda_feature(lambda_) {

        current_features.resize(feature_dim);
        next_features.resize(feature_dim);
        predicted_next_features.resize(feature_dim);
        action_onehot.resize(action_dim, 0.0f);

        // Get layer pointers for optimizer initialization
        std::vector<DenseLayer*> feature_layers;
        for (auto &layer : feature_encoder.layers) feature_layers.push_back(&layer);
        feature_optimizer.initialize(feature_layers);

        std::vector<DenseLayer*> inverse_layers;
        for (auto &layer : inverse_model.layers) inverse_layers.push_back(&layer);
        inverse_optimizer.initialize(inverse_layers);

        std::vector<DenseLayer*> forward_layers;
        for (auto &layer : forward_model.layers) forward_layers.push_back(&layer);
        forward_optimizer.initialize(forward_layers);
    }

    // Compute intrinsic reward for a transition
    [[nodiscard]] float compute_intrinsic_reward(
        const float *state,
        int action,
        const float *next_state) noexcept {

        // Encode states to features
        const float *phi_s = feature_encoder.predict(state);
        const float *phi_next_s = feature_encoder.predict(next_state);

        std::memcpy(current_features.data(), phi_s, feature_size * sizeof(float));
        std::memcpy(next_features.data(), phi_next_s, feature_size * sizeof(float));

        // One-hot encode action
        std::fill(action_onehot.begin(), action_onehot.end(), 0.0f);
        action_onehot[action] = 1.0f;

        // Concatenate φ(s) + action for forward model
        std::vector<float> forward_input(feature_size + action_size);
        std::memcpy(forward_input.data(), phi_s, feature_size * sizeof(float));
        std::memcpy(forward_input.data() + feature_size, action_onehot.data(),
                   action_size * sizeof(float));

        // Predict next features
        const float *phi_next_pred = forward_model.predict(forward_input.data());
        std::memcpy(predicted_next_features.data(), phi_next_pred,
                   feature_size * sizeof(float));

        // Compute prediction error (intrinsic reward)
        float error = 0.0f;
        for (int i = 0; i < feature_size; ++i) {
            float diff = phi_next_s[i] - phi_next_pred[i];
            error += diff * diff;
        }

        float intrinsic_reward = (eta / 2.0f) * error;
        return intrinsic_reward;
    }

    // Train ICM on a batch of transitions
    float train(const std::vector<float> &states,
                const std::vector<int> &actions,
                const std::vector<float> &next_states,
                size_t batch_size) {

        float total_forward_loss = 0.0f;
        float total_inverse_loss = 0.0f;

        for (size_t i = 0; i < batch_size; ++i) {
            const float *state = &states[i * state_size];
            const float *next_state = &next_states[i * state_size];
            int action = actions[i];

            // Encode features
            const float *phi_s = feature_encoder.predict(state);
            const float *phi_next_s = feature_encoder.predict(next_state);

            // === Forward Model Loss ===
            // Input: φ(s) + action, Target: φ(s')
            std::fill(action_onehot.begin(), action_onehot.end(), 0.0f);
            action_onehot[action] = 1.0f;

            std::vector<float> forward_input(feature_size + action_size);
            std::memcpy(forward_input.data(), phi_s, feature_size * sizeof(float));
            std::memcpy(forward_input.data() + feature_size, action_onehot.data(),
                       action_size * sizeof(float));

            const float *phi_next_pred = forward_model.predict(forward_input.data());

            // MSE loss
            float forward_loss = 0.0f;
            for (int j = 0; j < feature_size; ++j) {
                float diff = phi_next_s[j] - phi_next_pred[j];
                forward_loss += diff * diff;
            }
            forward_loss *= 0.5f;
            total_forward_loss += forward_loss;

            // Compute gradients (simplified - output layer only)
            auto &fwd_output_layer = forward_model.layers.back();
            for (int j = 0; j < feature_size; ++j) {
                float grad = -(phi_next_s[j] - phi_next_pred[j]) / batch_size;
                fwd_output_layer.bias_gradients[j] += grad;

                const float *prev_activation = fwd_output_layer.input_cache.data();
                for (int k = 0; k < fwd_output_layer.input_size; ++k) {
                    fwd_output_layer.weight_gradients[j * fwd_output_layer.input_size + k] +=
                        grad * prev_activation[k];
                }
            }

            // === Inverse Model Loss ===
            // Input: φ(s) + φ(s'), Target: action (classification)
            std::vector<float> inverse_input(feature_size * 2);
            std::memcpy(inverse_input.data(), phi_s, feature_size * sizeof(float));
            std::memcpy(inverse_input.data() + feature_size, phi_next_s,
                       feature_size * sizeof(float));

            const float *action_logits = inverse_model.predict(inverse_input.data());

            // Softmax
            std::vector<float> action_probs(action_size);
            float max_logit = *std::max_element(action_logits, action_logits + action_size);
            float sum_exp = 0.0f;
            for (int j = 0; j < action_size; ++j) {
                action_probs[j] = std::exp(action_logits[j] - max_logit);
                sum_exp += action_probs[j];
            }
            for (int j = 0; j < action_size; ++j) {
                action_probs[j] /= sum_exp;
            }

            // Cross-entropy loss
            float inverse_loss = -std::log(std::max(1e-8f, action_probs[action]));
            total_inverse_loss += inverse_loss;

            // Compute gradients
            auto &inv_output_layer = inverse_model.layers.back();
            for (int j = 0; j < action_size; ++j) {
                float target = (j == action) ? 1.0f : 0.0f;
                float grad = (action_probs[j] - target) / batch_size;

                inv_output_layer.bias_gradients[j] += grad;

                const float *prev_activation = inv_output_layer.input_cache.data();
                for (int k = 0; k < inv_output_layer.input_size; ++k) {
                    inv_output_layer.weight_gradients[j * inv_output_layer.input_size + k] +=
                        grad * prev_activation[k];
                }
            }

            // === Feature Encoder Loss ===
            // Backprop through both inverse and forward models
            // (Simplified - just update feature encoder with combined loss)
            auto &feature_output_layer = feature_encoder.layers.back();
            for (int j = 0; j < feature_size; ++j) {
                // Forward model contribution
                float fwd_grad = -(phi_next_s[j] - phi_next_pred[j]) * lambda_feature / batch_size;

                // Inverse model contribution (simplified)
                float inv_grad = 0.0f; // Would need full backprop

                float total_grad = (1.0f - beta) * fwd_grad + beta * inv_grad;

                feature_output_layer.bias_gradients[j] += total_grad;

                const float *prev_activation = feature_output_layer.input_cache.data();
                for (int k = 0; k < feature_output_layer.input_size; ++k) {
                    feature_output_layer.weight_gradients[j * feature_output_layer.input_size + k] +=
                        total_grad * prev_activation[k];
                }
            }
        }

        // Update networks
        std::vector<DenseLayer*> forward_layers;
        for (auto &layer : forward_model.layers) forward_layers.push_back(&layer);
        forward_optimizer.step(forward_layers);

        std::vector<DenseLayer*> inverse_layers;
        for (auto &layer : inverse_model.layers) inverse_layers.push_back(&layer);
        inverse_optimizer.step(inverse_layers);

        std::vector<DenseLayer*> feature_layers;
        for (auto &layer : feature_encoder.layers) feature_layers.push_back(&layer);
        feature_optimizer.step(feature_layers);

        float total_loss = (1.0f - beta) * total_forward_loss + beta * total_inverse_loss;
        return total_loss / batch_size;
    }

    // Get combined reward: extrinsic + intrinsic
    [[nodiscard]] float get_combined_reward(float extrinsic_reward,
                                            float intrinsic_reward) const noexcept {
        return extrinsic_reward + intrinsic_reward;
    }

    void save(const char *filename_prefix) const {
        std::string prefix(filename_prefix);

        std::ofstream feature_out((prefix + "_feature.bin").c_str(), std::ios::binary);
        for (const auto &layer : feature_encoder.layers) {
            feature_out.write(reinterpret_cast<const char *>(layer.weights.data()),
                            layer.weights.size() * sizeof(float));
            feature_out.write(reinterpret_cast<const char *>(layer.biases.data()),
                            layer.biases.size() * sizeof(float));
        }

        std::ofstream inverse_out((prefix + "_inverse.bin").c_str(), std::ios::binary);
        for (const auto &layer : inverse_model.layers) {
            inverse_out.write(reinterpret_cast<const char *>(layer.weights.data()),
                            layer.weights.size() * sizeof(float));
            inverse_out.write(reinterpret_cast<const char *>(layer.biases.data()),
                            layer.biases.size() * sizeof(float));
        }

        std::ofstream forward_out((prefix + "_forward.bin").c_str(), std::ios::binary);
        for (const auto &layer : forward_model.layers) {
            forward_out.write(reinterpret_cast<const char *>(layer.weights.data()),
                            layer.weights.size() * sizeof(float));
            forward_out.write(reinterpret_cast<const char *>(layer.biases.data()),
                            layer.biases.size() * sizeof(float));
        }
    }

    bool load(const char *filename_prefix) {
        std::string prefix(filename_prefix);

        std::ifstream feature_in((prefix + "_feature.bin").c_str(), std::ios::binary);
        if (!feature_in) return false;
        for (auto &layer : feature_encoder.layers) {
            feature_in.read(reinterpret_cast<char *>(layer.weights.data()),
                          layer.weights.size() * sizeof(float));
            feature_in.read(reinterpret_cast<char *>(layer.biases.data()),
                          layer.biases.size() * sizeof(float));
        }

        std::ifstream inverse_in((prefix + "_inverse.bin").c_str(), std::ios::binary);
        if (!inverse_in) return false;
        for (auto &layer : inverse_model.layers) {
            inverse_in.read(reinterpret_cast<char *>(layer.weights.data()),
                          layer.weights.size() * sizeof(float));
            inverse_in.read(reinterpret_cast<char *>(layer.biases.data()),
                          layer.biases.size() * sizeof(float));
        }

        std::ifstream forward_in((prefix + "_forward.bin").c_str(), std::ios::binary);
        if (!forward_in) return false;
        for (auto &layer : forward_model.layers) {
            forward_in.read(reinterpret_cast<char *>(layer.weights.data()),
                          layer.weights.size() * sizeof(float));
            forward_in.read(reinterpret_cast<char *>(layer.biases.data()),
                          layer.biases.size() * sizeof(float));
        }

        return true;
    }
};

// Helper: Add ICM to existing DQN agent
template<typename AgentType>
class CuriousDQNAgent {
public:
    AgentType base_agent;
    ICMModule icm;

    float extrinsic_weight;
    float intrinsic_weight;

    CuriousDQNAgent(int state_dim, int action_dim,
                   float ext_weight = 1.0f, float int_weight = 0.01f)
        : base_agent(state_dim, action_dim),
          icm(state_dim, action_dim, 128, 0.01f, 0.2f, 0.1f),
          extrinsic_weight(ext_weight),
          intrinsic_weight(int_weight) {}

    [[nodiscard]] int act(const std::vector<float> &state) {
        return base_agent.act(state);
    }

    void remember(const std::vector<float> &state, int action,
                 float extrinsic_reward,
                 const std::vector<float> &next_state, bool done) {

        // Compute intrinsic reward
        float intrinsic_reward = icm.compute_intrinsic_reward(
            state.data(), action, next_state.data()
        );

        // Combined reward
        float total_reward = extrinsic_weight * extrinsic_reward +
                           intrinsic_weight * intrinsic_reward;

        base_agent.remember(state, action, total_reward, next_state, done);
    }

    float train_step() {
        // Train base agent
        float dqn_loss = base_agent.train_step();

        // Train ICM (if we have enough samples)
        if (base_agent.replay_buffer.can_sample(32)) {
            auto sample = base_agent.replay_buffer.sample(32, base_agent.beta);
            if (!sample.indices.empty()) {
                std::vector<float> states, next_states;
                std::vector<int> actions;

                for (size_t idx : sample.indices) {
                    const auto &exp = base_agent.replay_buffer.buffer[idx];
                    states.insert(states.end(), exp.state.begin(), exp.state.end());
                    next_states.insert(next_states.end(), exp.next_state.begin(), exp.next_state.end());
                    actions.push_back(exp.action);
                }

                float icm_loss = icm.train(states, actions, next_states, sample.indices.size());
            }
        }

        return dqn_loss;
    }

    void set_epsilon(float eps) { base_agent.set_epsilon(eps); }

    bool save(const char *filename_prefix) const {
        std::string prefix(filename_prefix);
        bool success = base_agent.save((prefix + "_agent.bin").c_str());
        icm.save((prefix + "_icm").c_str());
        return success;
    }

    bool load(const char *filename_prefix) {
        std::string prefix(filename_prefix);
        bool success = base_agent.load((prefix + "_agent.bin").c_str());
        success = success && icm.load((prefix + "_icm").c_str());
        return success;
    }
};
