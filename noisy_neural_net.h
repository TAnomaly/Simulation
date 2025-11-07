/**
 * Noisy Networks for Deep Reinforcement Learning
 * Paper: https://arxiv.org/abs/1706.10295
 *
 * Replaces epsilon-greedy exploration with learnable noise parameters
 * Each weight has: w = μ + σ ⊙ ε (Factorized Gaussian noise)
 */

#pragma once
#include <algorithm>
#include <cmath>
#include <cstring>
#include <immintrin.h>
#include <random>
#include <vector>

// Factorized Gaussian noise: f(x) = sgn(x) * sqrt(|x|)
inline float factorized_noise(float x) {
    return std::copysign(std::sqrt(std::abs(x)), x);
}

// Noisy Dense Layer with factorized Gaussian noise
class NoisyDenseLayer {
public:
    int input_size;
    int output_size;

    // Weight parameters: w = μ + σ ⊙ ε
    std::vector<float> weight_mu;       // Mean weights
    std::vector<float> weight_sigma;    // Std weights
    std::vector<float> bias_mu;         // Mean biases
    std::vector<float> bias_sigma;      // Std biases

    // Noise samples
    std::vector<float> weight_epsilon;
    std::vector<float> bias_epsilon;

    // Actual noisy weights (computed from mu + sigma * epsilon)
    std::vector<float> weights;
    std::vector<float> biases;
    std::vector<float> output;

    // For training
    std::vector<float> weight_mu_gradients;
    std::vector<float> weight_sigma_gradients;
    std::vector<float> bias_mu_gradients;
    std::vector<float> bias_sigma_gradients;
    std::vector<float> input_cache;

    // Factorized noise for efficiency (O(n+m) instead of O(nm))
    std::vector<float> input_noise;
    std::vector<float> output_noise;

    std::mt19937 rng;

    NoisyDenseLayer(int in_size, int out_size)
        : input_size(in_size), output_size(out_size),
          weight_mu(in_size * out_size, 0.0f),
          weight_sigma(in_size * out_size, 0.0f),
          bias_mu(out_size, 0.0f),
          bias_sigma(out_size, 0.0f),
          weight_epsilon(in_size * out_size, 0.0f),
          bias_epsilon(out_size, 0.0f),
          weights(in_size * out_size, 0.0f),
          biases(out_size, 0.0f),
          output(out_size, 0.0f),
          weight_mu_gradients(in_size * out_size, 0.0f),
          weight_sigma_gradients(in_size * out_size, 0.0f),
          bias_mu_gradients(out_size, 0.0f),
          bias_sigma_gradients(out_size, 0.0f),
          input_cache(in_size, 0.0f),
          input_noise(in_size, 0.0f),
          output_noise(out_size, 0.0f) {

        std::random_device rd;
        rng.seed(rd());

        // Initialize mu with uniform distribution
        float mu_range = 1.0f / std::sqrt(static_cast<float>(in_size));
        std::uniform_real_distribution<float> mu_dist(-mu_range, mu_range);

        for (auto &w : weight_mu) {
            w = mu_dist(rng);
        }
        for (auto &b : bias_mu) {
            b = mu_dist(rng);
        }

        // Initialize sigma with constant
        float sigma_init = 0.5f / std::sqrt(static_cast<float>(in_size));
        std::fill(weight_sigma.begin(), weight_sigma.end(), sigma_init);
        std::fill(bias_sigma.begin(), bias_sigma.end(), sigma_init);

        // Sample initial noise
        reset_noise();
    }

    // Reset noise (called at start of each episode)
    void reset_noise() {
        std::normal_distribution<float> dist(0.0f, 1.0f);

        // Sample factorized noise
        for (int i = 0; i < input_size; ++i) {
            input_noise[i] = factorized_noise(dist(rng));
        }
        for (int i = 0; i < output_size; ++i) {
            output_noise[i] = factorized_noise(dist(rng));
        }

        // Compute weight epsilon: ε_ij = f(ε_i) * f(ε_j)
        for (int o = 0; o < output_size; ++o) {
            for (int i = 0; i < input_size; ++i) {
                weight_epsilon[o * input_size + i] =
                    input_noise[i] * output_noise[o];
            }
        }

        // Bias epsilon: ε_j = f(ε_j)
        for (int o = 0; o < output_size; ++o) {
            bias_epsilon[o] = output_noise[o];
        }

        // Update actual weights: w = μ + σ ⊙ ε
        for (size_t i = 0; i < weights.size(); ++i) {
            weights[i] = weight_mu[i] + weight_sigma[i] * weight_epsilon[i];
        }
        for (size_t i = 0; i < biases.size(); ++i) {
            biases[i] = bias_mu[i] + bias_sigma[i] * bias_epsilon[i];
        }
    }

    // Forward pass (same as regular layer, but using noisy weights)
    [[nodiscard]] inline const float *forward(const float *input) noexcept {
        std::memcpy(input_cache.data(), input, input_size * sizeof(float));

        for (int o = 0; o < output_size; ++o) {
            __m256 sum = _mm256_setzero_ps();
            int i = 0;

            for (; i + 7 < input_size; i += 8) {
                __m256 w = _mm256_loadu_ps(&weights[o * input_size + i]);
                __m256 inp = _mm256_loadu_ps(&input[i]);
                sum = _mm256_fmadd_ps(w, inp, sum);
            }

            float result = 0.0f;
            alignas(32) float temp[8];
            _mm256_store_ps(temp, sum);
            for (int j = 0; j < 8; ++j)
                result += temp[j];

            for (; i < input_size; ++i) {
                result += weights[o * input_size + i] * input[i];
            }

            output[o] = result + biases[o];
        }

        return output.data();
    }

    // Apply activation
    inline void apply_relu() noexcept {
        for (int i = 0; i < output_size; ++i) {
            output[i] = std::max(0.0f, output[i]);
        }
    }

    inline void apply_leaky_relu(float alpha = 0.01f) noexcept {
        for (int i = 0; i < output_size; ++i) {
            output[i] = output[i] > 0.0f ? output[i] : alpha * output[i];
        }
    }

    // Copy parameters
    inline void copy_weights_from(const NoisyDenseLayer &other) noexcept {
        std::memcpy(weight_mu.data(), other.weight_mu.data(),
                    weight_mu.size() * sizeof(float));
        std::memcpy(weight_sigma.data(), other.weight_sigma.data(),
                    weight_sigma.size() * sizeof(float));
        std::memcpy(bias_mu.data(), other.bias_mu.data(),
                    bias_mu.size() * sizeof(float));
        std::memcpy(bias_sigma.data(), other.bias_sigma.data(),
                    bias_sigma.size() * sizeof(float));

        // Update noisy weights
        for (size_t i = 0; i < weights.size(); ++i) {
            weights[i] = weight_mu[i] + weight_sigma[i] * weight_epsilon[i];
        }
        for (size_t i = 0; i < biases.size(); ++i) {
            biases[i] = bias_mu[i] + bias_sigma[i] * bias_epsilon[i];
        }
    }

    // Soft update
    inline void soft_update_from(const NoisyDenseLayer &other, float tau) noexcept {
        for (size_t i = 0; i < weight_mu.size(); ++i) {
            weight_mu[i] = tau * other.weight_mu[i] + (1.0f - tau) * weight_mu[i];
        }
        for (size_t i = 0; i < weight_sigma.size(); ++i) {
            weight_sigma[i] = tau * other.weight_sigma[i] + (1.0f - tau) * weight_sigma[i];
        }
        for (size_t i = 0; i < bias_mu.size(); ++i) {
            bias_mu[i] = tau * other.bias_mu[i] + (1.0f - tau) * bias_mu[i];
        }
        for (size_t i = 0; i < bias_sigma.size(); ++i) {
            bias_sigma[i] = tau * other.bias_sigma[i] + (1.0f - tau) * bias_sigma[i];
        }

        // Update noisy weights
        for (size_t i = 0; i < weights.size(); ++i) {
            weights[i] = weight_mu[i] + weight_sigma[i] * weight_epsilon[i];
        }
        for (size_t i = 0; i < biases.size(); ++i) {
            biases[i] = bias_mu[i] + bias_sigma[i] * bias_epsilon[i];
        }
    }
};

// Noisy Dueling Network
class NoisyDuelingNetwork {
public:
    std::vector<NoisyDenseLayer> shared_layers;
    std::vector<NoisyDenseLayer> value_stream;
    std::vector<NoisyDenseLayer> advantage_stream;
    std::vector<float> q_values;
    std::vector<float> shared_output;

    NoisyDuelingNetwork(int input_size, int action_size,
                       const std::vector<int> &shared_hidden = {512, 512, 256},
                       const std::vector<int> &stream_hidden = {256, 128}) {

        // Build shared layers
        int current_size = input_size;
        for (int hidden_size : shared_hidden) {
            shared_layers.emplace_back(current_size, hidden_size);
            current_size = hidden_size;
        }

        // Build value stream
        int value_size = current_size;
        for (int hidden_size : stream_hidden) {
            value_stream.emplace_back(value_size, hidden_size);
            value_size = hidden_size;
        }
        value_stream.emplace_back(value_size, 1);

        // Build advantage stream
        int advantage_size = current_size;
        for (int hidden_size : stream_hidden) {
            advantage_stream.emplace_back(advantage_size, hidden_size);
            advantage_size = hidden_size;
        }
        advantage_stream.emplace_back(advantage_size, action_size);

        q_values.resize(action_size);
        shared_output.resize(current_size);
    }

    // Reset noise in all layers
    void reset_noise() {
        for (auto &layer : shared_layers) layer.reset_noise();
        for (auto &layer : value_stream) layer.reset_noise();
        for (auto &layer : advantage_stream) layer.reset_noise();
    }

    [[nodiscard]] inline const float *predict(const float *input) noexcept {
        // Forward through shared layers
        const float *current = input;
        for (size_t i = 0; i < shared_layers.size(); ++i) {
            current = shared_layers[i].forward(current);
            shared_layers[i].apply_leaky_relu(0.01f);
        }

        std::memcpy(shared_output.data(), current,
                    shared_layers.back().output_size * sizeof(float));

        // Value stream
        const float *value_input = current;
        for (size_t i = 0; i < value_stream.size(); ++i) {
            value_input = value_stream[i].forward(value_input);
            if (i < value_stream.size() - 1) {
                value_stream[i].apply_leaky_relu(0.01f);
            }
        }
        float value = value_input[0];

        // Advantage stream
        const float *adv_input = current;
        for (size_t i = 0; i < advantage_stream.size(); ++i) {
            adv_input = advantage_stream[i].forward(adv_input);
            if (i < advantage_stream.size() - 1) {
                advantage_stream[i].apply_leaky_relu(0.01f);
            }
        }

        // Combine: Q(s,a) = V(s) + (A(s,a) - mean(A(s,a)))
        float mean_adv = 0.0f;
        int action_size = static_cast<int>(q_values.size());
        for (int i = 0; i < action_size; ++i) {
            mean_adv += adv_input[i];
        }
        mean_adv /= static_cast<float>(action_size);

        for (int i = 0; i < action_size; ++i) {
            q_values[i] = value + (adv_input[i] - mean_adv);
        }

        return q_values.data();
    }

    inline void copy_from(const NoisyDuelingNetwork &other) noexcept {
        for (size_t i = 0; i < shared_layers.size(); ++i) {
            shared_layers[i].copy_weights_from(other.shared_layers[i]);
        }
        for (size_t i = 0; i < value_stream.size(); ++i) {
            value_stream[i].copy_weights_from(other.value_stream[i]);
        }
        for (size_t i = 0; i < advantage_stream.size(); ++i) {
            advantage_stream[i].copy_weights_from(other.advantage_stream[i]);
        }
    }

    inline void soft_update_from(const NoisyDuelingNetwork &other, float tau) noexcept {
        for (size_t i = 0; i < shared_layers.size(); ++i) {
            shared_layers[i].soft_update_from(other.shared_layers[i], tau);
        }
        for (size_t i = 0; i < value_stream.size(); ++i) {
            value_stream[i].soft_update_from(other.value_stream[i], tau);
        }
        for (size_t i = 0; i < advantage_stream.size(); ++i) {
            advantage_stream[i].soft_update_from(other.advantage_stream[i], tau);
        }
    }

    // Get all layers for optimizer
    std::vector<NoisyDenseLayer*> get_all_layers() {
        std::vector<NoisyDenseLayer*> all_layers;
        for (auto &layer : shared_layers) all_layers.push_back(&layer);
        for (auto &layer : value_stream) all_layers.push_back(&layer);
        for (auto &layer : advantage_stream) all_layers.push_back(&layer);
        return all_layers;
    }

    [[nodiscard]] size_t num_parameters() const noexcept {
        size_t total = 0;
        for (const auto &layer : shared_layers) {
            total += layer.weight_mu.size() * 2; // mu + sigma for weights
            total += layer.bias_mu.size() * 2;    // mu + sigma for biases
        }
        for (const auto &layer : value_stream) {
            total += layer.weight_mu.size() * 2;
            total += layer.bias_mu.size() * 2;
        }
        for (const auto &layer : advantage_stream) {
            total += layer.weight_mu.size() * 2;
            total += layer.bias_mu.size() * 2;
        }
        return total;
    }
};

// Adam optimizer for Noisy Networks
class NoisyAdamOptimizer {
public:
    float learning_rate;
    float beta1;
    float beta2;
    float epsilon;
    float weight_decay;
    int step_count{0};

    // Moments for mu and sigma parameters
    std::vector<std::vector<float>> weight_mu_m, weight_mu_v;
    std::vector<std::vector<float>> weight_sigma_m, weight_sigma_v;
    std::vector<std::vector<float>> bias_mu_m, bias_mu_v;
    std::vector<std::vector<float>> bias_sigma_m, bias_sigma_v;

    NoisyAdamOptimizer(float lr = 0.0001f, float b1 = 0.9f, float b2 = 0.999f,
                       float eps = 1e-8f, float wd = 1e-6f)
        : learning_rate(lr), beta1(b1), beta2(b2), epsilon(eps),
          weight_decay(wd) {}

    void initialize(const std::vector<NoisyDenseLayer*> &layers) {
        weight_mu_m.clear(); weight_mu_v.clear();
        weight_sigma_m.clear(); weight_sigma_v.clear();
        bias_mu_m.clear(); bias_mu_v.clear();
        bias_sigma_m.clear(); bias_sigma_v.clear();
        step_count = 0;

        for (const auto *layer : layers) {
            weight_mu_m.emplace_back(layer->weight_mu.size(), 0.0f);
            weight_mu_v.emplace_back(layer->weight_mu.size(), 0.0f);
            weight_sigma_m.emplace_back(layer->weight_sigma.size(), 0.0f);
            weight_sigma_v.emplace_back(layer->weight_sigma.size(), 0.0f);
            bias_mu_m.emplace_back(layer->bias_mu.size(), 0.0f);
            bias_mu_v.emplace_back(layer->bias_mu.size(), 0.0f);
            bias_sigma_m.emplace_back(layer->bias_sigma.size(), 0.0f);
            bias_sigma_v.emplace_back(layer->bias_sigma.size(), 0.0f);
        }
    }

    void step(const std::vector<NoisyDenseLayer*> &layers) noexcept {
        step_count++;
        float bias_correction1 = 1.0f - std::pow(beta1, step_count);
        float bias_correction2 = 1.0f - std::pow(beta2, step_count);

        for (size_t l = 0; l < layers.size(); ++l) {
            auto &layer = *layers[l];

            // Update weight_mu
            for (size_t i = 0; i < layer.weight_mu.size(); ++i) {
                float grad = layer.weight_mu_gradients[i] + weight_decay * layer.weight_mu[i];

                weight_mu_m[l][i] = beta1 * weight_mu_m[l][i] + (1.0f - beta1) * grad;
                weight_mu_v[l][i] = beta2 * weight_mu_v[l][i] + (1.0f - beta2) * grad * grad;

                float m_hat = weight_mu_m[l][i] / bias_correction1;
                float v_hat = weight_mu_v[l][i] / bias_correction2;

                layer.weight_mu[i] -= learning_rate * m_hat / (std::sqrt(v_hat) + epsilon);
            }

            // Update weight_sigma
            for (size_t i = 0; i < layer.weight_sigma.size(); ++i) {
                float grad = layer.weight_sigma_gradients[i];

                weight_sigma_m[l][i] = beta1 * weight_sigma_m[l][i] + (1.0f - beta1) * grad;
                weight_sigma_v[l][i] = beta2 * weight_sigma_v[l][i] + (1.0f - beta2) * grad * grad;

                float m_hat = weight_sigma_m[l][i] / bias_correction1;
                float v_hat = weight_sigma_v[l][i] / bias_correction2;

                layer.weight_sigma[i] -= learning_rate * m_hat / (std::sqrt(v_hat) + epsilon);
                layer.weight_sigma[i] = std::max(0.0f, layer.weight_sigma[i]); // Keep positive
            }

            // Update bias_mu
            for (size_t i = 0; i < layer.bias_mu.size(); ++i) {
                float grad = layer.bias_mu_gradients[i];

                bias_mu_m[l][i] = beta1 * bias_mu_m[l][i] + (1.0f - beta1) * grad;
                bias_mu_v[l][i] = beta2 * bias_mu_v[l][i] + (1.0f - beta2) * grad * grad;

                float m_hat = bias_mu_m[l][i] / bias_correction1;
                float v_hat = bias_mu_v[l][i] / bias_correction2;

                layer.bias_mu[i] -= learning_rate * m_hat / (std::sqrt(v_hat) + epsilon);
            }

            // Update bias_sigma
            for (size_t i = 0; i < layer.bias_sigma.size(); ++i) {
                float grad = layer.bias_sigma_gradients[i];

                bias_sigma_m[l][i] = beta1 * bias_sigma_m[l][i] + (1.0f - beta1) * grad;
                bias_sigma_v[l][i] = beta2 * bias_sigma_v[l][i] + (1.0f - beta2) * grad * grad;

                float m_hat = bias_sigma_m[l][i] / bias_correction1;
                float v_hat = bias_sigma_v[l][i] / bias_correction2;

                layer.bias_sigma[i] -= learning_rate * m_hat / (std::sqrt(v_hat) + epsilon);
                layer.bias_sigma[i] = std::max(0.0f, layer.bias_sigma[i]); // Keep positive
            }

            // Zero gradients
            std::fill(layer.weight_mu_gradients.begin(), layer.weight_mu_gradients.end(), 0.0f);
            std::fill(layer.weight_sigma_gradients.begin(), layer.weight_sigma_gradients.end(), 0.0f);
            std::fill(layer.bias_mu_gradients.begin(), layer.bias_mu_gradients.end(), 0.0f);
            std::fill(layer.bias_sigma_gradients.begin(), layer.bias_sigma_gradients.end(), 0.0f);

            // Update noisy weights after parameter update
            for (size_t i = 0; i < layer.weights.size(); ++i) {
                layer.weights[i] = layer.weight_mu[i] + layer.weight_sigma[i] * layer.weight_epsilon[i];
            }
            for (size_t i = 0; i < layer.biases.size(); ++i) {
                layer.biases[i] = layer.bias_mu[i] + layer.bias_sigma[i] * layer.bias_epsilon[i];
            }
        }
    }
};
