#pragma once
#include <algorithm>
#include <cmath>
#include <cstring>
#include <immintrin.h> // AVX2/AVX-512
#include <random>
#include <vector>

// Aligned allocator for SIMD operations
template <typename T, std::size_t Alignment = 64>
struct AlignedAllocator {
  using value_type = T;
  using pointer = T*;
  using const_pointer = const T*;
  using size_type = std::size_t;
  using difference_type = std::ptrdiff_t;

  template<typename U>
  struct rebind {
    using other = AlignedAllocator<U, Alignment>;
  };

  AlignedAllocator() noexcept = default;

  template<typename U>
  AlignedAllocator(const AlignedAllocator<U, Alignment>&) noexcept {}

  T *allocate(std::size_t n) {
    if (n == 0) return nullptr;

    std::size_t size = n * sizeof(T);

    // Use aligned_alloc (C11/C++17)
    void *ptr = std::aligned_alloc(Alignment, ((size + Alignment - 1) / Alignment) * Alignment);

    if (!ptr) {
      throw std::bad_alloc();
    }

    return static_cast<T *>(ptr);
  }

  void deallocate(T *p, std::size_t) noexcept {
    if (p) std::free(p);
  }

  template<typename U>
  bool operator==(const AlignedAllocator<U, Alignment>&) const noexcept {
    return true;
  }

  template<typename U>
  bool operator!=(const AlignedAllocator<U, Alignment>&) const noexcept {
    return false;
  }
};

template <typename T, std::size_t A>
using AlignedVector = std::vector<T, AlignedAllocator<T, A>>;

// Activation functions with SIMD
namespace activation {

// ReLU with AVX2
inline void relu_avx2(float *data, int size) noexcept {
  const __m256 zero = _mm256_setzero_ps();
  int i = 0;

  // Process 8 floats at a time
  for (; i + 7 < size; i += 8) {
    __m256 x = _mm256_loadu_ps(data + i);
    __m256 result = _mm256_max_ps(x, zero);
    _mm256_storeu_ps(data + i, result);
  }

  // Handle remaining elements
  for (; i < size; ++i) {
    data[i] = std::max(0.0f, data[i]);
  }
}

// Leaky ReLU with AVX2
inline void leaky_relu_avx2(float *data, int size,
                             float alpha = 0.01f) noexcept {
  const __m256 alpha_vec = _mm256_set1_ps(alpha);
  const __m256 zero = _mm256_setzero_ps();
  int i = 0;

  for (; i + 7 < size; i += 8) {
    __m256 x = _mm256_loadu_ps(data + i);
    __m256 mask = _mm256_cmp_ps(x, zero, _CMP_GT_OQ);
    __m256 neg = _mm256_mul_ps(x, alpha_vec);
    __m256 result = _mm256_blendv_ps(neg, x, mask);
    _mm256_storeu_ps(data + i, result);
  }

  for (; i < size; ++i) {
    data[i] = data[i] > 0.0f ? data[i] : alpha * data[i];
  }
}

} // namespace activation

// Dense layer with SIMD optimization
class DenseLayer {
public:
  int input_size;
  int output_size;

  std::vector<float> weights;
  std::vector<float> biases;
  std::vector<float> output;

  // For training
  std::vector<float> weight_gradients;
  std::vector<float> bias_gradients;
  std::vector<float> input_cache;

  DenseLayer(int in_size, int out_size)
      : input_size(in_size), output_size(out_size),
        weights(in_size * out_size, 0.0f), biases(out_size, 0.0f),
        output(out_size, 0.0f), weight_gradients(in_size * out_size, 0.0f),
        bias_gradients(out_size, 0.0f), input_cache(in_size, 0.0f) {

    // He initialization for ReLU
    std::random_device rd;
    std::mt19937 gen(rd());
    float std = std::sqrt(2.0f / in_size);
    std::normal_distribution<float> dist(0.0f, std);

    for (auto &w : weights) {
      w = dist(gen);
    }
  }

  // Forward pass with AVX2 optimization
  [[nodiscard]] inline const float *forward(const float *input) noexcept {
    // Cache input for backward pass
    std::memcpy(input_cache.data(), input, input_size * sizeof(float));

    // Matrix-vector multiplication: output = weights * input + bias
    for (int o = 0; o < output_size; ++o) {
      __m256 sum = _mm256_setzero_ps();
      int i = 0;

      // SIMD dot product (unaligned loads)
      for (; i + 7 < input_size; i += 8) {
        __m256 w = _mm256_loadu_ps(&weights[o * input_size + i]);
        __m256 inp = _mm256_loadu_ps(&input[i]);
        sum = _mm256_fmadd_ps(w, inp, sum);
      }

      // Horizontal sum of SIMD register
      float result = 0.0f;
      alignas(32) float temp[8];
      _mm256_store_ps(temp, sum);
      for (int j = 0; j < 8; ++j)
        result += temp[j];

      // Handle remaining elements
      for (; i < input_size; ++i) {
        result += weights[o * input_size + i] * input[i];
      }

      output[o] = result + biases[o];
    }

    return output.data();
  }

  // Apply activation in-place
  inline void apply_relu() noexcept {
    activation::relu_avx2(output.data(), output_size);
  }

  inline void apply_leaky_relu(float alpha = 0.01f) noexcept {
    activation::leaky_relu_avx2(output.data(), output_size, alpha);
  }

  // Copy weights from another layer (for target network)
  inline void copy_weights_from(const DenseLayer &other) noexcept {
    std::memcpy(weights.data(), other.weights.data(),
                weights.size() * sizeof(float));
    std::memcpy(biases.data(), other.biases.data(),
                biases.size() * sizeof(float));
  }

  // Soft update: this = tau * other + (1 - tau) * this
  inline void soft_update_from(const DenseLayer &other, float tau) noexcept {
    for (size_t i = 0; i < weights.size(); ++i) {
      weights[i] = tau * other.weights[i] + (1.0f - tau) * weights[i];
    }
    for (size_t i = 0; i < biases.size(); ++i) {
      biases[i] = tau * other.biases[i] + (1.0f - tau) * biases[i];
    }
  }
};

// Simple feed-forward neural network for DQN
class NeuralNetwork {
public:
  std::vector<DenseLayer> layers;
  std::vector<float> input_buffer;

  NeuralNetwork(const std::vector<int> &layer_sizes) {
    input_buffer.resize(layer_sizes[0]);

    for (size_t i = 0; i < layer_sizes.size() - 1; ++i) {
      layers.emplace_back(layer_sizes[i], layer_sizes[i + 1]);
    }
  }

  // Forward pass through all layers
  [[nodiscard]] inline const float *forward(const float *input) noexcept {
    const float *current = input;

    for (size_t i = 0; i < layers.size(); ++i) {
      current = layers[i].forward(current);

      // Apply activation (no activation on output layer)
      if (i < layers.size() - 1) {
        layers[i].apply_leaky_relu(0.01f);
      }
    }

    return current;
  }

  // Get output for a specific state
  [[nodiscard]] inline const float *
  predict(const float *state_input) noexcept {
    return forward(state_input);
  }

  // Copy entire network (for target network)
  inline void copy_from(const NeuralNetwork &other) noexcept {
    for (size_t i = 0; i < layers.size(); ++i) {
      layers[i].copy_weights_from(other.layers[i]);
    }
  }

  // Soft update from another network
  inline void soft_update_from(const NeuralNetwork &other, float tau) noexcept {
    for (size_t i = 0; i < layers.size(); ++i) {
      layers[i].soft_update_from(other.layers[i], tau);
    }
  }

  // Get number of parameters
  [[nodiscard]] size_t num_parameters() const noexcept {
    size_t total = 0;
    for (const auto &layer : layers) {
      total += layer.weights.size() + layer.biases.size();
    }
    return total;
  }
};

// Dueling DQN architecture with separate value and advantage streams
class DuelingNetwork {
public:
  std::vector<DenseLayer> shared_layers;
  std::vector<DenseLayer> value_stream;
  std::vector<DenseLayer> advantage_stream;
  std::vector<float> q_values;
  std::vector<float> shared_output;

  DuelingNetwork(int input_size, int action_size,
                 const std::vector<int> &shared_hidden = {256, 256},
                 const std::vector<int> &stream_hidden = {128}) {

    // Build shared layers
    int current_size = input_size;
    for (int hidden_size : shared_hidden) {
      shared_layers.emplace_back(current_size, hidden_size);
      current_size = hidden_size;
    }

    // Build value stream (outputs single value)
    int value_size = current_size;
    for (int hidden_size : stream_hidden) {
      value_stream.emplace_back(value_size, hidden_size);
      value_size = hidden_size;
    }
    value_stream.emplace_back(value_size, 1);  // Single value output

    // Build advantage stream (outputs advantage for each action)
    int advantage_size = current_size;
    for (int hidden_size : stream_hidden) {
      advantage_stream.emplace_back(advantage_size, hidden_size);
      advantage_size = hidden_size;
    }
    advantage_stream.emplace_back(advantage_size, action_size);

    q_values.resize(action_size);
    shared_output.resize(current_size);
  }

  [[nodiscard]] inline const float *predict(const float *input) noexcept {
    // Forward through shared layers
    const float *current = input;
    for (size_t i = 0; i < shared_layers.size(); ++i) {
      current = shared_layers[i].forward(current);
      shared_layers[i].apply_leaky_relu(0.01f);
    }

    // Cache shared output for backward pass
    std::memcpy(shared_output.data(), current,
                shared_layers.back().output_size * sizeof(float));

    // Forward through value stream
    const float *value_input = current;
    for (size_t i = 0; i < value_stream.size(); ++i) {
      value_input = value_stream[i].forward(value_input);
      if (i < value_stream.size() - 1) {
        value_stream[i].apply_leaky_relu(0.01f);
      }
    }
    float value = value_input[0];

    // Forward through advantage stream
    const float *adv_input = current;
    for (size_t i = 0; i < advantage_stream.size(); ++i) {
      adv_input = advantage_stream[i].forward(adv_input);
      if (i < advantage_stream.size() - 1) {
        advantage_stream[i].apply_leaky_relu(0.01f);
      }
    }

    // Compute mean advantage
    float mean_adv = 0.0f;
    int action_size = static_cast<int>(q_values.size());
    for (int i = 0; i < action_size; ++i) {
      mean_adv += adv_input[i];
    }
    mean_adv /= static_cast<float>(action_size);

    // Combine: Q(s,a) = V(s) + (A(s,a) - mean(A(s,a)))
    for (int i = 0; i < action_size; ++i) {
      q_values[i] = value + (adv_input[i] - mean_adv);
    }

    return q_values.data();
  }

  inline void copy_from(const DuelingNetwork &other) noexcept {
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

  inline void soft_update_from(const DuelingNetwork &other, float tau) noexcept {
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

  [[nodiscard]] size_t num_parameters() const noexcept {
    size_t total = 0;
    for (const auto &layer : shared_layers) {
      total += layer.weights.size() + layer.biases.size();
    }
    for (const auto &layer : value_stream) {
      total += layer.weights.size() + layer.biases.size();
    }
    for (const auto &layer : advantage_stream) {
      total += layer.weights.size() + layer.biases.size();
    }
    return total;
  }

  // Get all layers for optimizer
  std::vector<DenseLayer*> get_all_layers() {
    std::vector<DenseLayer*> all_layers;
    for (auto &layer : shared_layers) all_layers.push_back(&layer);
    for (auto &layer : value_stream) all_layers.push_back(&layer);
    for (auto &layer : advantage_stream) all_layers.push_back(&layer);
    return all_layers;
  }
};

// Simple gradient descent optimizer
class SGDOptimizer {
public:
  float learning_rate;
  float momentum;
  float weight_decay;

  std::vector<std::vector<float>> weight_velocity;
  std::vector<std::vector<float>> bias_velocity;

  SGDOptimizer(float lr = 0.001f, float mom = 0.9f, float wd = 1e-4f)
      : learning_rate(lr), momentum(mom), weight_decay(wd) {}

  void initialize(const NeuralNetwork &net) {
    weight_velocity.clear();
    bias_velocity.clear();

    for (const auto &layer : net.layers) {
      weight_velocity.emplace_back(layer.weights.size(), 0.0f);
      bias_velocity.emplace_back(layer.biases.size(), 0.0f);
    }
  }

  // Simple gradient update with momentum
  void step(NeuralNetwork &net) noexcept {
    for (size_t l = 0; l < net.layers.size(); ++l) {
      auto &layer = net.layers[l];

      // Update weights
      for (size_t i = 0; i < layer.weights.size(); ++i) {
        float grad = layer.weight_gradients[i] + weight_decay * layer.weights[i];
        weight_velocity[l][i] = momentum * weight_velocity[l][i] - learning_rate * grad;
        layer.weights[i] += weight_velocity[l][i];
      }

      // Update biases
      for (size_t i = 0; i < layer.biases.size(); ++i) {
        float grad = layer.bias_gradients[i];
        bias_velocity[l][i] = momentum * bias_velocity[l][i] - learning_rate * grad;
        layer.biases[i] += bias_velocity[l][i];
      }

      // Zero gradients
      std::fill(layer.weight_gradients.begin(), layer.weight_gradients.end(), 0.0f);
      std::fill(layer.bias_gradients.begin(), layer.bias_gradients.end(), 0.0f);
    }
  }
};

// Adam optimizer for faster and more stable convergence
class AdamOptimizer {
public:
  float learning_rate;
  float beta1;
  float beta2;
  float epsilon;
  float weight_decay;
  int step_count{0};

  std::vector<std::vector<float>> weight_m;  // First moment
  std::vector<std::vector<float>> weight_v;  // Second moment
  std::vector<std::vector<float>> bias_m;
  std::vector<std::vector<float>> bias_v;

  AdamOptimizer(float lr = 0.0003f, float b1 = 0.9f, float b2 = 0.999f,
                float eps = 1e-8f, float wd = 1e-5f)
      : learning_rate(lr), beta1(b1), beta2(b2), epsilon(eps),
        weight_decay(wd) {}

  void initialize(const std::vector<DenseLayer*> &layers) {
    weight_m.clear();
    weight_v.clear();
    bias_m.clear();
    bias_v.clear();
    step_count = 0;

    for (const auto *layer : layers) {
      weight_m.emplace_back(layer->weights.size(), 0.0f);
      weight_v.emplace_back(layer->weights.size(), 0.0f);
      bias_m.emplace_back(layer->biases.size(), 0.0f);
      bias_v.emplace_back(layer->biases.size(), 0.0f);
    }
  }

  void step(const std::vector<DenseLayer*> &layers) noexcept {
    step_count++;
    float bias_correction1 = 1.0f - std::pow(beta1, step_count);
    float bias_correction2 = 1.0f - std::pow(beta2, step_count);

    for (size_t l = 0; l < layers.size(); ++l) {
      auto &layer = *layers[l];

      // Update weights
      for (size_t i = 0; i < layer.weights.size(); ++i) {
        float grad = layer.weight_gradients[i] + weight_decay * layer.weights[i];

        // Update biased first moment estimate
        weight_m[l][i] = beta1 * weight_m[l][i] + (1.0f - beta1) * grad;

        // Update biased second raw moment estimate
        weight_v[l][i] = beta2 * weight_v[l][i] + (1.0f - beta2) * grad * grad;

        // Compute bias-corrected moments
        float m_hat = weight_m[l][i] / bias_correction1;
        float v_hat = weight_v[l][i] / bias_correction2;

        // Update parameters
        layer.weights[i] -= learning_rate * m_hat / (std::sqrt(v_hat) + epsilon);
      }

      // Update biases
      for (size_t i = 0; i < layer.biases.size(); ++i) {
        float grad = layer.bias_gradients[i];

        bias_m[l][i] = beta1 * bias_m[l][i] + (1.0f - beta1) * grad;
        bias_v[l][i] = beta2 * bias_v[l][i] + (1.0f - beta2) * grad * grad;

        float m_hat = bias_m[l][i] / bias_correction1;
        float v_hat = bias_v[l][i] / bias_correction2;

        layer.biases[i] -= learning_rate * m_hat / (std::sqrt(v_hat) + epsilon);
      }

      // Zero gradients
      std::fill(layer.weight_gradients.begin(), layer.weight_gradients.end(), 0.0f);
      std::fill(layer.bias_gradients.begin(), layer.bias_gradients.end(), 0.0f);
    }
  }
};
