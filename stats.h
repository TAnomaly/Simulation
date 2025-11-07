#pragma once
#include <deque>
#include <numeric>

struct EpisodeStats {
  int episode{0};
  float reward{0.0f};
  float coverage{0.0f};
  int steps{0};
};

struct RunningStats {
  std::deque<float> rewards;
  std::deque<float> coverage;
  size_t window{100};

  void add(float rew, float cov) {
    rewards.push_back(rew);
    coverage.push_back(cov);
    if (rewards.size() > window) {
      rewards.pop_front();
      coverage.pop_front();
    }
  }

  [[nodiscard]] float avg_reward() const {
    if (rewards.empty())
      return 0.0f;
    float sum = std::accumulate(rewards.begin(), rewards.end(), 0.0f);
    return sum / rewards.size();
  }

  [[nodiscard]] float avg_coverage() const {
    if (coverage.empty())
      return 0.0f;
    float sum = std::accumulate(coverage.begin(), coverage.end(), 0.0f);
    return sum / coverage.size();
  }
};
