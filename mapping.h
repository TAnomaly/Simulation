#pragma once

#include "env.h"
#include <algorithm>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <optional>
#include <string>
#include <vector>

class CoverageMapper {
public:
  CoverageMapper() {
    accumulated_.resize(static_cast<size_t>(DroneEnv::coverage_x) *
                            DroneEnv::coverage_y * DroneEnv::coverage_z,
                        0.0f);
  }

  void accumulate(const DroneEnv &env) {
    const auto &grid = env.coverage_grid();
    if (grid.size() != accumulated_.size())
      return;
    for (size_t i = 0; i < grid.size(); ++i)
      accumulated_[i] = std::max(accumulated_[i], grid[i]);
  }

  bool export_ply(const DroneEnv &env, const std::string &path,
                  float threshold = DroneEnv::coverage_threshold) const {
    size_t voxelCount = 0;
    for (float v : accumulated_)
      if (v > threshold)
        ++voxelCount;

    const auto &trees = env.trees();
    size_t totalVertices = voxelCount + trees.size();

    if (totalVertices == 0)
      return false;

    std::filesystem::create_directories(std::filesystem::path(path).parent_path());
    std::ofstream out(path);
    if (!out.is_open())
      return false;

    out << "ply\nformat ascii 1.0\n";
    out << "element vertex " << totalVertices << "\n";
    out << "property float x\n";
    out << "property float y\n";
    out << "property float z\n";
    out << "property uchar red\n";
    out << "property uchar green\n";
    out << "property uchar blue\n";
    out << "property uchar alpha\n";
    out << "end_header\n";

    auto cellSizeX = DroneEnv::arena_size_xy / static_cast<float>(DroneEnv::coverage_x);
    auto cellSizeY = DroneEnv::arena_size_xy / static_cast<float>(DroneEnv::coverage_y);
    auto cellSizeZ = DroneEnv::max_height / static_cast<float>(DroneEnv::coverage_z);

    for (size_t idx = 0; idx < accumulated_.size(); ++idx) {
      float v = accumulated_[idx];
      if (v <= threshold)
        continue;
      int ix = static_cast<int>(idx % DroneEnv::coverage_x);
      int iy = static_cast<int>((idx / DroneEnv::coverage_x) % DroneEnv::coverage_y);
      int iz = static_cast<int>(idx /
                                (DroneEnv::coverage_x * DroneEnv::coverage_y));

      float x = (static_cast<float>(ix) + 0.5f) * cellSizeX;
      float y = (static_cast<float>(iy) + 0.5f) * cellSizeY;
      float z = (static_cast<float>(iz) + 0.5f) * cellSizeZ;

      uint8_t r = static_cast<uint8_t>(std::clamp(v, 0.0f, 1.0f) * 255.0f);
      uint8_t g = static_cast<uint8_t>(std::clamp(1.0f - v, 0.0f, 1.0f) * 128.0f);
      uint8_t b = 32;
      out << x << ' ' << y << ' ' << z << ' ' << static_cast<int>(r) << ' '
          << static_cast<int>(g) << ' ' << static_cast<int>(b) << " 255\n";
    }

    for (const auto &tree : trees) {
      uint8_t r = 80;
      uint8_t g = 160;
      uint8_t b = 80;
      out << tree.position.x << ' ' << tree.position.y << ' ' << tree.height
          << ' ' << static_cast<int>(r) << ' ' << static_cast<int>(g) << ' '
          << static_cast<int>(b) << " 255\n";
    }
    return true;
  }

private:
  std::vector<float> accumulated_;
};
