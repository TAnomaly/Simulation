# 🚀 HAYAT AI - Advanced Multi-Agent Reinforcement Learning

State-of-the-art humanoid training system combining cutting-edge RL algorithms with beautiful 3D visualization.

## ✨ Features

### 🧠 Advanced DQN Algorithms (100% C++)
- **Standard DQN**: Dueling architecture + Double DQN + Prioritized Experience Replay + N-step returns
- **Noisy Networks**: Learnable parameter space exploration (no epsilon-greedy needed!)
- **C51 (Distributional RL)**: Learn full return distributions (51 atoms)
- **ICM (Intrinsic Curiosity Module)**: Curiosity-driven exploration for sparse rewards

### 🌍 Enhanced Multi-Agent Environment
- **Real-time stats overlay**: Reward, distance, checkpoints, falls per agent
- **Agent trails visualization**: See movement paths with fade effect
- **Grid system**: Visual checkpoints and spatial reference
- **Interactive controls**: Spawn/remove agents during training
- **Multiple modes**: Individual, Cooperative, Competitive

### 🎓 Curriculum Learning
- Progressive difficulty from standing → walking → running → obstacles
- Automatic level transitions based on performance
- 9 difficulty levels with adaptive rewards
- Smart regression for struggling agents

### 🎮 Interactive Features
- **Keyboard controls**:
  - `A`: Spawn new agent
  - `R`: Remove last agent
  - `M`: Cycle training mode
  - `S`: Save checkpoint
  - `Q`: Quit
- **Real-time leaderboard** (competitive mode)
- **Dynamic camera** following agents

## 📦 Requirements

- C++23 compiler (GCC 12+, Clang 15+)
- Python 3.13+
- CMake 3.25+
- PyBullet
- Raylib (for standalone C++ visualizations)
- NumPy, Gymnasium

## 🛠️ Build

```bash
# Navigate to project directory
cd /home/tugmirk/Desktop/hayat

# Build C++ modules
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j$(nproc)

# Install Python dependencies
pip install pybullet gymnasium numpy
```

This will build:
- ✅ `dqn_cpp.so` - Standard DQN module
- ✅ `advanced_dqn_cpp.so` - Advanced algorithms (Noisy, C51, ICM)
- ✅ Standalone C++ executables (tetris_dqn, robot_ai, humanoid_ai)

## 🎯 Quick Start

### Train with Standard DQN (fastest, proven)
```bash
python train_ultimate.py \
  --algorithm standard \
  --num-agents 3 \
  --mode competitive \
  --episodes 500
```

### Train with Noisy Networks (better exploration)
```bash
python train_ultimate.py \
  --algorithm noisy \
  --num-agents 3 \
  --curriculum \
  --episodes 1000
```

### Train with C51 (more stable, distributional)
```bash
python train_ultimate.py \
  --algorithm c51 \
  --num-agents 5 \
  --mode cooperative \
  --episodes 1000
```

### Train with Curiosity (ICM) - best for sparse rewards
```bash
python train_ultimate.py \
  --algorithm icm \
  --curiosity-weight 0.01 \
  --curriculum \
  --episodes 2000
```

### Full-Featured Training
```bash
python train_ultimate.py \
  --algorithm noisy \
  --num-agents 5 \
  --mode competitive \
  --curriculum \
  --episodes 2000 \
  --save-interval 50
```

## 📊 Training Modes

### Individual Mode
Each agent trains independently, no inter-agent interactions.

### Cooperative Mode
Agents rewarded for staying together, group performance matters.

### Competitive Mode
Race to the finish! Real-time leaderboard, bonus for being ahead.

## 🎓 Curriculum Levels

1. **Standing Stability** (0.5m target) - Learn balance
2. **Small Steps** (2m target) - Basic locomotion
3. **Basic Walking** (5m target) - Steady forward motion
4. **Long Distance** (10m target) - Endurance
5. **Obstacle Navigation** (8m target) - Avoid obstacles
6. **Uneven Terrain** (8m target) - Adapt to terrain
7. **Fast Walking** (15m target) - Speed
8. **Adversarial** (10m target) - Wind + friction + obstacles
9. **Master Walker** (20m target) - All conditions combined

## 📈 Performance Tips

### For Speed
- Use `--no-render` for headless training (3x faster)
- Use Standard DQN (most optimized)
- Reduce `--num-agents` to 1-2

### For Quality
- Use Noisy Networks or C51
- Enable `--curriculum`
- Train for 2000+ episodes
- Use 5+ agents for diversity

### For Exploration
- Use ICM (curiosity-driven)
- Increase `--curiosity-weight` (0.01-0.1)
- Combine with curriculum learning

## 🔧 Algorithm Details

### Standard DQN (default)
- **Architecture**: Dueling (512-512-256 shared, 256-128 streams)
- **Training**: Double DQN with soft target updates (τ=0.001)
- **Replay**: Prioritized Experience Replay (α=0.7, β=0.4→1.0)
- **N-step**: 5-step returns (γ=0.99)
- **Optimizer**: Adam (lr=0.0001)
- **Exploration**: ε-greedy (1.0→0.01, decay=0.995)

### Noisy Networks
- All of Standard DQN, plus:
- **Noise**: Factorized Gaussian noise (μ + σ⊙ε)
- **Initialization**: σ = 0.5/√n
- **No epsilon**: Exploration through parameter noise
- **Reset**: New noise every episode

### C51 (Categorical DQN)
- **Distribution**: 51 atoms, support [-10, 10]
- **Loss**: Cross-entropy on projected distributions
- **Bellman**: Categorical Bellman operator
- **Better**: More stable, captures uncertainty

### ICM (Intrinsic Curiosity)
- **Feature Encoder**: 256-256-128 → features
- **Forward Model**: Predict next state features
- **Inverse Model**: Predict action from states
- **Intrinsic Reward**: r_i = η/2 ||φ(s') - φ̂(s')||²
- **Combined**: r_total = r_ext + λ·r_int

## 📁 Project Structure

```
hayat/
├── dqn_agent.h              # Standard DQN implementation
├── neural_net.h             # Neural network with AVX2
├── noisy_neural_net.h       # Noisy Networks
├── c51_agent.h              # Categorical DQN
├── icm_module.h             # Intrinsic Curiosity Module
├── dqn_pybind.cpp           # Standard DQN Python bindings
├── advanced_dqn_pybind.cpp  # Advanced algorithms bindings
├── enhanced_multi_agent_env.py    # PyBullet environment
├── curriculum_learning.py   # Curriculum system
├── train_ultimate.py        # Main training script
├── CMakeLists.txt          # Build configuration
└── README_ADVANCED.md      # This file
```

## 🎮 Controls (During Training)

- **A**: Spawn new agent at starting position
- **R**: Remove last spawned agent
- **M**: Cycle mode (individual → cooperative → competitive)
- **S**: Save checkpoint manually
- **Q**: Quit training (saves final models)

## 💾 Checkpoints

Checkpoints saved every 50 episodes (configurable):
- `checkpoint_epN_agent{i}.bin` - Agent weights
- `checkpoint_epN_curriculum.json` - Curriculum progress
- `checkpoint_epN_stats.json` - Training statistics
- `best_agent_{i}.bin` - Best performing agent
- `final_agent_{i}.bin` - Final trained agent

## 🐛 Troubleshooting

### Module not found
```bash
# Rebuild C++ modules
cmake --build build --clean-first -j$(nproc)
```

### Slow training
- Use `--no-render`
- Reduce `--num-agents`
- Use Standard DQN
- Check CPU affinity

### Agents falling immediately
- Enable `--curriculum` (starts from easy tasks)
- Reduce learning rate (modify in C++ source)
- Train longer (2000+ episodes)

## 📚 References

- **DQN**: Mnih et al. (2015) - Human-level control through deep RL
- **Dueling**: Wang et al. (2016) - Dueling Network Architectures
- **Double DQN**: van Hasselt et al. (2016) - Deep RL with Double Q-learning
- **PER**: Schaul et al. (2016) - Prioritized Experience Replay
- **Noisy Networks**: Fortunato et al. (2017) - Noisy Networks for Exploration
- **C51**: Bellemare et al. (2017) - A Distributional Perspective on RL
- **ICM**: Pathak et al. (2017) - Curiosity-driven Exploration

## 📝 License

MIT License - feel free to use for research and education!

## 🤝 Contributing

Contributions welcome! Areas for improvement:
- [ ] Rainbow DQN (combine all algorithms)
- [ ] Multi-task learning
- [ ] Transfer learning between environments
- [ ] Parallel training with multiple GPUs
- [ ] Web-based visualization

## 🌟 Acknowledgments

Built with:
- PyBullet (physics simulation)
- PyBind11 (C++/Python bindings)
- Raylib (graphics)
- AVX2 (SIMD optimizations)

---

**Happy Training! 🚀**

For questions or issues, please open a GitHub issue.
