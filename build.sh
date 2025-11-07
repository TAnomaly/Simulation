#!/bin/bash

# Build script for HAYAT AI Project
# Builds all C++ executables and Python modules

set -e  # Exit on error

echo "========================================"
echo "🚀 HAYAT AI - Build Script"
echo "========================================"
echo ""

# Colors
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
NC='\033[0m' # No Color

# Check requirements
echo "📋 Checking requirements..."

# Check C++ compiler
if ! command -v g++ &> /dev/null; then
    echo -e "${RED}❌ g++ not found!${NC}"
    echo "Install with: sudo apt install g++"
    exit 1
fi
echo -e "${GREEN}✅ g++ found: $(g++ --version | head -n1)${NC}"

# Check CMake
if ! command -v cmake &> /dev/null; then
    echo -e "${RED}❌ cmake not found!${NC}"
    echo "Install with: sudo apt install cmake"
    exit 1
fi
echo -e "${GREEN}✅ cmake found: $(cmake --version | head -n1)${NC}"

# Check Python
if ! command -v python3 &> /dev/null; then
    echo -e "${RED}❌ python3 not found!${NC}"
    exit 1
fi
echo -e "${GREEN}✅ python3 found: $(python3 --version)${NC}"

echo ""
echo "🛠️  Configuring CMake..."
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release

echo ""
echo "🔨 Building C++ modules..."
cmake --build build -j$(nproc)

echo ""
echo "========================================"
echo "✅ Build Complete!"
echo "========================================"
echo ""

# Check what was built
echo "📦 Built modules:"
echo ""

if [ -f "dqn_cpp.cpython-*.so" ]; then
    echo -e "  ${GREEN}✅ dqn_cpp.so${NC} - Standard DQN"
else
    echo -e "  ${YELLOW}⚠️  dqn_cpp.so not found${NC}"
fi

if [ -f "advanced_dqn_cpp.cpython-*.so" ]; then
    echo -e "  ${GREEN}✅ advanced_dqn_cpp.so${NC} - Noisy/C51/ICM"
else
    echo -e "  ${YELLOW}⚠️  advanced_dqn_cpp.so not found${NC}"
fi

if [ -f "build/tetris_dqn" ]; then
    echo -e "  ${GREEN}✅ tetris_dqn${NC} - Standalone Tetris"
else
    echo -e "  ${YELLOW}⚠️  tetris_dqn not found${NC}"
fi

if [ -f "build/robot_ai" ]; then
    echo -e "  ${GREEN}✅ robot_ai${NC} - Standalone Robot"
else
    echo -e "  ${YELLOW}⚠️  robot_ai not found${NC}"
fi

if [ -f "build/humanoid_ai" ]; then
    echo -e "  ${GREEN}✅ humanoid_ai${NC} - Standalone Humanoid"
else
    echo -e "  ${YELLOW}⚠️  humanoid_ai not found${NC}"
fi

echo ""
echo "🎯 Quick Start:"
echo ""
echo "  # Train with Standard DQN"
echo "  python train_ultimate.py --algorithm standard --episodes 100"
echo ""
echo "  # Train with Noisy Networks + Curriculum"
echo "  python train_ultimate.py --algorithm noisy --curriculum --episodes 500"
echo ""
echo "  # Train with C51 (Distributional RL)"
echo "  python train_ultimate.py --algorithm c51 --episodes 500"
echo ""
echo "  # Train with ICM (Curiosity)"
echo "  python train_ultimate.py --algorithm icm --curriculum --episodes 1000"
echo ""
echo "  # Test enhanced environment"
echo "  python enhanced_multi_agent_env.py"
echo ""
echo "  # Test curriculum learning"
echo "  python curriculum_learning.py"
echo ""

echo "📚 For more info, see:"
echo "  - README.md (Original project)"
echo "  - README_ADVANCED.md (Advanced features)"
echo ""
echo "Happy Training! 🚀"
