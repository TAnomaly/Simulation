#!/usr/bin/env python3
"""
Curriculum Learning System for Humanoid Walking
Progressively increases task difficulty based on agent performance
"""

import numpy as np
from typing import Dict, List, Tuple, Optional
from dataclasses import dataclass
from collections import deque


@dataclass
class CurriculumLevel:
    """Definition of a curriculum level"""
    level_id: int
    name: str
    description: str

    # Task parameters
    min_distance: float = 0.0
    target_distance: float = 5.0
    max_steps: int = 1000

    # Environment modifiers
    friction: float = 1.0
    gravity: float = -9.81
    wind_force: float = 0.0
    has_obstacles: bool = False
    uneven_terrain: bool = False

    # Success criteria
    success_distance: float = 5.0
    success_episodes: int = 10
    min_avg_reward: float = 100.0

    # Reward shaping
    distance_weight: float = 10.0
    height_weight: float = 3.0
    stability_weight: float = 5.0


class CurriculumManager:
    """Manages curriculum progression"""

    def __init__(self, initial_level: int = 0, window_size: int = 20):
        self.current_level = initial_level
        self.window_size = window_size

        # Performance tracking
        self.episode_rewards = deque(maxlen=window_size)
        self.episode_distances = deque(maxlen=window_size)
        self.episode_successes = deque(maxlen=window_size)

        # Statistics
        self.total_episodes = 0
        self.level_episodes = 0
        self.level_transitions = []

        # Define curriculum levels
        self.levels = self._create_curriculum()

        print(f"🎓 Curriculum Learning Initialized")
        print(f"   Total levels: {len(self.levels)}")
        print(f"   Starting level: {self.current_level}")

    def _create_curriculum(self) -> List[CurriculumLevel]:
        """Create curriculum levels from easy to hard"""
        levels = [
            # Level 0: Standing stability
            CurriculumLevel(
                level_id=0,
                name="Standing Stability",
                description="Learn to maintain upright posture",
                target_distance=0.5,
                max_steps=500,
                success_distance=0.3,
                success_episodes=10,
                min_avg_reward=50.0,
                distance_weight=2.0,
                height_weight=5.0,
                stability_weight=10.0
            ),

            # Level 1: Small steps
            CurriculumLevel(
                level_id=1,
                name="Small Steps",
                description="Take small controlled steps forward",
                target_distance=2.0,
                max_steps=600,
                success_distance=1.5,
                success_episodes=10,
                min_avg_reward=80.0,
                distance_weight=5.0,
                height_weight=4.0,
                stability_weight=8.0
            ),

            # Level 2: Basic walking
            CurriculumLevel(
                level_id=2,
                name="Basic Walking",
                description="Walk forward steadily",
                target_distance=5.0,
                max_steps=800,
                success_distance=4.0,
                success_episodes=10,
                min_avg_reward=120.0,
                distance_weight=10.0,
                height_weight=3.0,
                stability_weight=5.0
            ),

            # Level 3: Long distance walking
            CurriculumLevel(
                level_id=3,
                name="Long Distance Walking",
                description="Walk longer distances",
                target_distance=10.0,
                max_steps=1000,
                success_distance=8.0,
                success_episodes=10,
                min_avg_reward=200.0,
                distance_weight=12.0,
                height_weight=3.0,
                stability_weight=4.0
            ),

            # Level 4: Walking with obstacles
            CurriculumLevel(
                level_id=4,
                name="Obstacle Navigation",
                description="Walk while avoiding obstacles",
                target_distance=8.0,
                max_steps=1000,
                has_obstacles=True,
                success_distance=6.0,
                success_episodes=15,
                min_avg_reward=180.0,
                distance_weight=10.0,
                height_weight=3.0,
                stability_weight=6.0
            ),

            # Level 5: Walking on uneven terrain
            CurriculumLevel(
                level_id=5,
                name="Uneven Terrain",
                description="Walk on uneven ground",
                target_distance=8.0,
                max_steps=1000,
                uneven_terrain=True,
                success_distance=6.0,
                success_episodes=15,
                min_avg_reward=180.0,
                distance_weight=10.0,
                height_weight=4.0,
                stability_weight=7.0
            ),

            # Level 6: Fast walking/running
            CurriculumLevel(
                level_id=6,
                name="Fast Walking",
                description="Walk/run at high speed",
                target_distance=15.0,
                max_steps=1000,
                success_distance=12.0,
                success_episodes=15,
                min_avg_reward=300.0,
                distance_weight=15.0,
                height_weight=2.0,
                stability_weight=3.0
            ),

            # Level 7: Adversarial conditions
            CurriculumLevel(
                level_id=7,
                name="Adversarial Walking",
                description="Walk under difficult conditions",
                target_distance=10.0,
                max_steps=1000,
                friction=0.7,
                wind_force=2.0,
                has_obstacles=True,
                success_distance=8.0,
                success_episodes=20,
                min_avg_reward=200.0,
                distance_weight=12.0,
                height_weight=3.0,
                stability_weight=8.0
            ),

            # Level 8: Master level
            CurriculumLevel(
                level_id=8,
                name="Master Walker",
                description="Walk under all conditions",
                target_distance=20.0,
                max_steps=1500,
                friction=0.8,
                wind_force=1.5,
                has_obstacles=True,
                uneven_terrain=True,
                success_distance=15.0,
                success_episodes=25,
                min_avg_reward=400.0,
                distance_weight=15.0,
                height_weight=2.0,
                stability_weight=5.0
            ),
        ]

        return levels

    def get_current_level(self) -> CurriculumLevel:
        """Get current curriculum level"""
        return self.levels[min(self.current_level, len(self.levels) - 1)]

    def record_episode(self, distance: float, reward: float,
                      completed: bool = False) -> bool:
        """Record episode performance and check for level progression"""
        self.episode_distances.append(distance)
        self.episode_rewards.append(reward)
        self.episode_successes.append(1 if completed else 0)

        self.total_episodes += 1
        self.level_episodes += 1

        # Check if we should advance to next level
        if self._should_advance():
            return self._advance_level()

        # Check if we should go back (if struggling)
        if self._should_regress():
            return self._regress_level()

        return False

    def _should_advance(self) -> bool:
        """Check if agent is ready for next level"""
        if len(self.episode_rewards) < self.window_size:
            return False

        if self.current_level >= len(self.levels) - 1:
            return False

        level = self.get_current_level()

        # Check criteria
        avg_reward = np.mean(self.episode_rewards)
        avg_distance = np.mean(self.episode_distances)
        success_rate = np.mean(self.episode_successes)

        criteria_met = (
            avg_reward >= level.min_avg_reward and
            avg_distance >= level.success_distance and
            success_rate >= 0.5 and
            self.level_episodes >= level.success_episodes
        )

        return criteria_met

    def _should_regress(self) -> bool:
        """Check if agent is struggling and should go back"""
        if len(self.episode_rewards) < self.window_size:
            return False

        if self.current_level <= 0:
            return False

        if self.level_episodes < 50:  # Give it time
            return False

        # If performance is very poor, regress
        avg_reward = np.mean(self.episode_rewards)
        prev_level = self.levels[self.current_level - 1]

        # If not even meeting previous level's criteria
        if avg_reward < prev_level.min_avg_reward * 0.5:
            return True

        return False

    def _advance_level(self) -> bool:
        """Advance to next level"""
        old_level = self.current_level
        self.current_level = min(self.current_level + 1, len(self.levels) - 1)

        if self.current_level != old_level:
            self.level_transitions.append({
                'episode': self.total_episodes,
                'from_level': old_level,
                'to_level': self.current_level
            })

            self.level_episodes = 0
            self.episode_rewards.clear()
            self.episode_distances.clear()
            self.episode_successes.clear()

            new_level = self.get_current_level()
            print(f"\n🎓 LEVEL UP! {old_level} → {self.current_level}")
            print(f"   New Level: {new_level.name}")
            print(f"   Description: {new_level.description}")
            print(f"   Target: {new_level.success_distance}m in {new_level.max_steps} steps")
            print()

            return True

        return False

    def _regress_level(self) -> bool:
        """Go back to previous level"""
        old_level = self.current_level
        self.current_level = max(self.current_level - 1, 0)

        if self.current_level != old_level:
            print(f"\n⚠️  LEVEL DOWN: {old_level} → {self.current_level}")
            print(f"   Returning to easier level for more practice\n")

            self.level_episodes = 0
            self.episode_rewards.clear()
            self.episode_distances.clear()
            self.episode_successes.clear()

            return True

        return False

    def get_adaptive_reward_weights(self) -> Dict[str, float]:
        """Get reward weights for current level"""
        level = self.get_current_level()
        return {
            'distance': level.distance_weight,
            'height': level.height_weight,
            'stability': level.stability_weight,
        }

    def get_statistics(self) -> Dict:
        """Get curriculum statistics"""
        level = self.get_current_level()

        stats = {
            'current_level': self.current_level,
            'level_name': level.name,
            'total_episodes': self.total_episodes,
            'level_episodes': self.level_episodes,
            'num_transitions': len(self.level_transitions),
        }

        if len(self.episode_rewards) > 0:
            stats.update({
                'avg_reward': np.mean(self.episode_rewards),
                'avg_distance': np.mean(self.episode_distances),
                'success_rate': np.mean(self.episode_successes),
            })

        return stats

    def print_progress(self):
        """Print curriculum progress"""
        level = self.get_current_level()
        stats = self.get_statistics()

        print(f"📊 Curriculum Progress:")
        print(f"   Level: {self.current_level}/{len(self.levels)-1} - {level.name}")
        print(f"   Episodes: {self.level_episodes}/{level.success_episodes}")

        if 'avg_reward' in stats:
            print(f"   Avg Reward: {stats['avg_reward']:.1f} (target: {level.min_avg_reward:.1f})")
            print(f"   Avg Distance: {stats['avg_distance']:.2f}m (target: {level.success_distance:.1f}m)")
            print(f"   Success Rate: {stats['success_rate']*100:.1f}%")

    def save(self, filename: str):
        """Save curriculum progress"""
        import json

        data = {
            'current_level': self.current_level,
            'total_episodes': self.total_episodes,
            'level_episodes': self.level_episodes,
            'transitions': self.level_transitions,
        }

        with open(filename, 'w') as f:
            json.dump(data, f, indent=2)

        print(f"💾 Curriculum saved to {filename}")

    def load(self, filename: str) -> bool:
        """Load curriculum progress"""
        import json

        try:
            with open(filename, 'r') as f:
                data = json.load(f)

            self.current_level = data['current_level']
            self.total_episodes = data['total_episodes']
            self.level_episodes = data['level_episodes']
            self.level_transitions = data['transitions']

            print(f"📂 Curriculum loaded from {filename}")
            print(f"   Current level: {self.current_level}")
            return True

        except FileNotFoundError:
            print(f"⚠️  Curriculum file not found: {filename}")
            return False


# Example usage and testing
if __name__ == '__main__':
    print("🎓 Curriculum Learning System Test")
    print("=" * 60)

    curriculum = CurriculumManager()

    # Simulate training
    print("\n🎮 Simulating training episodes...")

    for episode in range(200):
        level = curriculum.get_current_level()

        # Simulate improving performance
        base_distance = level.target_distance * 0.3
        progress = min(1.0, curriculum.level_episodes / level.success_episodes)
        distance = base_distance + progress * level.target_distance * 0.7
        distance += np.random.normal(0, 0.5)

        base_reward = level.min_avg_reward * 0.5
        reward = base_reward + progress * level.min_avg_reward * 0.8
        reward += np.random.normal(0, 10)

        completed = distance >= level.success_distance * 0.8

        # Record episode
        level_changed = curriculum.record_episode(distance, reward, completed)

        # Print progress every 20 episodes
        if (episode + 1) % 20 == 0:
            curriculum.print_progress()
            print()

    print("\n✅ Training simulation completed!")
    print(f"   Final level: {curriculum.current_level}")
    print(f"   Total transitions: {len(curriculum.level_transitions)}")

    # Test save/load
    curriculum.save("curriculum_test.json")

    new_curriculum = CurriculumManager()
    new_curriculum.load("curriculum_test.json")

    print("\n✅ Curriculum Learning System Test Complete!")
