#!/usr/bin/env python3
"""
✨ PARTICLE EFFECTS SYSTEM
============================
Advanced particle system for PyBullet visualization.

Features:
- Checkpoint celebration effects
- Fall/recovery effects
- Speed boost particles
- Achievement unlocks
- Trail effects with glow
"""

import numpy as np
import pybullet as p
from typing import List, Tuple, Optional
import time
import math


class Particle:
    """Single particle with physics"""

    def __init__(self, position: List[float], velocity: List[float],
                 color: Tuple[float, float, float],
                 lifetime: float = 1.0, size: float = 0.1):
        self.position = np.array(position, dtype=float)
        self.velocity = np.array(velocity, dtype=float)
        self.color = color
        self.lifetime = lifetime
        self.age = 0.0
        self.size = size
        self.line_id = None

    def update(self, dt: float):
        """Update particle physics"""
        self.age += dt

        # Apply gravity
        self.velocity[2] -= 9.81 * dt * 0.3  # Reduced gravity for floaty effect

        # Update position
        self.position += self.velocity * dt

        # Air resistance
        self.velocity *= 0.95

    def is_alive(self) -> bool:
        """Check if particle is still alive"""
        return self.age < self.lifetime

    def get_alpha(self) -> float:
        """Get current alpha based on lifetime"""
        return 1.0 - (self.age / self.lifetime)


class ParticleEmitter:
    """Emits and manages particles"""

    def __init__(self, max_particles: int = 1000):
        self.max_particles = max_particles
        self.particles: List[Particle] = []
        self.last_update = time.time()

    def emit(self, position: List[float],
             count: int = 10,
             color: Tuple[float, float, float] = (1.0, 0.8, 0.0),
             velocity_range: float = 3.0,
             lifetime: float = 1.5,
             size: float = 0.15,
             pattern: str = 'sphere'):
        """
        Emit particles from a position

        Args:
            position: Emission position
            count: Number of particles
            color: Particle color (RGB)
            velocity_range: Initial velocity magnitude
            lifetime: How long particles live
            size: Particle size
            pattern: 'sphere', 'cone', 'ring', 'burst'
        """
        for i in range(count):
            if len(self.particles) >= self.max_particles:
                break

            # Generate velocity based on pattern
            if pattern == 'sphere':
                # Random direction in sphere
                theta = np.random.uniform(0, 2 * np.pi)
                phi = np.random.uniform(0, np.pi)
                vel = velocity_range * np.random.uniform(0.5, 1.0)
                velocity = [
                    vel * np.sin(phi) * np.cos(theta),
                    vel * np.sin(phi) * np.sin(theta),
                    vel * np.cos(phi)
                ]
            elif pattern == 'cone':
                # Upward cone
                theta = np.random.uniform(0, 2 * np.pi)
                phi = np.random.uniform(0, np.pi / 4)  # 45 degree cone
                vel = velocity_range * np.random.uniform(0.5, 1.0)
                velocity = [
                    vel * np.sin(phi) * np.cos(theta),
                    vel * np.sin(phi) * np.sin(theta),
                    vel * np.cos(phi)
                ]
            elif pattern == 'ring':
                # Horizontal ring
                theta = np.random.uniform(0, 2 * np.pi)
                vel = velocity_range * np.random.uniform(0.7, 1.0)
                velocity = [
                    vel * np.cos(theta),
                    vel * np.sin(theta),
                    np.random.uniform(-0.5, 0.5)
                ]
            elif pattern == 'burst':
                # Explosive burst
                theta = np.random.uniform(0, 2 * np.pi)
                phi = np.random.uniform(0, np.pi)
                vel = velocity_range * np.random.uniform(0.8, 1.5)
                velocity = [
                    vel * np.sin(phi) * np.cos(theta),
                    vel * np.sin(phi) * np.sin(theta),
                    vel * np.cos(phi)
                ]
            else:
                velocity = [0, 0, 0]

            particle = Particle(
                position=position,
                velocity=velocity,
                color=color,
                lifetime=lifetime,
                size=size
            )
            self.particles.append(particle)

    def update(self):
        """Update all particles"""
        now = time.time()
        dt = now - self.last_update
        self.last_update = now

        # Update each particle
        alive_particles = []
        for particle in self.particles:
            particle.update(dt)
            if particle.is_alive():
                alive_particles.append(particle)
            else:
                # Clean up dead particle visuals
                if particle.line_id is not None:
                    try:
                        p.removeUserDebugItem(particle.line_id)
                    except:
                        pass

        self.particles = alive_particles

    def draw(self):
        """Draw all particles"""
        for particle in self.particles:
            # Remove old visual
            if particle.line_id is not None:
                try:
                    p.removeUserDebugItem(particle.line_id)
                except:
                    pass

            # Create trail effect (line from current to previous position)
            alpha = particle.get_alpha()
            trail_length = particle.size * 2.0

            # Calculate trail end position
            trail_end = particle.position - particle.velocity * 0.05

            # Color with alpha
            color = [
                particle.color[0] * alpha,
                particle.color[1] * alpha,
                particle.color[2] * alpha
            ]

            # Draw particle as line (glow effect)
            particle.line_id = p.addUserDebugLine(
                particle.position.tolist(),
                trail_end.tolist(),
                lineColorRGB=color,
                lineWidth=max(1, particle.size * 20),
                lifeTime=0.05  # Short lifetime for smooth animation
            )

    def clear(self):
        """Clear all particles"""
        for particle in self.particles:
            if particle.line_id is not None:
                try:
                    p.removeUserDebugItem(particle.line_id)
                except:
                    pass
        self.particles.clear()


class EffectPresets:
    """Pre-configured particle effects"""

    @staticmethod
    def checkpoint_celebration(emitter: ParticleEmitter, position: List[float]):
        """Celebration effect when passing checkpoint"""
        # Gold burst
        emitter.emit(
            position=position,
            count=30,
            color=(1.0, 0.9, 0.0),  # Gold
            velocity_range=4.0,
            lifetime=2.0,
            size=0.2,
            pattern='burst'
        )

        # Green ring
        emitter.emit(
            position=[position[0], position[1], position[2] + 0.5],
            count=20,
            color=(0.0, 1.0, 0.3),  # Green
            velocity_range=3.0,
            lifetime=1.5,
            size=0.15,
            pattern='ring'
        )

    @staticmethod
    def fall_impact(emitter: ParticleEmitter, position: List[float]):
        """Impact effect when agent falls"""
        # Red/orange burst
        emitter.emit(
            position=position,
            count=25,
            color=(1.0, 0.3, 0.1),  # Red-orange
            velocity_range=3.0,
            lifetime=1.2,
            size=0.18,
            pattern='ring'
        )

    @staticmethod
    def recovery_glow(emitter: ParticleEmitter, position: List[float]):
        """Healing/recovery effect"""
        # Cyan upward spiral
        emitter.emit(
            position=position,
            count=15,
            color=(0.0, 1.0, 1.0),  # Cyan
            velocity_range=2.0,
            lifetime=2.0,
            size=0.12,
            pattern='cone'
        )

    @staticmethod
    def speed_boost(emitter: ParticleEmitter, position: List[float]):
        """Speed boost trail effect"""
        # Blue streaks
        emitter.emit(
            position=position,
            count=8,
            color=(0.2, 0.5, 1.0),  # Blue
            velocity_range=2.5,
            lifetime=0.8,
            size=0.15,
            pattern='sphere'
        )

    @staticmethod
    def milestone_unlock(emitter: ParticleEmitter, position: List[float]):
        """Achievement/milestone unlock"""
        # Rainbow burst
        colors = [
            (1.0, 0.0, 0.0),  # Red
            (1.0, 0.5, 0.0),  # Orange
            (1.0, 1.0, 0.0),  # Yellow
            (0.0, 1.0, 0.0),  # Green
            (0.0, 0.5, 1.0),  # Blue
            (0.5, 0.0, 1.0),  # Purple
        ]

        for color in colors:
            emitter.emit(
                position=position,
                count=10,
                color=color,
                velocity_range=5.0,
                lifetime=2.5,
                size=0.25,
                pattern='burst'
            )


# Example usage
if __name__ == '__main__':
    print("✨ Particle Effects System")
    print("=" * 60)
    print("Advanced particle system for PyBullet visualization.")
    print("Use with PyBullet environments for stunning visual effects!")
    print("=" * 60)
