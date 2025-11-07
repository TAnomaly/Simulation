#!/usr/bin/env python3
"""
🚀 ULTRA PRO ENVIRONMENT - Professional Edition
================================================
Next-generation visualization with:
✨ Advanced training dashboard
✨ Particle effects system
✨ Real-time metrics graphs
✨ Action visualization
✨ Agent comparison panel
✨ Cinematic camera modes
"""

from ultra_visual_env import UltraVisualEnv
from enhanced_ui_dashboard import EnhancedDashboard, AgentComparisonPanel
from particle_effects import ParticleEmitter, EffectPresets
import numpy as np
import pybullet as p
from typing import List, Optional
import time


class UltraProEnv(UltraVisualEnv):
    """Professional-grade environment with advanced UI"""

    def __init__(self, num_agents: int = 3, render_mode: Optional[str] = 'human',
                 mode: str = 'competitive', target_fps: int = 60,
                 enable_dashboard: bool = True,
                 enable_particles: bool = True,
                 enable_comparison_panel: bool = True):
        """
        Args:
            num_agents: Initial number of agents
            render_mode: 'human' for GUI, None for headless
            mode: 'cooperative', 'competitive', or 'individual'
            target_fps: Target FPS (default 60)
            enable_dashboard: Enable training dashboard
            enable_particles: Enable particle effects
            enable_comparison_panel: Enable agent comparison panel
        """
        super().__init__(num_agents, render_mode, mode, target_fps)

        # Enhanced UI components
        self.enable_dashboard = enable_dashboard and (render_mode == 'human')
        self.enable_particles = enable_particles and (render_mode == 'human')
        self.enable_comparison_panel = enable_comparison_panel and (render_mode == 'human')

        if self.enable_dashboard:
            self.dashboard = EnhancedDashboard(n_actions=self.n_actions)
            print("✅ Training Dashboard: ENABLED")

        if self.enable_particles:
            self.particle_emitter = ParticleEmitter(max_particles=2000)
            print("✅ Particle Effects: ENABLED")

        if self.enable_comparison_panel:
            self.comparison_panel = AgentComparisonPanel(max_agents=12)
            print("✅ Agent Comparison Panel: ENABLED")

        # Performance tracking
        self.training_start_time = time.time()
        self.total_training_steps = 0
        self.last_tps_update = time.time()
        self.steps_since_last_update = 0

        # Milestone tracking
        self.milestones = {
            10.0: False,   # 10m milestone
            25.0: False,   # 25m milestone
            50.0: False,   # 50m milestone
            100.0: False,  # 100m milestone
        }

        # Camera modes
        self.camera_modes = ['follow', 'birds_eye', 'cinematic', 'side_view']
        self.current_camera_mode = 0

        print("🚀 ULTRA PRO ENVIRONMENT INITIALIZED!")
        print("=" * 60)
        print("Enhanced Controls:")
        print("  F - Cycle camera modes")
        print("  T - Toggle trails")
        print("  L - Toggle lighting")
        print("  H - Toggle HUD")
        print("  D - Toggle dashboard")
        print("  P - Toggle particles")
        print("  C - Toggle comparison panel")
        print("=" * 60)

    def _update_dashboard_metrics(self, agent):
        """Update dashboard with agent metrics"""
        if not self.enable_dashboard:
            return

        pos, _ = p.getBasePositionAndOrientation(agent['id'])
        vel, _ = p.getBaseVelocity(agent['id'])

        # Update metrics
        self.dashboard.update_metric('reward', agent['total_reward'])
        self.dashboard.update_metric('distance', self._get_distance(agent))
        self.dashboard.update_metric('height', pos[2])
        self.dashboard.update_metric('velocity', vel[0])

        # Calculate TPS (Training steps Per Second)
        now = time.time()
        time_elapsed = now - self.last_tps_update
        if time_elapsed >= 1.0:  # Update every second
            tps = self.steps_since_last_update / time_elapsed
            fps = self.get_fps()
            self.dashboard.update_performance(fps, tps)
            self.last_tps_update = now
            self.steps_since_last_update = 0

    def _check_milestones(self, agent):
        """Check and celebrate distance milestones"""
        if not self.enable_particles:
            return

        distance = self._get_distance(agent)
        pos, _ = p.getBasePositionAndOrientation(agent['id'])

        for milestone_dist, achieved in self.milestones.items():
            if not achieved and distance >= milestone_dist:
                self.milestones[milestone_dist] = True
                # Epic celebration!
                EffectPresets.milestone_unlock(
                    self.particle_emitter,
                    [pos[0], pos[1], pos[2] + 1.0]
                )
                print(f"🎉 Agent {agent['agent_id']} reached {milestone_dist}m milestone!")

    def _flash_checkpoint(self, x_position: float):
        """Enhanced checkpoint celebration with particles"""
        super()._flash_checkpoint(x_position)

        if self.enable_particles:
            # Add celebration particles
            EffectPresets.checkpoint_celebration(
                self.particle_emitter,
                [x_position, 0, 2.0]
            )

    def _recover_agent(self, agent):
        """Enhanced recovery with particles"""
        pos, _ = p.getBasePositionAndOrientation(agent['id'])

        if self.enable_particles:
            # Fall impact effect
            EffectPresets.fall_impact(
                self.particle_emitter,
                [pos[0], pos[1], 0.2]
            )

        super()._recover_agent(agent)

        if self.enable_particles:
            # Recovery glow
            new_pos, _ = p.getBasePositionAndOrientation(agent['id'])
            EffectPresets.recovery_glow(
                self.particle_emitter,
                [new_pos[0], new_pos[1], new_pos[2]]
            )

    def _apply_camera_mode(self):
        """Apply current camera mode"""
        if self.render_mode != 'human' or not self.agents:
            return

        mode_name = self.camera_modes[self.current_camera_mode]

        if mode_name == 'follow':
            # Already handled by follow_camera
            self.follow_camera = True

        elif mode_name == 'birds_eye':
            # Top-down view
            self.follow_camera = False
            leader = max(self.agents, key=lambda a: self._get_distance(a))
            pos, _ = p.getBasePositionAndOrientation(leader['id'])
            p.resetDebugVisualizerCamera(
                cameraDistance=25.0,
                cameraYaw=0.0,
                cameraPitch=-89.0,
                cameraTargetPosition=[pos[0], pos[1], 0]
            )

        elif mode_name == 'cinematic':
            # Cinematic angle
            self.follow_camera = False
            leader = max(self.agents, key=lambda a: self._get_distance(a))
            pos, _ = p.getBasePositionAndOrientation(leader['id'])
            p.resetDebugVisualizerCamera(
                cameraDistance=8.0,
                cameraYaw=35.0,
                cameraPitch=-20.0,
                cameraTargetPosition=[pos[0] + 2, pos[1], pos[2] + 0.5]
            )

        elif mode_name == 'side_view':
            # Side view (perfect for gait analysis)
            self.follow_camera = False
            leader = max(self.agents, key=lambda a: self._get_distance(a))
            pos, _ = p.getBasePositionAndOrientation(leader['id'])
            p.resetDebugVisualizerCamera(
                cameraDistance=6.0,
                cameraYaw=90.0,
                cameraPitch=-10.0,
                cameraTargetPosition=[pos[0], pos[1], pos[2]]
            )

    def handle_keyboard_input(self):
        """Enhanced keyboard input with new controls"""
        super().handle_keyboard_input()

        keys = p.getKeyboardEvents()

        # 'D' key - Toggle dashboard
        if ord('d') in keys and keys[ord('d')] & p.KEY_WAS_TRIGGERED:
            self.enable_dashboard = not self.enable_dashboard
            print(f"🎨 Dashboard: {'ON' if self.enable_dashboard else 'OFF'}")
            if not self.enable_dashboard and hasattr(self, 'dashboard'):
                self.dashboard.clear()

        # 'P' key - Toggle particles
        if ord('p') in keys and keys[ord('p')] & p.KEY_WAS_TRIGGERED:
            self.enable_particles = not self.enable_particles
            print(f"✨ Particles: {'ON' if self.enable_particles else 'OFF'}")
            if not self.enable_particles and hasattr(self, 'particle_emitter'):
                self.particle_emitter.clear()

        # 'C' key - Toggle comparison panel
        if ord('c') in keys and keys[ord('c')] & p.KEY_WAS_TRIGGERED:
            self.enable_comparison_panel = not self.enable_comparison_panel
            print(f"📊 Comparison Panel: {'ON' if self.enable_comparison_panel else 'OFF'}")
            if not self.enable_comparison_panel and hasattr(self, 'comparison_panel'):
                self.comparison_panel.clear()

        # 'V' key - Cycle camera modes
        if ord('v') in keys and keys[ord('v')] & p.KEY_WAS_TRIGGERED:
            self.current_camera_mode = (self.current_camera_mode + 1) % len(self.camera_modes)
            mode_name = self.camera_modes[self.current_camera_mode]
            print(f"📹 Camera Mode: {mode_name.upper()}")
            self._apply_camera_mode()

        # 'B' key - Spawn test particles (for debugging)
        if ord('b') in keys and keys[ord('b')] & p.KEY_WAS_TRIGGERED:
            if self.enable_particles and self.agents:
                agent = self.agents[0]
                pos, _ = p.getBasePositionAndOrientation(agent['id'])
                EffectPresets.milestone_unlock(self.particle_emitter, pos)
                print("💥 Test particles spawned!")

    def step_all(self, actions: List[int]):
        """Enhanced step with dashboard and particle updates"""
        results = super().step_all(actions)

        self.total_training_steps += 1
        self.steps_since_last_update += 1

        # Update enhanced features
        for idx, agent in enumerate(self.agents):
            if not agent['active']:
                continue

            # Update dashboard metrics
            self._update_dashboard_metrics(agent)

            # Check milestones
            self._check_milestones(agent)

            # Speed boost particles for fast agents
            if self.enable_particles:
                vel, _ = p.getBaseVelocity(agent['id'])
                if vel[0] > 2.0:  # Moving fast!
                    pos, _ = p.getBasePositionAndOrientation(agent['id'])
                    if np.random.random() < 0.1:  # 10% chance each step
                        EffectPresets.speed_boost(
                            self.particle_emitter,
                            [pos[0] - 0.5, pos[1], pos[2] + 0.5]
                        )

        return results

    def _post_step_updates(self):
        """Enhanced post-step with dashboard and particles"""
        super()._post_step_updates()

        # Update particles
        if self.enable_particles:
            self.particle_emitter.update()
            self.particle_emitter.draw()

        # Update dashboard
        if self.enable_dashboard:
            self.dashboard.draw_all()

        # Update comparison panel
        if self.enable_comparison_panel:
            agent_data = []
            for agent in self.agents:
                if agent['active']:
                    agent_data.append({
                        'agent_id': agent['agent_id'],
                        'distance': self._get_distance(agent),
                        'total_reward': agent['total_reward'],
                        'checkpoints_passed': agent['checkpoints_passed'],
                        'fall_count': agent.get('falls', 0),
                    })
            self.comparison_panel.draw(agent_data)

        # Apply camera mode
        if self.current_camera_mode > 0:  # Not in follow mode
            self._apply_camera_mode()

    def close(self):
        """Clean up enhanced components"""
        if hasattr(self, 'dashboard'):
            self.dashboard.clear()
        if hasattr(self, 'particle_emitter'):
            self.particle_emitter.clear()
        if hasattr(self, 'comparison_panel'):
            self.comparison_panel.clear()
        super().close()


# Demo usage
if __name__ == '__main__':
    print("🚀 ULTRA PRO ENVIRONMENT - Demo")
    print("=" * 60)

    env = UltraProEnv(
        num_agents=3,
        mode='competitive',
        enable_dashboard=True,
        enable_particles=True,
        enable_comparison_panel=True
    )

    # Demo loop
    env.reset_all()

    print("\n▶️  Starting demo... (Press CTRL+C to stop)")
    print("Try the new controls: D, P, C, V, B")

    try:
        step = 0
        while step < 10000:
            env.handle_keyboard_input()

            # Random actions for demo
            actions = [np.random.randint(0, env.n_actions)
                      for _ in range(env.get_num_agents())]
            results = env.step_all(actions)

            env.render()

            # Print stats every 200 steps
            if step % 200 == 0 and step > 0:
                leaderboard = env.get_leaderboard()
                if leaderboard:
                    leader = leaderboard[0]
                    print(f"\n📊 Step {step}")
                    print(f"   Leader: Agent {leader['agent_id']}")
                    print(f"   Distance: {leader['distance']:.1f}m")
                    print(f"   Reward: {leader['reward']:.1f}")
                    print(f"   FPS: {env.get_fps():.1f}")

            step += 1

    except KeyboardInterrupt:
        print("\n\n⏸️  Demo stopped by user")

    env.close()
    print("✅ Demo completed!")
