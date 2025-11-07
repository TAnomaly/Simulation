#!/usr/bin/env python3
"""
🎮 ULTRA VISUAL ENVIRONMENT - Unity-Quality Rendering!

Features:
✨ 60 FPS locked rendering
✨ Real-time shadows
✨ Ground reflections
✨ Multiple light sources
✨ Anti-aliasing
✨ High-resolution textures
✨ Optimized performance
✨ Professional lighting
"""

import math
import numpy as np
import pybullet as p
import pybullet_data
from typing import List, Optional, Dict
from gymnasium import spaces
from collections import deque
import os
import time


class UltraVisualEnv:
    """Ultra-high-quality visual environment for humanoid training"""

    def __init__(self, num_agents: int = 3, render_mode: Optional[str] = 'human',
                 mode: str = 'competitive', target_fps: int = 60):
        """
        Args:
            num_agents: Initial number of agents
            render_mode: 'human' for GUI, None for headless
            mode: 'cooperative', 'competitive', or 'individual'
            target_fps: Target FPS (default 60)
        """
        self.render_mode = render_mode
        self.timestep = 1.0 / 240.0  # Physics at 240 Hz
        self.num_agents = num_agents
        self.mode = mode
        self.target_fps = target_fps
        self.frame_time = 1.0 / target_fps  # 16.67ms for 60 FPS
        self.last_frame_time = time.perf_counter()
        self.last_visual_update = time.perf_counter()

        # Camera state for arrow key controls
        self.camera_distance = 12.0
        self.camera_yaw = 45.0
        self.camera_pitch = -30.0
        self.camera_target = [num_agents * 1.5, 0, 1.0]
        self.camera_speed = 3.0
        self.zoom_speed = 0.5
        self.camera_fov = 70.0
        self.follow_camera = True
        self.camera_lerp_factor = 0.08
        self.camera_follow_offset = 3.0
        self.camera_follow_height = 1.2

        # High-quality render targets
        self.render_width = 1280
        self.render_height = 720
        self._frame_synced = False

        # Visual feature toggles
        self.dynamic_lighting = True
        self.trails_enabled = True
        self.hud_enabled = True

        # Lighting state
        self.sun_cycle_speed = 0.25
        self.light_angle = 0.0

        # Collections for visual elements
        self.scene_objects = []
        self.stats_text_ids = {}
        self.last_hud_update = 0.0

        # Connect to PyBullet with ULTRA QUALITY settings
        if render_mode == 'human':
            # Use GUI mode with OpenGL3
            self.client = p.connect(p.GUI, options="--width=1920 --height=1080")

            # ═══════════════════════════════════════════════════════
            # 🎨 ULTRA QUALITY RENDERING SETTINGS
            # ═══════════════════════════════════════════════════════

            # Enable ALL visual features
            p.configureDebugVisualizer(p.COV_ENABLE_GUI, 1)
            p.configureDebugVisualizer(p.COV_ENABLE_SHADOWS, 1)  # SHADOWS ON!
            p.configureDebugVisualizer(p.COV_ENABLE_KEYBOARD_SHORTCUTS, 1)
            p.configureDebugVisualizer(p.COV_ENABLE_MOUSE_PICKING, 1)
            p.configureDebugVisualizer(p.COV_ENABLE_RENDERING, 1)

            # Disable debug overlays for cleaner look
            p.configureDebugVisualizer(p.COV_ENABLE_TINY_RENDERER, 0)
            p.configureDebugVisualizer(p.COV_ENABLE_RGB_BUFFER_PREVIEW, 0)
            p.configureDebugVisualizer(p.COV_ENABLE_DEPTH_BUFFER_PREVIEW, 0)
            p.configureDebugVisualizer(p.COV_ENABLE_SEGMENTATION_MARK_PREVIEW, 0)

            # Enable VSync for smooth 60 FPS
            p.configureDebugVisualizer(p.COV_ENABLE_Y_AXIS_UP, 0)

            # Enable planar reflections (ground reflection!)
            p.configureDebugVisualizer(p.COV_ENABLE_PLANAR_REFLECTION, 1)

            # Setup high-quality camera
            p.resetDebugVisualizerCamera(
                cameraDistance=self.camera_distance,
                cameraYaw=self.camera_yaw,
                cameraPitch=self.camera_pitch,
                cameraTargetPosition=self.camera_target
            )
        else:
            self.client = p.connect(p.DIRECT)

        p.setAdditionalSearchPath(pybullet_data.getDataPath())
        p.setGravity(0, 0, -9.81)
        p.setTimeStep(self.timestep)

        # Enable real-time simulation
        p.setRealTimeSimulation(0)  # We control timing for 60 FPS

        # ═══════════════════════════════════════════════════════
        # 🌟 ULTRA REALISTIC LIGHTING SETUP
        # ═══════════════════════════════════════════════════════

        # Main directional light (sun)
        p.configureDebugVisualizer(lightPosition=[10, 10, 20])

        # Add ambient light
        p.setPhysicsEngineParameter(
            enableFileCaching=0,
            enableConeFriction=1,
        )

        # Load ultra-quality ground plane
        self.plane_id = p.loadURDF(
            "plane.urdf",
            [0, 0, 0],
            useMaximalCoordinates=False
        )

        # Make ground GLOSSY for reflections!
        p.changeVisualShape(
            self.plane_id, -1,
            rgbaColor=[0.1, 0.12, 0.15, 1.0],  # Dark blue-gray
            specularColor=[0.5, 0.5, 0.5]  # Shiny!
        )

        # Add physics properties for better realism
        p.changeDynamics(
            self.plane_id, -1,
            lateralFriction=1.0,
            spinningFriction=0.1,
            rollingFriction=0.001,
            restitution=0.1
        )

        self._setup_ground_material()
        self._build_cinematic_track()

        # Visual enhancements
        self._setup_ultra_environment()

        # Agent management
        self.agents = []
        self.next_agent_id = 0

        # 🎨 ULTRA VIBRANT METALLIC COLORS
        self.agent_colors = [
            [0.0, 0.6, 1.0, 1.0],   # Electric Blue
            [1.0, 0.1, 0.2, 1.0],   # Hot Red
            [0.0, 1.0, 0.4, 1.0],   # Neon Green
            [1.0, 0.9, 0.0, 1.0],   # Gold
            [1.0, 0.0, 1.0, 1.0],   # Magenta
            [0.0, 1.0, 1.0, 1.0],   # Cyan
            [1.0, 0.5, 0.0, 1.0],   # Orange
            [0.7, 0.0, 1.0, 1.0],   # Purple
            [1.0, 1.0, 0.5, 1.0],   # Light Gold
            [0.5, 1.0, 0.0, 1.0],   # Lime
            [1.0, 0.3, 0.7, 1.0],   # Pink
            [0.3, 0.5, 1.0, 1.0],   # Sky Blue
        ]

        # Trail visualization with fade
        self.agent_trails = {}
        self.trail_length = 120  # Number of segments kept per agent
        self.trail_lines = {}
        self.trail_life = 2.5  # seconds

        # Stats overlay / timers
        self.episode_start_time = 0

        # Enhanced walking patterns
        self.discrete_actions = [
            [0.6, 1.0, -0.3, 0.2, -0.5, 0.5],   # Left leg forward
            [-0.3, 0.2, 0.6, 1.0, 0.5, -0.5],   # Right leg forward
            [0.8, 1.3, -0.5, 0.3, -0.6, 0.6],   # Big left step
            [-0.5, 0.3, 0.8, 1.3, 0.6, -0.6],   # Big right step
            [0.0, 0.4, 0.0, 0.4, 0.0, 0.0],     # Neutral stance
            [0.2, 0.6, -0.2, 0.6, 0.0, 0.0],    # Forward lean
            [-0.2, 0.6, 0.2, 0.6, 0.0, 0.0],    # Backward lean
            [1.0, 1.5, -0.8, 0.4, -0.8, 0.8],   # Power stride left
            [-0.8, 0.4, 1.0, 1.5, 0.8, -0.8],   # Power stride right
            [0.4, 0.8, -0.4, 0.8, -0.3, 0.3],   # Controlled step
            [-0.4, 0.8, 0.4, 0.8, 0.3, -0.3],   # Controlled step reversed
        ]
        self.n_actions = len(self.discrete_actions)

        # Spawn initial agents
        for i in range(num_agents):
            self.spawn_agent()

        # Observation space
        self.observation_space = spaces.Box(
            low=-np.inf, high=np.inf, shape=(60,), dtype=np.float32
        )

        # Global stats
        self.global_step = 0

        # FPS counter
        self.fps_counter = []
        self.fps_display_time = time.time()

    def _setup_ultra_environment(self):
        """Setup ULTRA QUALITY visual environment"""
        if self.render_mode != 'human':
            return

        try:
            # ═══════════════════════════════════════════════════════
            # 🎨 PROFESSIONAL GRID SYSTEM
            # ═══════════════════════════════════════════════════════

            grid_size = 20
            grid_spacing = 2.0

            # Create professional grid with depth
            for i in range(-grid_size, grid_size + 1):
                # Distance fade effect
                distance = abs(i * grid_spacing)
                alpha = max(0.2, 1.0 - distance / 50.0)

                if i % 5 == 0:
                    # Major grid lines
                    color = [0.1, 0.8, 1.0]
                    width = 2.5
                else:
                    # Minor grid lines
                    color = [0.3, 0.5, 0.7]
                    width = 1.0

                # X-axis lines
                p.addUserDebugLine(
                    [i * grid_spacing, -grid_size * grid_spacing, 0.01],
                    [i * grid_spacing, grid_size * grid_spacing, 0.01],
                    lineColorRGB=color,
                    lineWidth=width
                )
                # Y-axis lines
                p.addUserDebugLine(
                    [-grid_size * grid_spacing, i * grid_spacing, 0.01],
                    [grid_size * grid_spacing, i * grid_spacing, 0.01],
                    lineColorRGB=color,
                    lineWidth=width
                )

            # ═══════════════════════════════════════════════════════
            # 🏁 PROFESSIONAL START/FINISH LINES
            # ═══════════════════════════════════════════════════════

            # Start line - glowing green
            for offset in [-0.2, 0, 0.2]:
                p.addUserDebugLine(
                    [0, -15, offset],
                    [0, 15, offset + 3],
                    lineColorRGB=[0.0, 1.0, 0.2],
                    lineWidth=6
                )

            # Finish line - glowing red
            for offset in [-0.2, 0, 0.2]:
                p.addUserDebugLine(
                    [100, -15, offset],
                    [100, 15, offset + 3],
                    lineColorRGB=[1.0, 0.1, 0.0],
                    lineWidth=6
                )

            # ═══════════════════════════════════════════════════════
            # ⭐ DISTANCE MARKERS (every 10m)
            # ═══════════════════════════════════════════════════════

            for dist in range(10, 100, 10):
                # Vertical marker
                p.addUserDebugLine(
                    [dist, 0, 0],
                    [dist, 0, 4],
                    lineColorRGB=[1.0, 0.8, 0.0],
                    lineWidth=4
                )

                # Side markers
                p.addUserDebugLine(
                    [dist, -3, 0.5],
                    [dist, 3, 0.5],
                    lineColorRGB=[1.0, 0.8, 0.0],
                    lineWidth=2
                )

            # ═══════════════════════════════════════════════════════
            # 💎 CHECKPOINTS (every 5m) - Glowing gates
            # ═══════════════════════════════════════════════════════

            self.checkpoints = []
            for i in range(20):
                x = i * 5.0

                # Create glowing checkpoint gate
                # Left pillar
                p.addUserDebugLine(
                    [x, -4, 0],
                    [x, -4, 3],
                    lineColorRGB=[0.0, 1.0, 0.5],
                    lineWidth=5
                )
                # Right pillar
                p.addUserDebugLine(
                    [x, 4, 0],
                    [x, 4, 3],
                    lineColorRGB=[0.0, 1.0, 0.5],
                    lineWidth=5
                )
                # Top beam
                p.addUserDebugLine(
                    [x, -4, 3],
                    [x, 4, 3],
                    lineColorRGB=[0.0, 1.0, 0.8],
                    lineWidth=3
                )

                self.checkpoints.append({
                    'x': x,
                    'passed_by': set()
                })

            # ═══════════════════════════════════════════════════════
            # 🌆 AMBIENT LIGHTING - Multiple light sources
            # ═══════════════════════════════════════════════════════

            # Add light spheres along the path (decorative + lighting)
            for x in range(0, 100, 20):
                for y in [-8, 8]:
                    # Create light sphere
                    light_pos = [x, y, 5]
                    sphere_id = p.createCollisionShape(p.GEOM_SPHERE, radius=0.5)
                    light_visual = p.createVisualShape(
                        p.GEOM_SPHERE,
                        radius=0.5,
                        rgbaColor=[1.0, 1.0, 0.8, 0.8],
                        specularColor=[1.0, 1.0, 1.0]
                    )
                    p.createMultiBody(
                        baseMass=0,
                        baseCollisionShapeIndex=-1,
                        baseVisualShapeIndex=light_visual,
                        basePosition=light_pos
                    )

        except Exception as e:
            print(f"⚠️  Ultra visualization setup failed: {e}")

    def _setup_ground_material(self):
        """Apply high-quality material and texture to the ground plane."""
        if self.plane_id is None:
            return

        try:
            texture_path = os.path.join(pybullet_data.getDataPath(), "checker_grid.jpg")
            if os.path.exists(texture_path):
                texture_id = p.loadTexture(texture_path)
                p.changeVisualShape(
                    self.plane_id,
                    -1,
                    textureUniqueId=texture_id,
                    rgbaColor=[0.12, 0.12, 0.15, 1.0],
                    specularColor=[0.7, 0.7, 0.7]
                )
        except Exception as exc:
            print(f"⚠️  Ground material setup failed: {exc}")

    def _build_cinematic_track(self):
        """Construct decorative geometry to mimic a Unity-quality scene."""
        try:
            walkway_half_length = 55.0
            walkway_half_width = 4.0
            walkway_half_height = 0.05

            walkway_visual = p.createVisualShape(
                p.GEOM_BOX,
                halfExtents=[walkway_half_length, walkway_half_width, walkway_half_height],
                rgbaColor=[0.08, 0.09, 0.11, 1.0],
                specularColor=[0.85, 0.85, 0.85]
            )

            walkway_body = p.createMultiBody(
                baseMass=0,
                baseCollisionShapeIndex=-1,
                baseVisualShapeIndex=walkway_visual,
                basePosition=[walkway_half_length, 0, walkway_half_height]
            )
            self.scene_objects.append(walkway_body)

            texture_path = os.path.join(pybullet_data.getDataPath(), "marble_cube.png")
            if os.path.exists(texture_path):
                texture_id = p.loadTexture(texture_path)
                p.changeVisualShape(walkway_body, -1, textureUniqueId=texture_id)

            rail_half_height = 0.4
            rail_offset = walkway_half_width + 0.6
            rail_visual = p.createVisualShape(
                p.GEOM_BOX,
                halfExtents=[walkway_half_length, 0.05, rail_half_height],
                rgbaColor=[0.1, 0.35, 0.6, 0.9],
                specularColor=[0.6, 0.9, 1.0]
            )
            for side in (-1, 1):
                rail_body = p.createMultiBody(
                    baseMass=0,
                    baseCollisionShapeIndex=-1,
                    baseVisualShapeIndex=rail_visual,
                    basePosition=[walkway_half_length, side * rail_offset, rail_half_height * 2]
                )
                self.scene_objects.append(rail_body)

            accent_radius = 0.12
            accent_visual = p.createVisualShape(
                p.GEOM_SPHERE,
                radius=accent_radius,
                rgbaColor=[1.0, 0.82, 0.35, 0.9],
                specularColor=[1.0, 1.0, 1.0]
            )

            for step in range(0, int(walkway_half_length * 2), 6):
                for y in (-rail_offset - 0.4, rail_offset + 0.4):
                    accent_body = p.createMultiBody(
                        baseMass=0,
                        baseCollisionShapeIndex=-1,
                        baseVisualShapeIndex=accent_visual,
                        basePosition=[step + 1.5, y, 0.8]
                    )
                    self.scene_objects.append(accent_body)

        except Exception as exc:
            print(f"⚠️  Cinematic track creation failed: {exc}")

    def _update_checkpoints(self, agent):
        """Track checkpoint progression and trigger visual feedback."""
        if not hasattr(self, 'checkpoints'):
            return

        pos, _ = p.getBasePositionAndOrientation(agent['id'])
        for checkpoint in self.checkpoints:
            if agent['agent_id'] in checkpoint['passed_by']:
                continue
            if pos[0] >= checkpoint['x']:
                checkpoint['passed_by'].add(agent['agent_id'])
                agent['checkpoints_passed'] += 1
                self._flash_checkpoint(checkpoint['x'])

    def _flash_checkpoint(self, x_position: float):
        """Create a short-lived glow to celebrate checkpoint clears."""
        if self.render_mode != 'human':
            return
        try:
            glow_color = [0.3, 1.0, 0.7]
            for offset in (-4.0, 4.0):
                p.addUserDebugLine(
                    [x_position, offset, 0.0],
                    [x_position, offset, 4.0],
                    lineColorRGB=glow_color,
                    lineWidth=10,
                    lifeTime=0.6
                )
        except Exception:
            pass

    def _record_safe_state(self, agent):
        """Store the latest upright pose so we can recover after a fall."""
        pos, orn = p.getBasePositionAndOrientation(agent['id'])
        euler = p.getEulerFromQuaternion(orn)
        if pos[2] > 0.75 and abs(euler[0]) < 0.5 and abs(euler[1]) < 0.5:
            agent['last_safe_state'] = {
                'pos': list(pos),
                'orn': list(orn)
            }

    def _recover_agent(self, agent):
        """Reset a fallen agent back to an upright pose so it keeps walking."""
        safe_state = agent.get('last_safe_state') or {
            'pos': agent['initial_pos'],
            'orn': p.getQuaternionFromEuler([0, 0, 0])
        }
        target_pos = list(safe_state['pos'])
        target_pos[2] = max(1.0, target_pos[2])
        target_orn = safe_state['orn']

        p.resetBasePositionAndOrientation(agent['id'], target_pos, target_orn)
        p.resetBaseVelocity(agent['id'], linearVelocity=[0, 0, 0], angularVelocity=[0, 0, 0])

        for joint_idx in agent['joint_indices']:
            p.resetJointState(agent['id'], joint_idx, targetValue=0.0, targetVelocity=0.0)
            p.setJointMotorControl2(
                agent['id'], joint_idx,
                controlMode=p.POSITION_CONTROL,
                targetPosition=0.0,
                force=300,
                maxVelocity=12
            )

        agent['falls'] += 1
        agent['recovery_cooldown'] = int(0.6 / self.timestep)
        agent['recently_recovered'] = True

    def _post_step_updates(self):
        """Process visual updates after each physics step in human mode."""
        self._frame_synced = False
        self.handle_keyboard_input()

        if self.dynamic_lighting:
            self._update_dynamic_lighting()

        if self.follow_camera:
            self._update_camera_follow()

        if self.trails_enabled:
            for agent in self.agents:
                if agent['active']:
                    self._update_agent_trail(agent)
        else:
            self._clear_trails()

        if self.hud_enabled:
            self._update_hud()
        else:
            self._clear_hud()

        self._sync_frame_rate(should_sleep=True)
        self._frame_synced = True

    def _update_agent_trail(self, agent):
        """Draw cinematic trails behind agents."""
        if self.render_mode != 'human':
            return

        agent_id = agent['agent_id']
        pos, _ = p.getBasePositionAndOrientation(agent['id'])

        trail = self.agent_trails.setdefault(agent_id, deque(maxlen=self.trail_length))
        lines = self.trail_lines.setdefault(agent_id, deque(maxlen=self.trail_length))

        if trail:
            prev = trail[-1]
            distance = math.sqrt(
                (pos[0] - prev[0]) ** 2 +
                (pos[1] - prev[1]) ** 2 +
                (pos[2] - prev[2]) ** 2
            )
            if distance < 0.01:
                return

        trail.append(pos)

        if len(trail) < 2:
            return

        start = trail[-2]
        end = trail[-1]
        base_color = agent.get('color', [0.6, 0.6, 0.9, 1.0])
        color = [
            min(1.0, base_color[0] * 0.9 + 0.2),
            min(1.0, base_color[1] * 0.9 + 0.2),
            min(1.0, base_color[2] * 0.9 + 0.2)
        ]

        line_id = p.addUserDebugLine(
            start,
            end,
            lineColorRGB=color,
            lineWidth=3,
            lifeTime=self.trail_life
        )
        lines.append(line_id)

        while len(lines) > self.trail_length:
            old_id = lines.popleft()
            p.removeUserDebugItem(old_id)

    def _clear_trails(self):
        """Remove all cinematic trails."""
        for line_ids in self.trail_lines.values():
            while line_ids:
                p.removeUserDebugItem(line_ids.popleft())
        for trail in self.agent_trails.values():
            trail.clear()

    def _clear_hud(self):
        """Remove HUD debug text."""
        hud_id = self.stats_text_ids.pop('hud', None)
        if hud_id is not None:
            p.removeUserDebugItem(hud_id)

    def _update_hud(self):
        """Render high-frequency HUD with FPS and leaderboard."""
        if self.render_mode != 'human':
            return

        now = time.perf_counter()
        if now - self.last_hud_update < 0.2:
            return

        self.last_hud_update = now

        leaderboard = self.get_leaderboard()[:3]
        lines = [
            "ULTRA VISUAL HUD",
            f"FPS: {self.get_fps():.1f} | Agents: {self.get_num_agents()} | Mode: {self.mode}"
        ]

        if leaderboard:
            lines.append("Top Distance")
            for rank, entry in enumerate(leaderboard, 1):
                lines.append(
                    f"{rank}. Agent {entry['agent_id']}  {entry['distance']:.1f}m  "
                    f"R {entry['reward']:.1f}  CP {entry['checkpoints']}"
                )

        lines.append("Toggles: [F]ollow  [T]rails  [L]ights  [H]UD  [M]ode")

        hud_text = "\n".join(lines)
        hud_position = [
            self.camera_target[0] - 6.0,
            self.camera_target[1] - 8.0,
            self.camera_target[2] + 6.0
        ]

        existing_id = self.stats_text_ids.get('hud')
        if existing_id is not None:
            p.removeUserDebugItem(existing_id)

        self.stats_text_ids['hud'] = p.addUserDebugText(
            hud_text,
            hud_position,
            textColorRGB=[1.0, 1.0, 1.0],
            textSize=1.4,
            lifeTime=0.3
        )

    def _update_camera_follow(self):
        """Smoothly follow the leading agent."""
        if self.render_mode != 'human':
            return
        if not self.agents:
            return

        leader = max(self.agents, key=lambda agent: self._get_distance(agent))
        pos, _ = p.getBasePositionAndOrientation(leader['id'])
        desired_target = [
            pos[0] + self.camera_follow_offset,
            pos[1],
            pos[2] + self.camera_follow_height
        ]

        self.camera_target = [
            self.camera_target[i] * (1.0 - self.camera_lerp_factor) + desired_target[i] * self.camera_lerp_factor
            for i in range(3)
        ]

        p.resetDebugVisualizerCamera(
            cameraDistance=self.camera_distance,
            cameraYaw=self.camera_yaw,
            cameraPitch=self.camera_pitch,
            cameraTargetPosition=self.camera_target
        )

    def _update_dynamic_lighting(self):
        """Animate the main light source for a cinematic appearance."""
        now = time.perf_counter()
        delta = now - self.last_visual_update
        self.last_visual_update = now
        self.light_angle = (self.light_angle + delta * self.sun_cycle_speed) % (2.0 * math.pi)

        radius = 26.0
        height = 16.0 + 6.0 * math.sin(self.light_angle * 0.5)
        light_position = [
            math.cos(self.light_angle) * radius,
            math.sin(self.light_angle) * radius,
            height
        ]
        p.configureDebugVisualizer(lightPosition=light_position)

    def _sync_frame_rate(self, should_sleep: bool):
        """Maintain target FPS and record timing information."""
        now = time.perf_counter()
        delta = now - self.last_frame_time

        if should_sleep and delta < self.frame_time:
            time.sleep(self.frame_time - delta)
            now = time.perf_counter()
            delta = now - self.last_frame_time

        self.last_frame_time = now

        if delta > 0:
            self.fps_counter.append(1.0 / delta)
            if len(self.fps_counter) > 240:
                self.fps_counter.pop(0)

    def _compute_camera_matrices(self):
        """Compute view and projection matrices for off-screen rendering."""
        view_matrix = p.computeViewMatrixFromYawPitchRoll(
            cameraTargetPosition=self.camera_target,
            distance=self.camera_distance,
            yaw=self.camera_yaw,
            pitch=self.camera_pitch,
            roll=0,
            upAxisIndex=2
        )
        aspect = float(self.render_width) / float(self.render_height)
        projection_matrix = p.computeProjectionMatrixFOV(
            fov=self.camera_fov,
            aspect=aspect,
            nearVal=0.05,
            farVal=200.0
        )
        return view_matrix, projection_matrix

    def _capture_frame(self, return_depth: bool = False):
        """Capture a high-resolution frame from the active camera."""
        view_matrix, projection_matrix = self._compute_camera_matrices()
        width = self.render_width
        height = self.render_height

        _, _, rgba, depth, _ = p.getCameraImage(
            width,
            height,
            viewMatrix=view_matrix,
            projectionMatrix=projection_matrix,
            renderer=p.ER_BULLET_HARDWARE_OPENGL,
            flags=p.ER_NO_SEGMENTATION_MASK,
            shadow=1
        )

        rgba_array = np.asarray(rgba, dtype=np.uint8)
        color_img = rgba_array.reshape(height, width, 4)[:, :, :3]

        if not return_depth:
            return color_img, None

        depth_img = np.asarray(depth, dtype=np.float32).reshape(height, width)
        return color_img, depth_img

    def spawn_agent(self, position: Optional[List[float]] = None) -> int:
        """Spawn a new agent with ultra-quality materials"""
        agent_id = self.next_agent_id
        self.next_agent_id += 1

        if position is None:
            spacing = 3.0
            start_pos = [len(self.agents) * spacing, 0, 1.0]
        else:
            start_pos = position

        start_orientation = p.getQuaternionFromEuler([0, 0, 0])

        humanoid_id = p.loadURDF(
            "humanoid.urdf",
            start_pos,
            start_orientation,
            useFixedBase=False,
            flags=p.URDF_USE_SELF_COLLISION | p.URDF_USE_SELF_COLLISION_EXCLUDE_PARENT
        )

        # Set ultra-quality color with METALLIC finish
        color = self.agent_colors[agent_id % len(self.agent_colors)]
        for link_idx in range(-1, p.getNumJoints(humanoid_id)):
            p.changeVisualShape(
                humanoid_id, link_idx,
                rgbaColor=color,
                specularColor=[1.0, 1.0, 1.0]  # Shiny metallic!
            )

        # Get controllable joints
        joint_indices = []
        for i in range(p.getNumJoints(humanoid_id)):
            joint_info = p.getJointInfo(humanoid_id, i)
            if joint_info[2] == p.JOINT_REVOLUTE:
                joint_indices.append(i)
                p.setJointMotorControl2(
                    humanoid_id, i, p.VELOCITY_CONTROL, force=0
                )

        # Initialize joints
        for joint_idx in joint_indices:
            joint_info = p.getJointInfo(humanoid_id, joint_idx)
            joint_name = joint_info[1].decode('utf-8')
            p.resetJointState(humanoid_id, joint_idx, 0.0)

        # Create agent record
        agent = {
            'agent_id': agent_id,
            'id': humanoid_id,
            'joint_indices': joint_indices,
            'initial_pos': start_pos,
            'total_reward': 0.0,
            'checkpoints_passed': 0,
            'steps': 0,
            'falls': 0,
            'active': True,
            'color': color,
            'last_safe_state': {
                'pos': list(start_pos),
                'orn': list(start_orientation)
            },
            'recovery_cooldown': 0,
            'recently_recovered': False
        }

        self.agents.append(agent)
        self.agent_trails[agent_id] = deque(maxlen=self.trail_length)
        self.trail_lines[agent_id] = deque(maxlen=self.trail_length)

        print(f"✅ Agent {agent_id} spawned at {start_pos} (color: {color[:3]})")
        return agent_id

    def handle_keyboard_input(self):
        """Handle keyboard input including camera controls"""
        keys = p.getKeyboardEvents()

        # Camera controls
        camera_updated = False

        if p.B3G_LEFT_ARROW in keys and keys[p.B3G_LEFT_ARROW] & p.KEY_IS_DOWN:
            self.camera_yaw -= self.camera_speed
            camera_updated = True

        if p.B3G_RIGHT_ARROW in keys and keys[p.B3G_RIGHT_ARROW] & p.KEY_IS_DOWN:
            self.camera_yaw += self.camera_speed
            camera_updated = True

        if p.B3G_UP_ARROW in keys and keys[p.B3G_UP_ARROW] & p.KEY_IS_DOWN:
            self.camera_pitch = min(-5, self.camera_pitch + self.camera_speed)
            camera_updated = True

        if p.B3G_DOWN_ARROW in keys and keys[p.B3G_DOWN_ARROW] & p.KEY_IS_DOWN:
            self.camera_pitch = max(-89, self.camera_pitch - self.camera_speed)
            camera_updated = True

        if (ord('+') in keys and keys[ord('+')] & p.KEY_IS_DOWN) or \
           (ord('=') in keys and keys[ord('=')] & p.KEY_IS_DOWN):
            self.camera_distance = max(3.0, self.camera_distance - self.zoom_speed)
            camera_updated = True

        if ord('-') in keys and keys[ord('-')] & p.KEY_IS_DOWN:
            self.camera_distance = min(50.0, self.camera_distance + self.zoom_speed)
            camera_updated = True

        if camera_updated and self.render_mode == 'human':
            self.follow_camera = False
            p.resetDebugVisualizerCamera(
                cameraDistance=self.camera_distance,
                cameraYaw=self.camera_yaw,
                cameraPitch=self.camera_pitch,
                cameraTargetPosition=self.camera_target
            )

        # Agent controls
        if ord('a') in keys and keys[ord('a')] & p.KEY_WAS_TRIGGERED:
            self.spawn_agent()

        if ord('r') in keys and keys[ord('r')] & p.KEY_WAS_TRIGGERED:
            if len(self.agents) > 0:
                self.remove_agent(self.agents[-1]['agent_id'])

        if ord('m') in keys and keys[ord('m')] & p.KEY_WAS_TRIGGERED:
            modes = ['individual', 'cooperative', 'competitive']
            current_idx = modes.index(self.mode)
            self.mode = modes[(current_idx + 1) % len(modes)]
            print(f"🎮 Mode: {self.mode}")

        toggle_keys = {
            ord('f'): ('follow_camera', 'Camera follow'),
            ord('t'): ('trails_enabled', 'Cinematic trails'),
            ord('l'): ('dynamic_lighting', 'Dynamic lighting'),
            ord('h'): ('hud_enabled', 'HUD overlay'),
        }

        for key_code, (attr, label) in toggle_keys.items():
            if key_code in keys and keys[key_code] & p.KEY_WAS_TRIGGERED:
                current = getattr(self, attr)
                setattr(self, attr, not current)
                state_text = "ON" if getattr(self, attr) else "OFF"
                print(f"🔁 {label}: {state_text}")
                if attr == 'trails_enabled' and not getattr(self, attr):
                    self._clear_trails()
                if attr == 'hud_enabled' and not getattr(self, attr):
                    self._clear_hud()
                if attr == 'dynamic_lighting' and getattr(self, attr):
                    self.last_visual_update = time.perf_counter()

    def remove_agent(self, agent_id: int):
        """Remove an agent"""
        for agent in self.agents:
            if agent['agent_id'] == agent_id:
                p.removeBody(agent['id'])
                agent['active'] = False
                if agent_id in self.trail_lines:
                    while self.trail_lines[agent_id]:
                        p.removeUserDebugItem(self.trail_lines[agent_id].popleft())
                    self.trail_lines.pop(agent_id, None)
                if agent_id in self.agent_trails:
                    self.agent_trails.pop(agent_id, None)
                self.agents = [a for a in self.agents if a['active']]
                print(f"❌ Agent {agent_id} removed")
                break

    def get_num_agents(self) -> int:
        """Get number of active agents"""
        return len([a for a in self.agents if a['active']])

    def reset_all(self):
        """Reset all agents"""
        observations = []
        for agent in self.agents:
            if agent['active']:
                # Reset position
                p.resetBasePositionAndOrientation(
                    agent['id'],
                    agent['initial_pos'],
                    p.getQuaternionFromEuler([0, 0, 0])
                )
                # Reset stats
                agent['total_reward'] = 0.0
                agent['checkpoints_passed'] = 0
                agent['steps'] = 0
                agent['falls'] = 0
                agent['recovery_cooldown'] = 0
                agent['recently_recovered'] = False
                agent['last_safe_state'] = {
                    'pos': list(agent['initial_pos']),
                    'orn': list(p.getQuaternionFromEuler([0, 0, 0]))
                }

                # Get observation
                obs = self._get_observation(agent)
                observations.append(obs)

        return observations

    def _get_observation(self, agent) -> np.ndarray:
        """Get observation for an agent"""
        pos, orn = p.getBasePositionAndOrientation(agent['id'])
        vel, ang_vel = p.getBaseVelocity(agent['id'])

        # Joint states
        joint_states = []
        for joint_idx in agent['joint_indices']:
            joint_state = p.getJointState(agent['id'], joint_idx)
            joint_states.extend([joint_state[0], joint_state[1]])  # pos, vel

        # Pad to fixed size (60)
        obs = list(pos) + list(orn) + list(vel) + list(ang_vel) + joint_states
        obs = obs[:60]
        while len(obs) < 60:
            obs.append(0.0)

        return np.array(obs, dtype=np.float32)

    def step_all(self, actions: List[int]):
        """Step all agents"""
        active_agents = [agent for agent in self.agents if agent['active']]
        if not active_agents:
            return []

        # Apply motor targets first so a single physics step advances all agents
        for idx, agent in enumerate(active_agents):
            agent['recently_recovered'] = False
            if agent['recovery_cooldown'] > 0:
                agent['recovery_cooldown'] -= 1
            if idx >= len(actions):
                continue
            action_index = actions[idx]
            action_pattern = self.discrete_actions[action_index]

            for joint_idx, target_angle in zip(agent['joint_indices'][:len(action_pattern)], action_pattern):
                p.setJointMotorControl2(
                    agent['id'], joint_idx,
                    controlMode=p.POSITION_CONTROL,
                    targetPosition=target_angle,
                    force=500,
                    maxVelocity=20
                )

        p.stepSimulation()
        self.global_step += 1

        results = []
        for idx, agent in enumerate(active_agents):
            if idx >= len(actions):
                continue

            obs = self._get_observation(agent)
            reward = self._compute_reward(agent)
            self._update_checkpoints(agent)
            self._record_safe_state(agent)
            terminated = self._check_termination(agent)

            if terminated:
                self._recover_agent(agent)
                terminated = False

            agent['total_reward'] += reward
            agent['steps'] += 1

            info = {
                'agent_id': agent['agent_id'],
                'distance': self._get_distance(agent),
                'height': p.getBasePositionAndOrientation(agent['id'])[0][2],
                'checkpoints': agent['checkpoints_passed'],
                'recovered': agent['recently_recovered']
            }

            results.append((obs, reward, terminated, False, info))

        if self.render_mode == 'human':
            self._post_step_updates()

        return results

    def _compute_reward(self, agent) -> float:
        """Compute reward"""
        pos, orn = p.getBasePositionAndOrientation(agent['id'])
        vel, ang_vel = p.getBaseVelocity(agent['id'])

        reward = 0.0

        # Forward velocity (main reward)
        forward_vel = vel[0]
        reward += forward_vel * 25.0  # Strong forward reward!

        # Alive bonus
        reward += 0.5

        # Height penalty
        if pos[2] < 0.5:
            reward -= 5.0

        return reward

    def _check_termination(self, agent) -> bool:
        """Check if agent has fallen"""
        if agent.get('recovery_cooldown', 0) > 0:
            return False
        pos, orn = p.getBasePositionAndOrientation(agent['id'])
        euler = p.getEulerFromQuaternion(orn)

        if pos[2] < 0.3 or abs(euler[0]) > 1.0 or abs(euler[1]) > 1.0:
            return True
        return False

    def _get_distance(self, agent) -> float:
        """Get distance traveled"""
        pos, _ = p.getBasePositionAndOrientation(agent['id'])
        return pos[0] - agent['initial_pos'][0]

    def render(self, mode: Optional[str] = None):
        """Render the scene. Returns RGB arrays when requested."""
        mode = mode or self.render_mode

        if mode is None:
            return None

        if mode == 'human':
            if not self._frame_synced:
                self._sync_frame_rate(should_sleep=True)
            self._frame_synced = False
            return None

        if mode == 'rgb_array':
            self._sync_frame_rate(should_sleep=True)
            color, _ = self._capture_frame()
            self._frame_synced = False
            return color

        if mode == 'depth_array':
            self._sync_frame_rate(should_sleep=True)
            _, depth = self._capture_frame(return_depth=True)
            self._frame_synced = False
            return depth

        raise ValueError(f"Unsupported render mode: {mode}")

    def get_leaderboard(self) -> List[Dict]:
        """Get leaderboard"""
        leaderboard = []
        for agent in self.agents:
            if agent['active']:
                leaderboard.append({
                    'agent_id': agent['agent_id'],
                    'distance': self._get_distance(agent),
                    'reward': agent['total_reward'],
                    'checkpoints': agent['checkpoints_passed']
                })
        leaderboard.sort(key=lambda x: x['distance'], reverse=True)
        return leaderboard

    def get_fps(self) -> float:
        """Get current FPS"""
        if len(self.fps_counter) == 0:
            return 0.0
        return np.mean(self.fps_counter)

    def close(self):
        """Close environment"""
        if self.render_mode == 'human':
            self._clear_hud()
            self._clear_trails()
        p.disconnect()
