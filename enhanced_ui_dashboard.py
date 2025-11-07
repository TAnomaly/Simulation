#!/usr/bin/env python3
"""
🎨 ENHANCED UI DASHBOARD - Modern Training Visualization
==========================================================
Professional-grade UI overlay system for RL training visualization.

Features:
✨ Real-time metric graphs (reward, loss, distance)
✨ Action probability visualization
✨ Agent comparison panels
✨ Performance monitoring (FPS, TPS)
✨ Modern gradient-based design
✨ Customizable layouts
"""

import numpy as np
import pybullet as p
from typing import List, Dict, Optional, Tuple
from collections import deque
import time


class MetricGraph:
    """Real-time line graph for training metrics"""

    def __init__(self, max_points: int = 100, name: str = "Metric",
                 color: Tuple[float, float, float] = (0.0, 1.0, 0.5)):
        self.max_points = max_points
        self.name = name
        self.color = color
        self.data = deque(maxlen=max_points)
        self.line_ids = []

    def add_point(self, value: float):
        """Add a new data point"""
        self.data.append(value)

    def clear(self):
        """Clear all data and visual elements"""
        self.data.clear()
        for line_id in self.line_ids:
            try:
                p.removeUserDebugItem(line_id)
            except:
                pass
        self.line_ids.clear()

    def draw(self, position: List[float], width: float = 8.0, height: float = 4.0):
        """Draw the graph at specified position"""
        # Clear old lines
        for line_id in self.line_ids:
            try:
                p.removeUserDebugItem(line_id)
            except:
                pass
        self.line_ids.clear()

        if len(self.data) < 2:
            return

        # Normalize data to fit in height
        data_array = np.array(self.data)
        min_val = np.min(data_array)
        max_val = np.max(data_array)

        if max_val - min_val < 0.01:
            normalized = np.ones_like(data_array) * 0.5
        else:
            normalized = (data_array - min_val) / (max_val - min_val)

        # Draw frame
        frame_color = [0.2, 0.2, 0.3]
        frame_ids = [
            # Bottom
            p.addUserDebugLine(
                position,
                [position[0] + width, position[1], position[2]],
                lineColorRGB=frame_color,
                lineWidth=2
            ),
            # Top
            p.addUserDebugLine(
                [position[0], position[1], position[2] + height],
                [position[0] + width, position[1], position[2] + height],
                lineColorRGB=frame_color,
                lineWidth=2
            ),
            # Left
            p.addUserDebugLine(
                position,
                [position[0], position[1], position[2] + height],
                lineColorRGB=frame_color,
                lineWidth=2
            ),
            # Right
            p.addUserDebugLine(
                [position[0] + width, position[1], position[2]],
                [position[0] + width, position[1], position[2] + height],
                lineColorRGB=frame_color,
                lineWidth=2
            ),
        ]
        self.line_ids.extend(frame_ids)

        # Draw grid lines
        grid_color = [0.15, 0.15, 0.2]
        for i in range(1, 4):
            y = position[2] + (height * i / 4)
            grid_id = p.addUserDebugLine(
                [position[0], position[1], y],
                [position[0] + width, position[1], y],
                lineColorRGB=grid_color,
                lineWidth=1
            )
            self.line_ids.append(grid_id)

        # Draw data line
        x_step = width / max(1, self.max_points - 1)
        for i in range(len(normalized) - 1):
            x1 = position[0] + i * x_step
            y1 = position[2] + normalized[i] * height
            x2 = position[0] + (i + 1) * x_step
            y2 = position[2] + normalized[i + 1] * height

            line_id = p.addUserDebugLine(
                [x1, position[1], y1],
                [x2, position[1], y2],
                lineColorRGB=self.color,
                lineWidth=3
            )
            self.line_ids.append(line_id)

        # Draw title and current value
        title_text = f"{self.name}: {data_array[-1]:.2f} (min: {min_val:.2f}, max: {max_val:.2f})"
        text_id = p.addUserDebugText(
            title_text,
            [position[0], position[1], position[2] + height + 0.5],
            textColorRGB=self.color,
            textSize=1.2,
            lifeTime=0.1
        )
        self.line_ids.append(text_id)


class ActionVisualizer:
    """Visualize action probabilities as bar chart"""

    def __init__(self, n_actions: int, action_names: Optional[List[str]] = None):
        self.n_actions = n_actions
        self.action_names = action_names or [f"A{i}" for i in range(n_actions)]
        self.action_probs = np.zeros(n_actions)
        self.bar_ids = []
        self.text_ids = []

    def update(self, probs: np.ndarray):
        """Update action probabilities"""
        self.action_probs = probs

    def clear(self):
        """Clear all visual elements"""
        for bar_id in self.bar_ids:
            try:
                p.removeUserDebugItem(bar_id)
            except:
                pass
        for text_id in self.text_ids:
            try:
                p.removeUserDebugItem(text_id)
            except:
                pass
        self.bar_ids.clear()
        self.text_ids.clear()

    def draw(self, position: List[float], width: float = 6.0, max_height: float = 3.0):
        """Draw action probability bars"""
        # Clear old visuals
        for bar_id in self.bar_ids:
            try:
                p.removeUserDebugItem(bar_id)
            except:
                pass
        for text_id in self.text_ids:
            try:
                p.removeUserDebugItem(text_id)
            except:
                pass
        self.bar_ids.clear()
        self.text_ids.clear()

        if len(self.action_probs) == 0:
            return

        bar_width = width / self.n_actions

        for i, prob in enumerate(self.action_probs):
            x = position[0] + i * bar_width
            bar_height = prob * max_height

            # Color based on probability (green = high, red = low)
            color = [
                1.0 - prob,  # Red channel (high when prob is low)
                prob,        # Green channel (high when prob is high)
                0.2
            ]

            # Draw bar
            bar_id = p.addUserDebugLine(
                [x + bar_width * 0.5, position[1], position[2]],
                [x + bar_width * 0.5, position[1], position[2] + bar_height],
                lineColorRGB=color,
                lineWidth=bar_width * 20
            )
            self.bar_ids.append(bar_id)

            # Draw action name
            text_id = p.addUserDebugText(
                self.action_names[i],
                [x + bar_width * 0.5, position[1], position[2] - 0.5],
                textColorRGB=[0.8, 0.8, 0.8],
                textSize=0.8,
                lifeTime=0.1
            )
            self.text_ids.append(text_id)


class EnhancedDashboard:
    """Modern dashboard for training visualization"""

    def __init__(self, n_actions: int = 11):
        self.metrics = {
            'reward': MetricGraph(max_points=150, name="Reward", color=(0.0, 1.0, 0.3)),
            'distance': MetricGraph(max_points=150, name="Distance (m)", color=(0.2, 0.6, 1.0)),
            'height': MetricGraph(max_points=150, name="Height (m)", color=(1.0, 0.8, 0.0)),
            'velocity': MetricGraph(max_points=150, name="Velocity (m/s)", color=(1.0, 0.3, 0.7)),
        }

        self.action_viz = ActionVisualizer(n_actions)

        self.stats_panel_ids = []
        self.last_update = time.time()
        self.update_interval = 0.05  # 20Hz update rate

        # Layout configuration
        self.panel_position = [5.0, -15.0, 8.0]  # Top-left corner
        self.graph_spacing = 5.0

        # Performance tracking
        self.fps_history = deque(maxlen=60)
        self.tps_history = deque(maxlen=60)  # Training steps per second

    def update_metric(self, metric_name: str, value: float):
        """Update a metric value"""
        if metric_name in self.metrics:
            self.metrics[metric_name].add_point(value)

    def update_action_probs(self, probs: np.ndarray):
        """Update action probability visualization"""
        self.action_viz.update(probs)

    def update_performance(self, fps: float, tps: float):
        """Update performance metrics"""
        self.fps_history.append(fps)
        self.tps_history.append(tps)

    def draw_all(self):
        """Draw the complete dashboard"""
        now = time.time()
        if now - self.last_update < self.update_interval:
            return
        self.last_update = now

        # Clear old stats panel
        for panel_id in self.stats_panel_ids:
            try:
                p.removeUserDebugItem(panel_id)
            except:
                pass
        self.stats_panel_ids.clear()

        # Draw header panel
        self._draw_header_panel()

        # Draw metric graphs in a grid layout
        pos = list(self.panel_position)
        pos[2] -= 2.0  # Move down from header

        # Top row: Reward and Distance
        self.metrics['reward'].draw([pos[0], pos[1], pos[2]], width=8.0, height=4.0)
        self.metrics['distance'].draw([pos[0] + 9.0, pos[1], pos[2]], width=8.0, height=4.0)

        # Bottom row: Height and Velocity
        pos[2] -= 5.5
        self.metrics['height'].draw([pos[0], pos[1], pos[2]], width=8.0, height=4.0)
        self.metrics['velocity'].draw([pos[0] + 9.0, pos[1], pos[2]], width=8.0, height=4.0)

        # Action probability visualization
        pos[2] -= 5.0
        self.action_viz.draw([pos[0], pos[1], pos[2]], width=17.0, max_height=3.0)

        # Draw performance stats
        pos[2] -= 4.5
        self._draw_performance_panel([pos[0], pos[1], pos[2]])

    def _draw_header_panel(self):
        """Draw dashboard header with title"""
        pos = self.panel_position

        # Title
        title_id = p.addUserDebugText(
            "🎮 TRAINING DASHBOARD",
            [pos[0], pos[1], pos[2]],
            textColorRGB=[0.0, 1.0, 0.8],
            textSize=2.0,
            lifeTime=0.1
        )
        self.stats_panel_ids.append(title_id)

        # Separator line
        line_id = p.addUserDebugLine(
            [pos[0], pos[1], pos[2] - 0.5],
            [pos[0] + 17.0, pos[1], pos[2] - 0.5],
            lineColorRGB=[0.0, 1.0, 0.8],
            lineWidth=3
        )
        self.stats_panel_ids.append(line_id)

    def _draw_performance_panel(self, position: List[float]):
        """Draw performance metrics (FPS, TPS)"""
        avg_fps = np.mean(self.fps_history) if self.fps_history else 0.0
        avg_tps = np.mean(self.tps_history) if self.tps_history else 0.0

        perf_text = f"⚡ FPS: {avg_fps:.1f} | TPS: {avg_tps:.1f}"

        text_id = p.addUserDebugText(
            perf_text,
            position,
            textColorRGB=[1.0, 0.8, 0.0],
            textSize=1.4,
            lifeTime=0.1
        )
        self.stats_panel_ids.append(text_id)

    def clear(self):
        """Clear all dashboard elements"""
        for metric in self.metrics.values():
            metric.clear()
        self.action_viz.clear()
        for panel_id in self.stats_panel_ids:
            try:
                p.removeUserDebugItem(panel_id)
            except:
                pass
        self.stats_panel_ids.clear()


class AgentComparisonPanel:
    """Side-by-side comparison of multiple agents"""

    def __init__(self, max_agents: int = 12):
        self.max_agents = max_agents
        self.panel_ids = []
        self.last_update = time.time()

    def draw(self, agents: List[Dict], position: List[float] = [50.0, -10.0, 10.0]):
        """Draw agent comparison table"""
        now = time.time()
        if now - self.last_update < 0.2:  # Update at 5Hz
            return
        self.last_update = now

        # Clear old panel
        for panel_id in self.panel_ids:
            try:
                p.removeUserDebugItem(panel_id)
            except:
                pass
        self.panel_ids.clear()

        if not agents:
            return

        # Header
        header = "┌─────────────── AGENT LEADERBOARD ───────────────┐"
        header_id = p.addUserDebugText(
            header,
            position,
            textColorRGB=[1.0, 1.0, 0.0],
            textSize=1.5,
            lifeTime=0.3
        )
        self.panel_ids.append(header_id)

        # Column headers
        pos = [position[0], position[1], position[2] - 1.0]
        col_header = "│ Rank │ Agent │ Distance │ Reward │ Checkpts │ Falls │"
        col_id = p.addUserDebugText(
            col_header,
            pos,
            textColorRGB=[0.8, 0.8, 0.8],
            textSize=1.2,
            lifeTime=0.3
        )
        self.panel_ids.append(col_id)

        # Separator
        pos[2] -= 0.7
        sep_id = p.addUserDebugText(
            "├──────┼───────┼──────────┼────────┼──────────┼───────┤",
            pos,
            textColorRGB=[0.5, 0.5, 0.5],
            textSize=1.2,
            lifeTime=0.3
        )
        self.panel_ids.append(sep_id)

        # Agent rows (sorted by distance)
        sorted_agents = sorted(agents,
                              key=lambda a: a.get('distance', 0.0),
                              reverse=True)

        for rank, agent in enumerate(sorted_agents[:self.max_agents], 1):
            pos[2] -= 0.9

            agent_id = agent.get('agent_id', '?')
            distance = agent.get('distance', 0.0)
            reward = agent.get('total_reward', 0.0)
            checkpoints = agent.get('checkpoints_passed', 0)
            falls = agent.get('fall_count', 0)

            # Color code by rank
            if rank == 1:
                color = [0.0, 1.0, 0.3]  # Gold
            elif rank == 2:
                color = [0.7, 0.7, 0.7]  # Silver
            elif rank == 3:
                color = [0.8, 0.5, 0.2]  # Bronze
            else:
                color = [0.6, 0.6, 0.6]  # Default

            row_text = f"│  {rank:2d}  │  {agent_id:3d}  │ {distance:7.1f}m │ {reward:6.1f} │    {checkpoints:2d}    │  {falls:2d}   │"

            row_id = p.addUserDebugText(
                row_text,
                pos,
                textColorRGB=color,
                textSize=1.1,
                lifeTime=0.3
            )
            self.panel_ids.append(row_id)

        # Footer
        pos[2] -= 0.7
        footer_id = p.addUserDebugText(
            "└──────┴───────┴──────────┴────────┴──────────┴───────┘",
            pos,
            textColorRGB=[0.5, 0.5, 0.5],
            textSize=1.2,
            lifeTime=0.3
        )
        self.panel_ids.append(footer_id)

    def clear(self):
        """Clear the panel"""
        for panel_id in self.panel_ids:
            try:
                p.removeUserDebugItem(panel_id)
            except:
                pass
        self.panel_ids.clear()


# Example usage
if __name__ == '__main__':
    print("🎨 Enhanced UI Dashboard Demo")
    print("=" * 60)
    print("This module provides advanced visualization tools for RL training.")
    print("Import and use with your PyBullet environments!")
    print("=" * 60)
