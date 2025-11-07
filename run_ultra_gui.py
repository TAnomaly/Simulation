#!/usr/bin/env python3
"""
Launch the UltraVisualEnv in GUI mode for interactive viewing.
"""

import numpy as np
from ultra_visual_env import UltraVisualEnv


def main() -> None:
    env = UltraVisualEnv(num_agents=3, render_mode='human', target_fps=60)
    try:
        while True:
            actions = [
                np.random.randint(env.n_actions)
                for _ in range(env.get_num_agents())
            ]
            env.step_all(actions)
            env.render()
    finally:
        env.close()


if __name__ == "__main__":
    main()
