# 🎮 HUMANOID TRAINING - KEYBOARD CONTROLS

## 📷 Camera Controls (Arrow Keys)

| Key | Action | Description |
|-----|--------|-------------|
| **⬅️ LEFT ARROW** | Rotate Left | Rotate camera counter-clockwise around the scene |
| **➡️ RIGHT ARROW** | Rotate Right | Rotate camera clockwise around the scene |
| **⬆️ UP ARROW** | Tilt Up | Tilt camera up (bird's eye view) |
| **⬇️ DOWN ARROW** | Tilt Down | Tilt camera down (ground level view) |
| **+** or **=** | Zoom In | Move camera closer to agents |
| **-** | Zoom Out | Move camera further from agents |

**💡 TIP:** Hold arrow keys for continuous camera movement!

---

## 🤖 Agent Management

| Key | Action | Description |
|-----|--------|-------------|
| **A** | Spawn Agent | Add a new humanoid agent to the simulation |
| **R** | Remove Agent | Remove the last spawned agent |
| **M** | Change Mode | Cycle through training modes:<br>• Individual<br>• Cooperative<br>• Competitive |
| **F** | Follow Leader | Auto-track the leading agent with camera |

---

## 🎯 Training Modes Explained

### Individual Mode
- Each agent trains independently
- Rewards based solely on individual performance
- No interaction between agents

### Cooperative Mode
- Agents work together
- Shared rewards based on group performance
- Encourages teamwork

### Competitive Mode
- Agents compete against each other
- Winner-takes-all mentality
- Highest distance traveled wins

---

## 🏆 Visual Indicators

| Color | Meaning |
|-------|---------|
| 🟦 **Blue** | Agent #1 |
| 🟥 **Red** | Agent #2 |
| 🟩 **Green** | Agent #3 |
| 🟨 **Yellow** | Agent #4 |
| 🟪 **Magenta** | Agent #5 |
| 🔵 **Cyan** | Agent #6 |
| 🟧 **Orange** | Agent #7 |
| 🟣 **Purple** | Agent #8 |
| 🟡 **Gold** | Agent #9 |
| 🟢 **Mint** | Agent #10 |
| 🌸 **Pink** | Agent #11 |
| 🔮 **Indigo** | Agent #12 |

### Environment Markers

| Visual | Meaning |
|--------|---------|
| **Green Line** | Starting line |
| **Red Line** | Finish line (100m) |
| **Gold Arrows** | Direction indicators |
| **Cyan Grid** | Distance grid (2m spacing) |
| **Bright Lines** | Every 10m markers |
| **Green Checkpoints** | 5m interval markers |

---

## 📊 On-Screen Stats

Each agent displays real-time stats above their head:
- **Distance:** Meters traveled from start
- **Reward:** Current episode reward
- **CP:** Checkpoints passed
- **Falls:** Number of times fallen

---

## ⚡ Performance Tips

1. **Faster Training:** Physics runs at 480 Hz (2x normal speed)
2. **Smooth Movement:** Each action is applied multiple times for fluid motion
3. **Real-Time Falls:** Watch agents stumble in slow-motion when they fall
4. **Camera Follow:** Press 'F' to auto-track the leader during races

---

## 🚀 Quick Start

1. Start training: `python train_fast.py`
2. Use arrow keys to adjust camera angle
3. Press 'A' to spawn more agents
4. Press 'M' to change competition mode
5. Press 'F' to follow the leader
6. Watch humanoids learn to walk!

---

## ⌨️ Hotkey Cheat Sheet

```
Camera Movement:
  ⬅️➡️⬆️⬇️  = Rotate/Tilt
  + / -      = Zoom

Agent Control:
  A = Add agent
  R = Remove agent
  M = Change mode
  F = Follow leader

ESC or Ctrl+C = Quit training
```

---

## 🎬 Training Script Differences

| Script | Speed | Visuals | Best For |
|--------|-------|---------|----------|
| `train_fast.py` | ⚡⚡⚡ Fast | 🎨 Enhanced | Quick experiments |
| `train_visual.py` | 🐢 Slow | 🎨 Detailed | Watching learning |
| `train_realtime.py` | ⚡ Medium | 🎨 Standard | Balanced viewing |
| `train_interactive.py` | ⚡ Medium | 🎨 Standard | Interactive testing |

---

**Made with ❤️ for humanoid walking research!**
