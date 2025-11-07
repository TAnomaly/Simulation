# 🤖 Hayat AI - Unity-Style Humanoid Training

**Modern 3D reinforcement learning platformu!** Unity benzeri editor ile humanoid robotların yürümeyi öğrenmesini izleyin.

## ✨ Özellikler

### 🎮 Unity-Style Editor
- **Visual Editor**: raygui ile modern UI
- **Multi-Agent Training**: Aynı anda birden fazla robot
- **Spawn/Delete**: Agent'ları dinamik olarak ekle/çıkar
- **Real-time Stats**: Training metrikleri ve grafikler
- **Orbit Camera**: Right-click ile 3D sahne kontrolü
- **Pause/Resume**: Simülasyonu durdur/devam ettir
- **Speed Control**: 0.1x - 5x hız ayarı

### 🏃 Humanoid Walking
- **13 Joint Skeleton**: Gerçekçi insan anatomisi
  - Root, Spine, Head
  - Left/Right Hip, Knee, Ankle
  - Left/Right Shoulder, Elbow
- **Physics-Based**: Gravity, ground contact, balance
- **8 DOF Control**: Hip, knee, ankle, shoulder açıları
- **Balance Detection**: Düşme algılama ve reset

### 📊 Training Dashboard
- Episode sayısı ve toplam adımlar
- Average ve best reward tracking
- Real-time reward grafiği
- Her agent için ayrı renkler
- Balance göstergesi (yeşil/sarı/kırmızı)
- FALLEN/OK status

## 🚀 Kurulum

```bash
cd build
cmake ..
make -j$(nproc)
```

## 🎯 Kullanım

### Humanoid Editor'ü Çalıştır
```bash
./humanoid_ai
```

**Editor Controls:**
- **Spawn Agent**: Sol panelde buton - yeni humanoid ekle
- **Clear All**: Tüm humanoidleri sil
- **Pause/Resume**: Training'i durdur/devam
- **Right-Click + Drag**: Kamerayı döndür
- **Mouse Wheel**: Zoom in/out
- **Sim Speed Slider**: Simülasyon hızını ayarla

### Diğer Modlar
```bash
# Tetris DQN (2D)
./tetris_dqn

# Robot Walking (3D grid)
./robot_ai
```

## 🧠 Environment Detayları

### Humanoid State Space (~114 boyut)
- Joint positions (13 joints × 3D)
- Joint velocities (13 joints × 3D)
- Joint angles (8 controllable)
- Joint angular velocities
- Center of mass (position + velocity)
- Balance metric
- Distance traveled
- Episode progress

### Action Space (8 continuous actions)
- Left Hip angle: [-1.5, +1.5] radians
- Left Knee angle: [0, +2.0] radians
- Left Ankle angle: [-0.8, +0.8] radians
- Right Hip angle: [-1.5, +1.5] radians
- Right Knee angle: [0, +2.0] radians
- Right Ankle angle: [-0.8, +0.8] radians
- Left Shoulder angle: [-1.0, +1.0] radians
- Right Shoulder angle: [-1.0, +1.0] radians

### Reward Function
- **Forward movement**: +1.0 per unit distance
- **Stay upright**: +0.5 per step (balance)
- **Falling penalty**: -100
- **Energy efficiency**: -0.01 × angular velocity
- **Distance bonus**: +0.1 × total distance

### Termination Conditions
- Fallen (head < 0.3m or balance < 0.2)
- Max steps reached (2000 steps)

## 🎨 Görsel Özellikler

### 3D Rendering
- **Stick Figure Skeleton**: Renk kodlu eklemler
- **Glow Effects**: Parlayan eklemler ve kafa
- **Status Indicators**: Balance ring ve düşme durumu
- **Agent ID Labels**: Her humanoidin numarası
- **Grid Floor**: 20×20 birimlik zemin

### UI Panelleri
- **Sol Panel (EDITOR)**:
  - Agent kontrolü
  - Pause/speed
  - Camera info
- **Sağ Panel (STATS)**:
  - Training metrikleri
  - Reward history grafiği
  - Best performance

## 📈 Training Tips

1. **Çoklu Agent**: 5-10 agent spawn edin paralel training için
2. **Sim Speed**: İlk öğrenme için 1x, sonra 2-3x hızlandırın
3. **Camera**: Başta zoom out yapın (mouse wheel) tüm robotları görmek için
4. **Pause**: Başarılı bir hareket görünce pause edip inceleyin

## 🔧 İleri Seviye

### DQN Integration (Yakında)
Şu anda **random policy** kullanıyor. DQN eklemek için:
- `dqn_agent.h` kullan
- Continuous action space için DDPG/TD3 eklenebilir
- Actor-Critic methods

### Custom Environments
`humanoid_env.h` değiştirerek:
- Farklı görevler (obstacle course, stairs)
- Farklı robot anatomileri
- Çoklu hedefler

## 📁 Dosya Yapısı

```
hayat/
├── humanoid_env.h          # Humanoid physics ve RL environment
├── editor_renderer.h/cpp   # Unity-style 3D editor
├── main_humanoid.cpp       # Multi-agent training loop
├── raygui.h/cpp           # UI library
├── robot_env.h            # Grid robot environment
├── env.h                  # Tetris environment
├── dqn_agent.h            # DQN agent (Dueling architecture)
├── neural_net.h           # Neural network
└── CMakeLists.txt         # Build config
```

## 🎥 Screenshots

**Editor Panel**:
- Spawn/Clear butonları
- Pause/Resume kontrolü
- Speed slider
- Camera bilgisi

**Training Stats**:
- Real-time grafikler
- Episode/step sayaçları
- Reward tracking

**3D Sahne**:
- Çoklu humanoidler
- Renk kodlu eklemler
- Balance indicators
- Grid floor

## 🐛 Troubleshooting

**Robotlar düzgün görünmüyor?**
- Kamerayı zoom out yapın (mouse wheel)
- Camera angle'ı right-click ile ayarlayın

**Spawn Agent çalışmıyor?**
- Sol paneldeki butona tıklayın
- Ekranda yeni renkli robot görünmeli

**Çok yavaş?**
- Sim Speed slider'ı artırın
- Agent sayısını azaltın (Clear All sonra 1-2 spawn)

## 🚀 Performans

- **60 FPS**: Normal rendering
- **1000+ steps/sec**: Headless mode için hazır
- **Multi-agent**: 10+ robot aynı anda

## 📝 Lisans

Eğitim amaçlıdır.

## 🎯 Roadmap

- [ ] DDPG/TD3 continuous control
- [ ] Curriculum learning
- [ ] Obstacle courses
- [ ] Bipedal locomotion policies
- [ ] Export trained policies
- [ ] Network visualization
- [ ] Replay buffer viewer
- [ ] Custom reward designer

---

**Developed with ❤️ using Raylib & raygui**
