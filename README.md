# 🍄 Mario RL Agent — Double DQN from Raw Pixels

A reinforcement learning agent trained to play **Super Mario Bros** using **Double DQN** with raw pixel observations. Built from scratch in PyTorch with no hand-crafted features — the agent learns purely from what it sees on screen.

---

## 📽️ Demo
![GIF](assets/mario.gif)
<!-- INSERT YOUR GAMEPLAY VIDEO/GIF HERE -->
<!-- Recommended: Convert a short clip to a GIF using ezgif.com and drag it into this section -->


---

## 📈 Training Curve

<!-- INSERT training_curve.png HERE -->
<!-- Just drag and drop the image into this line when editing on GitHub -->

![Training Curve](assets/training_curve.png)

The agent's average reward (red line) across 4300+ training episodes, rising from ~565 to ~2065 — nearly a 4× improvement. Individual episode rewards (blue) show the agent occasionally reaching 3000+, deep into World 1-1.

---

## 🧠 How It Works

### Algorithm — Double DQN
Standard DQN tends to overestimate Q-values because it uses the same network to both select and evaluate actions. Double DQN fixes this by decoupling the two steps:

- The **policy network** selects the best action for the next state
- The **target network** evaluates that action's Q-value

This produces more stable, less inflated targets and leads to better long-term learning.

```
Target Q = r + γ · Q_target(s', argmax Q_policy(s'))
```

### Observation Preprocessing
Raw Mario frames are 240×256 RGB images — far too large and redundant for efficient learning. The following pipeline reduces them to a compact, informative representation:

| Step | Transform | Output |
|------|-----------|--------|
| 1 | Grayscale | Remove color redundancy |
| 2 | Resize | 84×84 pixels |
| 3 | Frame Stack | 4 consecutive frames stacked → (4, 84, 84) |

Stacking 4 frames gives the agent a sense of motion — it can infer velocity and direction of moving enemies, which a single frame cannot convey.

### CNN Architecture

```
Input: (4, 84, 84)
→ Conv2d(4, 32, kernel=8, stride=4)  → ReLU
→ Conv2d(32, 64, kernel=4, stride=2) → ReLU
→ Conv2d(64, 64, kernel=3, stride=1) → ReLU
→ Flatten
→ Linear(3136, 512)                  → ReLU
→ Linear(512, num_actions)
```

### Experience Replay
Rather than training on consecutive frames (which are highly correlated), transitions `(state, action, next_state, reward, done)` are stored in a replay buffer of size 100,000. Random mini-batches of 64 are sampled every 4 steps, breaking temporal correlations and stabilizing training.

### Soft Target Network Updates
Instead of hard-copying weights every N steps, a soft update blends the policy network into the target network each step:

```
θ_target ← τ · θ_policy + (1 - τ) · θ_target     (τ = 0.005)
```

---

## 📁 Repository Structure

```
mario-rl-agent/
│
├── agent.py                # Main training and inference loop
├── dqn.py                  # CNN-based Double DQN model architecture
├── env.py                  # Environment setup with preprocessing wrappers
├── experience_memory.py    # Replay buffer implementation
├── reward_curve.py         # Script to plot training curve from log file
│
├── training_log.txt        # Log of best avg reward improvements per episode
│
├── training_log.txt # Log of best avg reward improvements per episode
│
├── assets/ # Media assets used in README
│ ├── training_curve.png # Reward vs episode plot
│ └── mario.gif # Demo GIF 

```

---

## 🚀 Getting Started

### Prerequisites

```bash
pip install torch torchvision
pip install gym gym-super-mario-bros nes-py
pip install matplotlib numpy
```

### Train the Agent

```python
# In agent.py, at the bottom:
run(is_training=True, render=False)
```

Training saves two checkpoints automatically:
- `best_model.pt` — best rolling average reward
- `best_single_model.pt` — best single episode reward

### Watch the Trained Agent Play

```python
run(is_training=False, render=True)
```

### Plot the Training Curve

```bash
python reward_curve.py
```

---

## ⚙️ Hyperparameters

| Parameter | Value |
|-----------|-------|
| Optimizer | Adam |
| Learning Rate | 1e-4 |
| Discount Factor (γ) | 0.99 |
| Replay Buffer Size | 100,000 |
| Batch Size | 64 |
| Epsilon Start | 1.0 |
| Epsilon Min | 0.02 |
| Epsilon Decay | 0.9995 |
| Soft Update (τ) | 0.005 |
| Optimize Frequency | Every 4 steps |
| Frame Stack | 4 |
| Input Resolution | 84×84 |

---

## 📊 Results

| Metric | Value |
|--------|-------|
| Training Episodes | ~4300 |
| Best Avg Reward (100 ep) | 2065 |
| Best Single Episode Reward | 3335 |
| Starting Avg Reward | ~565 |

The agent reliably navigates past the opening section of World 1-1, handles Goomba encounters, and progresses deep into the level on its best runs.

---

## 🔮 Future Work

- **Prioritized Experience Replay** — Currently all transitions are sampled with equal probability from the replay buffer. Prioritized Experience Replay (PER) assigns higher sampling probability to transitions with large TD errors — the experiences the agent has the most to learn from. This would make training significantly more sample-efficient and is likely the single highest-impact improvement for pushing the average reward curve further.

- **Dueling DQN** — Separate the Q-value into a state value V(s) and an advantage A(s,a), which helps the agent learn which states are inherently valuable independent of the action taken.


---

## 📚 References

- [Playing Atari with Deep Reinforcement Learning — Mnih et al., 2013](https://arxiv.org/abs/1312.5602)
- [Deep Reinforcement Learning with Double Q-learning — van Hasselt et al., 2015](https://arxiv.org/abs/1509.06461)
- [gym-super-mario-bros](https://github.com/Kautenja/gym-super-mario-bros)

---

## 👤 Author

**Parth** — [github.com/AlsoMeParth](https://github.com/AlsoMeParth)