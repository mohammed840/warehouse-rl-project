<div align="center">

<img src="assets/header.svg" alt="Warehouse Robot RL" width="800"/>

[![Python](https://img.shields.io/badge/Python-3.7+-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://python.org)
[![OpenAI Gym](https://img.shields.io/badge/OpenAI-Gym-0081A5?style=for-the-badge&logo=openai&logoColor=white)](https://gym.openai.com/)
[![PyTorch](https://img.shields.io/badge/PyTorch-Deep_RL-EE4C2C?style=for-the-badge&logo=pytorch&logoColor=white)](https://pytorch.org/)
[![Jupyter](https://img.shields.io/badge/Jupyter-Notebooks-F37626?style=for-the-badge&logo=jupyter&logoColor=white)](https://jupyter.org/)
[![License](https://img.shields.io/badge/License-MIT-green?style=for-the-badge)](LICENSE)

**Autonomous warehouse navigation using Reinforcement Learning**

*From Q-Tables to Deep Q-Networks — A complete journey through RL techniques*

[Overview](#-overview) • [Architecture](#-architecture) • [Milestones](#-milestones) • [Results](#-results) • [Getting Started](#-getting-started)

</div>

---

## 📋 Overview

This project tackles a classic industrial challenge: **making warehouse operations more efficient using autonomous robotic carts**. As an AI engineer at *Okanogan* (a fictional company with real-world warehouse problems), I developed RL agents that navigate between shelves and shipping areas without collisions.

```
┌─────────────────────────────────────────────────────────────┐
│                    WAREHOUSE GRID WORLD                      │
├─────────────────────────────────────────────────────────────┤
│   -    -    -    -    -    -    -    -    -                  │
│   -   [S]   -   [S]   -   [S]   -   [S]   -                  │
│   -   [S]  [X]  [S]   -   [S]   -   [S]   -   ← Robot (X)    │
│   -   [S]   -   [S]   -   [S]   -   [S]   -   ← Shelves (S)  │
│   -   [S]   -   [S]   -   [S]   -   [S]   -                  │
│   -    -    -    -    -    -    -    -   [G]  ← Goal (G)     │
└─────────────────────────────────────────────────────────────┘
```

### 🎯 Project Goals
- ✅ Implement tabular Q-learning for discrete state spaces
- ✅ Scale to Deep Q-Networks (DQN) for complex environments
- ✅ Apply stability techniques (Experience Replay, Target Networks)
- ✅ Build custom warehouse environment with obstacle avoidance

---

## 🏗️ Architecture

### Learning Pipeline

```mermaid
graph LR
    A[🏭 Environment] -->|State| B[🧠 Agent]
    B -->|Action| A
    A -->|Reward| B
    B -->|Update| C[📊 Q-Table/DQN]
    C -->|Policy| B
```

### Tech Stack

| Component | Technology | Purpose |
|-----------|------------|---------|
| 🐍 **Language** | Python 3.7+ | Core implementation |
| 🎮 **Simulation** | OpenAI Gym | Environment framework |
| 🔢 **Computation** | NumPy | State-action tables, math |
| 📈 **Visualization** | Matplotlib | Performance tracking |
| 🧠 **Deep Learning** | PyTorch | Neural network policies |
| 📓 **Development** | Jupyter/Colab | Interactive experimentation |

---

## 🚀 Milestones

### Progress Overview

```
Milestone 1 ████████████████████ 100% - Problem Framing
Milestone 2 ████████████████████ 100% - Q-Learning
Milestone 3 ████████████████████ 100% - Deep RL Intro
Milestone 4 ████████████████████ 100% - Stability Tricks
Milestone 5 ████████████████████ 100% - Custom Environment
```

---

### 📍 Milestone 1: Framing the Problem

<details>
<summary><b>Click to expand</b></summary>

Using OpenAI's **Taxi-v3** as a foundation — a grid world with clear pickup/dropoff rules that maps surprisingly well to warehouse logistics.

**Environment Specs:**
| Property | Value |
|----------|-------|
| State Space | 500 discrete states |
| Action Space | 6 actions (N, S, E, W, Pickup, Dropoff) |
| Reward | +20 (success), -1 (step), -10 (illegal) |

```python
# State encoding: (taxi_row, taxi_col, passenger_idx, destination_idx)
state = env.encode(3, 1, 2, 0)  # → State 328
```

</details>

---

### 📍 Milestone 2: Tabular Q-Learning

<details>
<summary><b>Click to expand</b></summary>

Classic Q-learning with an ε-greedy exploration strategy.

**Algorithm:**
```
Q(s,a) ← Q(s,a) + α[r + γ·max Q(s',a') - Q(s,a)]
```

**Hyperparameters:**
| Parameter | Value | Description |
|-----------|-------|-------------|
| α (alpha) | 0.1 | Learning rate |
| γ (gamma) | 0.6 | Discount factor |
| ε (epsilon) | Decaying | Exploration rate |
| Episodes | 10,000 | Training iterations |

**Training Time:** ~15 seconds for 10K episodes

</details>

---

### 📍 Milestone 3: Deep Q-Learning

<details>
<summary><b>Click to expand</b></summary>

Replaced Q-table with a neural network for **CarRacing-v0** — processing raw pixel inputs.

**Challenges Encountered:**
- 🔴 Training instability
- 🔴 Catastrophic forgetting
- 🟡 Slow convergence

**Key Insight:** Deep RL requires more than just swapping tables for networks.

</details>

---

### 📍 Milestone 4: Stability Improvements

<details>
<summary><b>Click to expand</b></summary>

Implemented two critical DQN improvements:

```mermaid
graph TD
    A[Raw Experience] --> B[Experience Replay Buffer]
    B --> C[Random Sampling]
    C --> D[Decorrelated Batches]
    D --> E[Stable Training]
    
    F[Online Network] --> G[Target Network]
    G -->|Periodic Sync| F
    G --> H[Stable Q-Targets]
```

| Technique | Problem Solved |
|-----------|----------------|
| **Experience Replay** | Breaks correlation between consecutive samples |
| **Target Network** | Prevents moving target problem |

</details>

---

### 📍 Milestone 5: Custom Warehouse Environment

<details>
<summary><b>Click to expand</b></summary>

Built a **9×9 grid-world** with shelf obstacles:

```
-----------------------------------------------------------------
-       -       -       -       -       -       -       -       -
-      [S]      -      [S]      -      [S]      -      [S]      -
-      [S]     [X]     [S]      -      [S]      -      [S]      -
-      [S]      -      [S]      -      [S]      -      [S]      -
-      [S]      -      [S]      -      [S]      -      [S]      -
-      [S]      -      [S]      -      [S]      -      [S]      -
-      [S]      -      [S]      -      [S]      -      [S]      -
-      [S]      -      [S]      -      [S]      -      [S]      -
-       -       -       -       -       -       -       -      [G]
-----------------------------------------------------------------
```

**Environment Features:**
- 81 states (9×9 grid)
- 4 actions (Up, Down, Left, Right)
- Shelf collision detection
- Custom reward shaping

</details>

---

## 📊 Results

### Q-Learning Performance (Milestone 2)

```
Reward
  ↑
  │                                    ╭────────────────
  │                              ╭─────╯
  │                        ╭─────╯
  │                  ╭─────╯
  │            ╭─────╯
  │      ╭─────╯
  │╭─────╯
  └──────────────────────────────────────────────────→ Episodes
   0        2000      4000      6000      8000     10000
```

### Key Metrics

| Metric | Q-Learning | DQN | DQN + Stability |
|--------|------------|-----|-----------------|
| Convergence | ~5K episodes | Unstable | ~8K episodes |
| Final Success Rate | 95%+ | ~60% | ~85% |
| Training Time | 15s | Hours | Hours |

---

## 🛠️ Getting Started

### Prerequisites

```bash
pip install gym numpy matplotlib torch
```

### Quick Start

```python
# Run Q-Learning on Taxi-v3
import gym
import numpy as np

env = gym.make("Taxi-v3")
# See Milestone 2.ipynb for full implementation
```

### Project Structure

```
warehouse-rl-project/
├── 📓 Milestone 1.ipynb    # Problem framing & environment setup
├── 📓 Milestone 2.ipynb    # Tabular Q-Learning implementation
├── 📓 Milestone 3.ipynb    # Deep Q-Learning introduction
├── 📓 Milestone 4.ipynb    # Experience Replay & Target Networks
├── 📓 Milestone 5.ipynb    # Custom warehouse environment
└── 📄 README.md            # You are here!
```

---

## 💡 Key Takeaways

| Approach | Pros | Cons |
|----------|------|------|
| **Q-Learning** | Simple, fast, interpretable | Doesn't scale to large state spaces |
| **Deep Q-Learning** | Handles complex inputs | Unstable, requires tuning |
| **DQN + Stability** | More reliable training | Computationally expensive |

> **Bottom Line:** Q-learning works great for small problems. Deep RL has more potential but requires careful engineering. Building custom environments is where the real learning happens.

---

## 📝 Notes for Future Work

- [ ] Implement Double DQN to reduce overestimation
- [ ] Add Prioritized Experience Replay
- [ ] Test with larger warehouse layouts
- [ ] Integrate with ROS for real robot deployment

---

<div align="center">

**Built with ☕ and curiosity**

*Good luck if you decide to wrangle a warehouse robot yourself!*

[![Made with Jupyter](https://img.shields.io/badge/Made%20with-Jupyter-orange?style=flat-square&logo=Jupyter)](https://jupyter.org/)

</div>
