# 01 · Classical Tabular & Linear Function Approximation RL

> **Algorithms**: Q-Learning · SARSA · Expected SARSA · Tile-Coded Linear Q-Learning  
> **Taxonomy**: `Model-Free` · `Value-Based` · `Off-Policy (Q-Learning, Tile-Q)` / `On-Policy (SARSA, Expected SARSA)`  
> **Source**: [`q_learning.py`](../../src/rl_arena/algorithms/tabular/q_learning.py) · [`sarsa.py`](../../src/rl_arena/algorithms/tabular/sarsa.py)

---

## 1. Core Intuition & Motivation

Tabular Temporal-Difference (TD) control forms the mathematical foundation of modern Reinforcement Learning. Rather than waiting until the end of an episode (Monte Carlo) or knowing the environment's transition probabilities (Dynamic Programming), TD methods bootstrap value estimates directly from the next state's estimate after every single step.

The central conceptual fork inside tabular TD control is **off-policy vs. on-policy bootstrapping**:

- **Q-Learning** (Watkins 1989) updates toward the *greedy* next action $\max_{a'} Q(s', a')$, learning the optimal deterministic policy $Q^*$ regardless of the exploratory behavior policy.
- **SARSA** (Rummery & Niranjan 1994) updates toward the *actual* next action $a' \sim \pi(\cdot \mid s')$ sampled by the exploratory $\epsilon$-greedy policy—making it explicitly **risk-aware** during exploration.
- **Expected SARSA** replaces the noisy sample $Q(s', a')$ with its exact expectation under $\pi(\cdot \mid s')$, eliminating action-sampling variance while retaining on-policy safety.
- **Tile-Coded Linear Q-Learning** bridges tabular lookup tables and deep networks by hashing overlapping coarse-coded tilings of continuous state vectors into a shared weight table.

---

## 2. Mathematical Formulation

### Q-Learning (Off-Policy TD(0))

$$Q(s_t, a_t) \leftarrow Q(s_t, a_t) + \alpha \left[ r_t + \gamma \max_{a' \in \mathcal{A}} Q(s_{t+1}, a') - Q(s_t, a_t) \right]$$

### SARSA (On-Policy TD(0))

$$Q(s_t, a_t) \leftarrow Q(s_t, a_t) + \alpha \left[ r_t + \gamma Q(s_{t+1}, a_{t+1}) - Q(s_t, a_t) \right]$$

### Expected SARSA

$$Q(s_t, a_t) \leftarrow Q(s_t, a_t) + \alpha \left[ r_t + \gamma \sum_{a' \in \mathcal{A}} \pi(a' \mid s_{t+1}) Q(s_{t+1}, a') - Q(s_t, a_t) \right]$$

### Tile-Coded Linear Q-Learning

Given $K = 8$ randomly offset tilings producing binary feature vector $\phi(s) \in \{0, 1\}^M$ with $\|\phi(s)\|_1 = K$:

$$Q_w(s, a) = \sum_{k=1}^{K} w_{h_k(s), a}, \qquad w_{h_k(s), a} \leftarrow w_{h_k(s), a} + \frac{\alpha}{K} \delta_t$$

---

## 3. Implementation Highlights

- **Tie-Breaking & Linear $\epsilon$-Decay**: In [`TabularQLearningAgent.act`](../../src/rl_arena/algorithms/tabular/q_learning.py), random tie-breaking among equal-value maximal actions prevents early directional lock-in on unvisited states.
- **Compact State Discretization for Super RL Bros**: To let pure tabular algorithms race live alongside Deep RL on World 1-1, [`SuperRLBrosEnv._get_tabular_obs`](../../src/rl_arena/envs/super_rl_bros/env.py) packs horizontal zone, ahead pit proximity, ahead obstacle height, nearest enemy zone, ground contact, and jump-latch readiness into `3,168` exact discrete states.
- **Vectorized Hash Tile Coding**: [`TileCodedQLearningAgent._active_tiles`](../../src/rl_arena/algorithms/tabular/q_learning.py) computes all 8 offset tilings in one vectorized NumPy polynomial hash (`table_size=4096`) and clips TD errors to `[-20, 20]` for linear stability.

---

## 4. Empirical Results (3-Seed Mean ± Std)

| Environment | Algorithm | Steps | Eval Return | Win Rate | Wall Time |
|---|---|---:|---:|---:|---:|
| **Stochastic Cliff-Dungeon** | **Q-Learning** | 50k | **13.00 ± 0.00** | **100.0%** | **1.20 s** |
| **Stochastic Cliff-Dungeon** | **SARSA** | 50k | **13.00 ± 0.00** | **100.0%** | **1.12 s** |
| **Stochastic Cliff-Dungeon** | **Expected SARSA** | 50k | **13.00 ± 0.00** | **100.0%** | **1.60 s** |
| **Super RL Bros World 1-1** | **Q-Learning** *(tabular obs)* | 280k | 31.89 ± 24.80 | 0.0% *(19.0% prog)* | **7.94 s** |
| **Super RL Bros World 1-1** | **SARSA** *(tabular obs)* | 280k | 27.17 ± 30.14 | 0.0% *(20.2% prog)* | **7.86 s** |
| **Rocket Lander (Discretized)** | **Tile-Coded Q** | 180k | -73.69 ± 4.04 | 0.0% | 14.31 s |

![Stochastic Cliff-Dungeon Analysis](../../assets/plots/02_cliff_dungeon_analysis.png)

---

## 5. Behavioral Observations

1. **Tabular Domination on Small Stochastic MDPs**: On *Stochastic Cliff-Dungeon* (`144` states), Q-Learning, SARSA, and Expected SARSA all reach **100% win rate in ~1.2 seconds**, while deep neural agents (`PPO` `-80.0`, `REINFORCE` `-80.0`, `DQN` `-16.9`) are completely overwhelmed by the early lava-reset penalty and slow gradient propagation.
2. **Textbook Risk Separation**: Inspecting the learned policy vector fields in the figure above reveals the exact theoretical divergence: **Q-Learning** routes aggressively near the lower icy cliff edge, whereas **SARSA** routes immediately upward (`↑`) onto the safe middle/upper stone rows to avoid accidental $\epsilon$-exploratory slips into the `-25` molten lava.
3. **State Aliasing & Curse of Dimensionality**: In the *Super RL Bros* simultaneous race, Q-Learning and SARSA genuinely learn to hop over Goomba #1 and Pipe #1 (`~28–42%` progress on best seeds) in just **7.9 seconds**, but plateau around Pit #1 / Pipe #3 because coarse 6-tile `x_zone` bucketing aliases exact take-off pixel timing. Likewise, **Tile-Coded Linear Q** (`-73.69`) collapses on 8-dimensional Rocket Lander because hashing 8 continuous axes into 6 bins per axis ($6^8 = 1.68\text{M}$ cells into `4096` slots) suffers severe hash collisions.

---

## 6. Strengths, Weaknesses & When to Use It

| Strengths | Weaknesses |
|---|---|
| Provable convergence guarantees in finite MDPs | Exponential state explosion (curse of dimensionality) |
| **10–100× faster wall-clock speed** than Deep RL on small discrete tasks | Zero generalization across unvisited states without feature engineering |
| Transparent, inspectable Q-tables & risk-sensitive control (SARSA) | Coarse discretization introduces fatal state aliasing on timing-critical physics |

**Best fit**: Discrete MDPs with fewer than $\sim 10^4$ states, inventory/routing grids, and sanity-check baselines before deploying neural networks.
