# 03 · Deep Value-Based RL (DQN & Rainbow-lite)

> **Algorithms**: DQN · Rainbow-lite (Double Q + Dueling + 3-Step Returns + Prioritized Experience Replay)  
> **Taxonomy**: `Model-Free` · `Value-Based` · `Off-Policy` · `Deep RL`  
> **Source**: [`dqn.py`](../../src/rl_arena/algorithms/value_based/dqn.py) · [`rainbow_lite.py`](../../src/rl_arena/algorithms/value_based/rainbow_lite.py) · [`buffers.py`](../../src/rl_arena/core/buffers.py)

---

## 1. Core Intuition & Motivation

Replacing a lookup table with a neural network $Q_\theta(s, a)$ unlocks generalization across rich continuous state vectors—but naively combining neural networks, bootstrapping, and off-policy updates triggers the **Deadly Triad** (divergence due to correlated sequential samples and moving TD targets).

- **DQN** (Mnih et al. 2015) stabilizes Deep Q-Learning with two pillars: an **Experience Replay Buffer** (breaking temporal correlations and enabling off-policy data reuse) and a slowly updated **Target Network** $Q_{\theta^-}$.
- **Rainbow-lite** (inspired by Hessel et al. 2018) fixes four major remaining flaws of vanilla DQN simultaneously:
  1. **Double Q-Learning**: Eliminates upward maximization bias by decoupling action selection ($Q_\theta$) from evaluation ($Q_{\theta^-}$).
  2. **Dueling Architecture**: Splits the network into state-value $V_\theta(s)$ and advantage $A_\theta(s, a)$ streams so the agent learns state quality even when action choice barely matters (e.g., mid-air frames in *Super RL Bros*!).
  3. **$n$-Step Returns ($n = 3$)**: Propagates sparse rewards (coins, stomps, Key, Flagpole) $3\times$ faster than 1-step TD.
  4. **Prioritized Experience Replay (SumTree PER)**: Samples surprising high-TD-error transitions (like finally clearing a pit or landing softly on the rocket pad!) far more frequently, corrected with importance-sampling weights $w_i$.

---

## 2. Mathematical Formulation

### Vanilla DQN Target (Smooth L1 / Huber Loss)

$$y_t^{\text{DQN}} = r_t + \gamma (1 - d_t) \max_{a'} Q_{\theta^-}(s_{t+1}, a')$$

### Rainbow-lite: Double + Dueling + $n$-Step + PER

1. **Dueling Aggregation**:
   $$Q_\theta(s, a) = V_\theta(s) + \left( A_\theta(s, a) - \frac{1}{|\mathcal{A}|} \sum_{a'} A_\theta(s, a') \right)$$
2. **$n$-Step Double-Q Target**:
   $$R_t^{(n)} = \sum_{k=0}^{n-1} \gamma^k r_{t+k}, \qquad y_t^{\text{Rainbow}} = R_t^{(n)} + \gamma^n (1 - d_{t+n-1}) Q_{\theta^-}\!\left(s_{t+n}, \arg\max_{a'} Q_\theta(s_{t+n}, a')\right)$$
3. **Prioritized Sampling & Importance-Sampling Weighted Loss**:
   $$P(i) = \frac{(|\delta_i| + \varepsilon)^{\alpha_{\text{per}}}}{\sum_k (|\delta_k| + \varepsilon)^{\alpha_{\text{per}}}}, \qquad w_i = \left(N \cdot P(i)\right)^{-\beta}, \qquad \mathcal{L}(\theta) = \mathbb{E}\left[ w_i \cdot \mathcal{L}_{\text{Huber}}(\delta_i) \right]$$

---

## 3. Implementation Highlights

- **Exact $\mathcal{O}(\log N)$ Binary SumTree**: Implemented cleanly from scratch in [`PrioritizedReplayBuffer`](../../src/rl_arena/core/buffers.py) with per-environment $n$-step deques that properly flush partial returns upon episode termination.
- **LayerNorm inside `DuelingQNetwork`**: Adding LayerNorm in [`DuelingQNetwork`](../../src/rl_arena/core/networks.py) dramatically stabilizes Q-value scaling across diverse reward scales (from `-25` cliffs to `+265` Mario speedruns).
- **Polyak Target Sync**: Both DQN and Rainbow-lite use smooth Polyak averaging ($\tau = 0.015$) every gradient step.

---

## 4. Empirical Results (3-Seed Mean ± Std)

| Environment | Algorithm | Steps | Eval Return | Win Rate | Wall Time |
|---|---|---:|---:|---:|---:|
| **Super RL Bros World 1-1** | **Rainbow-lite** | 280k | **264.89 ± 3.65** | **100.0%** *(99.6% prog)* | 233.9 s |
| **Super RL Bros World 1-1** | **DQN** | 280k | 62.76 ± 51.41 | 0.0% *(40.2% prog)* | 91.0 s |
| **Super RL Bros World 1-3 (Sparse)** | **Rainbow-lite** | 280k | **91.52 ± 53.40** | **66.7%** *(77.2% prog)* | 261.3 s |
| **Super RL Bros World 1-3 (Sparse)** | **DQN** | 280k | 51.26 ± 55.13 | 33.3% *(53.2% prog)* | 102.2 s |
| **Rocket Lander (9-Action Discretized)** | **Rainbow-lite** | 180k | **139.46 ± 3.65** | **100.0%** | 127.1 s |
| **Rocket Lander (9-Action Discretized)** | **DQN** | 180k | 104.23 ± 40.68 | 70.0% | 49.8 s |
| **Stochastic Cliff-Dungeon** | **DQN** | 50k | -16.90 ± 24.00 | 100.0%* | 12.2 s |

*\*DQN reaches the goal in Cliff-Dungeon after occasional lava resets during exploration.*

![Super RL Bros Learning Curves](../../assets/plots/01_super_rl_bros_curves.png)

---

## 5. Behavioral Observations

1. **The Biggest Single Algorithmic Leap in the Entire Study**: Upgrading vanilla **DQN** to **Rainbow-lite** produced an astonishing jump across EVERY discrete environment:
   - **World 1-1**: `62.76` (0% wins) → **`264.89 ± 3.65` (3/3 100% Flagpole clears!)**
   - **World 1-3 Sparse**: `51.26` (33% wins) → **`91.52` (67% Flagpole clears — #1 overall!)**
   - **Rocket Lander**: `104.23` (70% landings) → **`139.46 ± 3.65` (3/3 100% Soft Landings — #1 overall!)**
2. **Why Rainbow Dominates Timing-Critical Platforming**: In the *Super RL Bros* simultaneous race video, vanilla DQN develops oscillatory jump timing around mid-level pipes and Pit #2, whereas Rainbow-lite executes crisp, rhythmic run-release-jump cycles, stomping Goombas and soaring cleanly over the final pyramid chasm. Crucially, **3-step returns + PER** latch immediately onto rare high-value milestones (like grabbing the Golden Key in World 1-3 or touching the Flagpole) and replay them aggressively until mastered.
3. **Surprising Rocket Lander Finding**: Discretizing 2D rocket thrusters into 9 well-chosen combos allowed **Rainbow-lite (`139.46`, 100% landings)** to actually outperform continuous PPO (`112.51`, 83.3%) and Continuous SAC (`18.25`), proving that coarse action discretization is *not* always a handicap in low-dimensional control when paired with an ultra-strong off-policy value estimator!

---

## 6. Strengths, Weaknesses & When to Use It

| Strengths | Weaknesses |
|---|---|
| Unmatched discrete-control performance & seed stability (**Rainbow-lite #1 on 3 of 5 tasks!**) | Cannot natively handle high-dimensional continuous action spaces without discretization |
| Off-policy replay + PER excels at propagating sparse discoveries | Higher per-step compute overhead (SumTree updates + dueling forward pass = ~2.5× slower wall time than vanilla DQN/PPO) |
| Dueling head shines when many actions have near-equal value (e.g. airborne platformer ticks) | Vanilla DQN suffers high seed variance and overestimation bias without Double/PER |

**Best fit**: Discrete-action games, Atari/platformers, scheduling, and low-dimensional control where a clean discrete action set can be defined.
