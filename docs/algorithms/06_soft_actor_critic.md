# 06 · Soft Actor-Critic (Continuous & Exact Discrete SAC)

> **Algorithm**: Soft Actor-Critic (Continuous Reparameterized SAC & Exact Discrete SAC)  
> **Taxonomy**: `Model-Free` · `Actor-Critic` · `Off-Policy` · `Maximum-Entropy RL`  
> **Source**: [`sac.py`](../../src/rl_arena/algorithms/actor_critic/sac.py) · [`networks.py`](../../src/rl_arena/core/networks.py)

---

## 1. Core Intuition & Motivation

Standard RL maximizes expected cumulative reward $\sum_t \mathbb{E}[r_t]$. **Maximum-Entropy RL** augments the objective with policy entropy $\mathcal{H}(\pi(\cdot \mid s_t))$, asking the agent to succeed *while acting as stochastically as possible*:

$$J(\pi) = \sum_{t=0}^{T} \mathbb{E}_{(s_t, a_t) \sim \rho_\pi}\Big[ r(s_t, a_t) + \alpha \mathcal{H}\big(\pi(\cdot \mid s_t)\big) \Big]$$

**Soft Actor-Critic (SAC)** (Haarnoja et al. 2018) combines three powerhouses:
1. **Off-Policy Experience Replay** for dramatic sample efficiency.
2. **Clipped Double Q-Critics** ($\min(Q_1, Q_2)$) to suppress value overestimation.
3. **Automatic Entropy Temperature Tuning** ($\alpha$) targeting an explicit entropy floor $\bar{\mathcal{H}}$.

In RL-Arena, we implement **both** the continuous reparameterized formulation *and* **Exact Discrete SAC** (Christodoulou 2019), which computes the expectation over all $|\mathcal{A}|$ actions analytically—removing Monte-Carlo variance from both the soft Bellman backup and actor gradient!

---

## 2. Mathematical Formulation

### Continuous SAC (Tanh-Squashed Reparameterization)

Actions are sampled via $a = \tanh(\mu_\theta(s) + \sigma_\theta(s) \odot \varepsilon)$, $\varepsilon \sim \mathcal{N}(0, I)$, with exact change-of-variables log-density:

$$\log \pi_\theta(a \mid s) = \log \mathcal{N}(u; \mu_\theta, \sigma_\theta^2) - \sum_{i=1}^{d} \log\left(1 - \tanh^2(u_i) + \varepsilon\right)$$

$$y = r + \gamma (1 - d) \left( \min_{j=1,2} Q_{\bar{\phi}_j}(s', \tilde{a}') - \alpha \log \pi_\theta(\tilde{a}' \mid s') \right)$$

### Exact Discrete SAC (Zero-Variance Expectation)

For discrete action spaces (like *Super RL Bros*' 7 actions), $\pi_\theta(\cdot \mid s) \in \Delta^{|\mathcal{A}|}$ and $Q_\phi(s, \cdot) \in \mathbb{R}^{|\mathcal{A}|}$ yield closed-form expectations:

$$V_{\text{soft}}(s') = \sum_{a' \in \mathcal{A}} \pi_\theta(a' \mid s') \left[ \min_{j=1,2} Q_{\bar{\phi}_j}(s', a') - \alpha \log \pi_\theta(a' \mid s') \right]$$

$$\mathcal{L}_{\text{actor}}(\theta) = \mathbb{E}_{s \sim \mathcal{D}} \left[ \sum_{a \in \mathcal{A}} \pi_\theta(a \mid s) \left( \alpha \log \pi_\theta(a \mid s) - \min_{j=1,2} Q_{\phi_j}(s, a) \right) \right]$$

### Automatic Temperature Tuning

$$\mathcal{L}(\alpha) = \mathbb{E}\left[ -\log\alpha \cdot \big(\log \pi_\theta(a \mid s) + \bar{\mathcal{H}}\big) \right]$$

with $\bar{\mathcal{H}} = -\dim(\mathcal{A})$ for continuous control and $\bar{\mathcal{H}} = 0.25 \log |\mathcal{A}|$ for discrete platforming.

---

## 3. Implementation Highlights

- Both continuous and discrete formulations live cleanly side-by-side in [`SACAgent`](../../src/rl_arena/algorithms/actor_critic/sac.py), automatically dispatching via `continuous: bool`.
- Clamping `log_alpha` to `[-5.0, 1.0]` (continuous) / `[-5.0, 0.5]` (discrete) prevents temperature blowup during early sparse-reward exploration.
- On discrete *Super RL Bros*, reducing `target_entropy` from `0.45 * log(7)` to `0.25 * log(7)` was critical—higher target entropy kept jump decisions too stochastic near narrow pit edges.

---

## 4. Empirical Results (3-Seed Mean ± Std)

| Environment | Variant | Steps | Eval Return | Win Rate | Wall Time |
|---|---|---:|---:|---:|---:|
| **Low-Budget Swing-Up** | **Continuous SAC** | **15k** | **233.85 ± 0.38** | **100.0%** | 53.7 s |
| **Super RL Bros World 1-1** | **Discrete SAC** | 280k | **143.62 ± 89.23** | **33.3%** *(peak 259.8!)* | 248.8 s |
| **Super RL Bros World 1-3 (Sparse)** | **Discrete SAC** | 280k | 50.80 ± 54.42 | 33.3% *(65.5% prog)* | 266.7 s |
| **Rocket Lander (Continuous)** | **Continuous SAC** | 180k | 18.25 ± 1.64 | 0.0% | 167.8 s |

![Swing-Up Sample Efficiency](../../assets/plots/04_swingup_sample_efficiency.png)

---

## 5. Behavioral Observations

1. **#1 Overall Winner on Low-Budget Swing-Up (`233.85 ± 0.38`, 100% Win Rate in 15k Steps!)**: Continuous SAC beat every single algorithm—even edging out model-based **PETS-MPC (`222.22`)** on final score while running nearly **3× faster in wall-clock time** (`53.7s` vs `147.0s`). High off-policy replay reuse lets SAC pump energy into the pendulum and lock upright with sub-degree precision.
2. **Blazing Speedrunner on Super RL Bros World 1-1**: Look at the hero race keyframes (`hero_race_mid.png` & `hero_race_late.png`)—**Discrete SAC (purple)** bursts into **#1 overall lead** across the pipes and pyramid jump, hitting a peak score of **`259.81`** and clearing the flagpole cleanly!
3. **Fascinating Real Failure Mode — The "Safe Hover" Equilibrium on Rocket Lander**: Why did Continuous SAC dominate Swing-Up (`233.85`) yet flatline with tiny variance (`18.25 ± 1.64`, 0% landings) on *Rocket Lander*? Visually inspecting `rocket_fleet_mid.png` reveals the exact mechanism: SAC's maximum-entropy objective rewards *staying alive in a high-entropy hover above the landing pad* (collecting `+18` potential shaping reward with zero risk of triggering the `-45` hard-touchdown crash penalty!). Committing to touchdown collapses action entropy and risks a sharp cliff penalty, creating a classic **max-entropy risk-aversion trap** when landing rewards sit behind a dangerous boundary.

---

## 6. Strengths, Weaknesses & When to Use It

| Strengths | Weaknesses |
|---|---|
| Exceptional sample efficiency in smooth continuous control (**#1 on Swing-Up!**) | Max-entropy bonus can trap policies in "safe hover" local optima near sharp terminal cliffs |
| Exact Discrete SAC brings max-entropy off-policy power to discrete games | Sensitive to `target_entropy` scaling and twin-critic compute cost (~3× slower wall time than PPO) |
| Self-tuning exploration temperature $\alpha$ | Replay buffer can go stale in non-stationary or multi-agent settings |

**Best fit**: Continuous robotics/locomotion control, smooth physics stabilization under tight interaction budgets, and sample-efficient off-policy actor-critic tasks.
