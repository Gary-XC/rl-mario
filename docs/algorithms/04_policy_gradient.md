# 04 · Pure Policy Gradient (REINFORCE with Baseline)

> **Algorithm**: REINFORCE with Learned Value Baseline  
> **Taxonomy**: `Model-Free` · `Policy-Based` · `On-Policy` · `Monte Carlo`  
> **Source**: [`reinforce.py`](../../src/rl_arena/algorithms/policy_based/reinforce.py)

---

## 1. Core Intuition & Motivation

Value-based methods (Q-Learning, DQN) learn an indirect proxy $Q(s, a)$ and derive a policy via $\arg\max_a$. **Policy Gradient** methods instead parameterize the stochastic policy $\pi_\theta(a \mid s)$ directly and perform stochastic gradient ascent on expected episode return $J(\theta) = \mathbb{E}_{\tau \sim \pi_\theta}[R(\tau)]$.

**REINFORCE** (Williams 1992) is the purest Monte Carlo instantiation of the Policy Gradient Theorem: roll out complete episodes, compute exact discounted returns $G_t$, and push up log-probabilities of actions that achieved higher-than-baseline return. Adding a learned state-value baseline $b_\phi(s) \approx V^\pi(s)$ dramatically cuts gradient variance *without* introducing bias.

---

## 2. Mathematical Formulation

By the **Policy Gradient Theorem** with state-dependent baseline $b_\phi(s_t)$:

$$\nabla_\theta J(\theta) = \mathbb{E}_{\tau \sim \pi_\theta}\left[ \sum_{t=0}^{T-1} \nabla_\theta \log \pi_\theta(a_t \mid s_t) \left( G_t - b_\phi(s_t) \right) \right], \qquad G_t = \sum_{k=t}^{T-1} \gamma^{k-t} r_k$$

In [`REINFORCEAgent.train`](../../src/rl_arena/algorithms/policy_based/reinforce.py), we normalize advantages across a batch of `episodes_per_update = 8` complete episodes, regress $b_\phi(s_t)$ toward $G_t$ via MSE, and add mild entropy regularization $-\beta_H \mathcal{H}(\pi_\theta(\cdot \mid s_t))$:

$$\mathcal{L}(\theta, \phi) = -\mathbb{E}\left[ \log \pi_\theta(a_t \mid s_t) \hat{A}_t \right] + 0.5\,\mathbb{E}\left[ (b_\phi(s_t) - G_t)^2 \right] - c_{\text{ent}} \mathcal{H}(\pi_\theta)$$

---

## 3. Implementation Highlights

- Supports **both discrete (`Categorical`) and continuous (`Normal`)** action spaces through the shared [`ActorCriticNet`](../../src/rl_arena/core/networks.py) backbone.
- Exposes `use_baseline: bool` to compare raw high-variance REINFORCE against baseline-subtracted REINFORCE.
- Uses full-episode Monte Carlo returns (zero TD bootstrapping bias), exposing the exact variance bottleneck that motivated A2C and PPO.

---

## 4. Empirical Results (3-Seed Mean ± Std)

| Environment | Steps | Eval Return | Win Rate | Wall Time |
|---|---:|---:|---:|---:|
| **Super RL Bros World 1-1** | 280k | 28.16 ± 15.77 | 0.0% *(23.3% prog)* | 142.0 s |
| **Stochastic Cliff-Dungeon** | 50k | -80.00 ± 0.00 | 0.0% | 20.0 s |
| **Rocket Lander (Continuous)** | 180k | 3.83 ± 10.47 | 0.0% | 66.8 s |
| **Low-Budget Swing-Up** | 15k | 1.57 ± 0.43 | 0.0% | 6.0 s |

---

## 5. Behavioral Observations

1. **The Credit-Assignment & Variance Bottleneck Made Visible**: Across every single benchmark, REINFORCE served as our crystal-clear empirical anchor explaining *why* modern RL relies on bootstrapped critics and clipped surrogate updates:
   - On **World 1-1**, REINFORCE learns to run right and hop early Goombas (`23.3%` progress, peaking at `40.21`), noticeably visible in the hero race video falling behind PPO, DreamCurio-PPO, and Rainbow-lite right around Pipe #2 / Pit #1. Because a single late pit death penalizes *all* earlier actions in the Monte Carlo return $G_t$, noisy gradient steps repeatedly undo good early jump timing.
   - On **Rocket Lander**, REINFORCE improves smoothly from `-75` crashes to `+3.83` controlled slow descents—actually edging out A2C (`-9.67`) on final eval—but cannot refine the precise final-second touchdown flare due to episode-level credit dilution.
   - On **Low-Budget Swing-Up (15k steps)**, waiting for full 200-step episodes yields only `~18` gradient updates total (`1.57` return vs. `233.85` for SAC and `222.22` for PETS-MPC).

---

## 6. Strengths, Weaknesses & When to Use It

| Strengths | Weaknesses |
|---|---|
| Unbiased gradient estimator (zero TD bootstrapping bias) | Extreme gradient variance on long-horizon tasks |
| Naturally handles continuous & stochastic action spaces | Strictly on-policy and episode-level: terrible sample efficiency |
| Minimal implementation (~40 lines of core math) | Single unconstrained gradient step can catastrophically collapse policy |

**Best fit**: Short-horizon bandit/contextual problems, RLHF/sequence-level reward fine-tuning (where full-episode trajectory rewards are naturally terminal), and educational baselines.
