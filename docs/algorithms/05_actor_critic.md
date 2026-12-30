# 05 · On-Policy Actor-Critic (A2C & PPO)

> **Algorithms**: Synchronous Advantage Actor-Critic (A2C) · Proximal Policy Optimization (PPO)  
> **Taxonomy**: `Model-Free` · `Actor-Critic` · `On-Policy` · `Deep RL`  
> **Source**: [`a2c.py`](../../src/rl_arena/algorithms/actor_critic/a2c.py) · [`ppo.py`](../../src/rl_arena/algorithms/actor_critic/ppo.py) · [`buffers.py`](../../src/rl_arena/core/buffers.py)

---

## 1. Core Intuition & Motivation

On-policy Actor-Critic methods solve REINFORCE's variance crisis by replacing noisy full-episode Monte Carlo returns $G_t$ with a learned **bootstrapped Critic** $V_\phi(s)$ and **Generalized Advantage Estimation (GAE-$\lambda$)**:

- **A2C** (Mnih et al. 2016) collects short $n$-step rollouts (`n_steps=16`) across `16` synchronized parallel environments and performs a **single** policy-gradient + critic update per rollout. It is blazingly fast in wall-clock time, but discards every batch after one gradient step and can still suffer destructive policy jumps.
- **PPO** (Schulman et al. 2017) collects longer vectorized rollouts (`n_steps=64`, `1024` transitions/update) and reuses them across **6 minibatch epochs** while preventing catastrophic policy collapse via a **clipped probability-ratio surrogate objective** $r_t(\theta) = \frac{\pi_\theta(a_t \mid s_t)}{\pi_{\theta_{\text{old}}}(a_t \mid s_t)}$.

---

## 2. Mathematical Formulation

### Generalized Advantage Estimation (GAE-$\lambda$)

$$\delta_t = r_t + \gamma (1 - d_{t+1}) V_\phi(s_{t+1}) - V_\phi(s_t), \qquad \hat{A}_t^{\text{GAE}(\gamma, \lambda)} = \sum_{l=0}^{T-t-1} (\gamma \lambda)^l \delta_{t+l}$$

### PPO Clipped Surrogate Objective

$$r_t(\theta) = \frac{\pi_\theta(a_t \mid s_t)}{\pi_{\theta_{\text{old}}}(a_t \mid s_t)}, \qquad \mathcal{L}^{\text{CLIP}}(\theta) = \mathbb{E}_t\left[ \min\Big( r_t(\theta)\hat{A}_t,\; \operatorname{clip}\big(r_t(\theta),\, 1-\epsilon,\, 1+\epsilon\big)\hat{A}_t \Big) \right]$$

Combined with clipped value-function loss and entropy bonus:

$$\mathcal{L}^{\text{PPO}}(\theta, \phi) = -\mathcal{L}^{\text{CLIP}}(\theta) + c_1 \mathcal{L}^{\text{VF-CLIP}}(\phi) - c_2 \mathcal{H}(\pi_\theta)$$

---

## 3. Implementation Highlights

- **Vectorized `SyncVecEnv`**: Both [`A2CAgent`](../../src/rl_arena/algorithms/actor_critic/a2c.py) and [`PPOAgent`](../../src/rl_arena/algorithms/actor_critic/ppo.py) step 16 pure-NumPy environments in lockstep with zero IPC overhead.
- **CleanRL Stabilization Recipes**: Orthogonal layer initialization (`std=sqrt(2)` hidden, `0.01` actor head, `1.0` critic head), per-minibatch advantage normalization, global gradient norm clipping (`0.5`), value loss clipping, and linear learning-rate annealing.
- **Update Cadence Lesson**: During profiling we observed that shrinking PPO's rollout horizon from `n_steps=128` (`2048` batch) to `n_steps=64` (`1024` batch, `minibatch_size=128`) doubled the number of gradient updates per environment budget and dramatically accelerated convergence on both *Rocket Lander* and *Super RL Bros*.

---

## 4. Empirical Results (3-Seed Mean ± Std)

| Environment | Algorithm | Steps | Eval Return | Win Rate | Wall Time |
|---|---|---:|---:|---:|---:|
| **Super RL Bros World 1-1** | **PPO** | 280k | **115.92 ± 2.08** | 0.0% *(76.3% prog)* | 85.0 s |
| **Super RL Bros World 1-1** | **A2C** | 280k | 18.18 ± 9.47 | 0.0% *(13.9% prog)* | **41.5 s** |
| **Super RL Bros World 1-3 (Sparse)** | **PPO** | 280k | **53.05 ± 52.40** | **33.3%** *(66.3% prog)* | 79.5 s |
| **Rocket Lander (Continuous)** | **PPO** | 180k | **112.51 ± 26.55** | **83.3%** | **36.6 s** |
| **Rocket Lander (Continuous)** | **A2C** | 180k | -9.67 ± 28.47 | 0.0% | **12.4 s** |
| **Low-Budget Swing-Up** | **PPO** | 15k | **58.32 ± 4.03** | 20.0% | 3.5 s |
| **Low-Budget Swing-Up** | **A2C** | 15k | 31.82 ± 0.24 | 0.0% | **0.93 s** |
| **Stochastic Cliff-Dungeon** | **PPO** | 50k | -80.00 ± 0.00 | 0.0% | 11.3 s |

![Rocket Lander Continuous vs Discretized](../../assets/plots/03_rocket_lander_curves.png)

---

## 5. Behavioral Observations

1. **PPO Is the Undisputed All-Around Workhorse**: Across all 5 environments, **PPO** was the single most reliable *generalist*—solving continuous **Rocket Lander** at **83.3% soft landings in just 36.6 seconds** (the #1 continuous-action algorithm on Rocket Lander!), achieving **ultra-low variance (`115.92 ± 2.08`, 76.3% course progress)** on World 1-1, solving World 1-3 Sparse on seed 0 (`127.15`), and leading all on-policy algorithms on 15k Swing-Up (`58.32`).
2. **Why PPO Crushes A2C Everywhere**: On *World 1-1* (`115.92` vs `18.18`) and *Rocket Lander* (`112.51` vs `-9.67`), A2C's single unclipped gradient step per 16-step rollout frequently overshoots and unlearns jump/landing policies—demonstrating empirically why PPO's clipped multi-epoch reuse became the modern standard.
3. **Where PPO Struggles**:
   - **Tight Sample Budgets (15k Swing-Up)**: Discarding past data after each rollout leaves PPO (`58.32`) nearly **4× behind** off-policy SAC (`233.85`) and model-based PETS-MPC (`222.22`).
   - **Small Penalized Tabular Grids (Cliff-Dungeon)**: Without $\epsilon$-greedy exploration or tabular exact backups, PPO rapidly learns to hug the start tile (`-80.0`) rather than risk `-25` lava hits to discover the goal.

---

## 6. Strengths, Weaknesses & When to Use It

| Strengths | Weaknesses |
|---|---|
| Rock-solid stability across discrete **and** continuous action spaces | Lower sample efficiency than off-policy (SAC, Rainbow) and model-based (PETS) methods |
| Fast wall-clock speed (~2.5–3× faster than Rainbow/SAC for equal env steps) | Can get trapped in safe local optima under sharp negative penalties or sparse rewards |
| Minimal hyperparameter fragility; scales trivially with parallel workers | On-policy: cannot reuse offline datasets or replay buffers |

**Best fit**: Default first-choice baseline for almost any fast simulator, robotics control, game AI, or multi-agent problem.
