# 07 · Deep Model-Based RL (PETS-MPC & Dreamer-lite)

> **Algorithms**: PETS-MPC (Probabilistic Ensemble + CEM Shooting) · Dreamer-lite (Latent World Model + Imagination Actor-Critic)  
> **Taxonomy**: `Model-Based` · `Deep RL` · `Online Planning (PETS)` / `Latent Imagination (Dreamer)`  
> **Source**: [`pets_mpc.py`](../../src/rl_arena/algorithms/model_based/pets_mpc.py) · [`dreamer_lite.py`](../../src/rl_arena/algorithms/model_based/dreamer_lite.py) · [`networks.py`](../../src/rl_arena/core/networks.py)

---

## 1. Core Intuition & Motivation

Model-free Deep RL learns purely by trial and error—requiring hundreds of thousands of real interactions because it never learns *how the world works*. **Deep Model-Based RL** learns a neural dynamics model $\hat{p}_\psi(s_{t+1}, r_t \mid s_t, a_t)$ and uses it in two fundamentally different ways:

1. **Online Trajectory Planning — PETS-MPC** (Chua et al. 2018): Maintain an ensemble of $E=5$ probabilistic Gaussian dynamics networks capturing both *aleatoric* (environment) and *epistemic* (model) uncertainty. At every decision step, run **Cross-Entropy Method (CEM)** model-predictive control over $K=150$ candidate action sequences of horizon $H=16$ inside the learned ensemble, execute the first actions, and replan!
2. **Policy Learning in Latent Imagination — Dreamer-lite** (inspired by Hafner et al. 2020): Compress observations into a compact latent space $z_t = f_\psi(s_t)$, learn latent transition/reward/continue dynamics, and train a fast feed-forward Actor-Critic via **batched imagined rollouts** inside the frozen world model—giving fast $\mathcal{O}(1)$ inference at test time (critical for real-time platformers like *Super RL Bros*!).

---

## 2. Mathematical Formulation

### PETS-MPC: Probabilistic Ensemble NLL + CEM Trajectory Shooting

Each ensemble member $m \in \{1,\dots,E\}$ predicts mean and log-variance of state delta $\Delta s = s_{t+1} - s_t$ and reward $r_t$, trained on bootstrapped replay batches via heteroscedastic Gaussian Negative Log-Likelihood:

$$\mathcal{L}_{\text{NLL}}(\psi_m) = \mathbb{E}\left[ (\mu_{\psi_m}(s, a) - \Delta s)^\top \Sigma_{\psi_m}^{-1} (\mu_{\psi_m}(s, a) - \Delta s) + \log\det \Sigma_{\psi_m}(s, a) \right]$$

At inference/collection, CEM iteratively refines a Gaussian distribution $\mathcal{N}(\mu_{1:H}, \sigma_{1:H}^2)$ over action sequences by rolling out $K$ particles partitioned across ensemble members (**TS1** propagation) and fitting to the top $M$ elite trajectories:

$$\mu^{(k+1)} = (1 - \alpha)\mu^{(k)} + \alpha \operatorname{mean}(\mathcal{E}^{(k)}), \qquad \sigma^{(k+1)} = (1 - \alpha)\sigma^{(k)} + \alpha \operatorname{std}(\mathcal{E}^{(k)})$$

### Dreamer-lite: Latent World Model + Imagined $\lambda$-Returns

1. **World Model Loss** (reconstruction prevents latent collapse):
   $$\mathcal{L}_{\text{WM}} = \|\hat{s}_t - s_t\|_2^2 + 2\|\hat{z}_{t+1} - \operatorname{sg}(z_{t+1})\|_2^2 + 2\mathcal{L}_{\text{Huber}}(\hat{r}_t, r_t) + \mathcal{L}_{\text{BCE}}(\hat{c}_t, 1 - d_t)$$
2. **Imagined $\lambda$-Return** along rolled-out latent horizon $H = 6\text{–}8$:
   $$V_t^\lambda = \hat{r}_t + \gamma \hat{c}_t \Big[ (1 - \lambda) V_\phi(\hat{z}_{t+1}) + \lambda V_{t+1}^\lambda \Big]$$

---

## 3. Implementation Highlights

- **Fused `BatchedEnsembleLinear` (`torch.bmm`)**: Replacing a naive Python loop over ensemble members with a single batched `[E, P, D] × [E, D, H]` tensor multiply in [`BatchedEnsembleLinear`](../../src/rl_arena/core/networks.py) plus 2-step receding-horizon replanning sped up PETS-MPC by **~15×**!
- **Real-Replay Value Anchor in Dreamer-lite**: In [`DreamerLiteAgent._update_actor_critic_in_imagination`](../../src/rl_arena/algorithms/model_based/dreamer_lite.py), anchoring 50% of the critic loss to real encoded replay transitions keeps latent value estimates calibrated even while the world model is still immature.

---

## 4. Empirical Results (3-Seed Mean ± Std)

| Environment | Algorithm | Steps | Eval Return | Win Rate | Wall Time |
|---|---|---:|---:|---:|---:|
| **Low-Budget Swing-Up** | **PETS-MPC** | **15k** | **222.22 ± 0.08** | **100.0%** | 147.0 s |
| **Low-Budget Swing-Up** | **Dreamer-lite** | **15k** | 43.36 ± 16.06 | 0.0% | 51.7 s |
| **Rocket Lander (Continuous)** | **PETS-MPC** | **16k** *(11× fewer steps!)* | -12.90 ± 24.11 | 0.0% | 98.6 s |
| **Super RL Bros World 1-1** | **Dreamer-lite** | 280k | **90.61 ± 50.17** | 0.0% *(57.0% prog; 127.6 peak)* | 381.4 s |
| **Super RL Bros World 1-3 (Sparse)** | **Dreamer-lite** | 280k | 6.40 ± 8.09 | 0.0% *(38.6% prog)* | 691.2 s |

![Swing-Up Sample Efficiency](../../assets/plots/04_swingup_sample_efficiency.png)

---

## 5. Behavioral Observations

1. **PETS-MPC's Sample-Efficiency Masterclass on Swing-Up**: Look at `04_swingup_sample_efficiency.png`—**PETS-MPC** takes off *immediately* after its 500-step warmup, already hitting `~100` return by **6,000 steps** (when every single other algorithm including SAC is still below `30`!) and converging to **`222.22 ± 0.08` (100% win rate across all 3 seeds, near-zero variance!)** within 15,000 steps. Because pendulum dynamics are smooth and 4-dimensional, the 5-member ensemble learns near-exact physics in ~2,000 interactions.
2. **Where Planning Horizon & Discontinuous Dynamics Bite**: On *Rocket Lander*, PETS-MPC shoots up from `-80` to `-12.9` in just **16,000 steps** (climbing far steeper than every model-free curve at the 16k mark in `03_rocket_lander_curves.png`!), yet a 16-step horizon (`0.64s` lookahead) cannot "see" the terminal landing pad from high altitude, demonstrating the classic **finite-horizon myopia** of pure MPC without a terminal value critic.
3. **Dreamer-lite on Super RL Bros (Model Bias vs. Fast Inference)**: In the *Super RL Bros* simultaneous race (`hero_race_late.png`), **Dreamer-lite (rose)** genuinely navigates pipes, Goombas, and Pit #1–2 via pure latent imagination (`74%` peak progress, `127.6` return!)—an impressive feat on sharp tile-collision physics. However, on **World 1-3 (Sparse)** (`6.40`), Dreamer-lite stalls because a neural reward predictor trained on mostly `-0.01` transitions predicts near-zero reward everywhere until the sparse Key/Flagpole is repeatedly observed.

---

## 6. Strengths, Weaknesses & When to Use It

| Strengths | Weaknesses |
|---|---|
| Unrivaled early sample efficiency on smooth continuous dynamics (**PETS-MPC: `222.2 ± 0.08` in 15k steps!**) | High wall-clock compute per environment step (online CEM search / world-model training) |
| Learned dynamics model can be repurposed for new reward functions without re-collecting data | **Model bias** & compounding rollout errors on discontinuous collisions or sparse rewards |
| Epistemic uncertainty from ensembles guards against hallucinated trajectories | Pure finite-horizon MPC struggles on long-horizon tasks without a learned value tail |

**Best fit**: Real-world robotics, physical control systems, chemical/industrial process control, and expensive simulators where every environment step costs real time or money.
