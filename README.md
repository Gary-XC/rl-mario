# Super RL Bros & The RL Paradigm Arena

**An empirical comparative study of 16 from-scratch Reinforcement Learning algorithms across 5 custom environments—spanning Tabular, Model-Based, Deep Value, Policy Gradient, Actor-Critic, Max-Entropy, Evolutionary, Custom Hybrid (`DreamCurio-PPO`), and Multi-Agent RL.**

<p align="center">
  <img src="assets/media/hero_race.gif" alt="Super RL Bros: All 12 RL Paradigms Racing Simultaneously on World 1-1" width="100%">
</p>

<p align="center">
  <em><strong>Simultaneous 12-Paradigm Ghost Race on World 1-1</strong> — Every trained model runs head-to-head in the exact same scrolling world with live course minimap, glowing motion trails, and dynamically updating race standings.</em><br>
  <a href="assets/media/hero_race.mp4">Watch the Full 4-Act 1152×648 Showcase Reel (MP4)</a> ·
  <a href="docs/BENCHMARK_REPORT.md">Read the Master Benchmark Report</a> ·
  <a href="docs/ENVIRONMENTS.md">Environment Specs</a>
</p>

---

## Why This Project Exists

Most RL repositories benchmark a single algorithm on a single game using a black-box library. **RL-Arena** takes a research-engineering approach:

1. **100% From-Scratch PyTorch & NumPy Implementations** — Zero SB3/RLlib wrappers. Every Bellman backup, SumTree PER update, GAE loop, clipped surrogate, exact Discrete & Continuous SAC expectation, fused `torch.bmm` ensemble MPC planner, latent imagination rollout, RND curiosity critic, and monotonic QMIX hypernetwork is cleanly written and directly linked in the write-ups.
2. **Simultaneous Visual Showcases** — Instead of dry learning curves alone, custom compositors render all competing paradigms **acting together in the same world at the same time** so you immediately see *who clears the pipes, who hovers safely, who holds the cooperative switch, and who pulls ahead*.
3. **5 Complementary Environments (168 Multi-Seed Runs)** — Each environment isolates a specific RL trade-off, proving empirically where every paradigm shines and where it breaks down.

---

## Secondary Visual Showcases

| Continuous Control Fleet (Rocket Lander) | Multi-Agent Coordination (IPPO vs MAPPO vs QMIX) |
| :---: | :---: |
| <img src="assets/media/continuous_fleet.gif" alt="Rocket Lander Simultaneous Fleet" width="100%"> | <img src="assets/media/marl_arena.gif" alt="MARL Arena Split Screen" width="100%"> |
| *10 continuous & discretized models descending together onto one landing pad.* | *Side-by-side coordination: holding laser switches so teammates raid the vault.* |

| Training Evolution Timelapse (World 1-1) | Sparse-Reward Key & Gate (World 1-3) |
| :---: | :---: |
| <img src="assets/media/training_timelapse.gif" alt="Training Evolution Timelapse" width="100%"> | <img src="assets/media/world_1_3_sparse.gif" alt="World 1-3 Sparse Challenge" width="100%"> |
| *Watch the same model progress from Early (8%) → Mid → Late → Converged.* | *Zero distance shaping: climb for the Golden Key to unlock the gate to the flagpole.* |

---

## Empirical Benchmark Highlights (3-Seed Mean ± Std)

Every number below is measured directly from our reproducible 168-run multi-seed benchmark ([`results/benchmark_summary.csv`](results/benchmark_summary.csv)):

| Environment | #1 Winner | Runner-Up | Key Empirical Insight |
|---|---|---|---|
| **1. Super RL Bros (World 1-1)** *(12 paradigms · 280k)* | **Rainbow-lite** `264.9 ± 3.7` (**100% Flag**) | **OpenAI-ES** `182.1 ± 52.7` *(36s!)* | Double + Dueling + 3-step + PER beats vanilla DQN (`62.8`) by **4.2×**; gradient-free ES shines on deterministic courses. |
| **1b. World 1-3 (Sparse Key & Gate)** *(280k)* | **Rainbow-lite** `91.5 ± 53.4` (**67% Flag**) | **PPO / DreamCurio-PPO** `53.1 / 51.8` | In our 4-way ablation, **DreamCurio-PPO** leads online sparse return (`~108`) & progress (`72.5%`), rescuing RND via adaptive decay. |
| **2. Stochastic Cliff-Dungeon** *(50k)* | **Dyna-Q / Dyna-Q+** `14.3 ± 0.9` (**100% · 3.4s**) | **Q-Learn / SARSA** `13.0 ± 0.0` (**1.1s**) | Tabular planning crushes Deep RL (`PPO -80.0`, `DQN -16.9`); SARSA visibly routes upstairs away from slippery lava cliffs. |
| **3. Rocket Lander Fleet** *(180k)* | **Rainbow-lite (9-act)** `139.5 ± 3.7` (**100% Land**) | **PPO (Continuous)** `112.5 ± 26.6` (**83%**) | Continuous PPO dominates smooth thrusting, while Continuous SAC (`18.3`) reveals a fascinating **"safe hover" max-entropy trap**. |
| **4. Low-Budget Swing-Up** *(strict 15k steps)* | **Continuous SAC** `233.9 ± 0.4` (**100%**) | **PETS-MPC** `222.2 ± 0.1` (**100%**) | Model-based PETS-MPC & off-policy SAC crush on-policy model-free RL (`PPO 58.3`, `A2C 31.8`, `REINFORCE 1.6`) by **~4×**. |
| **5. MARL Switch & Coin Arena** *(160k)* | **QMIX (CTDE)** `121.8 ± 7.9` (**100% Clear**) | **MAPPO (CTDE)** `119.3 ± 13.3` *(peak 131.0)* | Under partial observability, CTDE global critics/mixers cleanly beat decentralized `IPPO` (`108.2`) and `IQL` (`86.7`). |

<p align="center">
  <img src="assets/plots/06_cross_env_heatmap.png" alt="Cross-Environment Empirical Performance Matrix" width="84%">
</p>

<p align="center">
  <img src="assets/plots/07_paradigm_radar.png" alt="Empirical RL Paradigm Strengths Radar" width="66%">
</p>

---

## Algorithm Taxonomy & In-Depth Write-Ups

Each write-up covers core intuition, LaTeX math, source-code pointers, measured 3-seed tables & curves, visual behavior notes, and failure modes:

| # | Write-Up | Algorithms Covered | Taxonomy | Core Source |
|---|---|---|---|---|
| 01 | [**Classical Tabular & Tile Coding**](docs/algorithms/01_tabular_rl.md) | Q-Learning, SARSA, Expected SARSA, Tile-Coded Q | `Model-Free` · `Value` · `Tabular` | [`q_learning.py`](src/rl_arena/algorithms/tabular/q_learning.py), [`sarsa.py`](src/rl_arena/algorithms/tabular/sarsa.py) |
| 02 | [**Tabular Model-Based Planning**](docs/algorithms/02_dyna_q.md) | Dyna-Q, Dyna-Q+ | `Model-Based` · `Value` · `Planning` | [`dyna_q.py`](src/rl_arena/algorithms/tabular/dyna_q.py) |
| 03 | [**Deep Value-Based RL**](docs/algorithms/03_deep_value_based.md) | DQN, Rainbow-lite (Double + Dueling + 3-Step + PER) | `Model-Free` · `Deep Value` · `Off-Policy` | [`dqn.py`](src/rl_arena/algorithms/value_based/dqn.py), [`rainbow_lite.py`](src/rl_arena/algorithms/value_based/rainbow_lite.py) |
| 04 | [**Pure Policy Gradient**](docs/algorithms/04_policy_gradient.md) | REINFORCE with Learned Value Baseline | `Model-Free` · `Policy` · `Monte Carlo` | [`reinforce.py`](src/rl_arena/algorithms/policy_based/reinforce.py) |
| 05 | [**On-Policy Actor-Critic**](docs/algorithms/05_actor_critic.md) | A2C, PPO (GAE + Clipped Surrogate) | `Model-Free` · `Actor-Critic` · `On-Policy` | [`a2c.py`](src/rl_arena/algorithms/actor_critic/a2c.py), [`ppo.py`](src/rl_arena/algorithms/actor_critic/ppo.py) |
| 06 | [**Soft Actor-Critic (Max-Entropy)**](docs/algorithms/06_soft_actor_critic.md) | Continuous SAC & Exact Discrete SAC | `Model-Free` · `Actor-Critic` · `Off-Policy` | [`sac.py`](src/rl_arena/algorithms/actor_critic/sac.py) |
| 07 | [**Deep Model-Based RL**](docs/algorithms/07_deep_model_based.md) | PETS-MPC (Batched Ensemble + CEM), Dreamer-lite | `Model-Based` · `Planning` / `Imagination` | [`pets_mpc.py`](src/rl_arena/algorithms/model_based/pets_mpc.py), [`dreamer_lite.py`](src/rl_arena/algorithms/model_based/dreamer_lite.py) |
| 08 | [**Evolutionary & Custom `DreamCurio-PPO`**](docs/algorithms/08_custom_and_es.md) | OpenAI-ES, **`DreamCurio-PPO`** (+ 4-Way Ablation!) | `Evolutionary` / `Custom Hybrid` | [`evolution_strategies.py`](src/rl_arena/algorithms/custom/evolution_strategies.py), [`dreamcurio_ppo.py`](src/rl_arena/algorithms/custom/dreamcurio_ppo.py) |
| 09 | [**Multi-Agent RL (MARL)**](docs/algorithms/09_multi_agent_rl.md) | IQL, IPPO, MAPPO (CTDE), QMIX (CTDE) | `Multi-Agent` · `Indep` vs `CTDE` | [`iql.py`](src/rl_arena/algorithms/marl/iql.py), [`mappo.py`](src/rl_arena/algorithms/marl/mappo.py), [`qmix.py`](src/rl_arena/algorithms/marl/qmix.py) |

- **Master Comparative Report**: [`docs/BENCHMARK_REPORT.md`](docs/BENCHMARK_REPORT.md) *(full tables, systems profiling note, & algorithm selection decision tree)*
- **Environment Specs**: [`docs/ENVIRONMENTS.md`](docs/ENVIRONMENTS.md)

---

## Quickstart & Reproducibility

Requires Python 3.11+, [`uv`](https://docs.astral.sh/uv/), and `ffmpeg` (for MP4/GIF rendering).

```bash
# 1. Install dependencies
uv sync

# 2. Run the full unit test suite (39 tests: all 5 envs, all 16 algos, compositors & ffmpeg)
uv run pytest -v

# 3. Fast end-to-end smoke check (~2-3 min across all 5 envs & 16 algos)
uv run python scripts/train_all.py --mode fast --workers 6
uv run python scripts/run_ablation.py --mode fast --workers 6
uv run python scripts/render_showcase.py

# 4. Reproduce the full 168-run 3-seed empirical benchmark + ablation study
uv run python scripts/train_all.py --mode full --workers 6
uv run python scripts/run_ablation.py --mode full --workers 6
uv run python scripts/render_showcase.py

# 5. Train a single (environment, algorithm) pair
uv run python scripts/train_all.py --mode full --env super_rl_bros_1_1 --algo rainbow_lite --seeds 0
```

---

## Repository Structure

```text
rl-mario/
├── assets/
│   ├── media/                 # hero_race.gif, hero_race.mp4, continuous_fleet.gif, marl_arena.gif, training_timelapse.gif, world_1_3_sparse.gif
│   └── plots/                 # 8 auto-generated publication-quality Matplotlib figures
├── configs/benchmark.yaml     # Reproducible fast & full hyperparameter profiles
├── docs/
│   ├── BENCHMARK_REPORT.md    # Master empirical analysis & decision flowchart
│   ├── ENVIRONMENTS.md        # Detailed MDP & physics specs for all 5 environments
│   └── algorithms/            # 9 dedicated math + empirical write-ups (01–09)
├── results/                   # Aggregated multi-seed CSV & JSON benchmark/ablation tables
├── scripts/                   # CLI entrypoints: train_all.py, run_ablation.py, render_showcase.py
├── src/rl_arena/
│   ├── core/                  # BaseAgent, PyTorch networks, SumTree PER & GAE buffers, logger, registry
│   ├── envs/                  # All 5 pure-NumPy Gymnasium/MARL envs + simultaneous compositors
│   ├── algorithms/            # 16 from-scratch RL algorithms organized by paradigm
│   ├── training/              # SyncVecEnv, deterministic evaluator/recorder, suite runner
│   └── visualization/         # Shared palette, ffmpeg encoder, hero montage, plot suite
└── tests/                     # 39 pytest unit & integration tests
```
