# Master Empirical Benchmark Report

> **Total Runs**: **168 full-mode training runs** (`144` main benchmark runs across 5 environments × 3 seeds + `24` controlled `DreamCurio-PPO` ablation runs)  
> **Raw Logs & Tables**: [`results/benchmark_summary.csv`](../results/benchmark_summary.csv) · [`results/ablation_summary.csv`](../results/ablation_summary.csv)  
> **Hardware**: 16-Core Linux / WSL2 CPU + NVIDIA GeForce RTX 4060 Ti (8 GB) · PyTorch `2.16.0+cu132`

---

## 1. Cross-Environment Performance Overview

![Cross-Environment Empirical Matrix](../assets/plots/06_cross_env_heatmap.png)

![Empirical RL Paradigm Strengths Radar](../assets/plots/07_paradigm_radar.png)

### Complete 3-Seed Results Table (Mean Eval Return ± Std · Win Rate · Wall Time)

| Algorithm | Paradigm | Super RL Bros 1-1 *(280k)* | Super RL Bros 1-3 Sparse *(280k)* | Cliff-Dungeon *(50k)* | Rocket Lander *(180k)* | Low-Budget Swing-Up *(15k)* | MARL Arena *(160k)* |
|---|---|---:|---:|---:|---:|---:|---:|
| **Q-Learning** | Tabular · Off-Policy | 31.9 ± 24.8 *(0%)* | — | **13.0 ± 0.0** *(100% · 1.2s)* | — | — | — |
| **SARSA** | Tabular · On-Policy | 27.2 ± 30.1 *(0%)* | — | **13.0 ± 0.0** *(100% · 1.1s)* | — | — | — |
| **Expected SARSA** | Tabular · On-Policy | — | — | **13.0 ± 0.0** *(100% · 1.6s)* | — | — | — |
| **Tile-Coded Q** | Linear Tabular | — | — | — | -73.7 ± 4.0 *(0%)* | — | — |
| **Dyna-Q** | Tabular Model-Based | 31.3 ± 22.1 *(0%)* | — | **14.3 ± 0.9** *(100% · 3.4s)* | — | — | — |
| **Dyna-Q+** | Tabular Model-Based | — | — | **14.3 ± 0.9** *(100% · 3.6s)* | — | — | — |
| **DQN** | Deep Value | 62.8 ± 51.4 *(0%)* | 51.3 ± 55.1 *(33%)* | -16.9 ± 24.0 *(100%)* | 104.2 ± 40.7 *(70%)* | — | — |
| **Rainbow-lite** | Deep Value (D+D+N+PER) | **264.9 ± 3.7 *(100%)*** | **91.5 ± 53.4 *(67%)*** | — | **139.5 ± 3.7 *(100%)*** | — | — |
| **REINFORCE** | Policy Gradient | 28.2 ± 15.8 *(0%)* | — | -80.0 ± 0.0 *(0%)* | 3.8 ± 10.5 *(0%)* | 1.6 ± 0.4 *(0%)* | — |
| **A2C** | Actor-Critic (On-Pol) | 18.2 ± 9.5 *(0%)* | — | — | -9.7 ± 28.5 *(0%)* | 31.8 ± 0.2 *(0%)* | — |
| **PPO** | Actor-Critic (On-Pol) | 115.9 ± 2.1 *(0%)* | 53.1 ± 52.4 *(33%)* | -80.0 ± 0.0 *(0%)* | **112.5 ± 26.6 *(83%)*** | 58.3 ± 4.0 *(20%)* | — |
| **SAC** *(Disc/Cont)* | Max-Ent Off-Policy AC | 143.6 ± 89.2 *(33%)* | 50.8 ± 54.4 *(33%)* | — | 18.3 ± 1.6 *(0%)* | **233.9 ± 0.4 *(100%)*** | — |
| **PETS-MPC** | Deep Model-Based (Plan) | — | — | — | -12.9 ± 24.1 *(16k steps)* | **222.2 ± 0.1 *(100%)*** | — |
| **Dreamer-lite** | Deep Model-Based (Imag) | 90.6 ± 50.2 *(0%)* | 6.4 ± 8.1 *(0%)* | — | — | 43.4 ± 16.1 *(0%)* | — |
| **OpenAI-ES** | Gradient-Free ES | **182.1 ± 52.7 *(33% · 36s)*** | — | — | -16.4 ± 32.2 *(7%)* | 57.2 ± 3.6 *(7%)* | — |
| **DreamCurio-PPO** | **Custom Hybrid** | 127.7 ± 87.6 *(33%)* | 51.8 ± 52.7 *(33%)* | — | 98.5 ± 62.9 *(67%)* | 55.2 ± 1.8 *(13%)* | — |
| **IQL** | MARL (Indep Value) | — | — | — | — | — | 86.7 ± 4.3 *(100%)* |
| **IPPO** | MARL (Indep AC) | — | — | — | — | — | 108.2 ± 0.6 *(100%)* |
| **MAPPO** | MARL (CTDE AC) | — | — | — | — | — | **119.3 ± 13.3** *(peak 131.0)* |
| **QMIX** | MARL (CTDE Mixing) | — | — | — | — | — | **121.8 ± 7.9 *(100%)*** |

---

## 2. Six Core Empirical Discoveries

### 1. There Is No Single "Best" RL Algorithm — Every Paradigm Won Its Home Turf
- **Tabular Model-Based (`Dyna-Q` / `Dyna-Q+`)** crushed Deep RL on *Stochastic Cliff-Dungeon* (`14.3` in **3.4s** vs. `PPO -80.0` and `DQN -16.9`).
- **Deep Value-Based (`Rainbow-lite`)** dominated discrete action benchmarks, winning **#1 on World 1-1 (`264.9`, 100% wins)**, **#1 on World 1-3 Sparse (`91.5`, 67% wins)**, and **#1 on Rocket Lander (`139.5`, 100% landings)**.
- **Max-Entropy Off-Policy (`Continuous SAC`) & Deep Model-Based (`PETS-MPC`)** demolished all on-policy methods by **4×** under the strict 15,000-step *Low-Budget Swing-Up* regime (`233.9` and `222.2` vs. `PPO 58.3` and `REINFORCE 1.6`).
- **Gradient-Free Evolution (`OpenAI-ES`)** shocked as **#2 overall on World 1-1 (`182.1`, 33% Flagpole clears in only 36.5s)** thanks to deterministic rollouts and zero bootstrapping drift—yet struggled on stochastic *Rocket Lander* (`-16.4`).
- **CTDE Multi-Agent RL (`QMIX 121.8` & `MAPPO 119.3`)** cleanly outperformed decentralized `IPPO` (`108.2`) and `IQL` (`86.7`) under genuine partial observability.

### 2. Why Rainbow Beats Vanilla DQN by 4× on Platforming
Upgrading DQN with **Double Q + Dueling streams + 3-step returns + SumTree PER** jumped World 1-1 return from `62.8` (0% win) to **`264.9 ± 3.7` (100% win)**. Prioritized replay + 3-step returns rapidly amplify rare milestone discoveries (clearing Pit #3, grabbing the Key in World 1-3, touching the Flagpole).

### 3. The Max-Entropy "Safe Hover" Trap (`SAC` on Rocket Lander)
While **Continuous SAC** won #1 on *Low-Budget Swing-Up* (`233.9 ± 0.4`), it flatlined at **`18.3 ± 1.6`** on *Rocket Lander*. Visual inspection of `continuous_fleet.gif` revealed that SAC's entropy bonus rewarded hovering indefinitely above the landing pad to avoid the `-45` crash boundary, whereas annealed-entropy **PPO** committed to touchdown (**83.3% soft landings**).

### 4. Ablating `DreamCurio-PPO`: Uncertainty-Filtered Imagination > Naive RND
Our 4-way controlled ablation (`08_dreamcurio_ablation.png`) proved two subtle lessons:
- Naive fixed-weight **RND curiosity (`PPO + RND`)** *hurt* final return on both World 1-1 (`91.5 → 65.2`) and World 1-3 (`45.1 → 11.7`), because unannealed novelty kept pulling agents away from exploitation even after discovering the Key!
- Adding **uncertainty-filtered short-horizon imagination (`PPO + Imagination`)** jumped World 1-1 mean return by **+70%** (`91.5 → 155.2`, unlocking 100% Flagpole clears), and adding **adaptive progress-modulated decay (`DreamCurio-PPO`)** eliminated RND's dense-reward penalty while achieving the **highest online training return (~108) and evaluation progress (72.5%) on sparse World 1-3**!

### 5. Systems Profiling Insight: CPU vs. CUDA for Compact Vector-State RL
Microbenchmarking our `(128, 128)` MLPs on **RTX 4060 Ti (CUDA 13.2)** vs. **2-thread AVX2 CPU** revealed:

| Batch Size | 2-Thread CPU | RTX 4060 Ti CUDA | Speedup |
|---|---:|---:|---:|
| `bsz = 1` (single-step inference) | **10.4 ms** | 163.3 ms | **15.7× CPU** |
| `bsz = 16` (vectorized rollout) | **16.2 ms** | 53.6 ms | **3.3× CPU** |
| `bsz = 256` (gradient update) | **300.1 ms** | 654.8 ms | **2.2× CPU** |

Because compact vector-state RL is **kernel-launch-bound** rather than FLOP-bound, running 2-thread CPU PyTorch across **6 parallel process workers** completed all 168 multi-seed runs dramatically faster than serial GPU execution! (Conversely, pixel-input CNNs or large Transformers flip strongly toward GPU.)

### 6. Honest Environment Design Lesson: The NES Jump-Release Latch
During early testing, allowing held-jump inputs to auto-bunny-hop on landing let four algorithms converge to an identical trivial constant-action exploit (`action = 6` forever). Enforcing an authentic **NES jump-release latch** (verified by automated pytest `test_super_rl_bros_no_constant_action_clears_world_1_1`) immediately forced genuine state-conditioned timing and exposed the true performance hierarchy across all 12 paradigms!

---

## 3. Practical Decision Guide: Which RL Algorithm Should You Choose?

```mermaid
flowchart TD
    Q1{"Small finite discrete MDP\n(< 10k states)?"}
    Q1 -- Yes --> A1["Tabular RL / Dyna-Q\n(SARSA if safety matters)"]
    Q1 -- No --> Q2{"Multiple interacting\nagents?"}
    Q2 -- Yes --> A2["CTDE MARL:\nMAPPO (fast, general) or\nQMIX (discrete value mixing)"]
    Q2 -- No --> Q3{"Tight sample budget\n& smooth physics?"}
    Q3 -- Yes --> A3["PETS-MPC (Model-Based)\nor Continuous SAC"]
    Q3 -- No --> Q4{"Action space?"}
    Q4 -- Discrete --> A4["Rainbow-lite (max score)\nor PPO / DreamCurio-PPO (fast wall-clock)"]
    Q4 -- Continuous --> A5["PPO (robust default)\nor Continuous SAC (smooth control)"]
```
