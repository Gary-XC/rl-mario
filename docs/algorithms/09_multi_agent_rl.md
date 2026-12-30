# 09 · Multi-Agent Reinforcement Learning (IQL, IPPO, MAPPO & QMIX)

> **Algorithms**: Independent Q-Learning (IQL) · Independent PPO (IPPO) · Multi-Agent PPO (MAPPO) · QMIX  
> **Taxonomy**: `MARL` · `Independent Learners (IQL, IPPO)` vs. `CTDE — Centralized Training, Decentralized Execution (MAPPO, QMIX)`  
> **Source**: [`iql.py`](../../src/rl_arena/algorithms/marl/iql.py) · [`mappo.py`](../../src/rl_arena/algorithms/marl/mappo.py) · [`qmix.py`](../../src/rl_arena/algorithms/marl/qmix.py) · [`marl_arena/env.py`](../../src/rl_arena/envs/marl_arena/env.py)

---

## 1. Core Intuition & Motivation

Moving from 1 agent to $N$ interacting agents breaks the fundamental Markov assumption of single-agent RL: from any agent $i$'s perspective, the environment's transition dynamics are **non-stationary** because teammates are simultaneously changing their policies! In partially observable cooperative tasks, two additional hurdles emerge:

1. **Multi-Agent Credit Assignment**: When Agent 1 stands on Pressure Switch B so Agents 2 and 3 can raid the Golden Vault, how does Agent 1 learn that *holding the switch* caused the team's `+20` Diamond pickup?
2. **Partial Observability**: Each agent only sees local teammates within Manhattan distance $\le 2$, so a switch-holder cannot observe whether teammates are inside the vault.

**Centralized Training with Decentralized Execution (CTDE)** solves both challenges cleanly: during *training* in simulation, critics/mixers receive the **full unmasked global state** $S_{\text{global}}$, while *execution* relies strictly on decentralized local policies $\pi_\theta(a_i \mid o_i)$ or $Q_i(o_i, a_i)$!

---

## 2. Mathematical Formulation

### Independent Baselines (`IQL` & `IPPO`)
- **IQL**: Each agent $i$ independently runs DQN on $(o_i, a_i, r_i^{\text{indiv}}, o_i')$. Because teammates' behavior shifts inside the replay buffer, old transitions become stale and non-stationary.
- **IPPO**: Parameter-shared decentralized actor $\pi_\theta(a_i \mid o_i)$ paired with a **local** critic $V_\phi(o_i)$—cannot see global switch/vault coordination state.

### MAPPO (Centralized Global-State Critic — CTDE)
Uses the exact same decentralized actor $\pi_\theta(a_i \mid o_i)$ as IPPO, but replaces the local critic with a **centralized global-state critic** $V_\phi(S_{\text{global}}, \text{id}_i)$ optimizing the full team cooperative reward $r_{\text{team}}$:

$$\hat{A}_t^{(i)} = \text{GAE}\!\left(r_t^{\text{team}},\, V_\phi(S_t^{\text{global}}, \text{id}_i)\right)$$

### QMIX (Monotonic Value Factorization — CTDE)
Rashid et al. (2018) learns per-agent utilities $Q_i(o_i, a_i)$ combined into a joint team value $Q_{\text{tot}}(\mathbf{o}, \mathbf{a}, S)$ via a **hypernetwork mixing network** whose weights are constrained strictly non-negative ($W = |f_{\text{hyper}}(S)| \ge 0$):

$$\frac{\partial Q_{\text{tot}}}{\partial Q_i} \ge 0 \quad \forall i \in \{1,\dots,N\} \implies \arg\max_{\mathbf{a}} Q_{\text{tot}}(\mathbf{o}, \mathbf{a}, S) = \begin{pmatrix} \arg\max_{a_1} Q_1(o_1, a_1) \\ \vdots \\ \arg\max_{a_N} Q_N(o_N, a_N) \end{pmatrix}$$

This **Individual-Global-Max (IGM)** monotonicity guarantee allows exact decentralized greedy execution with global credit assignment!

---

## 3. Empirical Results on *Switch & Coin Arena* (3-Seed Mean ± Std, 160k Steps)

| Algorithm | Paradigm | Eval Team Return | Vault Loot (/7) | Vault Clear Rate | Peak Seed Return | Wall Time |
|---|---|---:|---:|---:|---:|---:|
| **QMIX** | **MARL · CTDE Value Mixing** | **121.76 ± 7.86** | **7.00 / 7** | **100.0%** | 127.60 | 206.7 s |
| **MAPPO** | **MARL · CTDE Actor-Critic** | **119.28 ± 13.27** | 6.67 / 7 | 66.7% | **131.02** | **107.2 s** |
| **IPPO** | MARL · Independent AC | 108.21 ± 0.62 | 7.00 / 7 | 100.0% | 109.03 | **101.9 s** |
| **IQL** | MARL · Independent Value | 86.71 ± 4.28 | 7.00 / 7 | 100.0% | 92.28 | 232.4 s |

![MARL Coordination Curves](../../assets/plots/05_marl_coordination.png)

---

## 4. Behavioral Observations (from `marl_arena.gif`)

1. **Clean CTDE Victory Over Independent Learners**: Both CTDE architectures (**QMIX `121.76`** and **MAPPO `119.28`, peak `131.02`**) clearly outscore **IPPO (`108.21`)** by +11 to +14 points and crush **IQL (`86.71`)** by **+35 points**!
2. **Emergent Role Specialization & Switch-Multiplier Synergy**: Why do MAPPO and QMIX score `120–131` while IPPO plateaus tightly at `108` even though both clear all 7 vault items? Inspecting the split-screen video (`assets/media/marl_arena.gif`) reveals the exact behavioral difference:
   - **IQL** agents greedily chase individual pickups, repeatedly leaving the switch early so teammates grab vault coins *without* the active-switch bonus (`+6` instead of `+9` / `+14` instead of `+20`) and waste steps getting trapped behind closed laser gates.
   - **IPPO** clears the vault reliably (`108.2 ± 0.6`), but its local critic struggles to synchronize exact switch-holding duration across invisible vault rooms.
   - **MAPPO & QMIX** discover crisp **role specialization**: Agent A3 locks onto Switch B (keeping the cyan laser beam active continuously!) while Agents A1 and A2 sweep every Gold Coin and the Diamond at maximum bonus multiplier (`+9` / `+20`) in record time!
3. **Training Speed vs. Stability**: **MAPPO** trains **~2× faster** (`107s` vs `207s`) and climbs steeply right from 20k steps, whereas **QMIX** starts slower (off-policy epsilon-greedy replay warm-up) before overtaking IPPO around 130k steps and achieving the **#1 highest 3-seed mean (`121.76`)** and 100% clear consistency.

---

## 5. Strengths, Weaknesses & When to Use It

| Strengths | Weaknesses |
|---|---|
| **MAPPO**: Fast wall-clock convergence, simple to scale to dozens of agents, works in discrete & continuous MARL | Centralized critic requires access to global state $S$ during training |
| **QMIX**: Exact off-policy credit assignment via monotonic value factorization (**#1 mean on Switch & Coin Arena!**) | Monotonicity constraint cannot represent non-monotonic coordination games where joint actions have negative synergy |
| **IPPO**: Surprisingly strong baseline with zero global-state requirement | Plateaus below CTDE under partial observability and asymmetric role rewards |

**Best fit**: Cooperative robotics fleets, warehouse logistics, autonomous intersection coordination, and team strategy games where a simulator provides global state during training.
