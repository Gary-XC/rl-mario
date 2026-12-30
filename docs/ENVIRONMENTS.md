# Benchmark Environments Specification

All five environments in **RL-Arena** are built with **pure-NumPy deterministic physics** (running at **10,000–50,000 steps/sec** with zero brittle C++ native dependencies like `box2d-py` or `nes-py`), expose standard **Gymnasium `Env`** (or parallel MARL) APIs, and feature custom headless Pillow → `ffmpeg` simultaneous multi-model renderers.

Each environment is deliberately engineered to isolate a distinct core challenge in Reinforcement Learning so the empirical benchmark reveals *why* each paradigm exists.

---

## 1. Super RL Bros (`World 1-1` Classic & `World 1-3` Sparse Key & Gate)

> **Source**: [`src/rl_arena/envs/super_rl_bros/`](../src/rl_arena/envs/super_rl_bros/)  
> **Isolates**: Long-horizon platforming timing, authentic jump-release control, dense vs. sparse credit assignment, and simultaneous multi-paradigm racing.

- **Physics**: 30-FPS-calibrated sub-tile AABB platformer with ground/air acceleration, friction, variable-height jump hold, 2-tick coyote time, patrolling stompable Goomba-like enemies, collectible coins, pipes, bottomless chasms, staircase jumps, and a castle flagpole.
- **Authentic NES Jump-Release Latch**: Holding a jump action does *not* auto-bunny-hop upon landing—agents must release jump and re-trigger it with real state-conditioned timing (enforced by unit test `test_super_rl_bros_no_constant_action_clears_world_1_1` confirming no constant action can pass 30% of the level).
- **Action Space**: `Discrete(7)` — `NOOP`, `LEFT`, `RIGHT`, `JUMP`, `RIGHT+JUMP`, `LEFT+JUMP`, `SPRINT+RIGHT+JUMP`.
- **Observation Modes**:
  - `obs_mode="vector"` (`Box(56,)`): 8 player kinematics/latch/key flags + 13 relative obstacle/pit/enemy/coin/key/flag sensors + $5 \times 7$ forward-biased local terrain/entity patch.
  - `obs_mode="tabular"` (`Discrete(3168)`): Compact state tuple packing horizontal zone, ahead pit distance, ahead wall height, nearby enemy zone, ground state, and jump-latch readiness so pure Tabular RL races head-to-head alongside Deep RL!
- **Levels**:
  - **World 1-1 ("Classic Flag Run", 126 tiles)**: Dense progress shaping (`+1.0 Δmax_x`), coins (`+3`), stomps (`+6`), death (`-5`), Flagpole (`+80` + up to `+30` speed bonus). Powers the flagship 12-paradigm simultaneous ghost-race banner!
  - **World 1-3 ("Key & Gate — Sparse Challenge", 72 tiles)**: **Zero distance shaping** (`-0.01`/step). Agent must climb stepping platforms to grab an elevated Golden Key (`+15`) to unlock a full-height gate before jumping a chasm to reach the Flagpole (`+100`).

---

## 2. Stochastic Cliff-Dungeon

> **Source**: [`src/rl_arena/envs/stochastic_grid/env.py`](../src/rl_arena/envs/stochastic_grid/env.py)  
> **Isolates**: Exact Bellman optimality, **on-policy risk aversion (SARSA) vs. off-policy optimism (Q-Learning)**, tabular planning speedup (**Dyna-Q**), and the failure mode of throwing Deep RL at tiny stochastic MDPs.

- **Layout**: $12 \times 6$ grid (`144` states including optional Gem state bit). Start at `(5, 0)`, Goal at `(5, 11)` (`+30.0`), Molten Lava cliff along `(5, 1..10)` (`-25.0` & respawn at Start), Slippery Ice ridge directly above lava on row 4 (`8%` downward slip probability into lava), and safe stone upper bridge with an optional Bonus Gem (`+2.0`) at `(1, 6)`.
- **Action Space**: `Discrete(4)` (`UP`, `RIGHT`, `DOWN`, `LEFT`).
- **Observation Modes**: `tabular` (`Discrete(144)`) and `vector` (`Box(75,)`: one-hot cell + normalized coords + gem bit).

---

## 3. Rocket Lander Fleet

> **Source**: [`src/rl_arena/envs/rocket_lander/`](../src/rl_arena/envs/rocket_lander/)  
> **Isolates**: 2D rigid-body **continuous control**, proportional thrust vs. discrete bang-bang thrusting, wind disturbances, and simultaneous fleet overlay visualization.

- **Physics**: Pure-NumPy 2D rigid-body descent over mountainous lunar terrain with sinusoidal horizontal wind gusts, angular inertia/damping, and finite fuel budget.
- **State Space**: `Box(8,)` — `[x, y, vx, vy, angle, omega, wind, fuel]`.
- **Action Space**:
  - Continuous: `Box(2,)` in `[-1, 1]` (`main_throttle ∈ [0, 1]`, `side_torque ∈ [-1, 1]`).
  - Discretized Wrapper (`RocketLanderDiscreteWrapper`): `Discrete(9)` bang-bang thruster combos so **Tile-Coded Q, DQN, and Rainbow-lite** compete directly in the exact same fleet descent!
- **Rewards**: Potential-based shaping toward pad center `(0, 0)` + small fuel penalty + **Soft Landing Bonus** (`+85` to `+135` for precision, gentle velocity, and remaining fuel) vs. **Crash Penalty** (`-45` to `-75`).

---

## 4. Low-Budget Swing-Up (Strict 15,000-Step Sample Efficiency Test)

> **Source**: [`src/rl_arena/envs/sparse_swingup/env.py`](../src/rl_arena/envs/sparse_swingup/env.py)  
> **Isolates**: **Sample efficiency** under a tight `15,000`-step budget (only `75` total episodes!), directly contrasting **Model-Based Planning (PETS-MPC)** and **Off-Policy Max-Entropy (SAC)** against On-Policy Model-Free algorithms (PPO, A2C, REINFORCE).

- **Physics**: Smooth RK2-integrated nonlinear inverted pendulum starting straight down ($\theta \approx \pi$). Agent must pump energy via continuous torque $u \in [-1, 1]$ and balance upright ($\theta = 0$) over 200-step episodes.
- **State / Action**: `Box(4,)` (`[cos θ, sin θ, θ̇/8, prev_u]`) · `Box(1,)` (`[-1, 1]`).
- **Reward**: Smooth upright score $\frac{1}{2}(1 + \cos\theta) - 0.002\dot{\theta}^2 - 0.04 u^2$ plus a `+0.35` balance bonus when upright and calm (max return `~245`).

---

## 5. MARL Switch & Coin Arena

> **Source**: [`src/rl_arena/envs/marl_arena/`](../src/rl_arena/envs/marl_arena/)  
> **Isolates**: Multi-agent non-stationarity, **partial observability**, asymmetric role specialization, and **CTDE (`MAPPO`, `QMIX`) vs. Independent Learners (`IQL`, `IPPO`)**.

- **Layout**: $7 \times 9$ cooperative arena with **3 agents**. Left courtyard holds 3 bronze coins (`+1` each) and two **Pressure Switches** (`SW-A`, `SW-B`) that unlock North/South **Vault Laser Gates**. Inside the right-side Golden Vault sit 6 Gold Coins (`+9` while a teammate holds a switch, `+6` otherwise) and a central Diamond (`+20` while switch held, `+14` otherwise), plus a `+25` full-vault clear bonus.
- **Observability Split**:
  - Per-agent local observation (`24-dim`): Only senses teammates within **Manhattan radius $\le 2$**—a switch-holder cannot locally observe teammates raiding the vault!
  - Global State (`44-dim`): Unmasked arena state provided strictly to centralized critics/mixers during training (`MAPPO`, `QMIX`) and discarded at execution.
