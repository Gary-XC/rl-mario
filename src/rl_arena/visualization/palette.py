"""Single source of truth for algorithm visual identity across videos, HUDs, and charts."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class AlgoStyle:
    id: str
    name: str
    short_name: str
    paradigm: str
    color: str
    marker: str = "o"
    linestyle: str = "-"


ALGO_STYLES: dict[str, AlgoStyle] = {
    # Tabular / Classical
    "q_learning": AlgoStyle("q_learning", "Q-Learning", "Q-Learn", "Tabular", "#94A3B8", "s", "--"),
    "sarsa": AlgoStyle("sarsa", "SARSA", "SARSA", "Tabular", "#64748B", "^", "--"),
    "expected_sarsa": AlgoStyle("expected_sarsa", "Expected SARSA", "Exp-SARSA", "Tabular", "#CBD5E1", "v", ":"),
    "tile_q": AlgoStyle("tile_q", "Tile-Coded Q", "Tile-Q", "Linear Tabular", "#94A3B8", "s", "--"),
    "dyna_q": AlgoStyle("dyna_q", "Dyna-Q", "Dyna-Q", "Model-Based (Tab)", "#2DD4BF", "D", "-."),
    "dyna_q_plus": AlgoStyle("dyna_q_plus", "Dyna-Q+", "Dyna-Q+", "Model-Based (Tab)", "#14B8A6", "d", "-."),
    # Deep Value-Based
    "dqn": AlgoStyle("dqn", "DQN", "DQN", "Deep Value", "#38BDF8", "o", "-"),
    "rainbow_lite": AlgoStyle("rainbow_lite", "Rainbow-lite", "Rainbow", "Deep Value", "#3B82F6", "p", "-"),
    # Policy Gradient
    "reinforce": AlgoStyle("reinforce", "REINFORCE", "REINFORCE", "Policy Gradient", "#FBBF24", "x", ":"),
    # Actor-Critic
    "a2c": AlgoStyle("a2c", "A2C", "A2C", "Actor-Critic", "#FB923C", "^", "-."),
    "ppo": AlgoStyle("ppo", "PPO", "PPO", "Actor-Critic", "#22C55E", "o", "-"),
    "sac": AlgoStyle("sac", "SAC", "SAC", "Max-Ent AC", "#A855F7", "D", "-"),
    # Deep Model-Based
    "pets_mpc": AlgoStyle("pets_mpc", "PETS-MPC", "PETS-MPC", "Model-Based", "#EC4899", "h", "-"),
    "dreamer_lite": AlgoStyle("dreamer_lite", "Dreamer-lite", "Dreamer", "Model-Based", "#F43F5E", "H", "-"),
    # Custom & Alternative ("etc.")
    "es": AlgoStyle("es", "OpenAI-ES", "ES", "Evolutionary", "#EAB308", "v", "--"),
    "dreamcurio_ppo": AlgoStyle("dreamcurio_ppo", "DreamCurio-PPO", "DreamCurio", "Custom Hybrid", "#00F5D4", "*", "-"),
    # Ablation variants of DreamCurio-PPO
    "ppo_rnd": AlgoStyle("ppo_rnd", "PPO + RND", "PPO+RND", "Ablation", "#06B6D4", "s", "-."),
    "ppo_imagination": AlgoStyle("ppo_imagination", "PPO + Imagination", "PPO+Imag", "Ablation", "#F472B6", "^", "--"),
    # Multi-Agent RL
    "iql": AlgoStyle("iql", "IQL", "IQL", "MARL (Indep)", "#94A3B8", "s", "--"),
    "ippo": AlgoStyle("ippo", "IPPO", "IPPO", "MARL (Indep)", "#FB923C", "^", "-."),
    "mappo": AlgoStyle("mappo", "MAPPO", "MAPPO", "MARL (CTDE)", "#22C55E", "*", "-"),
    "qmix": AlgoStyle("qmix", "QMIX", "QMIX", "MARL (CTDE)", "#A855F7", "D", "-"),
}


def hex_to_rgb(hex_color: str) -> tuple[int, int, int]:
    """Convert #RRGGBB hex color to (R, G, B) tuple."""
    h = hex_color.lstrip("#")
    return (int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16))


def get_style(algo_id: str) -> AlgoStyle:
    if algo_id in ALGO_STYLES:
        return ALGO_STYLES[algo_id]
    return AlgoStyle(algo_id, algo_id.upper(), algo_id[:10], "Other", "#E2E8F0")
