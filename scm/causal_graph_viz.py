"""
Causal Graph Visualization with Activation Coloring.

Generates DOT notation and ASCII art of the SepsisTrace SCM with:
- Active edges highlighted (color / weight proportional to activation strength)
- Node activation levels shown as fill intensity
- Stage overlays showing which nodes belong to each stage
- Counterfactual path highlighting (which edges the intervention targets)

Output formats:
1. DOT string (pipe to graphviz dot for PNG/SVG)
2. Rich terminal ASCII art (no external dependency)
3. JSON graph state (for web dashboard)
"""

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

from ..config import CAUSAL_EFFECT_SIZES, STAGE_THRESHOLDS


# Terminal color codes for Rich-free ASCII visualization
COLORS = {
    "red":    "\033[91m",
    "yellow": "\033[93m",
    "green":  "\033[92m",
    "blue":   "\033[94m",
    "gray":   "\033[90m",
    "bold":   "\033[1m",
    "reset":  "\033[0m",
}


def _activation_to_color(activation: float) -> str:
    if activation > 0.7:
        return "red"
    elif activation > 0.4:
        return "yellow"
    elif activation > 0.1:
        return "green"
    return "gray"


def _activation_to_dot_color(activation: float) -> str:
    if activation > 0.7:
        return "#FF4444"
    elif activation > 0.4:
        return "#FFA500"
    elif activation > 0.1:
        return "#44BB44"
    return "#AAAAAA"


def _activation_to_width(activation: float) -> float:
    return 1.0 + activation * 4.0


class CausalGraphVisualizer:
    """
    Generates visual representations of the active causal state.
    """

    # Node groupings by biological layer
    LAYER_GROUPS = {
        "infection":     ["infection_source", "bacterial_load"],
        "immune":        ["immune_activation", "cytokine_level"],
        "inflammatory":  ["wbc", "crp", "procalcitonin"],
        "organ_stress":  ["lactate", "creatinine", "bilirubin"],
        "outcome":       ["sofa_score", "mortality_risk"],
    }

    def generate_dot(
        self,
        node_activations: Dict[str, float],
        active_links: Dict[str, float],
        stage: int,
        intervention_target_link: Optional[str] = None,
        title: str = "SepsisTrace Causal Activation State",
    ) -> str:
        """
        Generate Graphviz DOT notation with activation coloring.
        Pipe to: echo '<dot>' | dot -Tpng -o graph.png
        """
        lines = [
            f'digraph SepsisTrace {{',
            f'  label="{title}";',
            f'  labelloc=t; fontsize=14; fontname="Helvetica";',
            f'  rankdir=TB;',
            f'  node [shape=box, style=filled, fontname="Helvetica", fontsize=11];',
            f'  edge [fontname="Helvetica", fontsize=9];',
            f'',
        ]

        # Subgraphs by layer (enforces visual hierarchy)
        for layer, nodes in self.LAYER_GROUPS.items():
            lines.append(f'  subgraph cluster_{layer} {{')
            lines.append(f'    label="{layer.replace("_", " ").title()}"; style=dotted;')
            for node in nodes:
                act = node_activations.get(node, 0.0)
                color = _activation_to_dot_color(act)
                font_color = "white" if act > 0.4 else "black"
                label = f'{node}\\n{act:.2f}'
                lines.append(
                    f'    "{node}" [label="{label}", fillcolor="{color}", '
                    f'fontcolor="{font_color}"];'
                )
            lines.append(f'  }}')
            lines.append('')

        # Edges
        for (src, tgt), weight in CAUSAL_EFFECT_SIZES.items():
            link_key = f"{src}->{tgt}"
            activation = active_links.get(link_key, 0.0)
            edge_color = _activation_to_dot_color(activation)
            edge_width = _activation_to_width(activation)
            is_active = link_key in active_links
            is_target = link_key == intervention_target_link

            style = "solid" if is_active else "dashed"
            if is_target:
                edge_color = "#0000FF"
                edge_width = 4.0
                style = "bold"

            lines.append(
                f'  "{src}" -> "{tgt}" '
                f'[label="{weight:.2f}", color="{edge_color}", '
                f'penwidth={edge_width:.1f}, style="{style}"];'
            )

        # Legend
        lines += [
            '',
            '  subgraph cluster_legend {',
            '    label="Legend"; style=filled; fillcolor="#F5F5F5";',
            f'    stage_label [label="Stage {stage}", shape=diamond, '
            f'fillcolor="{["#44BB44","#FFA500","#FF8C00","#FF0000"][stage]}", fontcolor=white];',
            '    active_edge [label="Active edge", shape=none];',
            '    inactive_edge [label="Inactive edge", shape=none];',
            '  }',
            '}',
        ]

        return "\n".join(lines)

    def generate_ascii(
        self,
        node_activations: Dict[str, float],
        active_links: Dict[str, float],
        stage: int,
        sofa: float,
        mortality_risk: float,
        patient_id: str = "",
    ) -> str:
        """
        Rich terminal ASCII visualization of causal activation state.
        Works without graphviz or external dependencies.
        """
        c = COLORS

        def node_str(name: str, width: int = 20) -> str:
            act = node_activations.get(name, 0.0)
            color = c[_activation_to_color(act)]
            bar = "█" * int(act * 8)
            label = f"{name[:14]:<14} {act:.2f} {bar}"
            return f"{color}{label:<{width}}{c['reset']}"

        def edge_str(src: str, tgt: str) -> str:
            key = f"{src}->{tgt}"
            act = active_links.get(key, 0.0)
            is_active = key in active_links
            arrow = "═══►" if is_active else "───►"
            weight = CAUSAL_EFFECT_SIZES.get((src, tgt), 0)
            color = c[_activation_to_color(act)] if is_active else c["gray"]
            return f"{color}{arrow}({weight:.2f}){c['reset']}"

        stage_colors = ["green", "yellow", "red", "red"]
        sc = c[stage_colors[stage]]

        lines = [
            f"{c['bold']}{'='*72}{c['reset']}",
            f"{c['bold']} SepsisTrace — Causal Activation Map | Patient {patient_id}{c['reset']}",
            f"{sc}{c['bold']} STAGE {stage} | SOFA {sofa:.1f} | Mortality {mortality_risk:.1%}{c['reset']}",
            f"{c['bold']}{'='*72}{c['reset']}",
            "",
            f"  INFECTION LAYER",
            f"  {node_str('infection_source')}",
            f"      {edge_str('infection_source', 'bacterial_load')}",
            f"  {node_str('bacterial_load')}",
            f"      ├─{edge_str('bacterial_load', 'immune_activation')}─► IMMUNE",
            f"      └─{edge_str('bacterial_load', 'lactate')}──────────► ORGAN (direct)",
            "",
            f"  IMMUNE LAYER",
            f"  {node_str('immune_activation')}",
            f"      {edge_str('immune_activation', 'cytokine_level')}",
            f"  {node_str('cytokine_level')}",
            f"      ├─{edge_str('cytokine_level', 'wbc')}",
            f"      ├─{edge_str('cytokine_level', 'crp')}",
            f"      ├─{edge_str('cytokine_level', 'procalcitonin')}",
            f"      ├─{edge_str('cytokine_level', 'creatinine')}",
            f"      └─{edge_str('cytokine_level', 'bilirubin')}",
            "",
            f"  INFLAMMATORY MARKERS          ORGAN STRESS",
            f"  {node_str('wbc')}             {node_str('lactate')}",
            f"  {node_str('crp')}             {node_str('creatinine')}",
            f"  {node_str('procalcitonin')}   {node_str('bilirubin')}",
            "",
            f"  OUTCOME LAYER",
            f"  {node_str('sofa_score')}",
            f"      {edge_str('sofa_score', 'mortality_risk')}",
            f"  {node_str('mortality_risk')}",
            "",
            f"  ACTIVE LINKS ({len(active_links)}):",
        ]

        for link, strength in sorted(active_links.items(), key=lambda x: -x[1])[:6]:
            color = c[_activation_to_color(strength)]
            lines.append(f"    {color}{link:<45} {strength:.3f}{c['reset']}")

        lines.append(f"{c['bold']}{'='*72}{c['reset']}")
        return "\n".join(lines)

    def generate_json_state(
        self,
        node_activations: Dict[str, float],
        active_links: Dict[str, float],
        inactive_links: Dict[str, float],
        stage: int,
        sofa: float,
        mortality_risk: float,
    ) -> Dict:
        """
        JSON graph state for web dashboard rendering.
        Compatible with vis.js / D3.js / Cytoscape.js network formats.
        """
        nodes = []
        for node, act in node_activations.items():
            nodes.append({
                "id": node,
                "label": node.replace("_", "\n"),
                "activation": round(act, 3),
                "color": _activation_to_dot_color(act),
                "size": 20 + int(act * 30),
                "layer": self._get_layer(node),
            })

        edges = []
        all_links = {**active_links, **inactive_links}
        for (src, tgt), weight in CAUSAL_EFFECT_SIZES.items():
            key = f"{src}->{tgt}"
            activation = all_links.get(key, 0.0)
            is_active = key in active_links
            edges.append({
                "from": src,
                "to": tgt,
                "weight": weight,
                "activation": round(activation, 3),
                "active": is_active,
                "color": _activation_to_dot_color(activation) if is_active else "#DDDDDD",
                "width": round(_activation_to_width(activation), 1),
                "label": f"{weight:.2f}",
            })

        return {
            "nodes": nodes,
            "edges": edges,
            "stage": stage,
            "sofa": sofa,
            "mortality_risk": round(mortality_risk, 3),
            "active_link_count": len(active_links),
            "total_links": len(CAUSAL_EFFECT_SIZES),
        }

    def _get_layer(self, node: str) -> str:
        for layer, nodes in self.LAYER_GROUPS.items():
            if node in nodes:
                return layer
        return "unknown"
