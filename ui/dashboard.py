"""
Real-time Rich Terminal Dashboard.

Live-updating terminal UI showing causal graph activation as it evolves
across hourly monitoring windows. Built on Rich's Live display.

Shows simultaneously:
- Per-patient causal graph with activation bars
- Stage history timeline (ASCII Gantt)
- Active link strength table (sorted by activation)
- Bayesian query results with CI bars
- Alert panel (escalation / driver shift)
- qSOFA comparison (SepsisTrace vs baseline)
- Intervention recommendation
"""

import time
import sys
from typing import Dict, List, Optional

try:
    from rich.console import Console
    from rich.layout import Layout
    from rich.live import Live
    from rich.table import Table
    from rich.panel import Panel
    from rich.progress import BarColumn, Progress, TextColumn
    from rich.text import Text
    from rich.columns import Columns
    from rich.rule import Rule
    from rich import box
    RICH_AVAILABLE = True
except ImportError:
    RICH_AVAILABLE = False

from ..config import CAUSAL_EFFECT_SIZES, STAGE_THRESHOLDS


STAGE_STYLES = {0: "green", 1: "yellow", 2: "dark_orange", 3: "bold red"}
STAGE_ICONS  = {0: "○", 1: "◔", 2: "◑", 3: "●"}


class SepsisTraceDashboard:
    """
    Rich-based terminal dashboard for real-time causal monitoring.

    Usage:
        dashboard = SepsisTraceDashboard()
        with dashboard.live():
            for window_result in agent.stream(patient_id, vitals_stream):
                dashboard.update(patient_id, window_result)
    """

    def __init__(self, n_patients: int = 3):
        self.console = Console() if RICH_AVAILABLE else None
        self._patient_histories: Dict[str, List[Dict]] = {}
        self._live = None
        self._n_patients = n_patients

    def update(self, patient_id: str, result: Dict):
        """Push new window result to dashboard."""
        if patient_id not in self._patient_histories:
            self._patient_histories[patient_id] = []
        self._patient_histories[patient_id].append(result)

        if self._live and RICH_AVAILABLE:
            self._live.update(self._render_all())
        elif not RICH_AVAILABLE:
            self._print_plain(patient_id, result)

    def live(self):
        """Context manager for live updating."""
        if not RICH_AVAILABLE:
            return _NoOpContext()
        self._live = Live(
            self._render_all(),
            console=self.console,
            refresh_per_second=2,
            screen=False,
        )
        return self._live

    def _render_all(self):
        """Render full dashboard layout."""
        if not RICH_AVAILABLE:
            return ""

        panels = []
        for pid, history in list(self._patient_histories.items())[:self._n_patients]:
            if history:
                panels.append(self._render_patient_panel(pid, history))

        if not panels:
            return Panel("Waiting for patient data...", title="SepsisTrace Dashboard")

        if len(panels) == 1:
            return panels[0]

        layout = Layout()
        layout.split_column(*[Layout(p) for p in panels])
        return layout

    def _render_patient_panel(self, patient_id: str, history: List[Dict]) -> Panel:
        """Render one patient's monitoring panel."""
        latest = history[-1]
        sc   = latest.get("stage_classification", {})
        plan = latest.get("intervention_plan", {})
        bq   = latest.get("bayesian_queries", {})
        temp = latest.get("temporal_report", {})
        shap = latest.get("causal_shap", {})
        hte  = latest.get("hte", {})
        cf   = latest.get("counterfactual", {})

        stage   = sc.get("stage", 0)
        sofa    = sc.get("sofa_score", 0)
        mort    = sc.get("mortality_risk", 0)
        urgency = plan.get("urgency", "MONITOR")
        active  = sc.get("active_links", [])
        dom_path = sc.get("dominant_pathway", "")

        style  = STAGE_STYLES.get(stage, "white")
        icon   = STAGE_ICONS.get(stage, "?")
        u_style = {"MONITOR": "green", "ROUTINE": "blue", "URGENT": "yellow", "IMMEDIATE": "bold red"}.get(urgency, "white")

        layout = Layout()
        layout.split_row(
            Layout(name="left",  ratio=2),
            Layout(name="right", ratio=3),
        )

        # ── Left: Stage + Vitals ──────────────────────────────────────────
        left_table = Table(show_header=False, box=box.SIMPLE, padding=(0, 1))
        left_table.add_column(style="bold cyan", width=18)
        left_table.add_column()

        left_table.add_row("Stage", Text(f"{icon} {stage} — {sc.get('label', '')[:30]}", style=style))
        left_table.add_row("Urgency", Text(urgency, style=u_style))
        left_table.add_row("SOFA", f"{sofa:.1f} ({sc.get('sofa_delta', 0):+.1f}/hr)")
        left_table.add_row("Mortality", f"{mort:.1%}")
        left_table.add_row("Pathway", dom_path)
        left_table.add_row("Active links", str(sc.get("active_link_count", 0)))

        if sc.get("septic_shock_criteria"):
            left_table.add_row(Text("⚠ SHOCK", style="bold red"), "Sepsis-3 criteria met")

        # Stage history mini-timeline
        timeline = self._render_stage_timeline(history)
        left_table.add_row("History", timeline)

        layout["left"].update(Panel(left_table, title=f"Patient {patient_id}", border_style=style))

        # ── Right: Causal + Bayesian + Recommendation ─────────────────────
        right_layout = Layout()
        right_layout.split_column(
            Layout(name="top",    ratio=2),
            Layout(name="bottom", ratio=3),
        )

        # Top: Causal activation bars
        act_table = Table(title="Causal Activation", box=box.SIMPLE, show_lines=False)
        act_table.add_column("Node", style="cyan", width=20)
        act_table.add_column("Activation", width=30)
        act_table.add_column("Value", justify="right", width=6)

        node_acts = latest.get("activation_state", {}).get("node_activations", {})
        for node, act in sorted(node_acts.items(), key=lambda x: -x[1])[:6]:
            bar_len = int(act * 20)
            bar_color = "red" if act > 0.7 else "yellow" if act > 0.4 else "green"
            bar = Text("█" * bar_len + "░" * (20 - bar_len), style=bar_color)
            act_table.add_row(node[:18], bar, f"{act:.3f}")

        # Bayesian queries
        bq_text = ""
        if bq:
            for qname, qdata in bq.items():
                mean = qdata.get("mean", 0)
                ci = qdata.get("ci_95", [0, 0])
                p = qdata.get("p_active", 0)
                bq_text += f"{qname[:20]}: {mean:.3f} [{ci[0]:.2f}–{ci[1]:.2f}] P={p:.2f}\n"

        # Causal SHAP
        shap_text = ""
        if shap:
            for feat, val in list(shap.items())[:3]:
                arrow = "↑" if val > 0 else "↓"
                shap_text += f"  {feat[:18]:<18} {arrow} {abs(val):.3f}\n"

        top_content = Table.grid(padding=0)
        top_content.add_column()
        top_content.add_row(act_table)
        if bq_text:
            top_content.add_row(Panel(bq_text.strip(), title="Bayesian Queries", border_style="blue", padding=(0,1)))
        if shap_text:
            top_content.add_row(Panel(shap_text.strip(), title="Causal SHAP", border_style="magenta", padding=(0,1)))

        right_layout["top"].update(top_content)

        # Bottom: Recommendation + Alert
        bottom_content = Table.grid(padding=0)
        bottom_content.add_column()

        # Intervention
        mech = plan.get("mechanism", "")[:200]
        sofa_red = plan.get("expected_sofa_reduction", 0)
        mort_ben = plan.get("expected_mortality_benefit_pct", 0)
        plan_text = (
            f"Target: {plan.get('target_causal_link', '')}\n"
            f"Mechanism: {mech}\n"
            f"Expected SOFA reduction: {sofa_red:.2f} | Mortality benefit: {mort_ben:.1f}%"
        )
        bottom_content.add_row(Panel(plan_text, title=f"[{u_style}]{urgency}[/{u_style}] — {plan.get('primary_intervention','').upper()}", border_style=u_style, padding=(0,1)))

        # Counterfactual
        if cf and isinstance(cf.get("mortality_benefit"), dict):
            mb = cf["mortality_benefit"]
            cf_text = (
                f"{cf.get('hours_earlier', 0):.1f}h earlier → "
                f"SOFA reduction {cf.get('sofa_reduction', {}).get('mean', 0):.2f} "
                f"[{cf.get('sofa_reduction', {}).get('ci_lower_95', 0):.2f}–"
                f"{cf.get('sofa_reduction', {}).get('ci_upper_95', 0):.2f}] | "
                f"Mortality benefit {mb.get('mean', 0):.1%} [{mb.get('ci_lower_95', 0):.1%}–{mb.get('ci_upper_95', 0):.1%}]"
            )
            bottom_content.add_row(Panel(cf_text, title="Counterfactual (Bayesian)", border_style="cyan", padding=(0,1)))

        # Escalation alert
        if latest.get("escalation_alert"):
            alert_msg = latest.get("alert_message", "")
            bottom_content.add_row(Panel(
                Text(alert_msg, style="bold red"),
                title="⚠ ESCALATION ALERT", border_style="red", padding=(0,1)
            ))

        # Temporal trajectory
        if temp and temp.get("has_prior_state") and temp.get("delta"):
            delta = temp["delta"]
            trend = temp.get("trajectory_trend", "unknown")
            trend_style = {"deteriorating": "red", "stable": "yellow", "improving": "green"}.get(trend, "white")
            temp_text = (
                f"Trend: [{trend_style}]{trend}[/{trend_style}] | "
                f"Windows: {temp.get('windows_monitored', 1)} | "
                f"SOFA Δ: {delta.get('sofa_delta', 0):+.2f}"
            )
            if delta.get("dominant_pathway_changed"):
                temp_text += f" | DRIVER SHIFT: {delta.get('previous_dominant')} → {delta.get('current_dominant')}"
            bottom_content.add_row(Panel(temp_text, title="Temporal Trajectory", border_style="blue", padding=(0,1)))

        right_layout["bottom"].update(bottom_content)
        layout["right"].update(right_layout)

        return Panel(layout, title=f"SepsisTrace | {patient_id} | Window {latest.get('stage_classification',{}).get('sofa_score', 0):.0f} SOFA", border_style=style)

    def _render_stage_timeline(self, history: List[Dict]) -> str:
        """ASCII stage timeline for last 12 windows."""
        icons = {0: "○", 1: "◔", 2: "◑", 3: "●"}
        last12 = history[-12:]
        timeline = ""
        for h in last12:
            s = h.get("stage_classification", {}).get("stage", 0)
            timeline += icons.get(s, "?")
        return timeline

    def print_window_plain(self, patient_id: str, result: Dict):
        """Non-Rich fallback output."""
        sc = result.get("stage_classification", {})
        plan = result.get("intervention_plan", {})
        print(f"\n{'='*60}")
        print(f"Patient {patient_id} | Stage {sc.get('stage',0)} | SOFA {sc.get('sofa_score',0):.1f}")
        print(f"Urgency: {plan.get('urgency','?')} | {plan.get('primary_intervention','?').upper()}")
        print(f"Dominant pathway: {sc.get('dominant_pathway','')}")
        print(f"Mortality risk: {sc.get('mortality_risk',0):.1%}")
        narr = result.get("clinical_narrative", "")
        if narr:
            print(f"\nNarrative:\n{narr[:500]}")
        if result.get("escalation_alert"):
            print(f"\n!!! ALERT: {result.get('alert_message','')}")

    def _print_plain(self, patient_id: str, result: Dict):
        self.print_window_plain(patient_id, result)


class _NoOpContext:
    def __enter__(self): return self
    def __exit__(self, *a): pass
    def update(self, *a): pass
