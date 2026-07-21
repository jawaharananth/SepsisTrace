"""
TemporalTracker Tool

Computes the causal delta between consecutive monitoring windows and detects
dominant driver shifts — the capability that makes SepsisTrace longitudinal
rather than point-in-time.

The core insight: a patient whose SOFA is 6 in two consecutive windows may be
"stable" or "deceptively stable before rapid deterioration" — the raw number
cannot distinguish these. The causal delta CAN: if the cytokine→organ_stress
links are strengthening while bacterial_load links weaken, the patient is
entering a self-sustaining organ failure phase where the downstream cascade
is now partially independent of the bacterial driver. This transition requires
a different clinical response than "stable SOFA = no action."

This mirrors the clinical reasoning of experienced ICU clinicians who
"look at the trend, not just the number" — but formalized as measurable
changes in causal activation vectors.
"""

import numpy as np
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

from ..scm.sepsis_scm import CausalActivationState
from ..memory.causal_memory import CausalMemoryStore, CausalDelta
from ..tools.stage_identifier import StageClassification
from ..config import STAGE_THRESHOLDS


@dataclass
class TemporalReport:
    """Full output of TemporalTracker for one monitoring window."""
    patient_id: str
    window_id: int

    # Delta
    delta: Optional[CausalDelta]
    has_prior_state: bool

    # Escalation alerts
    escalation_alert: bool
    alert_type: str             # "driver_shift" | "sofa_acceleration" | "stage_jump" | ""
    alert_message: str

    # Pathway evolution narrative (plain text for LLM context)
    evolution_narrative: str

    # Similar historical cases (for few-shot LLM context)
    similar_cases: List[Dict]

    # Trajectory summary
    windows_monitored: int
    trajectory_trend: str       # "deteriorating" | "stable" | "improving" | "unknown"


class TemporalTracker:
    """
    Detects dominant driver shifts and generates pathway evolution narratives.

    At each window:
    1. Retrieve previous state from ChromaDB
    2. Compute causal delta (which links changed, by how much)
    3. Detect dominant driver shifts (inflammatory → organ failure etc.)
    4. Fire escalation alerts if shift magnitude exceeds threshold
    5. Generate evolution narrative for LLM context
    6. Store current state to ChromaDB
    """

    SHIFT_DESCRIPTIONS = {
        ("infection",    "inflammatory"):   "bacterial_load driving cytokine storm — inflammatory cascade now self-amplifying",
        ("infection",    "organ_failure"):  "RAPID ESCALATION: infection bypassing inflammatory phase → direct organ failure",
        ("inflammatory", "organ_failure"):  "cytokine storm transitioning to organ dysfunction — downstream cascade self-sustaining",
        ("inflammatory", "infection"):      "inflammatory markers declining relative to bacterial indicators — source control may be insufficient",
        ("organ_failure","inflammatory"):   "organ stress outpacing inflammatory markers — possible late-stage sepsis phenotype",
        ("organ_failure","infection"):      "organ failure persisting with low bacterial markers — post-septic organ dysfunction",
    }

    def __init__(self, memory_store: CausalMemoryStore):
        self.memory = memory_store

    def track(
        self,
        current_state: CausalActivationState,
        stage_classification: StageClassification,
    ) -> TemporalReport:
        """
        Full temporal tracking for one monitoring window.
        Retrieves prior state, computes delta, stores current state, returns report.
        """
        # Retrieve previous state
        prior = self.memory.get_previous_state(
            current_state.patient_id, current_state.window_id
        )

        has_prior = prior is not None
        delta = None
        escalation_alert = False
        alert_type = ""
        alert_message = ""

        if has_prior:
            delta = self._compute_delta(prior, current_state, stage_classification)
            escalation_alert, alert_type, alert_message = self._evaluate_escalation(delta)

        # Similar historical cases
        similar = self.memory.find_similar_cases(current_state, n_results=2)

        # Evolution narrative
        trajectory = self._get_trajectory(current_state.patient_id)
        narrative = self._build_narrative(
            current_state, stage_classification, delta, trajectory
        )

        # Trajectory trend
        trend = "unknown"
        if len(trajectory) >= 3:
            recent_sofas = [t.get("sofa_score", 0) for t in trajectory[-3:]]
            deltas = [recent_sofas[i+1] - recent_sofas[i] for i in range(len(recent_sofas)-1)]
            mean_delta = np.mean(deltas)
            if mean_delta > 0.5:
                trend = "deteriorating"
            elif mean_delta < -0.5:
                trend = "improving"
            else:
                trend = "stable"

        # Store current state
        self.memory.store(current_state)

        return TemporalReport(
            patient_id=current_state.patient_id,
            window_id=current_state.window_id,
            delta=delta,
            has_prior_state=has_prior,
            escalation_alert=escalation_alert,
            alert_type=alert_type,
            alert_message=alert_message,
            evolution_narrative=narrative,
            similar_cases=similar,
            windows_monitored=len(trajectory) + 1,
            trajectory_trend=trend,
        )

    def _compute_delta(
        self,
        prior: Dict,
        current: CausalActivationState,
        sc: StageClassification,
    ) -> CausalDelta:
        """
        Compute element-wise causal activation delta between windows.
        """
        prior_active = set(prior.get("active_links", {}).keys())
        curr_active = set(current.active_links.keys())

        newly_active   = sorted(curr_active - prior_active)
        newly_inactive = sorted(prior_active - curr_active)

        # Strength changes for links active in both windows
        prior_strengths = prior.get("active_links", {})
        curr_strengths  = current.active_links
        both_active = curr_active & prior_active

        strengthened = {}
        weakened = {}
        for link in both_active:
            delta_s = curr_strengths.get(link, 0) - prior_strengths.get(link, 0)
            if delta_s > 0.05:
                strengthened[link] = round(delta_s, 3)
            elif delta_s < -0.05:
                weakened[link] = round(delta_s, 3)

        # Pathway shift
        prior_pathway = prior.get("dominant_pathway", "unknown")
        curr_pathway  = current.dominant_pathway
        pathway_changed = prior_pathway != curr_pathway

        # Stage change
        prior_stage = prior.get("stage", 0)
        curr_stage  = sc.stage
        stage_changed = prior_stage != curr_stage
        if curr_stage > prior_stage:
            stage_direction = "escalation"
        elif curr_stage < prior_stage:
            stage_direction = "improvement"
        else:
            stage_direction = "stable"

        # SOFA
        sofa_delta = current.sofa_score - prior.get("sofa_score", current.sofa_score)
        sofa_trend = "worsening" if sofa_delta > 0.3 else ("improving" if sofa_delta < -0.3 else "stable")

        # Total activation vector shift (L2 norm)
        prior_nodes = prior.get("node_activations", {})
        curr_nodes  = current.node_activations
        all_nodes = set(prior_nodes) | set(curr_nodes)
        activation_diff = np.array([
            curr_nodes.get(n, 0) - prior_nodes.get(n, 0)
            for n in sorted(all_nodes)
        ])
        total_delta = float(np.linalg.norm(activation_diff))

        escalation = (
            total_delta > STAGE_THRESHOLDS["escalation_delta"]
            or pathway_changed
            or stage_direction == "escalation"
        )

        return CausalDelta(
            patient_id=current.patient_id,
            from_window=prior.get("window_id", 0),
            to_window=current.window_id,
            time_delta_hours=1.0,
            newly_active_links=newly_active,
            newly_inactive_links=newly_inactive,
            strengthened_links=strengthened,
            weakened_links=weakened,
            dominant_pathway_changed=pathway_changed,
            previous_dominant=prior_pathway,
            current_dominant=curr_pathway,
            stage_changed=stage_changed,
            previous_stage=prior_stage,
            current_stage=curr_stage,
            stage_direction=stage_direction,
            sofa_delta=round(sofa_delta, 2),
            sofa_trend=sofa_trend,
            total_activation_delta=round(total_delta, 3),
            escalation_alert=escalation,
        )

    def _evaluate_escalation(self, delta: CausalDelta) -> Tuple[bool, str, str]:
        """Classify escalation type and generate alert message."""
        if not delta.escalation_alert:
            return False, "", ""

        if delta.stage_changed and delta.stage_direction == "escalation":
            msg = (
                f"STAGE ESCALATION: {delta.previous_stage} → {delta.current_stage}. "
                f"New active links: {', '.join(delta.newly_active_links[:3]) or 'none'}. "
                f"SOFA delta: {delta.sofa_delta:+.1f}."
            )
            return True, "stage_jump", msg

        if delta.dominant_pathway_changed:
            shift_key = (delta.previous_dominant, delta.current_dominant)
            description = self.SHIFT_DESCRIPTIONS.get(
                shift_key, f"{delta.previous_dominant} → {delta.current_dominant}"
            )
            msg = (
                f"DOMINANT DRIVER SHIFT: {description}. "
                f"Activation delta magnitude: {delta.total_activation_delta:.3f}. "
                f"SOFA trend: {delta.sofa_trend}."
            )
            return True, "driver_shift", msg

        if delta.sofa_delta > 2.0:
            msg = (
                f"SOFA ACCELERATION: +{delta.sofa_delta:.1f} in 1 hour. "
                f"Strengthened links: {', '.join(delta.strengthened_links.keys())}."
            )
            return True, "sofa_acceleration", msg

        return True, "activation_shift", (
            f"Causal activation shift magnitude {delta.total_activation_delta:.3f} "
            f"exceeds escalation threshold {STAGE_THRESHOLDS['escalation_delta']}."
        )

    def _get_trajectory(self, patient_id: str) -> List[Dict]:
        return self.memory.get_patient_trajectory(patient_id, max_windows=24)

    def _build_narrative(
        self,
        state: CausalActivationState,
        sc: StageClassification,
        delta: Optional[CausalDelta],
        trajectory: List[Dict],
    ) -> str:
        """
        Build pathway evolution narrative for LLM context.
        This is structured text, not free generation — the LLM receives this
        as context and translates it into clinical language without inventing
        causal claims.
        """
        lines = [
            f"=== CAUSAL PATHWAY EVOLUTION — Patient {state.patient_id} ===",
            f"Window {state.window_id} | SOFA {state.sofa_score:.1f} | "
            f"Stage {sc.stage}: {sc.label}",
            f"Dominant pathway: {state.dominant_pathway}",
            f"Active causal links ({len(state.active_links)}): "
            f"{', '.join(sorted(state.active_links.keys())[:5])}",
            "",
        ]

        if delta:
            lines.append("--- Changes from previous window ---")
            if delta.newly_active_links:
                lines.append(f"Newly activated: {', '.join(delta.newly_active_links)}")
            if delta.newly_inactive_links:
                lines.append(f"Deactivated: {', '.join(delta.newly_inactive_links)}")
            if delta.strengthened_links:
                strengths = [f"{k} (+{v:.3f})" for k, v in delta.strengthened_links.items()]
                lines.append(f"Strengthening: {', '.join(strengths)}")
            if delta.weakened_links:
                weaks = [f"{k} ({v:.3f})" for k, v in delta.weakened_links.items()]
                lines.append(f"Weakening: {', '.join(weaks)}")
            if delta.dominant_pathway_changed:
                lines.append(
                    f"PATHWAY SHIFT: {delta.previous_dominant} → {delta.current_dominant}"
                )
            lines.append(f"SOFA delta: {delta.sofa_delta:+.2f} ({delta.sofa_trend})")
            lines.append("")

        if len(trajectory) >= 2:
            lines.append("--- Trajectory summary ---")
            recent = trajectory[-min(6, len(trajectory)):]
            for t in recent:
                lines.append(
                    f"  W{t.get('window_id', '?'):03d}: "
                    f"Stage {t.get('stage', '?')} | "
                    f"SOFA {t.get('sofa_score', 0):.1f} | "
                    f"{t.get('dominant_pathway', 'unknown')}"
                )

        return "\n".join(lines)
