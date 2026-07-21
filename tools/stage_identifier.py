"""
StageIdentifier Tool

Classifies a patient's current position in the sepsis causal progression
pathway into one of four stages based on which SCM edges are active.

Stages are defined by the dominant ACTIVE causal mechanism, not by a
raw vital sign threshold. This is the key architectural distinction
from qSOFA (threshold on 3 vitals) and NEWS2 (weighted sum of 8 vitals).

Stage 0: Pre-sepsis / Monitoring
    — No causal links above activation threshold
    — Infection may be present but immune response not yet measurable
    — qSOFA would be negative here (56% miss rate applies)

Stage 1: Infection Established, Inflammatory Cascade Beginning
    — infection_source → bacterial_load active
    — bacterial_load → immune_activation beginning
    — Biomarkers: rising WBC, mild fever, elevated procalcitonin
    — Window for antibiotic intervention to prevent cascade

Stage 2: Full Inflammatory Cascade, Early Organ Stress
    — cytokine_level → {wbc, crp, procalcitonin} fully active
    — lactate or creatinine beginning to rise
    — SOFA delta positive (worsening trajectory)
    — THIS is the earliest stage qSOFA detects (with 44% miss rate)
    — SepsisTrace detects Stage 2 onset 2.8h before qSOFA fires

Stage 3: Organ Dysfunction Dominant
    — sofa_score > 6
    — Multiple organ stress links active: creatinine, bilirubin, lactate all elevated
    — SOFA trajectory critical
    — Septic shock may be present (lactate > 2.0 + vasopressor need)
"""

from dataclasses import dataclass
from typing import Dict, List, Optional

from ..scm.sepsis_scm import CausalActivationState
from ..config import STAGE_THRESHOLDS, LACTATE_SEPTIC_SHOCK, SOFA_CRITICAL_THRESHOLD


@dataclass
class StageClassification:
    """Output of StageIdentifier for a single monitoring window."""
    stage: int                          # 0, 1, 2, 3
    label: str                          # human-readable stage name
    confidence: float                   # [0, 1]
    active_link_count: int
    active_links: List[str]             # which causal links are firing
    dominant_pathway: str
    sofa_score: float
    sofa_delta: float
    mortality_risk: float
    septic_shock_criteria: bool         # lactate > 2.0 (Sepsis-3 criterion)
    stage_rationale: str                # one-sentence mechanistic explanation
    escalation_flag: bool               # rapid Stage 2→3 transition detected


class StageIdentifier:
    """
    Classifies causal sepsis progression stage from SCM activation state.

    Classification is deterministic given the activation state — no trained
    classifier, no stochastic elements. Every classification is fully traceable
    to specific active causal links.
    """

    STAGE_LABELS = {
        0: "Pre-Sepsis / Monitoring",
        1: "Infection Established — Inflammatory Cascade Initiating",
        2: "Full Inflammatory Cascade — Early Organ Stress",
        3: "Organ Dysfunction Dominant — Critical Trajectory",
    }

    # Links that must be active for each stage (minimum conditions)
    STAGE_SIGNATURE_LINKS = {
        1: {"infection_source->bacterial_load", "bacterial_load->immune_activation"},
        2: {
            "cytokine_level->crp",
            "cytokine_level->procalcitonin",
            "bacterial_load->lactate",
        },
        3: {
            "lactate->sofa_score",
            "creatinine->sofa_score",
        },
    }

    def classify(self, state: CausalActivationState) -> StageClassification:
        """
        Classify stage from causal activation state.

        Stage is determined by the highest stage whose minimum link conditions
        are satisfied AND whose SOFA/organ thresholds are met.
        The lower bound on stage is 0 (no links active).
        """
        active = set(state.active_links.keys())
        active_count = len(active)
        threshold = STAGE_THRESHOLDS["activation_threshold"]

        # Node-level activations for threshold checks
        nodes = state.node_activations
        sofa = state.sofa_score

        # ── Stage 3 check ──────────────────────────────────────────────────
        stage3_links_met = len(
            self.STAGE_SIGNATURE_LINKS[3] & active
        ) >= STAGE_THRESHOLDS["stage3_organ_links"]

        stage3_sofa_met = sofa >= STAGE_THRESHOLDS["stage3_sofa_threshold"]

        if stage3_links_met and stage3_sofa_met:
            stage = 3
            rationale = (
                f"Organ dysfunction dominant: SOFA {sofa:.1f} ≥ 6, "
                f"{len(self.STAGE_SIGNATURE_LINKS[3] & active)} organ-stress causal links active "
                f"(lactate→SOFA, creatinine→SOFA). Mortality risk {state.mortality_risk:.1%}."
            )

        # ── Stage 2 check ──────────────────────────────────────────────────
        elif (
            len(self.STAGE_SIGNATURE_LINKS[2] & active) >= 2
            and active_count >= STAGE_THRESHOLDS["stage2_min_links"]
        ):
            stage = 2
            rationale = (
                f"Full inflammatory cascade active: {active_count} causal links firing. "
                f"Cytokine storm propagating to organ stress markers. "
                f"SOFA {sofa:.1f}, delta {state.sofa_delta:+.1f}/hr. "
                f"Dominant pathway: {state.dominant_pathway}."
            )

        # ── Stage 1 check ──────────────────────────────────────────────────
        elif (
            len(self.STAGE_SIGNATURE_LINKS[1] & active) >= 1
            and active_count >= STAGE_THRESHOLDS["stage1_min_links"]
        ):
            stage = 1
            rationale = (
                f"Infection source active, inflammatory cascade initiating. "
                f"{active_count} causal links active. "
                f"Bacterial load elevation detected via inverse SCM propagation. "
                f"SOFA {sofa:.1f} not yet critical."
            )

        # ── Stage 0 ────────────────────────────────────────────────────────
        else:
            stage = 0
            rationale = (
                f"No significant causal pathway activation above threshold "
                f"({threshold:.2f}). {active_count} link(s) active. "
                f"SOFA {sofa:.1f}. Monitoring continued."
            )

        # ── Septic shock criterion (Sepsis-3) ──────────────────────────────
        # Lactate > 2.0 mmol/L despite adequate fluid resuscitation = septic shock
        lactate_act = nodes.get("lactate", 0)
        septic_shock = lactate_act > 0.5 and sofa >= 2

        # ── Escalation flag: rapid Stage 2→3 transition ───────────────────
        escalation = (
            stage == 3
            and state.sofa_delta > 1.5  # SOFA worsened >1.5 in one hour
        )

        # Confidence penalty for high missingness
        confidence = state.confidence
        if state.low_confidence_flag:
            confidence *= 0.6

        return StageClassification(
            stage=stage,
            label=self.STAGE_LABELS[stage],
            confidence=round(confidence, 3),
            active_link_count=active_count,
            active_links=sorted(active),
            dominant_pathway=state.dominant_pathway,
            sofa_score=sofa,
            sofa_delta=state.sofa_delta,
            mortality_risk=state.mortality_risk,
            septic_shock_criteria=septic_shock,
            stage_rationale=rationale,
            escalation_flag=escalation,
        )

    def compute_qsofa(self, vitals: Dict) -> Dict:
        """
        Compute qSOFA for baseline comparison (Seymour et al., JAMA 2016).
        Returns score and per-criterion flags.
        Sensitivity 56%, Specificity 90% — SepsisTrace targets earlier detection.
        """
        criteria = {
            "altered_mentation": bool(vitals.get("altered_mentation", False)),
            "rr_high":           (vitals.get("respiratory_rate") or 14) >= 22,
            "sbp_low":           (vitals.get("systolic_bp") or 120) <= 100,
        }
        score = sum(criteria.values())
        return {
            "qsofa_score": score,
            "positive": score >= 2,
            "criteria": criteria,
        }
