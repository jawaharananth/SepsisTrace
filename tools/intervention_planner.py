"""
InterventionPlanner Tool

Generates counterfactual treatment recommendations grounded in do-calculus.

Every recommendation specifies:
1. Which causal link the intervention targets
2. Expected downstream effect on SOFA trajectory
3. Estimated mortality benefit (calibrated to Kumar et al. 2006)
4. Why the current treatment plan is insufficient given the causal stage

This is the capability that distinguishes SepsisTrace from alert systems:
not "this patient is high risk" but "the bacterial_load → immune_activation
link is the active driver; administering broad-spectrum antibiotics NOW
will reduce bacterial_load by ~47% over 6 hours, projected SOFA reduction
of 2.1 points, absolute mortality benefit ~16.3%."
"""

from dataclasses import dataclass, field
from typing import Dict, List, Optional

from ..scm.sepsis_scm import SepsisStructuralCausalModel, CausalActivationState
from ..tools.stage_identifier import StageClassification
from ..config import (
    MORTALITY_INCREASE_PER_HOUR_DELAY,
    BASELINE_SURVIVAL_HOUR1,
    LACTATE_SEPTIC_SHOCK,
    PCT_SEPSIS_THRESHOLD,
    CAUSAL_EFFECT_SIZES,
)


@dataclass
class InterventionRecommendation:
    """Structured output of InterventionPlanner."""
    # Primary recommendation
    primary_intervention: str               # "antibiotics" | "vasopressor" | "fluids" | "monitor"
    urgency: str                            # "IMMEDIATE" | "URGENT" | "ROUTINE" | "MONITOR"
    target_causal_link: str                 # e.g. "bacterial_load -> immune_activation"
    mechanism: str                          # one sentence: what the intervention does causally

    # Counterfactual numbers
    hours_earlier_recommended: float        # hours before current time to target
    counterfactual: Dict                    # full counterfactual output from SCM
    expected_sofa_reduction: float
    expected_mortality_benefit_pct: float   # absolute percentage

    # Supporting evidence
    active_links_targeted: List[str]
    biomarker_triggers: Dict[str, str]      # biomarker: "why this matters"
    kumar_2006_context: str                 # how Kumar's dose-delay curve applies

    # Multi-intervention plan
    secondary_interventions: List[str] = field(default_factory=list)
    monitoring_targets: List[str] = field(default_factory=list)

    # Caveats
    confidence: float = 1.0
    contraindications: List[str] = field(default_factory=list)


class InterventionPlanner:
    """
    Generates causal counterfactual recommendations for each monitoring window.

    Recommendation logic is stage-conditional — each stage has a different
    dominant causal mechanism, so the intervention target differs:
    - Stage 1: Interrupt infection→cascade before cytokine storm (antibiotics window)
    - Stage 2: Suppress inflammatory cascade + prevent further organ stress
    - Stage 3: Address organ failure directly + vasopressor if shock criteria met
    """

    def __init__(self, scm: SepsisStructuralCausalModel):
        self.scm = scm

    def plan(
        self,
        stage_classification: StageClassification,
        state: CausalActivationState,
        vitals: Dict,
        current_hour_since_onset: float = 4.0,
        antibiotics_given_hour: Optional[float] = None,
    ) -> InterventionRecommendation:
        """
        Generate counterfactual intervention plan.

        Args:
            stage_classification: output from StageIdentifier
            state: CausalActivationState from SCM
            vitals: current hourly vitals
            current_hour_since_onset: hours since sepsis onset estimation
            antibiotics_given_hour: if known, when antibiotics were given (or None)
        """
        stage = stage_classification.stage
        nodes = state.node_activations

        # ── Stage-conditional intervention ─────────────────────────────────
        if stage == 0:
            return self._plan_monitor(stage_classification, state, vitals)
        elif stage == 1:
            return self._plan_stage1(stage_classification, state, vitals,
                                     current_hour_since_onset, antibiotics_given_hour)
        elif stage == 2:
            return self._plan_stage2(stage_classification, state, vitals,
                                     current_hour_since_onset, antibiotics_given_hour)
        else:  # stage == 3
            return self._plan_stage3(stage_classification, state, vitals,
                                     current_hour_since_onset, antibiotics_given_hour)

    def _plan_monitor(self, sc, state, vitals) -> InterventionRecommendation:
        return InterventionRecommendation(
            primary_intervention="monitor",
            urgency="MONITOR",
            target_causal_link="infection_source -> bacterial_load (not yet active)",
            mechanism="No causal pathway above activation threshold. Continue monitoring.",
            hours_earlier_recommended=0.0,
            counterfactual={},
            expected_sofa_reduction=0.0,
            expected_mortality_benefit_pct=0.0,
            active_links_targeted=[],
            biomarker_triggers={},
            kumar_2006_context="No antibiotic indication at Stage 0.",
            monitoring_targets=["lactate", "procalcitonin", "heart_rate", "respiratory_rate"],
            confidence=sc.confidence,
        )

    def _plan_stage1(self, sc, state, vitals, current_hour, abx_hour) -> InterventionRecommendation:
        """
        Stage 1: Infection established, cascade beginning.
        Optimal intervention window: interrupt bacterial_load → immune_activation
        BEFORE cytokine storm becomes self-sustaining.
        """
        # Counterfactual: what if antibiotics given at Hour 1 (now vs actual)
        target_hour = max(1.0, current_hour - 1.0)
        cf = self.scm.counterfactual_antibiotic_timing(
            vitals, target_hour, abx_hour or current_hour
        )

        pct = vitals.get("procalcitonin") or 0
        wbc = vitals.get("wbc") or 7
        temp = vitals.get("temperature") or 37.0

        biomarker_triggers = {}
        if pct and pct > PCT_SEPSIS_THRESHOLD:
            biomarker_triggers["procalcitonin"] = (
                f"{pct:.1f} ng/mL > sepsis threshold {PCT_SEPSIS_THRESHOLD} ng/mL — "
                f"bacterial infection confirmed with {0.92:.0%} specificity"
            )
        if wbc and (wbc > 12 or wbc < 4):
            biomarker_triggers["wbc"] = (
                f"{wbc:.1f} × 10⁹/L {'elevated (leukocytosis)' if wbc > 12 else 'low (leukopenia)'} "
                f"— immune activation via cytokine_level → WBC causal link (effect size 0.71)"
            )
        if temp and (temp > 38.3 or temp < 36.0):
            biomarker_triggers["temperature"] = (
                f"{temp:.1f}°C — {'fever' if temp > 38.3 else 'hypothermia'} consistent "
                f"with systemic inflammatory response to bacterial load"
            )

        return InterventionRecommendation(
            primary_intervention="antibiotics",
            urgency="URGENT",
            target_causal_link="bacterial_load -> immune_activation",
            mechanism=(
                "Broad-spectrum antibiotics target the bacterial_load node directly, "
                "interrupting the bacterial_load → immune_activation causal edge "
                "(SCM effect size 0.78) before the cytokine storm becomes self-sustaining. "
                "Intervention at this stage prevents Stage 2 escalation."
            ),
            hours_earlier_recommended=max(0, current_hour - target_hour),
            counterfactual=cf,
            expected_sofa_reduction=cf.get("sofa_reduction", 0),
            expected_mortality_benefit_pct=cf.get("mortality_benefit", 0) * 100,
            active_links_targeted=[
                "infection_source->bacterial_load",
                "bacterial_load->immune_activation",
            ],
            biomarker_triggers=biomarker_triggers,
            kumar_2006_context=(
                f"Kumar et al. (2006, N={2154}): each hour of delay increases mortality "
                f"by {MORTALITY_INCREASE_PER_HOUR_DELAY:.1%}. "
                f"Current hour {current_hour:.1f} vs optimal hour 1 = "
                f"+{(current_hour - 1) * MORTALITY_INCREASE_PER_HOUR_DELAY:.1%} excess mortality."
            ),
            secondary_interventions=["blood cultures before antibiotics", "fluid resuscitation 30mL/kg"],
            monitoring_targets=["lactate_serial", "procalcitonin_6h", "SOFA_hourly"],
            confidence=sc.confidence,
        )

    def _plan_stage2(self, sc, state, vitals, current_hour, abx_hour) -> InterventionRecommendation:
        """
        Stage 2: Full inflammatory cascade. Window is narrowing.
        Primary: interrupt cytokine→organ_stress chain.
        """
        target_hour = max(1.0, current_hour - 2.0)
        cf = self.scm.counterfactual_antibiotic_timing(
            vitals, target_hour, abx_hour or current_hour
        )

        lactate = vitals.get("lactate") or 1.0
        creat = vitals.get("creatinine") or 0.9
        sofa = sc.sofa_score

        biomarker_triggers = {
            "lactate": (
                f"{lactate:.1f} mmol/L — "
                f"{'above septic shock criterion (>2.0)' if lactate > LACTATE_SEPTIC_SHOCK else 'rising'} "
                f"via bacterial_load → lactate causal link (effect 0.62 × {sc.active_link_count} active paths)"
            ),
            "creatinine": (
                f"{creat:.2f} mg/dL — renal stress via cytokine_level → creatinine "
                f"(effect size 0.55). Renal SOFA subcomponent: "
                f"{'elevated' if creat > 1.2 else 'borderline'}."
            ),
            "sofa": (
                f"SOFA {sofa:.1f}, delta {sc.sofa_delta:+.1f}/hr. "
                f"Trajectory {'critical — worsening' if sc.sofa_delta > 0 else 'stable'}."
            ),
        }

        contraindications = []
        if lactate > LACTATE_SEPTIC_SHOCK:
            contraindications.append(
                f"Lactate {lactate:.1f} > 2.0 mmol/L meets Sepsis-3 septic shock criterion — "
                "vasopressor may be required alongside antibiotics"
            )

        return InterventionRecommendation(
            primary_intervention="antibiotics",
            urgency="IMMEDIATE",
            target_causal_link="cytokine_level -> creatinine (renal stress pathway)",
            mechanism=(
                "Cytokine storm is fully active (cytokine_level node above threshold). "
                "Antibiotics reduce bacterial_load, attenuating the upstream driver "
                "of the cytokine_level → {creatinine, bilirubin} organ stress cascade. "
                "Effect propagates: ↓bacterial_load → ↓immune_activation → ↓cytokine_level "
                "→ ↓renal and hepatic stress → ↓SOFA."
            ),
            hours_earlier_recommended=current_hour - target_hour,
            counterfactual=cf,
            expected_sofa_reduction=cf.get("sofa_reduction", 0),
            expected_mortality_benefit_pct=cf.get("mortality_benefit", 0) * 100,
            active_links_targeted=sorted(state.active_links.keys()),
            biomarker_triggers=biomarker_triggers,
            kumar_2006_context=(
                f"Kumar 2006: survival at hour 1 = {BASELINE_SURVIVAL_HOUR1:.1%}. "
                f"At current hour {current_hour:.1f}: estimated survival "
                f"{max(0, BASELINE_SURVIVAL_HOUR1 - MORTALITY_INCREASE_PER_HOUR_DELAY * current_hour):.1%}. "
                f"Counterfactual: earlier by {current_hour - target_hour:.1f}h → "
                f"survival {BASELINE_SURVIVAL_HOUR1 - MORTALITY_INCREASE_PER_HOUR_DELAY * target_hour:.1%}."
            ),
            secondary_interventions=[
                "serial lactate every 2 hours",
                "vasopressor initiation if MAP < 65 mmHg despite fluids",
                "renal function monitoring (urine output, creatinine trend)",
            ],
            monitoring_targets=["lactate_clearance", "SOFA_6h", "urine_output"],
            confidence=sc.confidence,
            contraindications=contraindications,
        )

    def _plan_stage3(self, sc, state, vitals, current_hour, abx_hour) -> InterventionRecommendation:
        """
        Stage 3: Organ dysfunction dominant. SOFA > 6.
        Multiple interventions needed simultaneously.
        """
        target_hour = max(1.0, current_hour - 3.0)
        cf = self.scm.counterfactual_antibiotic_timing(
            vitals, target_hour, abx_hour or current_hour
        )

        sofa = sc.sofa_score
        mortality = sc.mortality_risk
        lactate = vitals.get("lactate") or 2.5
        creat = vitals.get("creatinine") or 2.0

        biomarker_triggers = {
            "sofa": (
                f"SOFA {sofa:.1f} ≥ 6 — SOFA > 11 correlates with >90% ICU mortality "
                f"(Sepsis-3 validation cohorts). Current trajectory: {sc.sofa_delta:+.1f}/hr."
            ),
            "lactate": (
                f"{lactate:.1f} mmol/L — "
                f"{'SEPTIC SHOCK CRITERION MET (>2.0 mmol/L)' if lactate > LACTATE_SEPTIC_SHOCK else 'elevated'}"
                f". Lactate clearance is the primary resuscitation endpoint."
            ),
            "creatinine": (
                f"{creat:.2f} mg/dL — renal SOFA subcomponent elevated. "
                f"AKI likely via cytokine_level → creatinine causal link (effect 0.55)."
            ),
            "mortality_risk": (
                f"SCM mortality estimate: {mortality:.1%}. "
                f"Source: sofa_score → mortality_risk causal link (effect 0.87)."
            ),
        }

        return InterventionRecommendation(
            primary_intervention="antibiotics",
            urgency="IMMEDIATE",
            target_causal_link="sofa_score -> mortality_risk (direct organ failure pathway)",
            mechanism=(
                "Organ dysfunction is the dominant active causal pathway. "
                "The sofa_score → mortality_risk link (effect 0.87) is fully active. "
                "Antibiotics target bacterial_load to attenuate upstream drivers, "
                "but direct organ support (vasopressors, renal protection) is now "
                "required in parallel as downstream organ stress has become partially "
                "self-sustaining independent of bacterial load."
            ),
            hours_earlier_recommended=current_hour - target_hour,
            counterfactual=cf,
            expected_sofa_reduction=cf.get("sofa_reduction", 0),
            expected_mortality_benefit_pct=cf.get("mortality_benefit", 0) * 100,
            active_links_targeted=sorted(state.active_links.keys()),
            biomarker_triggers=biomarker_triggers,
            kumar_2006_context=(
                f"Kumar 2006 dose-delay curve: current delay of {current_hour:.1f}h "
                f"represents +{current_hour * MORTALITY_INCREASE_PER_HOUR_DELAY:.1%} excess mortality "
                f"vs hour-1 administration. Counterfactual benefit of earlier intervention "
                f"diminishes at Stage 3 — organ dysfunction creates partial independence "
                f"from bacterial load. Organ support is now co-primary."
            ),
            secondary_interventions=[
                "norepinephrine if MAP < 65 mmHg despite 30 mL/kg IV fluids",
                "vasopressin as second-line vasopressor",
                "corticosteroids if vasopressor-refractory shock",
                "renal replacement therapy if AKI Stage 3",
                "source control (drainage/debridement) if indicated",
            ],
            monitoring_targets=[
                "MAP target ≥ 65 mmHg",
                "lactate clearance ≥ 10%/2hr",
                "urine output ≥ 0.5 mL/kg/hr",
                "SOFA trend q4h",
            ],
            confidence=sc.confidence * 0.9,  # slight penalty at stage 3 complexity
            contraindications=[
                "Fluid resuscitation must be guided by dynamic response measures "
                "(pulse pressure variation, stroke volume variation) — avoid fluid overload"
            ],
        )
