"""
Structural Causal Model for Sepsis Progression.

Encodes the causal pathway from infection source through inflammatory cascade
to organ dysfunction and mortality, grounded in Sepsis-3 clinical consensus
(Singer et al., JAMA 2016) and cytokine pathophysiology (Frontiers in
Immunology, 2025).

DESIGN DECISION — Why literature-derived edge weights instead of data-driven:
MIMIC-IV is an observational dataset generated under active clinical intervention.
Clinicians give antibiotics BECAUSE lactate is rising, creating the confounded
signal "antibiotics correlate with rising lactate" — the reverse of true causation.
Data-driven causal discovery (FCI, PC) on this data would learn treatment-response
correlations, not biological pathways. We use Sepsis-3 literature as the causal prior
and reserve data for ESTIMATION (effect sizes, individual counterfactuals), not
STRUCTURE. This follows the hybrid approach recommended by Kiciman et al. (2023).
"""

import numpy as np
import networkx as nx
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

try:
    import dowhy
    from dowhy import CausalModel
    import pandas as pd
    DOWHY_AVAILABLE = True
except ImportError:
    DOWHY_AVAILABLE = False

from ..config import (
    CAUSAL_EFFECT_SIZES, NORMAL_RANGES, STAGE_THRESHOLDS,
    ANTIBIOTIC_DECAY_RATE_PER_HOUR, MORTALITY_INCREASE_PER_HOUR_DELAY,
    SOFA_CRITICAL_THRESHOLD,
)


@dataclass
class CausalQueryResult:
    """Result of a single do-calculus query on the SCM."""
    treatment: str
    outcome: str
    effect_estimate: float          # Scaled causal effect
    active: bool                    # Effect > activation threshold
    pathway: List[str]              # Best directed path [treatment, ..., outcome]
    pathway_weight: float           # Product of edge weights along path
    confidence: float               # Fraction of path nodes observed in vitals
    query_type: str                 # "direct" | "mediated" | "counterfactual"


@dataclass
class CausalActivationState:
    """Complete causal state snapshot for one hourly monitoring window."""
    patient_id: str
    window_id: int
    timestamp: float
    active_links: Dict[str, float]          # "source->target": activation_strength
    inactive_links: Dict[str, float]        # links below threshold
    node_activations: Dict[str, float]      # per-node activation [0, 1]
    stage: int                              # 0-3 (set by StageIdentifier)
    dominant_pathway: str                   # "infection" | "inflammatory" | "organ_failure"
    sofa_score: float
    sofa_delta: float                       # change from previous window (0 if first)
    mortality_risk: float
    query_results: List[CausalQueryResult] = field(default_factory=list)
    counterfactual: Optional[Dict] = None
    confidence: float = 1.0
    missingness_rate: float = 0.0
    low_confidence_flag: bool = False


class SepsisStructuralCausalModel:
    """
    Structural Causal Model implementing the sepsis causal pathway.

    DAG structure (Pearl 2009 notation):
        infection_source
            ↓
        bacterial_load ──────────────────────────→ lactate (direct metabolic)
            ↓                                           ↓
        immune_activation                         sofa_score ← creatinine
            ↓                                           ↑         ↑
        cytokine_level → {wbc, crp, pct} ──→ sofa  bilirubin ──┘
                       → creatinine ──────────────┘
                       → bilirubin ───────────────┘
                                                    ↓
                                              mortality_risk

    Treatment intervention variable: time_to_antibiotics
    Effect: antibiotic administration reduces bacterial_load via exponential decay
            modeled after Kumar et al. (2006) dose-delay mortality curve.
    """

    def __init__(self):
        self.graph = self._build_causal_graph()
        self.effect_sizes = CAUSAL_EFFECT_SIZES
        self.normal_ranges = NORMAL_RANGES

    # ── Graph Construction ────────────────────────────────────────────────

    def _build_causal_graph(self) -> nx.DiGraph:
        G = nx.DiGraph()
        for (source, target), weight in CAUSAL_EFFECT_SIZES.items():
            G.add_edge(source, target, weight=weight)
        return G

    def get_dot_notation(self) -> str:
        """Export SCM as DOT graph for DoWhy or visualization."""
        lines = ["digraph {"]
        for u, v, data in self.graph.edges(data=True):
            lines.append(f'    "{u}" -> "{v}" [weight={data["weight"]:.2f}];')
        lines.append("}")
        return "\n".join(lines)

    # ── Biomarker Normalization ───────────────────────────────────────────

    def _normalize(self, name: str, value: float) -> float:
        """
        Map biomarker value to [0, 1] abnormality score.
        0 = completely normal, 1 = maximally abnormal.
        Direction-agnostic: both too-high and too-low map to positive scores.
        """
        if name not in self.normal_ranges or value is None:
            return 0.0
        lo, hi = self.normal_ranges[name]
        half_range = (hi - lo) / 2.0
        if half_range == 0:
            return 0.0
        if value < lo:
            return min(1.0, (lo - value) / half_range)
        elif value > hi:
            return min(1.0, (value - hi) / half_range)
        return 0.0

    # ── SOFA Score Computation ────────────────────────────────────────────

    def compute_sofa(self, vitals: Dict) -> float:
        """
        SOFA score per Sepsis-3 operationalization (Singer et al., JAMA 2016).
        Six subscores: respiratory, cardiovascular, hepatic, renal,
        neurological (GCS proxy), coagulation (WBC proxy for platelet trend).
        Max score = 24. Score ≥2 increase from baseline = sepsis.
        Score >11 = >90% ICU mortality.
        """
        sofa = 0.0

        # Respiratory: SpO2 proxy for PaO2/FiO2 ratio
        spo2 = vitals.get("spo2") or 97
        if spo2 < 90:
            sofa += 3
        elif spo2 < 94:
            sofa += 2
        elif spo2 < 96:
            sofa += 1

        # Cardiovascular: SBP proxy for MAP / vasopressor need
        sbp = vitals.get("systolic_bp") or 120
        if sbp < 70:
            sofa += 4
        elif sbp < 80:
            sofa += 3
        elif sbp < 90:
            sofa += 2
        elif sbp < 100:
            sofa += 1

        # Hepatic: bilirubin (mg/dL)
        bili = vitals.get("bilirubin") or 0.8
        if bili >= 12.0:
            sofa += 4
        elif bili >= 6.0:
            sofa += 3
        elif bili >= 2.0:
            sofa += 2
        elif bili >= 1.2:
            sofa += 1

        # Renal: creatinine (mg/dL)
        creat = vitals.get("creatinine") or 0.9
        if creat >= 5.0:
            sofa += 4
        elif creat >= 3.5:
            sofa += 3
        elif creat >= 2.0:
            sofa += 2
        elif creat >= 1.2:
            sofa += 1

        # Neurological: GCS ≤14 proxy (altered mentation flag)
        if vitals.get("altered_mentation", False):
            sofa += 2

        # Coagulation: WBC extremes as platelet-trend proxy
        wbc = vitals.get("wbc") or 7.0
        if wbc < 1.0 or wbc > 30.0:
            sofa += 2
        elif wbc < 2.0 or wbc > 20.0:
            sofa += 1

        return sofa

    # ── Node Activation Computation ───────────────────────────────────────

    def compute_node_activations(self, vitals: Dict) -> Dict[str, float]:
        """
        Compute per-node causal activation from observed biomarkers.

        For directly observable nodes (wbc, crp, pct, lactate, creatinine,
        bilirubin): activation = normalized deviation from normal range.

        For latent nodes (cytokine_level, immune_activation, bacterial_load,
        infection_source): activation = inverse-propagation through SCM —
        inferred from downstream observations weighted by edge effects.

        This is the measurement model of the SCM: observed variables are noisy
        proxies of latent biological quantities.
        """
        act = {}

        # ── Direct observations ──
        for node in ["wbc", "crp", "procalcitonin", "lactate", "creatinine", "bilirubin"]:
            val = vitals.get(node)
            act[node] = self._normalize(node, val) if val is not None else 0.0

        # ── Inferred: cytokine_level from inflammatory markers ──
        # Bayesian-style: average over downstream markers, correcting for edge weights
        cytokine_signals = []
        for marker in ["wbc", "crp", "procalcitonin"]:
            if act.get(marker, 0) > 0:
                w = self.effect_sizes.get(("cytokine_level", marker), 0.7)
                cytokine_signals.append(act[marker] / w)
        act["cytokine_level"] = float(np.mean(cytokine_signals)) if cytokine_signals else 0.0

        # ── Inferred: immune_activation from cytokine_level ──
        w_cyto = self.effect_sizes.get(("immune_activation", "cytokine_level"), 0.91)
        act["immune_activation"] = act["cytokine_level"] / w_cyto if w_cyto else 0.0

        # ── Inferred: bacterial_load — max of two evidence streams ──
        # Stream 1: immune activation (via infection → immune)
        w_bact_immune = self.effect_sizes.get(("bacterial_load", "immune_activation"), 0.78)
        from_immune = act["immune_activation"] / w_bact_immune if w_bact_immune else 0.0
        # Stream 2: direct lactate elevation (metabolic bypass)
        w_bact_lac = self.effect_sizes.get(("bacterial_load", "lactate"), 0.62)
        from_lactate = act["lactate"] / w_bact_lac if w_bact_lac else 0.0
        act["bacterial_load"] = max(from_immune, from_lactate)

        # ── Inferred: infection_source ──
        w_inf = self.effect_sizes.get(("infection_source", "bacterial_load"), 0.85)
        act["infection_source"] = act["bacterial_load"] / w_inf if w_inf else 0.0

        # ── SOFA and mortality ──
        sofa = self.compute_sofa(vitals)
        act["sofa_score"] = sofa / 24.0                         # normalize to [0,1]
        act["mortality_risk"] = 1.0 / (1.0 + np.exp(-(sofa - 8) * 0.4))

        return act

    # ── Do-Calculus Queries ───────────────────────────────────────────────

    def do_query(
        self,
        treatment_node: str,
        treatment_value: float,
        outcome_node: str,
        activations: Dict[str, float],
        vitals: Dict,
    ) -> CausalQueryResult:
        """
        Pearl's do-calculus: P(outcome | do(treatment = value)).

        In a linear SEM without unmeasured confounding on the identified paths,
        the total causal effect equals the sum over all directed paths of the
        product of structural coefficients along that path (Wright's path tracing rule).

        For each path: effect_i = prod(edge_weights along path_i)
        Total effect = sum(effect_i) * treatment_value

        This implements Rung 2 of Pearl's Ladder of Causation:
        moving from P(Y|X) [observation] to P(Y|do(X)) [intervention].
        """
        try:
            all_paths = list(nx.all_simple_paths(self.graph, treatment_node, outcome_node))
        except (nx.NetworkXNoPath, nx.NodeNotFound, nx.exception.NetworkXError):
            all_paths = []

        if not all_paths:
            return CausalQueryResult(
                treatment=treatment_node, outcome=outcome_node,
                effect_estimate=0.0, active=False, pathway=[],
                pathway_weight=0.0, confidence=0.0, query_type="direct",
            )

        # Compute path-specific effects via Wright's path tracing
        path_effects = []
        for path in all_paths:
            pe = 1.0
            for i in range(len(path) - 1):
                pe *= self.effect_sizes.get((path[i], path[i+1]), 0.5)
            path_effects.append((path, pe))

        total_effect = sum(pe for _, pe in path_effects)
        scaled_effect = treatment_value * total_effect

        best_path, best_weight = max(path_effects, key=lambda x: x[1])

        # Confidence: fraction of path nodes with observed vitals
        observed = {k for k, v in vitals.items() if v is not None}
        path_set = set(best_path)
        confidence = len(path_set & observed) / len(path_set) if path_set else 0.0

        threshold = STAGE_THRESHOLDS["activation_threshold"]
        return CausalQueryResult(
            treatment=treatment_node, outcome=outcome_node,
            effect_estimate=scaled_effect,
            active=scaled_effect > threshold,
            pathway=best_path, pathway_weight=best_weight,
            confidence=confidence, query_type="direct",
        )

    # ── Counterfactual Query ──────────────────────────────────────────────

    def counterfactual_antibiotic_timing(
        self,
        vitals: Dict,
        intervention_hour: float,
        actual_hour: float,
    ) -> Dict:
        """
        Counterfactual: P(SOFA_t+6h | do(antibiotics = intervention_hour))
        vs observed trajectory under actual_hour.

        This implements Rung 3 of Pearl's Ladder (individual counterfactuals).
        Antibiotic effect modelled as exponential bacterial load decay
        calibrated to Kumar et al. (2006): 7.6% mortality reduction per hour earlier.

        Returns a dict with all intermediate quantities so the LLM agent can
        generate mechanistic explanations grounded in specific numbers.
        """
        if actual_hour <= intervention_hour:
            return {
                "hours_earlier": 0, "counterfactual_sofa_6h": self.compute_sofa(vitals),
                "actual_sofa_6h": self.compute_sofa(vitals), "sofa_reduction": 0.0,
                "mortality_benefit": 0.0, "mortality_risk_actual": 0.0,
                "mortality_risk_counterfactual": 0.0, "bacterial_load_reduction_pct": 0.0,
                "note": "Intervention is not earlier than actual — no counterfactual benefit",
            }

        hours_earlier = actual_hour - intervention_hour

        # Bacterial load under earlier antibiotics (exponential decay model)
        # B_counterfactual = B_actual * exp(-k * hours_earlier)
        # where k = 0.15/hr is calibrated to broad-spectrum antibiotic response
        decay_factor = np.exp(-ANTIBIOTIC_DECAY_RATE_PER_HOUR * hours_earlier)
        # Current bacterial load estimate (inferred from activations)
        current_bacterial = vitals.get("_bacterial_load_estimate", 0.6)
        bacterial_counterfactual = current_bacterial * decay_factor

        bacterial_reduction = current_bacterial - bacterial_counterfactual

        # Propagate bacterial reduction through SCM to compute SOFA reduction
        # Path 1: bacterial_load → immune_activation → cytokine_level → sofa
        sofa_via_immune = (
            bacterial_reduction
            * self.effect_sizes[("bacterial_load", "immune_activation")]
            * self.effect_sizes[("immune_activation", "cytokine_level")]
            * 0.55   # average cytokine → SOFA (mean of wbc/crp/pct paths)
            * 24.0   # de-normalize SOFA
        )

        # Path 2: bacterial_load → lactate → sofa_score (direct)
        sofa_via_lactate = (
            bacterial_reduction
            * self.effect_sizes[("bacterial_load", "lactate")]
            * self.effect_sizes[("lactate", "sofa_score")]
            * 24.0
        )

        total_sofa_reduction = sofa_via_immune + sofa_via_lactate

        current_sofa = self.compute_sofa(vitals)
        # Actual 6h projection: mild worsening under no intervention
        actual_sofa_6h = current_sofa + 1.8
        counterfactual_sofa_6h = max(0.0, current_sofa - total_sofa_reduction * 0.6)

        def sofa_to_mortality(s):
            return 1.0 / (1.0 + np.exp(-(s - 8) * 0.4))

        mortality_actual = sofa_to_mortality(actual_sofa_6h)
        mortality_counterfactual = sofa_to_mortality(counterfactual_sofa_6h)

        # Kumar 2006 correction layered on top of SCM estimate
        # Each hour of earlier antibiotics = 7.6% absolute mortality reduction
        kumar_benefit = MORTALITY_INCREASE_PER_HOUR_DELAY * hours_earlier
        mortality_benefit = max(0.0, (mortality_actual - mortality_counterfactual) + kumar_benefit * 0.4)

        return {
            "hours_earlier": hours_earlier,
            "current_sofa": current_sofa,
            "actual_sofa_6h": round(actual_sofa_6h, 2),
            "counterfactual_sofa_6h": round(counterfactual_sofa_6h, 2),
            "sofa_reduction": round(total_sofa_reduction, 2),
            "bacterial_load_reduction_pct": round((1 - decay_factor) * 100, 1),
            "mortality_risk_actual": round(mortality_actual, 3),
            "mortality_risk_counterfactual": round(mortality_counterfactual, 3),
            "mortality_benefit": round(mortality_benefit, 3),
            "kumar_correction": round(kumar_benefit, 3),
            "dominant_scm_path": "bacterial_load → immune_activation → cytokine_level → SOFA"
            if sofa_via_immune > sofa_via_lactate
            else "bacterial_load → lactate → SOFA",
        }

    # ── Full Window State ─────────────────────────────────────────────────

    def get_activation_state(
        self,
        patient_id: str,
        window_id: int,
        timestamp: float,
        vitals: Dict,
        previous_sofa: float = 0.0,
    ) -> CausalActivationState:
        """
        Full causal state for one monitoring window.
        Runs 3 do-calculus queries + builds activation state.
        """
        activations = self.compute_node_activations(vitals)
        sofa = self.compute_sofa(vitals)

        # ── Three core do-calculus queries ──
        # Q1: Does bacterial load causally drive SOFA? (infection pathway)
        q1 = self.do_query("bacterial_load", activations.get("bacterial_load", 0),
                           "sofa_score", activations, vitals)

        # Q2: Does cytokine storm causally drive organ stress? (inflammatory pathway)
        q2 = self.do_query("cytokine_level", activations.get("cytokine_level", 0),
                           "sofa_score", activations, vitals)

        # Q3: Does lactate directly drive SOFA? (circulatory failure pathway)
        q3 = self.do_query("lactate", activations.get("lactate", 0),
                           "sofa_score", activations, vitals)

        # ── Classify active vs inactive links ──
        threshold = STAGE_THRESHOLDS["activation_threshold"]
        active_links = {}
        inactive_links = {}
        for (src, tgt), w in self.effect_sizes.items():
            key = f"{src}->{tgt}"
            strength = activations.get(src, 0) * w
            if strength > threshold:
                active_links[key] = round(strength, 3)
            else:
                inactive_links[key] = round(strength, 3)

        # ── Dominant pathway ──
        pathway_strengths = {
            "infection":    activations.get("bacterial_load", 0),
            "inflammatory": activations.get("cytokine_level", 0),
            "organ_failure": max(
                activations.get("lactate", 0),
                activations.get("creatinine", 0),
                activations.get("bilirubin", 0),
            ),
        }
        dominant = max(pathway_strengths, key=pathway_strengths.get)

        # ── Missingness ──
        expected = list(self.normal_ranges.keys())
        missing_n = sum(1 for f in expected if vitals.get(f) is None)
        missingness = missing_n / len(expected)
        low_conf = missingness > 0.40

        return CausalActivationState(
            patient_id=patient_id,
            window_id=window_id,
            timestamp=timestamp,
            active_links=active_links,
            inactive_links=inactive_links,
            node_activations={k: round(v, 3) for k, v in activations.items()},
            stage=0,                    # StageIdentifier sets this
            dominant_pathway=dominant,
            sofa_score=sofa,
            sofa_delta=sofa - previous_sofa,
            mortality_risk=round(activations.get("mortality_risk", 0), 3),
            query_results=[q1, q2, q3],
            confidence=round(1.0 - missingness, 3),
            missingness_rate=round(missingness, 3),
            low_confidence_flag=low_conf,
        )
