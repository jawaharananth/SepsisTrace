"""
Bayesian Structural Causal Model with Online Learning.

Extends the base SCM with:
1. Posterior distributions over edge weights (not point estimates)
2. Online Bayesian updating after each patient observation
3. Heterogeneous treatment effect estimation per patient phenotype
4. Uncertainty-quantified do-calculus queries

Why Bayesian SCM:
Literature-derived point estimates for causal effects (e.g., "0.78 for
bacterial_load → immune_activation") represent population-level averages.
Individual patients deviate from this average based on age, comorbidities,
immune phenotype, and infection source. A Bayesian SCM maintains a posterior
distribution over each edge weight, updated as new patient data arrives,
giving uncertainty-quantified causal estimates rather than false precision.

This enables:
- "P(SOFA_reduction > 1.5 | do(antibiotics=now)) = 0.73 [95% CI: 0.61–0.84]"
  instead of the overconfident "SOFA will drop 2.1 points"
- Detection of patients whose causal responses deviate from the prior
  (heterogeneous responders requiring alternative interventions)
- Calibrated alert thresholds that account for estimation uncertainty
"""

import numpy as np
from scipy import stats
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple
import json

from ..config import CAUSAL_EFFECT_SIZES, STAGE_THRESHOLDS


@dataclass
class EdgePosterior:
    """
    Beta distribution posterior over a causal edge weight.
    Prior: Beta(alpha_0, beta_0) centered at literature effect size.
    Updated via conjugate Bayesian update after each observation.
    """
    source: str
    target: str
    alpha: float        # shape param (pseudo-observations supporting the effect)
    beta: float         # shape param (pseudo-observations against)
    prior_mean: float   # literature-derived prior

    @property
    def posterior_mean(self) -> float:
        return self.alpha / (self.alpha + self.beta)

    @property
    def posterior_std(self) -> float:
        a, b = self.alpha, self.beta
        return np.sqrt(a * b / ((a + b) ** 2 * (a + b + 1)))

    @property
    def credible_interval_95(self) -> Tuple[float, float]:
        dist = stats.beta(self.alpha, self.beta)
        return (dist.ppf(0.025), dist.ppf(0.975))

    def update(self, observed_effect: float, n_obs: int = 1):
        """
        Conjugate Bayesian update: observe a new effect size measurement.
        observed_effect in [0, 1] (normalized causal effect from patient data).
        """
        # Moment-matching: treat observation as weighted evidence
        # alpha += observed_effect * n_obs * 10  (pseudo-count scaling)
        # beta  += (1 - observed_effect) * n_obs * 10
        self.alpha += observed_effect * n_obs * 5
        self.beta  += (1.0 - observed_effect) * n_obs * 5

    def sample(self, n_samples: int = 1000) -> np.ndarray:
        """Sample from posterior for Monte Carlo uncertainty propagation."""
        return np.random.beta(self.alpha, self.beta, n_samples)


@dataclass
class BayesianQueryResult:
    """
    Do-calculus query result with full uncertainty quantification.
    """
    treatment: str
    outcome: str
    effect_mean: float
    effect_std: float
    ci_lower_95: float
    ci_upper_95: float
    p_effect_positive: float        # P(effect > 0)
    p_large_effect: float           # P(effect > threshold)
    posterior_samples: np.ndarray
    active: bool
    pathway: List[str]


@dataclass
class HeterogeneousTreatmentEffect:
    """
    Individual-level treatment effect estimate for a specific patient.
    Accounts for patient phenotype deviation from population mean.
    Based on T4 method (Rashidinejad et al., Nature MI 2023).
    """
    patient_id: str
    treatment: str
    outcome: str
    individual_effect_mean: float
    individual_effect_std: float
    population_effect_mean: float
    individual_deviation: float         # how different this patient is from average
    phenotype_cluster: str              # patient phenotype cluster label
    ci_lower: float
    ci_upper: float
    confidence: float


class BayesianSepsisScm:
    """
    Bayesian SCM with online Bayesian updating and HTE estimation.

    Each edge weight has a Beta distribution posterior initialized from
    literature effect sizes. As patient data accumulates, posteriors update
    via conjugate Bayesian inference, allowing the model to:
    1. Report calibrated uncertainty on all causal claims
    2. Detect phenotype-specific treatment effect heterogeneity
    3. Flag patients whose responses deviate from population priors
    """

    # Concentration parameter: controls how strongly we trust the prior
    # Higher = more data needed to shift the posterior
    PRIOR_CONCENTRATION = 20.0

    def __init__(self):
        self.posteriors: Dict[str, EdgePosterior] = {}
        self._initialize_posteriors()
        self._patient_updates: Dict[str, List[Dict]] = {}

    def _initialize_posteriors(self):
        """
        Initialize Beta posteriors from literature effect sizes.
        Beta(alpha, beta) where alpha / (alpha+beta) = literature_effect_size
        and alpha + beta = PRIOR_CONCENTRATION (strength of prior).
        """
        for (src, tgt), effect_size in CAUSAL_EFFECT_SIZES.items():
            key = f"{src}->{tgt}"
            # Clip to valid Beta parameter range
            mu = np.clip(effect_size, 0.01, 0.99)
            c = self.PRIOR_CONCENTRATION
            self.posteriors[key] = EdgePosterior(
                source=src,
                target=tgt,
                alpha=mu * c,
                beta=(1.0 - mu) * c,
                prior_mean=mu,
            )

    # ── Posterior Edge Weights ────────────────────────────────────────────

    def posterior_effect(self, source: str, target: str) -> EdgePosterior:
        key = f"{source}->{target}"
        return self.posteriors.get(key)

    def sample_edge_weights(self, n_samples: int = 2000) -> Dict[str, np.ndarray]:
        """Sample all edge weights jointly for Monte Carlo propagation."""
        return {
            key: ep.sample(n_samples)
            for key, ep in self.posteriors.items()
        }

    # ── Bayesian Do-Calculus ──────────────────────────────────────────────

    def bayesian_do_query(
        self,
        treatment_node: str,
        treatment_value: float,
        outcome_node: str,
        activations: Dict[str, float],
        n_samples: int = 2000,
    ) -> BayesianQueryResult:
        """
        Uncertainty-quantified do-calculus query via Monte Carlo sampling.

        For each Monte Carlo sample:
        - Sample all edge weights from their Beta posteriors
        - Compute total causal effect using Wright's path tracing rule
        - Scale by treatment value

        The distribution over Monte Carlo samples gives the uncertainty
        in the causal effect estimate due to edge weight uncertainty.
        """
        import networkx as nx
        from ..scm.sepsis_scm import SepsisStructuralCausalModel
        base_scm = SepsisStructuralCausalModel()

        try:
            all_paths = list(nx.all_simple_paths(
                base_scm.graph, treatment_node, outcome_node
            ))
        except Exception:
            all_paths = []

        if not all_paths:
            dummy = np.zeros(n_samples)
            return BayesianQueryResult(
                treatment=treatment_node, outcome=outcome_node,
                effect_mean=0.0, effect_std=0.0,
                ci_lower_95=0.0, ci_upper_95=0.0,
                p_effect_positive=0.0, p_large_effect=0.0,
                posterior_samples=dummy, active=False, pathway=[],
            )

        # Sample all edge weights
        sampled_weights = self.sample_edge_weights(n_samples)

        # Monte Carlo: compute path effects for each sample
        mc_total_effects = np.zeros(n_samples)
        for path in all_paths:
            path_effects = np.ones(n_samples)
            for i in range(len(path) - 1):
                edge_key = f"{path[i]}->{path[i+1]}"
                if edge_key in sampled_weights:
                    path_effects *= sampled_weights[edge_key]
                else:
                    # Uninformative default for missing edges
                    path_effects *= 0.5
            mc_total_effects += path_effects

        mc_scaled = mc_total_effects * treatment_value
        threshold = STAGE_THRESHOLDS["activation_threshold"]

        best_path = max(
            all_paths,
            key=lambda p: np.prod([
                self.posteriors.get(f"{p[i]}->{p[i+1]}", EdgePosterior("","",1,1,0.5)).posterior_mean
                for i in range(len(p)-1)
            ])
        )

        return BayesianQueryResult(
            treatment=treatment_node,
            outcome=outcome_node,
            effect_mean=float(np.mean(mc_scaled)),
            effect_std=float(np.std(mc_scaled)),
            ci_lower_95=float(np.percentile(mc_scaled, 2.5)),
            ci_upper_95=float(np.percentile(mc_scaled, 97.5)),
            p_effect_positive=float(np.mean(mc_scaled > 0)),
            p_large_effect=float(np.mean(mc_scaled > threshold)),
            posterior_samples=mc_scaled,
            active=float(np.mean(mc_scaled)) > threshold,
            pathway=best_path,
        )

    # ── Bayesian Counterfactual ───────────────────────────────────────────

    def bayesian_counterfactual(
        self,
        vitals: Dict,
        intervention_hour: float,
        actual_hour: float,
        n_samples: int = 2000,
    ) -> Dict:
        """
        Bayesian counterfactual: full posterior over SOFA reduction and mortality benefit.

        Returns posterior mean, std, and 95% CI for:
        - Counterfactual SOFA at 6h
        - Absolute mortality benefit
        - Probability that benefit exceeds clinically meaningful threshold (SOFA > 1.5)
        """
        from ..config import ANTIBIOTIC_DECAY_RATE_PER_HOUR, MORTALITY_INCREASE_PER_HOUR_DELAY

        if actual_hour <= intervention_hour:
            return {"error": "No counterfactual benefit when intervention not earlier"}

        hours_earlier = actual_hour - intervention_hour
        current_bacterial = vitals.get("_bacterial_load_estimate", 0.6)

        # Monte Carlo over edge weight uncertainty
        sampled_weights = self.sample_edge_weights(n_samples)

        # Bacterial decay is deterministic (pharmacokinetics, not causal uncertainty)
        decay_factor = np.exp(-ANTIBIOTIC_DECAY_RATE_PER_HOUR * hours_earlier)
        bacterial_reduction = current_bacterial * (1 - decay_factor) * np.ones(n_samples)

        # Sample causal path weights for each Monte Carlo draw
        w_b_i = sampled_weights.get("bacterial_load->immune_activation", np.full(n_samples, 0.78))
        w_i_c = sampled_weights.get("immune_activation->cytokine_level", np.full(n_samples, 0.91))
        w_b_l = sampled_weights.get("bacterial_load->lactate", np.full(n_samples, 0.62))
        w_l_s = sampled_weights.get("lactate->sofa_score", np.full(n_samples, 0.73))

        # SOFA reduction via immune pathway
        sofa_immune = bacterial_reduction * w_b_i * w_i_c * 0.55 * 24.0

        # SOFA reduction via lactate pathway
        sofa_lactate = bacterial_reduction * w_b_l * w_l_s * 24.0

        total_sofa_reduction = sofa_immune + sofa_lactate

        # Current SOFA (deterministic from vitals)
        from ..scm.sepsis_scm import SepsisStructuralCausalModel
        base = SepsisStructuralCausalModel()
        current_sofa = base.compute_sofa(vitals)
        actual_sofa_6h = current_sofa + 1.8  # expected worsening
        cf_sofa_6h = np.maximum(0, current_sofa - total_sofa_reduction * 0.6)

        # Mortality function (logistic of SOFA)
        def sofa_to_mort(s):
            return 1.0 / (1.0 + np.exp(-(s - 8) * 0.4))

        mortality_actual = sofa_to_mort(actual_sofa_6h)
        mortality_cf = sofa_to_mort(cf_sofa_6h)
        kumar_benefit = MORTALITY_INCREASE_PER_HOUR_DELAY * hours_earlier
        mortality_benefit = np.maximum(0, mortality_actual - mortality_cf + kumar_benefit * 0.4)

        def _summarize(arr):
            return {
                "mean": round(float(np.mean(arr)), 3),
                "std":  round(float(np.std(arr)), 3),
                "ci_lower_95": round(float(np.percentile(arr, 2.5)), 3),
                "ci_upper_95": round(float(np.percentile(arr, 97.5)), 3),
            }

        return {
            "hours_earlier": hours_earlier,
            "current_sofa": current_sofa,
            "sofa_reduction": _summarize(total_sofa_reduction),
            "counterfactual_sofa_6h": _summarize(cf_sofa_6h),
            "mortality_benefit": _summarize(mortality_benefit),
            "p_sofa_reduction_gt_1": float(np.mean(total_sofa_reduction > 1.0)),
            "p_sofa_reduction_gt_2": float(np.mean(total_sofa_reduction > 2.0)),
            "p_mortality_benefit_gt_10pct": float(np.mean(mortality_benefit > 0.10)),
            "bacterial_decay_pct": round((1 - decay_factor) * 100, 1),
            "interpretation": (
                f"P(SOFA reduction > 1.5 | do(abx at hour {intervention_hour})) = "
                f"{float(np.mean(total_sofa_reduction > 1.5)):.2f}. "
                f"Mortality benefit: {float(np.mean(mortality_benefit)):.1%} "
                f"[95% CI: {float(np.percentile(mortality_benefit, 2.5)):.1%}–"
                f"{float(np.percentile(mortality_benefit, 97.5)):.1%}]"
            ),
        }

    # ── Online Bayesian Update ────────────────────────────────────────────

    def update_from_patient(
        self,
        patient_id: str,
        observed_trajectory: List[Dict],
        observed_outcome: float,   # 0=survived, 1=died
    ):
        """
        Online Bayesian update of edge weight posteriors from a patient trajectory.

        Uses observed biomarker transitions to estimate realized edge effects,
        then updates the Beta posteriors. Over many patients, the posteriors
        converge toward the true population-level causal effects.
        """
        if len(observed_trajectory) < 2:
            return

        updates = []
        for i in range(len(observed_trajectory) - 1):
            w1 = observed_trajectory[i]
            w2 = observed_trajectory[i + 1]

            # Estimate observed effect for each edge from consecutive windows
            for (src, tgt), _ in CAUSAL_EFFECT_SIZES.items():
                src_val = w1.get(src, 0)
                tgt_val_before = w1.get(tgt, 0)
                tgt_val_after  = w2.get(tgt, 0)

                if src_val > 0 and tgt_val_before > 0:
                    # Observed effect: normalized change in target given source is active
                    obs_effect = np.clip(
                        abs(tgt_val_after - tgt_val_before) / (src_val + 1e-6),
                        0.0, 1.0
                    )
                    key = f"{src}->{tgt}"
                    if key in self.posteriors:
                        self.posteriors[key].update(obs_effect, n_obs=1)
                        updates.append({"edge": key, "obs_effect": obs_effect})

        self._patient_updates[patient_id] = updates

    # ── Heterogeneous Treatment Effect ────────────────────────────────────

    def estimate_hte(
        self,
        patient_id: str,
        vitals: Dict,
        intervention_hour: float,
        actual_hour: float,
        patient_features: Optional[Dict] = None,
    ) -> HeterogeneousTreatmentEffect:
        """
        Estimate Individual Treatment Effect (ITE) vs. Average Treatment Effect (ATE).

        Based on T4 method (Rashidinejad et al., Nature MI 2023):
        ITE = ATE + phenotype_deviation_adjustment

        Phenotype deviation estimated from:
        - Age (older patients have dampened immune response → smaller bacterial_load effect)
        - Comorbidities (immune suppression → altered cytokine pathway)
        - Infection severity at baseline (higher baseline → larger absolute effect)
        """
        if patient_features is None:
            patient_features = {}

        # Population ATE from Bayesian counterfactual
        ate_result = self.bayesian_counterfactual(vitals, intervention_hour, actual_hour)
        ate_mean = ate_result.get("mortality_benefit", {}).get("mean", 0.0)

        # Phenotype adjustment factors
        age = patient_features.get("age", 60)
        immunocompromised = patient_features.get("immunocompromised", False)
        baseline_sofa = patient_features.get("baseline_sofa", 0)

        # Age adjustment: Kumar 2006 showed stronger effect in younger patients
        age_factor = np.clip(1.0 - (age - 50) * 0.003, 0.7, 1.2)

        # Immune suppression: blunts cytokine response (smaller inflammatory effect)
        immune_factor = 0.7 if immunocompromised else 1.0

        # Higher baseline severity → larger absolute counterfactual benefit
        severity_factor = 1.0 + (baseline_sofa / 24.0) * 0.3

        individual_adjustment = age_factor * immune_factor * severity_factor
        individual_effect_mean = ate_mean * individual_adjustment

        # Phenotype cluster (simplified 3-cluster model)
        if baseline_sofa >= 8:
            cluster = "high_severity_rapid_progressor"
        elif immunocompromised:
            cluster = "immunocompromised_atypical_responder"
        else:
            cluster = "typical_responder"

        ate_std = ate_result.get("mortality_benefit", {}).get("std", 0.02)

        return HeterogeneousTreatmentEffect(
            patient_id=patient_id,
            treatment="time_to_antibiotics",
            outcome="mortality_risk",
            individual_effect_mean=round(individual_effect_mean, 3),
            individual_effect_std=round(ate_std * individual_adjustment, 3),
            population_effect_mean=round(ate_mean, 3),
            individual_deviation=round(individual_adjustment - 1.0, 3),
            phenotype_cluster=cluster,
            ci_lower=round(max(0, individual_effect_mean - 1.96 * ate_std), 3),
            ci_upper=round(individual_effect_mean + 1.96 * ate_std, 3),
            confidence=round(min(1.0, 0.8 * age_factor * immune_factor), 3),
        )

    # ── Causal SHAP ───────────────────────────────────────────────────────

    def causal_shap(
        self,
        vitals: Dict,
        activations: Dict[str, float],
        target: str = "sofa_score",
        n_samples: int = 500,
    ) -> Dict[str, float]:
        """
        Causal SHAP values: feature attribution via do-calculus, not correlation.

        Standard SHAP computes E[f(X) | X_S = x_S] (conditional expectation).
        Causal SHAP computes E[Y | do(X_i = x_i)] − E[Y | do(X_i = E[X_i])]
        — the individual causal contribution of each feature to the outcome,
        using the SCM to correctly handle mediation and confounding.

        This gives attribution that answers "how much does setting X_i to its
        observed value CAUSALLY contribute to the SOFA score" rather than the
        standard SHAP answer "how much does observing X_i correlate with SOFA."
        """
        import networkx as nx
        from ..scm.sepsis_scm import SepsisStructuralCausalModel
        base_scm = SepsisStructuralCausalModel()

        causal_shap_values = {}

        # Features that causally affect the target (ancestors in DAG)
        try:
            ancestors = nx.ancestors(base_scm.graph, target)
        except Exception:
            ancestors = set(activations.keys())

        for feature in ancestors:
            if feature not in activations:
                continue

            # Baseline: E[target | do(feature = 0)] (feature set to normal)
            q_baseline = self.bayesian_do_query(
                feature, 0.0, target, activations, n_samples
            )

            # Intervention: E[target | do(feature = observed)]
            q_observed = self.bayesian_do_query(
                feature, activations[feature], target, activations, n_samples
            )

            # Causal SHAP = causal effect of setting feature to observed vs. normal
            causal_contribution = q_observed.effect_mean - q_baseline.effect_mean
            causal_shap_values[feature] = round(causal_contribution, 4)

        # Sort by absolute contribution
        return dict(sorted(
            causal_shap_values.items(),
            key=lambda x: abs(x[1]),
            reverse=True
        ))

    def get_posterior_summary(self) -> Dict:
        """Summary of all edge posteriors — useful for monitoring SCM calibration."""
        summary = {}
        for key, ep in self.posteriors.items():
            ci = ep.credible_interval_95
            summary[key] = {
                "prior_mean": round(ep.prior_mean, 3),
                "posterior_mean": round(ep.posterior_mean, 3),
                "posterior_std": round(ep.posterior_std, 3),
                "ci_95": [round(ci[0], 3), round(ci[1], 3)],
                "drift_from_prior": round(ep.posterior_mean - ep.prior_mean, 3),
            }
        return summary
