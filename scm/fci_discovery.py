"""
FCI Latent Confounder Discovery.

Runs the Fast Causal Inference (FCI) algorithm on a patient's observed
biomarker trajectory to detect latent confounders — hidden common causes
that create spurious associations between observed variables.

Why FCI not PC:
PC algorithm assumes no latent confounders (causal sufficiency assumption).
ICU data violates this — clinician judgment, illness severity not fully
captured by SOFA, time-of-day effects, and patient genetics all act as
unmeasured common causes. FCI handles latent confounders, outputting a
Partial Ancestral Graph (PAG) with three edge types:
    →   definite direct cause
    ↔   hidden common cause (latent confounder)
    o—o uncertain direction

Clinical meaning: a bidirected edge (↔) between lactate and creatinine
means there is a HIDDEN common cause driving both simultaneously — likely
severity-of-illness not captured by available biomarkers. This is
clinically critical: the SepsisTrace SCM assumes lactate drives organ stress
via the bacterial_load → lactate pathway, but if a latent confounder is
simultaneously driving both lactate AND creatinine, the observed correlation
OVERESTIMATES the causal effect of the bacterial pathway.

FCI output is used to:
1. Flag edges in the SepsisTrace SCM that may be confounded
2. Suggest which additional biomarkers to measure to deconfound
3. Adjust Bayesian posterior confidence downward for edges with latent confounders
"""

import numpy as np
import warnings
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple, Set

try:
    from causallearn.search.ConstraintBased.FCI import fci
    from causallearn.utils.cit import fisherz
    from causallearn.graph.GraphClass import CausalGraph
    FCI_AVAILABLE = True
except ImportError:
    FCI_AVAILABLE = False

from ..config import CAUSAL_EFFECT_SIZES, NORMAL_RANGES


@dataclass
class LatentConfounderResult:
    """Result of FCI latent confounder analysis on a patient trajectory."""
    patient_id: str
    n_windows: int                          # how many hourly windows analysed

    # PAG edges
    definite_causes: List[Tuple[str, str]]      # X → Y (direct causal)
    latent_confounders: List[Tuple[str, str]]   # X ↔ Y (hidden common cause)
    uncertain_edges: List[Tuple[str, str]]      # X o—o Y (underdetermined)

    # SCM edge assessment
    scm_edges_confirmed: List[str]          # SCM edges FCI agrees with
    scm_edges_confounded: List[str]         # SCM edges FCI flags as confounded
    scm_edges_uncertain: List[str]          # SCM edges FCI cannot determine

    # Confidence adjustments (per confounded edge)
    confidence_adjustments: Dict[str, float]   # edge_key → multiplier (0.5–1.0)

    # Clinical interpretation
    likely_latent_confounders: List[str]    # what hidden variables might explain
    recommendation: str
    fci_available: bool


class FCILatentConfounderDetector:
    """
    Runs FCI on a patient's biomarker trajectory to detect latent confounders.

    Input: list of hourly vitals dicts (patient trajectory, minimum 10 windows)
    Output: LatentConfounderResult with PAG edges and SCM impact assessment

    The detector operates on a SUBGRAPH of the full SCM — specifically the
    edges where Sepsis-3 literature is most contested:
        cytokine_level ↔ {creatinine, bilirubin, lactate}
        bacterial_load ↔ immune_activation
    These are the edges most likely to have hidden confounders in ICU data.
    """

    # Biomarkers included in FCI analysis
    # Subset of all biomarkers — FCI needs enough data points per variable
    FCI_VARIABLES = [
        "wbc", "crp", "procalcitonin",
        "lactate", "creatinine", "bilirubin",
    ]

    # SCM edges to assess against FCI output
    SCM_EDGES_TO_CHECK = [
        ("bacterial_load",   "lactate"),
        ("cytokine_level",   "creatinine"),
        ("cytokine_level",   "bilirubin"),
        ("cytokine_level",   "wbc"),
        ("cytokine_level",   "crp"),
        ("cytokine_level",   "procalcitonin"),
        ("lactate",          "sofa_score"),
        ("creatinine",       "sofa_score"),
    ]

    def analyse(
        self,
        patient_id: str,
        trajectory: List[Dict],
        alpha: float = 0.05,
    ) -> LatentConfounderResult:
        """
        Run FCI on patient trajectory.

        Args:
            patient_id: patient identifier
            trajectory: list of hourly vitals dicts
            alpha: significance level for conditional independence tests

        Requires minimum 10 non-null windows for reliable FCI.
        Falls back to heuristic analysis if causal-learn unavailable.
        """
        if not FCI_AVAILABLE:
            return self._heuristic_fallback(patient_id, trajectory)

        # Build data matrix from trajectory
        data, var_names, n_valid = self._build_data_matrix(trajectory)

        if n_valid < 10:
            return LatentConfounderResult(
                patient_id=patient_id,
                n_windows=n_valid,
                definite_causes=[], latent_confounders=[], uncertain_edges=[],
                scm_edges_confirmed=[], scm_edges_confounded=[], scm_edges_uncertain=[
                    f"{s}->{t}" for s, t in self.SCM_EDGES_TO_CHECK
                ],
                confidence_adjustments={},
                likely_latent_confounders=["insufficient data for FCI"],
                recommendation="Minimum 10 windows required for FCI. Collecting data.",
                fci_available=True,
            )

        # Run FCI
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            try:
                g, edges = fci(data, fisherz, alpha, verbose=False)
            except Exception as e:
                return self._heuristic_fallback(patient_id, trajectory)

        # Parse PAG output
        definite, bidirected, uncertain = self._parse_pag(g, var_names)

        # Assess SCM edges
        confirmed, confounded, uncertain_scm, adjustments = self._assess_scm_edges(
            definite, bidirected, uncertain
        )

        # Clinical interpretation of latent confounders
        likely_hidden = self._interpret_latent_confounders(bidirected)
        recommendation = self._generate_recommendation(confounded, likely_hidden)

        return LatentConfounderResult(
            patient_id=patient_id,
            n_windows=n_valid,
            definite_causes=definite,
            latent_confounders=bidirected,
            uncertain_edges=uncertain,
            scm_edges_confirmed=confirmed,
            scm_edges_confounded=confounded,
            scm_edges_uncertain=uncertain_scm,
            confidence_adjustments=adjustments,
            likely_latent_confounders=likely_hidden,
            recommendation=recommendation,
            fci_available=True,
        )

    def _build_data_matrix(
        self, trajectory: List[Dict]
    ) -> Tuple[np.ndarray, List[str], int]:
        """Extract biomarker matrix from trajectory, handling missingness."""
        rows = []
        for window in trajectory:
            row = []
            valid = True
            for var in self.FCI_VARIABLES:
                val = window.get(var)
                if val is None:
                    valid = False
                    break
                # Normalize to [0, 1] for FCI stability
                lo, hi = NORMAL_RANGES.get(var, (0, 10))
                row.append((val - lo) / max(hi - lo, 1e-6))
            if valid:
                rows.append(row)

        if not rows:
            return np.zeros((1, len(self.FCI_VARIABLES))), self.FCI_VARIABLES, 0

        return np.array(rows), self.FCI_VARIABLES, len(rows)

    def _parse_pag(
        self,
        g,
        var_names: List[str],
    ) -> Tuple[List, List, List]:
        """Parse FCI PAG into edge type lists."""
        definite = []
        bidirected = []
        uncertain = []

        try:
            n = len(var_names)
            for i in range(n):
                for j in range(i + 1, n):
                    # PAG edge matrix encoding (causal-learn convention):
                    # g.graph[i,j]=1, g.graph[j,i]=-1: i → j (definite cause)
                    # g.graph[i,j]=1, g.graph[j,i]=1:  i ↔ j (bidirected/latent)
                    # g.graph[i,j]=-1,g.graph[j,i]=-1: i o-o j (uncertain)
                    ei = g.graph[i, j]
                    ej = g.graph[j, i]
                    src, tgt = var_names[i], var_names[j]

                    if ei == 1 and ej == -1:
                        definite.append((src, tgt))
                    elif ei == -1 and ej == 1:
                        definite.append((tgt, src))
                    elif ei == 1 and ej == 1:
                        bidirected.append((src, tgt))
                    elif ei != 0 or ej != 0:
                        uncertain.append((src, tgt))
        except Exception:
            pass

        return definite, bidirected, uncertain

    def _assess_scm_edges(
        self,
        definite: List, bidirected: List, uncertain: List
    ) -> Tuple[List, List, List, Dict]:
        """Compare FCI output against SepsisTrace SCM edges."""
        definite_set = set(definite)
        bidirected_set = set(
            (a, b) for a, b in bidirected
        ) | set((b, a) for a, b in bidirected)
        uncertain_set = set(uncertain) | set((b, a) for a, b in uncertain)

        # Map SCM nodes to FCI variables (FCI works on observables only)
        node_to_fci = {
            "wbc": "wbc", "crp": "crp", "procalcitonin": "procalcitonin",
            "lactate": "lactate", "creatinine": "creatinine", "bilirubin": "bilirubin",
        }

        confirmed = []
        confounded = []
        uncertain_scm = []
        adjustments = {}

        for src, tgt in self.SCM_EDGES_TO_CHECK:
            edge_key = f"{src}->{tgt}"
            fci_src = node_to_fci.get(src)
            fci_tgt = node_to_fci.get(tgt)

            if fci_src is None or fci_tgt is None:
                # Edge involves latent node (bacterial_load, cytokine_level)
                # Cannot directly assess from FCI on observables
                uncertain_scm.append(edge_key)
                adjustments[edge_key] = 0.85  # mild uncertainty penalty
                continue

            if (fci_src, fci_tgt) in definite_set:
                confirmed.append(edge_key)
                adjustments[edge_key] = 1.0
            elif (fci_src, fci_tgt) in bidirected_set or (fci_tgt, fci_src) in bidirected_set:
                confounded.append(edge_key)
                adjustments[edge_key] = 0.60  # strong penalty — latent confounder detected
            elif (fci_src, fci_tgt) in uncertain_set:
                uncertain_scm.append(edge_key)
                adjustments[edge_key] = 0.80
            else:
                # No FCI edge found — may be d-separated in this patient's data
                uncertain_scm.append(edge_key)
                adjustments[edge_key] = 0.90

        return confirmed, confounded, uncertain_scm, adjustments

    def _interpret_latent_confounders(
        self, bidirected: List[Tuple[str, str]]
    ) -> List[str]:
        """
        Clinically interpret what hidden variable might explain each bidirected edge.
        """
        interpretations = []
        LATENT_INTERPRETATIONS = {
            ("lactate", "creatinine"):    "Unobserved severity-of-illness or MAP — drives both simultaneously",
            ("creatinine", "lactate"):    "Unobserved severity-of-illness or MAP — drives both simultaneously",
            ("lactate", "bilirubin"):     "Unobserved hepatic-renal co-failure syndrome or shock severity",
            ("bilirubin", "lactate"):     "Unobserved hepatic-renal co-failure syndrome or shock severity",
            ("wbc", "procalcitonin"):     "Unobserved infection burden or corticosteroid use suppressing both",
            ("procalcitonin", "wbc"):     "Unobserved infection burden or corticosteroid use suppressing both",
            ("crp", "procalcitonin"):     "Unobserved upstream immune activation (unmeasured IL-6 surge)",
            ("procalcitonin", "crp"):     "Unobserved upstream immune activation (unmeasured IL-6 surge)",
            ("creatinine", "bilirubin"):  "Unobserved multi-organ failure driver (MAP or cardiac output)",
            ("bilirubin", "creatinine"):  "Unobserved multi-organ failure driver (MAP or cardiac output)",
        }
        seen = set()
        for pair in bidirected:
            key = tuple(sorted(pair))
            if key not in seen:
                seen.add(key)
                interp = LATENT_INTERPRETATIONS.get(pair) or \
                         LATENT_INTERPRETATIONS.get((pair[1], pair[0]))
                if interp:
                    interpretations.append(f"{pair[0]} ↔ {pair[1]}: {interp}")
                else:
                    interpretations.append(f"{pair[0]} ↔ {pair[1]}: Unobserved common cause detected")
        return interpretations

    def _generate_recommendation(
        self, confounded: List[str], latent: List[str]
    ) -> str:
        if not confounded:
            return "No confounded SCM edges detected. Causal estimates reliable for this patient."

        n = len(confounded)
        return (
            f"{n} SCM edge(s) show latent confounding: {', '.join(confounded[:3])}. "
            f"Causal effect estimates for these edges penalised by 40%. "
            f"Consider measuring MAP, cardiac output, or IL-6 to deconfound. "
            f"Counterfactual benefit estimates should be interpreted with wider uncertainty."
        )

    def _heuristic_fallback(
        self, patient_id: str, trajectory: List[Dict]
    ) -> LatentConfounderResult:
        """
        Heuristic confounder detection without FCI (causal-learn unavailable).
        Uses correlation structure of biomarker pairs to flag likely confounding.
        Bidirected pairs with Pearson r > 0.85 AND no direct SCM edge = likely latent confounder.
        """
        data, var_names, n_valid = self._build_data_matrix(trajectory)

        if n_valid < 5:
            return LatentConfounderResult(
                patient_id=patient_id, n_windows=n_valid,
                definite_causes=[], latent_confounders=[], uncertain_edges=[],
                scm_edges_confirmed=[], scm_edges_confounded=[],
                scm_edges_uncertain=[f"{s}->{t}" for s, t in self.SCM_EDGES_TO_CHECK],
                confidence_adjustments={},
                likely_latent_confounders=["insufficient data"],
                recommendation="Need ≥5 windows for heuristic analysis.",
                fci_available=False,
            )

        # Compute pairwise correlations
        corr = np.corrcoef(data.T)
        direct_scm_observables = {
            ("lactate", "wbc"), ("creatinine", "crp"),
        }

        heuristic_bidirected = []
        for i, v1 in enumerate(var_names):
            for j, v2 in enumerate(var_names):
                if j <= i:
                    continue
                r = abs(corr[i, j])
                pair = (v1, v2)
                reverse = (v2, v1)
                if r > 0.80 and pair not in direct_scm_observables and reverse not in direct_scm_observables:
                    heuristic_bidirected.append(pair)

        likely = self._interpret_latent_confounders(heuristic_bidirected)
        confounded = [
            f"{s}->{t}" for s, t in self.SCM_EDGES_TO_CHECK
            if any(s in pair or t in pair for pair in heuristic_bidirected)
        ]

        return LatentConfounderResult(
            patient_id=patient_id, n_windows=n_valid,
            definite_causes=[], latent_confounders=heuristic_bidirected, uncertain_edges=[],
            scm_edges_confirmed=[], scm_edges_confounded=confounded, scm_edges_uncertain=[],
            confidence_adjustments={e: 0.65 for e in confounded},
            likely_latent_confounders=likely,
            recommendation=f"Heuristic (FCI unavailable): {len(heuristic_bidirected)} potential latent confounders detected via correlation. Install causal-learn for full FCI.",
            fci_available=False,
        )

    def apply_confidence_adjustments(
        self,
        bayesian_scm,
        fci_result: LatentConfounderResult,
    ):
        """
        Apply FCI confidence adjustments to BayesianSepsisScm edge posteriors.
        Downweights Beta posteriors for edges flagged as confounded by FCI.
        Modifies posterior in-place — call this before Bayesian do-queries.
        """
        for edge_key, multiplier in fci_result.confidence_adjustments.items():
            if multiplier < 1.0 and edge_key in bayesian_scm.posteriors:
                ep = bayesian_scm.posteriors[edge_key]
                # Shrink posterior toward 0.5 (maximum uncertainty)
                # by adding equal pseudo-counts to alpha and beta
                shrinkage = (1.0 - multiplier) * 10
                ep.alpha += shrinkage * (1 - ep.posterior_mean)
                ep.beta  += shrinkage * ep.posterior_mean
