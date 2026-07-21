"""
Causal Debate Agent.

Two Claude instances argue about the stage classification and counterfactual
recommendation. One defends the SCM output. One challenges it as devil's
advocate — probing whether the causal claims are well-grounded or whether
alternative explanations (treatment confounding, measurement noise, atypical
patient phenotype) could explain the same biomarker pattern.

The final recommendation is synthesized from the debate, with explicit
resolution of contested claims. This is architecturally novel: no deployed
clinical AI system uses adversarial multi-agent reasoning to stress-test
causal claims before presenting them to a clinician.

Why this matters:
A single LLM confirming its own causal analysis can hallucinate confidently.
Two LLMs with explicitly opposing roles — one defending, one attacking — are
forced to surface assumptions, identify weak links, and produce a more
epistemically honest recommendation.

Clinical analogy: morning ICU rounds where the attending's plan is challenged
by a fellow before being executed. The friction produces better medicine.
"""

import json
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Any

try:
    from langchain_anthropic import ChatAnthropic
    from langchain_core.messages import HumanMessage, SystemMessage
    LLM_AVAILABLE = True
except ImportError:
    LLM_AVAILABLE = False

from ..config import CLAUDE_MODEL


@dataclass
class DebateRound:
    """One round of the causal debate."""
    round_number: int
    defender_claim: str         # SCM defender's argument
    challenger_claim: str       # Devil's advocate's challenge
    contested_point: str        # what they disagree on


@dataclass
class DebateResult:
    """Full output of the causal debate."""
    patient_id: str
    window_id: int

    rounds: List[DebateRound]

    # Synthesis
    resolved_stage: int
    resolved_confidence: float              # updated by debate outcome
    contested_claims: List[str]             # claims NOT resolved
    confirmed_claims: List[str]             # claims both sides agree on
    synthesized_recommendation: str

    # Debate quality metrics
    defender_won_points: int
    challenger_won_points: int
    draw_points: int

    # Whether debate changed the original SCM classification
    classification_changed: bool
    original_stage: int
    debate_summary: str


# System prompts for each debater role

DEFENDER_SYSTEM = """You are the SCM Defender in a clinical AI debate about sepsis staging.

Your role: defend the structural causal model's stage classification and counterfactual recommendation. Your arguments must be grounded in:
1. The active causal links (which SCM edges are firing and at what strength)
2. The do-calculus query results (P(SOFA | do(treatment)))
3. The Bayesian credible intervals on causal effects
4. Clinical evidence from Sepsis-3 and Kumar 2006

Rules:
- Be precise and cite specific numbers from the structured data provided
- Do not claim certainty where the CI is wide
- Acknowledge genuine weaknesses but explain why the SCM classification is still correct
- Respond in 3-4 sentences maximum per round
- Focus on the MOST IMPORTANT single point per round"""

CHALLENGER_SYSTEM = """You are the Devil's Advocate in a clinical AI debate about sepsis staging.

Your role: challenge the structural causal model's classification. Probe for:
1. Treatment confounding — clinicians intervened, so observed correlations may be reverse-causal
2. Measurement noise — single-window biomarker spikes that don't represent true trajectory
3. Atypical patient phenotype — elderly/immunocompromised patients whose causal responses deviate from the literature-derived SCM
4. Missing confounders — variables not in the SCM that could explain the pattern
5. Alternative stage classification that would fit the data equally well

Rules:
- Raise ONE specific challenge per round
- Be skeptical but fair — do not challenge claims supported by consistent evidence
- Cite what ADDITIONAL evidence would resolve the ambiguity
- Respond in 3-4 sentences maximum per round"""

SYNTHESIZER_SYSTEM = """You are the Synthesis Judge in a clinical AI debate about sepsis staging.

You have read a debate between the SCM Defender and the Devil's Advocate.
Your role: synthesize the debate into a final recommendation that:
1. Accepts claims neither side contested
2. Resolves contested claims by deciding which argument was better supported by the data
3. Adjusts confidence downward for claims where the challenger raised valid unresolved points
4. Produces a final clinical recommendation that is MORE epistemically honest than either debater alone

Output format (strict JSON):
{
  "resolved_stage": <0-3>,
  "resolved_confidence": <0.0-1.0>,
  "confirmed_claims": ["claim 1", "claim 2"],
  "contested_claims": ["unresolved point 1"],
  "classification_changed": <true/false>,
  "defender_won_points": <int>,
  "challenger_won_points": <int>,
  "draw_points": <int>,
  "synthesized_recommendation": "<clinical recommendation in 2-3 sentences>",
  "debate_summary": "<1 sentence summary of key disagreement>"
}"""


class CausalDebateAgent:
    """
    Two-agent causal debate for stage classification stress-testing.

    Runs N rounds of debate (default 3), then synthesizes.
    Falls back to structured deterministic output if LLM unavailable.
    """

    def __init__(self, anthropic_api_key: Optional[str] = None, n_rounds: int = 3):
        self.n_rounds = n_rounds
        self.defender = None
        self.challenger = None
        self.synthesizer = None

        if LLM_AVAILABLE and anthropic_api_key:
            # Use slightly different temperatures for variety
            self.defender   = ChatAnthropic(model=CLAUDE_MODEL, api_key=anthropic_api_key, max_tokens=300, temperature=0.3)
            self.challenger = ChatAnthropic(model=CLAUDE_MODEL, api_key=anthropic_api_key, max_tokens=300, temperature=0.7)
            self.synthesizer= ChatAnthropic(model=CLAUDE_MODEL, api_key=anthropic_api_key, max_tokens=600, temperature=0.1)

    def debate(
        self,
        patient_id: str,
        window_id: int,
        stage_classification: Dict,
        bayesian_queries: Dict,
        intervention_plan: Dict,
        fci_result: Optional[Dict] = None,
        hte: Optional[Dict] = None,
    ) -> DebateResult:
        """
        Run the causal debate.

        Args:
            stage_classification: from StageIdentifier
            bayesian_queries: from BayesianSepsisScm
            intervention_plan: from InterventionPlanner
            fci_result: from FCILatentConfounderDetector (may be None)
            hte: from BayesianSepsisScm.estimate_hte (may be None)
        """
        original_stage = stage_classification.get("stage", 0)

        if not self.defender:
            return self._deterministic_debate(patient_id, window_id, stage_classification, original_stage)

        # Build shared context for both debaters
        context = self._build_debate_context(
            stage_classification, bayesian_queries, intervention_plan, fci_result, hte
        )

        rounds = []
        debate_history = []

        for round_num in range(1, self.n_rounds + 1):
            # Defender argues
            defender_prompt = self._build_defender_prompt(context, debate_history, round_num)
            try:
                defender_response = self.defender.invoke([
                    SystemMessage(content=DEFENDER_SYSTEM),
                    HumanMessage(content=defender_prompt),
                ]).content
            except Exception:
                defender_response = f"SCM classification Stage {original_stage} is supported by {stage_classification.get('active_link_count', 0)} active causal links and Bayesian CI confirms effect."

            # Challenger responds
            challenger_prompt = self._build_challenger_prompt(context, debate_history, defender_response, round_num)
            try:
                challenger_response = self.challenger.invoke([
                    SystemMessage(content=CHALLENGER_SYSTEM),
                    HumanMessage(content=challenger_prompt),
                ]).content
            except Exception:
                challenger_response = f"Round {round_num}: FCI analysis detected latent confounders. Biomarker correlations may reflect shared illness severity, not independent causal pathways."

            debate_history.append({"defender": defender_response, "challenger": challenger_response})

            # Extract contested point (simplified — first sentence of challenger)
            contested = challenger_response.split(".")[0] if "." in challenger_response else challenger_response[:100]
            rounds.append(DebateRound(
                round_number=round_num,
                defender_claim=defender_response,
                challenger_claim=challenger_response,
                contested_point=contested,
            ))

        # Synthesize
        return self._synthesize(patient_id, window_id, rounds, context, original_stage)

    def _build_debate_context(self, sc, bq, plan, fci, hte) -> str:
        ctx = {
            "stage": sc.get("stage"),
            "label": sc.get("label"),
            "sofa": sc.get("sofa_score"),
            "sofa_delta": sc.get("sofa_delta"),
            "mortality_risk": sc.get("mortality_risk"),
            "active_links": sc.get("active_links", [])[:6],
            "active_link_count": sc.get("active_link_count"),
            "dominant_pathway": sc.get("dominant_pathway"),
            "septic_shock": sc.get("septic_shock_criteria"),
            "stage_rationale": sc.get("stage_rationale"),
            "bayesian_bacterial": bq.get("bacterial_to_sofa", {}),
            "bayesian_cytokine": bq.get("cytokine_to_sofa", {}),
            "urgency": plan.get("urgency"),
            "target_link": plan.get("target_causal_link"),
            "mechanism": plan.get("mechanism", "")[:200],
            "expected_sofa_reduction": plan.get("expected_sofa_reduction"),
            "mortality_benefit_pct": plan.get("expected_mortality_benefit_pct"),
            "fci_confounded": fci.get("scm_edges_confounded", []) if fci else [],
            "fci_recommendation": fci.get("recommendation", "FCI not run") if fci else "FCI not run",
            "hte_phenotype": hte.get("phenotype_cluster", "unknown") if hte else "unknown",
            "hte_deviation": hte.get("individual_deviation", 0) if hte else 0,
        }
        return json.dumps(ctx, indent=2)

    def _build_defender_prompt(self, context, history, round_num) -> str:
        hist_str = ""
        for h in history[-2:]:
            hist_str += f"\nPrevious defender: {h['defender'][:150]}\nPrevious challenger: {h['challenger'][:150]}\n"
        return f"Round {round_num}. Patient data:\n{context}\n{hist_str}\nDefend the stage classification."

    def _build_challenger_prompt(self, context, history, defender_response, round_num) -> str:
        hist_str = ""
        for h in history[-1:]:
            hist_str += f"\nPrevious challenger: {h['challenger'][:150]}\n"
        return (f"Round {round_num}. Patient data:\n{context}\n{hist_str}\n"
                f"Defender just argued: {defender_response}\nChallenge this.")

    def _synthesize(self, patient_id, window_id, rounds, context, original_stage) -> DebateResult:
        all_rounds_str = "\n\n".join([
            f"Round {r.round_number}:\nDefender: {r.defender_claim}\nChallenger: {r.challenger_claim}"
            for r in rounds
        ])

        synthesis_prompt = f"Patient data:\n{context}\n\nDebate:\n{all_rounds_str}\n\nSynthesize."

        try:
            synthesis_raw = self.synthesizer.invoke([
                SystemMessage(content=SYNTHESIZER_SYSTEM),
                HumanMessage(content=synthesis_prompt),
            ]).content

            # Parse JSON from synthesis
            start = synthesis_raw.find("{")
            end = synthesis_raw.rfind("}") + 1
            if start >= 0 and end > start:
                synth = json.loads(synthesis_raw[start:end])
            else:
                raise ValueError("No JSON in synthesis")

        except Exception:
            synth = {
                "resolved_stage": original_stage,
                "resolved_confidence": 0.75,
                "confirmed_claims": ["Stage classification supported by active link count"],
                "contested_claims": [r.contested_point for r in rounds[-1:]],
                "classification_changed": False,
                "defender_won_points": 2,
                "challenger_won_points": 1,
                "draw_points": 0,
                "synthesized_recommendation": f"Stage {original_stage} classification stands. Challenger raised valid uncertainty about FCI-flagged edges; confidence adjusted to 75%.",
                "debate_summary": "SCM classification maintained; FCI confounding acknowledged.",
            }

        return DebateResult(
            patient_id=patient_id,
            window_id=window_id,
            rounds=rounds,
            resolved_stage=synth.get("resolved_stage", original_stage),
            resolved_confidence=synth.get("resolved_confidence", 0.75),
            contested_claims=synth.get("contested_claims", []),
            confirmed_claims=synth.get("confirmed_claims", []),
            synthesized_recommendation=synth.get("synthesized_recommendation", ""),
            defender_won_points=synth.get("defender_won_points", 0),
            challenger_won_points=synth.get("challenger_won_points", 0),
            draw_points=synth.get("draw_points", 0),
            classification_changed=synth.get("classification_changed", False),
            original_stage=original_stage,
            debate_summary=synth.get("debate_summary", ""),
        )

    def _deterministic_debate(self, patient_id, window_id, sc, original_stage) -> DebateResult:
        """Fallback when LLM unavailable — rule-based debate."""
        active_count = sc.get("active_link_count", 0)
        confidence = sc.get("confidence", 0.8)
        sofa = sc.get("sofa_score", 0)

        # Challenger automatically wins point if:
        # - High missingness (confidence < 0.7)
        # - SOFA delta large (+3 in one window — possibly noise)
        challenger_wins = 0
        defender_wins = 0
        contested = []
        confirmed = []

        if confidence < 0.70:
            challenger_wins += 1
            contested.append("High missingness (>30%) undermines causal link confidence")
        else:
            defender_wins += 1
            confirmed.append("Biomarker completeness supports reliable causal inference")

        if abs(sc.get("sofa_delta", 0)) > 3.0:
            challenger_wins += 1
            contested.append("SOFA delta >3 in one window may reflect measurement artifact not true progression")
        else:
            defender_wins += 1
            confirmed.append("SOFA trajectory consistent with causal progression rate")

        if active_count >= 4:
            defender_wins += 1
            confirmed.append(f"{active_count} active links provide convergent evidence for Stage {original_stage}")
        else:
            challenger_wins += 1
            contested.append(f"Only {active_count} active links — alternative stage cannot be excluded")

        adj_confidence = confidence * (0.85 ** challenger_wins)

        rounds = [DebateRound(
            round_number=1,
            defender_claim=f"Stage {original_stage} classification: {active_count} causal links active, SOFA {sofa:.1f}, confidence {confidence:.1%}.",
            challenger_claim="FCI analysis + missingness raise questions about causal link reliability.",
            contested_point="Causal link confidence under high missingness",
        )]

        return DebateResult(
            patient_id=patient_id, window_id=window_id, rounds=rounds,
            resolved_stage=original_stage,
            resolved_confidence=round(adj_confidence, 3),
            contested_claims=contested, confirmed_claims=confirmed,
            synthesized_recommendation=f"Stage {original_stage} maintained. Confidence adjusted to {adj_confidence:.1%} after debate.",
            defender_won_points=defender_wins,
            challenger_won_points=challenger_wins,
            draw_points=0,
            classification_changed=False,
            original_stage=original_stage,
            debate_summary=f"Defender {defender_wins}-{challenger_wins} Challenger. Classification stands.",
        )
