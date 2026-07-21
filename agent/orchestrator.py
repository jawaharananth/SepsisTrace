"""
SepsisTrace Multi-Agent Orchestrator (LangGraph Supervisor Pattern).

Architecture: 6 specialized agents coordinated by a supervisor LangGraph.

    ┌─────────────────────────────────────────────────────┐
    │                  SUPERVISOR AGENT                    │
    │     (routes queries to appropriate specialist)       │
    └───────────┬──────────┬──────────┬───────────────────┘
                │          │          │
         ┌──────▼──┐  ┌────▼────┐  ┌─▼────────────┐
         │ CAUSAL  │  │COUNTER  │  │  EVIDENCE    │
         │DISCOVERY│  │FACTUAL  │  │INTEGRATION   │
         │ AGENT   │  │ AGENT   │  │  AGENT (RAG) │
         └──────┬──┘  └────┬────┘  └─┬────────────┘
                │          │          │
         ┌──────▼──────────▼──────────▼──────────────┐
         │           NARRATIVE SYNTHESIZER             │
         │    (Claude translates structured outputs    │
         │     into clinical language — never invents  │
         │     causal claims independently)            │
         └──────────────┬──────────────────────────────┘
                        │
         ┌──────────────▼──────────────────────────────┐
         │          DIALOGUE AGENT                      │
         │  (responds to clinician natural language     │
         │   questions by routing to appropriate tool)  │
         └─────────────────────────────────────────────┘

Each agent is a LangGraph node. State flows through the graph.
The LLM is called ONLY in NarrativeSynthesizer and DialogueAgent
— all causal computation happens in deterministic tool nodes.
"""

import json
import time
from typing import Any, Dict, List, Optional, TypedDict, Annotated
from dataclasses import asdict

try:
    from langgraph.graph import StateGraph, END
    from langgraph.graph.message import add_messages
    from langchain_anthropic import ChatAnthropic
    from langchain_core.messages import HumanMessage, SystemMessage, AIMessage
    LANGGRAPH_AVAILABLE = True
except ImportError:
    LANGGRAPH_AVAILABLE = False
    # Fallback: plain list reducer so TypedDict can be defined unconditionally
    def add_messages(left, right):
        if left is None:
            left = []
        if right is None:
            right = []
        return left + (right if isinstance(right, list) else [right])

from ..config import CLAUDE_MODEL, STAGE_THRESHOLDS
from ..scm.sepsis_scm import SepsisStructuralCausalModel, CausalActivationState
from ..scm.bayesian_scm import BayesianSepsisScm
from ..tools.stage_identifier import StageIdentifier, StageClassification
from ..tools.intervention_planner import InterventionPlanner
from ..tools.temporal_tracker import TemporalTracker, TemporalReport
from ..memory.causal_memory import CausalMemoryStore


# ── Agent State ───────────────────────────────────────────────────────────────

class SepsisAgentState(TypedDict):
    """
    Shared state flowing through the multi-agent graph.
    Every node reads from and writes to this shared dict.
    Annotated[list, add_messages] = messages accumulate (not overwrite).
    """
    # Input
    patient_id: str
    window_id: int
    timestamp: float
    vitals: Dict
    patient_features: Dict          # age, comorbidities, etc.
    previous_sofa: float
    current_hour_since_onset: float
    antibiotics_given_hour: Optional[float]
    dialogue_query: Optional[str]   # clinician's natural language question

    # Causal computation results
    activation_state: Optional[Dict]
    stage_classification: Optional[Dict]
    bayesian_queries: Optional[Dict]
    counterfactual: Optional[Dict]
    hte: Optional[Dict]
    causal_shap: Optional[Dict]
    temporal_report: Optional[Dict]
    intervention_plan: Optional[Dict]

    # LLM outputs
    messages: Annotated[List, add_messages]
    clinical_narrative: str
    dialogue_response: str
    escalation_alert: bool
    alert_message: str

    # Routing
    next_agent: str
    error: Optional[str]


# ── Node Functions ────────────────────────────────────────────────────────────

def causal_computation_node(state: SepsisAgentState) -> Dict:
    """
    Node 1: Core SCM computation.
    Runs base SCM to get activation state, stage classification,
    and intervention plan. Deterministic — no LLM.
    """
    try:
        scm = SepsisStructuralCausalModel()
        activation_state = scm.get_activation_state(
            patient_id=state["patient_id"],
            window_id=state["window_id"],
            timestamp=state["timestamp"],
            vitals=state["vitals"],
            previous_sofa=state.get("previous_sofa", 0.0),
        )

        identifier = StageIdentifier()
        sc = identifier.classify(activation_state)
        activation_state.stage = sc.stage  # write back stage

        planner = InterventionPlanner(scm)
        plan = planner.plan(
            stage_classification=sc,
            state=activation_state,
            vitals=state["vitals"],
            current_hour_since_onset=state.get("current_hour_since_onset", 4.0),
            antibiotics_given_hour=state.get("antibiotics_given_hour"),
        )

        # Convert dataclasses to dicts for JSON serialization through state
        activation_dict = {
            "patient_id": activation_state.patient_id,
            "window_id": activation_state.window_id,
            "active_links": activation_state.active_links,
            "inactive_links": activation_state.inactive_links,
            "node_activations": activation_state.node_activations,
            "stage": activation_state.stage,
            "dominant_pathway": activation_state.dominant_pathway,
            "sofa_score": activation_state.sofa_score,
            "sofa_delta": activation_state.sofa_delta,
            "mortality_risk": activation_state.mortality_risk,
            "confidence": activation_state.confidence,
            "missingness_rate": activation_state.missingness_rate,
            "low_confidence_flag": activation_state.low_confidence_flag,
            "query_results": [
                {
                    "treatment": q.treatment, "outcome": q.outcome,
                    "effect_estimate": q.effect_estimate, "active": q.active,
                    "pathway": q.pathway, "confidence": q.confidence,
                }
                for q in activation_state.query_results
            ],
        }

        stage_dict = {
            "stage": sc.stage, "label": sc.label,
            "confidence": sc.confidence, "active_link_count": sc.active_link_count,
            "active_links": sc.active_links, "dominant_pathway": sc.dominant_pathway,
            "sofa_score": sc.sofa_score, "sofa_delta": sc.sofa_delta,
            "mortality_risk": sc.mortality_risk,
            "septic_shock_criteria": sc.septic_shock_criteria,
            "stage_rationale": sc.stage_rationale,
            "escalation_flag": sc.escalation_flag,
        }

        plan_dict = {
            "primary_intervention": plan.primary_intervention,
            "urgency": plan.urgency,
            "target_causal_link": plan.target_causal_link,
            "mechanism": plan.mechanism,
            "hours_earlier_recommended": plan.hours_earlier_recommended,
            "expected_sofa_reduction": plan.expected_sofa_reduction,
            "expected_mortality_benefit_pct": plan.expected_mortality_benefit_pct,
            "active_links_targeted": plan.active_links_targeted,
            "biomarker_triggers": plan.biomarker_triggers,
            "kumar_2006_context": plan.kumar_2006_context,
            "secondary_interventions": plan.secondary_interventions,
            "monitoring_targets": plan.monitoring_targets,
            "confidence": plan.confidence,
            "contraindications": plan.contraindications,
            "counterfactual": plan.counterfactual,
        }

        return {
            "activation_state": activation_dict,
            "stage_classification": stage_dict,
            "intervention_plan": plan_dict,
            "error": None,
        }

    except Exception as e:
        return {"error": f"causal_computation_node error: {str(e)}"}


def bayesian_inference_node(state: SepsisAgentState) -> Dict:
    """
    Node 2: Bayesian SCM — uncertainty quantification.
    Runs Monte Carlo over edge weight posteriors to produce
    credible intervals on all causal claims.
    """
    if state.get("error"):
        return {}

    try:
        bscm = BayesianSepsisScm()
        vitals = state["vitals"]
        act = state.get("activation_state", {})
        node_acts = act.get("node_activations", {})

        # Bayesian do-calculus queries
        q_bacterial = bscm.bayesian_do_query(
            "bacterial_load", node_acts.get("bacterial_load", 0),
            "sofa_score", node_acts, n_samples=1000
        )
        q_cytokine = bscm.bayesian_do_query(
            "cytokine_level", node_acts.get("cytokine_level", 0),
            "sofa_score", node_acts, n_samples=1000
        )

        bayesian_queries = {
            "bacterial_to_sofa": {
                "mean": q_bacterial.effect_mean,
                "ci_95": [q_bacterial.ci_lower_95, q_bacterial.ci_upper_95],
                "p_active": q_bacterial.p_large_effect,
                "active": q_bacterial.active,
            },
            "cytokine_to_sofa": {
                "mean": q_cytokine.effect_mean,
                "ci_95": [q_cytokine.ci_lower_95, q_cytokine.ci_upper_95],
                "p_active": q_cytokine.p_large_effect,
                "active": q_cytokine.active,
            },
        }

        # Bayesian counterfactual
        abx_hour = state.get("antibiotics_given_hour")
        current_hour = state.get("current_hour_since_onset", 4.0)
        cf_result = {}
        if abx_hour and abx_hour > 1.0:
            cf_result = bscm.bayesian_counterfactual(
                vitals, 1.0, abx_hour, n_samples=1000
            )

        # HTE estimation
        hte = bscm.estimate_hte(
            patient_id=state["patient_id"],
            vitals=vitals,
            intervention_hour=1.0,
            actual_hour=abx_hour or current_hour,
            patient_features=state.get("patient_features", {}),
        )

        # Causal SHAP
        causal_shap = bscm.causal_shap(vitals, node_acts, "sofa_score", n_samples=300)

        hte_dict = {
            "individual_effect_mean": hte.individual_effect_mean,
            "individual_effect_std": hte.individual_effect_std,
            "population_effect_mean": hte.population_effect_mean,
            "individual_deviation": hte.individual_deviation,
            "phenotype_cluster": hte.phenotype_cluster,
            "ci_lower": hte.ci_lower,
            "ci_upper": hte.ci_upper,
            "confidence": hte.confidence,
        }

        return {
            "bayesian_queries": bayesian_queries,
            "counterfactual": cf_result if cf_result else state["intervention_plan"].get("counterfactual", {}),
            "hte": hte_dict,
            "causal_shap": causal_shap,
        }

    except Exception as e:
        return {"error": f"bayesian_inference_node error: {str(e)}"}


def temporal_tracking_node(state: SepsisAgentState, memory_store: CausalMemoryStore) -> Dict:
    """
    Node 3: Temporal tracking — detect dominant driver shifts.
    Retrieves prior state from ChromaDB, computes delta, stores current.
    """
    if state.get("error"):
        return {}

    try:
        act_dict = state.get("activation_state", {})
        sc_dict = state.get("stage_classification", {})

        # Reconstruct lightweight activation state for tracker
        from ..scm.sepsis_scm import CausalActivationState
        act_state = CausalActivationState(
            patient_id=state["patient_id"],
            window_id=state["window_id"],
            timestamp=state["timestamp"],
            active_links=act_dict.get("active_links", {}),
            inactive_links=act_dict.get("inactive_links", {}),
            node_activations=act_dict.get("node_activations", {}),
            stage=sc_dict.get("stage", 0),
            dominant_pathway=act_dict.get("dominant_pathway", "unknown"),
            sofa_score=act_dict.get("sofa_score", 0),
            sofa_delta=act_dict.get("sofa_delta", 0),
            mortality_risk=act_dict.get("mortality_risk", 0),
            confidence=act_dict.get("confidence", 1.0),
            missingness_rate=act_dict.get("missingness_rate", 0),
            low_confidence_flag=act_dict.get("low_confidence_flag", False),
        )

        from ..tools.stage_identifier import StageClassification
        sc = StageClassification(
            stage=sc_dict.get("stage", 0),
            label=sc_dict.get("label", ""),
            confidence=sc_dict.get("confidence", 1.0),
            active_link_count=sc_dict.get("active_link_count", 0),
            active_links=sc_dict.get("active_links", []),
            dominant_pathway=sc_dict.get("dominant_pathway", ""),
            sofa_score=sc_dict.get("sofa_score", 0),
            sofa_delta=sc_dict.get("sofa_delta", 0),
            mortality_risk=sc_dict.get("mortality_risk", 0),
            septic_shock_criteria=sc_dict.get("septic_shock_criteria", False),
            stage_rationale=sc_dict.get("stage_rationale", ""),
            escalation_flag=sc_dict.get("escalation_flag", False),
        )

        tracker = TemporalTracker(memory_store)
        report = tracker.track(act_state, sc)

        report_dict = {
            "patient_id": report.patient_id,
            "window_id": report.window_id,
            "has_prior_state": report.has_prior_state,
            "escalation_alert": report.escalation_alert,
            "alert_type": report.alert_type,
            "alert_message": report.alert_message,
            "evolution_narrative": report.evolution_narrative,
            "windows_monitored": report.windows_monitored,
            "trajectory_trend": report.trajectory_trend,
            "similar_cases_count": len(report.similar_cases),
            "similar_cases_similarity": [
                s.get("similarity", 0) for s in report.similar_cases
            ],
            "delta": None,
        }

        if report.delta:
            report_dict["delta"] = {
                "newly_active_links": report.delta.newly_active_links,
                "newly_inactive_links": report.delta.newly_inactive_links,
                "strengthened_links": report.delta.strengthened_links,
                "weakened_links": report.delta.weakened_links,
                "dominant_pathway_changed": report.delta.dominant_pathway_changed,
                "previous_dominant": report.delta.previous_dominant,
                "current_dominant": report.delta.current_dominant,
                "stage_direction": report.delta.stage_direction,
                "sofa_delta": report.delta.sofa_delta,
                "sofa_trend": report.delta.sofa_trend,
                "total_activation_delta": report.delta.total_activation_delta,
            }

        return {
            "temporal_report": report_dict,
            "escalation_alert": report.escalation_alert,
            "alert_message": report.alert_message,
        }

    except Exception as e:
        return {"error": f"temporal_tracking_node error: {str(e)}"}


def narrative_synthesizer_node(state: SepsisAgentState, llm: Any) -> Dict:
    """
    Node 4: LLM Narrative Synthesis.

    THE ONLY NODE THAT CALLS THE LLM.

    The LLM receives fully structured causal outputs and translates them into
    clinical natural language. It is explicitly prohibited from generating causal
    claims not grounded in the DoWhy query results provided.

    This is the "grounded generation" constraint: every mechanistic claim in the
    output must be traceable to a specific number in the structured input.
    """
    if state.get("error") and not state.get("activation_state"):
        return {"clinical_narrative": f"Error in causal computation: {state.get('error')}"}

    if not LANGGRAPH_AVAILABLE:
        # Fallback narrative without LLM
        sc = state.get("stage_classification", {})
        plan = state.get("intervention_plan", {})
        narrative = _build_fallback_narrative(state, sc, plan)
        return {"clinical_narrative": narrative}

    sc = state.get("stage_classification", {})
    plan = state.get("intervention_plan", {})
    bq = state.get("bayesian_queries", {})
    cf = state.get("counterfactual", {})
    hte = state.get("hte", {})
    shap = state.get("causal_shap", {})
    temporal = state.get("temporal_report", {})

    system_prompt = """You are SepsisTrace's clinical narrative synthesizer. You receive structured outputs from a causal inference engine and translate them into clear clinical language.

STRICT RULES:
1. Every causal claim you make MUST be grounded in the structured data provided. Do not invent causal relationships.
2. Report uncertainty using the credible intervals provided — never state effects as precise point estimates without their CI.
3. Use clinical terminology appropriate for ICU physicians.
4. Highlight the most actionable finding first.
5. Keep the narrative under 300 words.
6. Format: [URGENCY] [Stage] [Dominant mechanism] [Key numbers] [Recommended action] [Counterfactual if relevant]"""

    structured_input = {
        "stage": sc.get("stage", 0),
        "stage_label": sc.get("label", ""),
        "urgency": plan.get("urgency", "MONITOR"),
        "sofa": sc.get("sofa_score", 0),
        "sofa_delta": sc.get("sofa_delta", 0),
        "mortality_risk": sc.get("mortality_risk", 0),
        "dominant_pathway": sc.get("dominant_pathway", ""),
        "target_causal_link": plan.get("target_causal_link", ""),
        "mechanism": plan.get("mechanism", ""),
        "primary_intervention": plan.get("primary_intervention", ""),
        "expected_sofa_reduction": plan.get("expected_sofa_reduction", 0),
        "expected_mortality_benefit_pct": plan.get("expected_mortality_benefit_pct", 0),
        "bayesian_bacterial_to_sofa": bq.get("bacterial_to_sofa", {}),
        "bayesian_cytokine_to_sofa": bq.get("cytokine_to_sofa", {}),
        "counterfactual_interpretation": cf.get("interpretation", ""),
        "hte_phenotype": hte.get("phenotype_cluster", ""),
        "hte_individual_vs_population": hte.get("individual_deviation", 0),
        "top_causal_shap": dict(list(shap.items())[:3]) if shap else {},
        "temporal_alert": temporal.get("escalation_alert", False),
        "temporal_alert_message": temporal.get("alert_message", ""),
        "kumar_2006_context": plan.get("kumar_2006_context", ""),
        "active_links": sc.get("active_links", [])[:5],
        "septic_shock_criteria": sc.get("septic_shock_criteria", False),
        "secondary_interventions": plan.get("secondary_interventions", []),
        "monitoring_targets": plan.get("monitoring_targets", []),
    }

    try:
        response = llm.invoke([
            SystemMessage(content=system_prompt),
            HumanMessage(content=json.dumps(structured_input, indent=2)),
        ])
        narrative = response.content
    except Exception as e:
        narrative = _build_fallback_narrative(state, sc, plan)

    return {"clinical_narrative": narrative}


def dialogue_agent_node(state: SepsisAgentState, llm: Any) -> Dict:
    """
    Node 5: Natural Language Causal Dialogue.

    Allows clinicians to ask natural language questions and receive
    causal answers grounded in the SCM:
    - "What if we gave vancomycin instead?"
    - "Why did the SOFA worsen in the last hour?"
    - "What's driving the lactate elevation?"
    - "What would happen if we increased fluids to 60 mL/kg?"

    The agent routes to the appropriate tool (counterfactual, SHAP, delta)
    and synthesizes a grounded answer.
    """
    query = state.get("dialogue_query", "")
    if not query:
        return {"dialogue_response": ""}

    if not LANGGRAPH_AVAILABLE:
        return {"dialogue_response": f"(LangGraph not available) Query received: {query}"}

    sc = state.get("stage_classification", {})
    act = state.get("activation_state", {})
    shap = state.get("causal_shap", {})
    temporal = state.get("temporal_report", {})
    cf = state.get("counterfactual", {})
    narrative = state.get("clinical_narrative", "")

    system = """You are SepsisTrace's clinical dialogue agent. You answer clinician questions about a specific patient's causal sepsis pathway. You have access to:
- The current causal activation state (which SCM edges are active)
- Causal SHAP values (what is driving the SOFA)
- Counterfactual analysis (what would happen under alternative treatments)
- Temporal trajectory (how the pathway has evolved)
- The clinical narrative from the current window

Answer ONLY based on the structured data provided. If a question requires a causal analysis not available in the data, say so explicitly. Never speculate beyond the data."""

    context = {
        "stage": sc.get("stage"),
        "sofa": sc.get("sofa_score"),
        "dominant_pathway": sc.get("dominant_pathway"),
        "active_links": sc.get("active_links", []),
        "causal_shap_top5": dict(list(shap.items())[:5]) if shap else {},
        "counterfactual_summary": cf.get("interpretation", ""),
        "temporal_trend": temporal.get("trajectory_trend", "unknown"),
        "temporal_alert": temporal.get("alert_message", ""),
        "current_narrative": narrative[:500],
    }

    try:
        response = llm.invoke([
            SystemMessage(content=system),
            HumanMessage(content=f"Question: {query}\n\nPatient data:\n{json.dumps(context, indent=2)}"),
        ])
        return {"dialogue_response": response.content}
    except Exception as e:
        return {"dialogue_response": f"Dialogue error: {str(e)}"}


def _build_fallback_narrative(state, sc, plan) -> str:
    """Deterministic fallback narrative without LLM — always available."""
    stage = sc.get("stage", 0)
    sofa = sc.get("sofa_score", 0)
    urgency = plan.get("urgency", "MONITOR")
    mortality = sc.get("mortality_risk", 0)
    active_count = sc.get("active_link_count", 0)
    dominant = sc.get("dominant_pathway", "unknown")
    target_link = plan.get("target_causal_link", "")
    mechanism = plan.get("mechanism", "")
    primary = plan.get("primary_intervention", "monitor")
    secondary = plan.get("secondary_interventions", [])
    kumar = plan.get("kumar_2006_context", "")

    cf = plan.get("counterfactual", {})
    cf_benefit = cf.get("mortality_benefit", 0) if isinstance(cf.get("mortality_benefit"), float) else \
                 cf.get("mortality_benefit", {}).get("mean", 0) if isinstance(cf.get("mortality_benefit"), dict) else 0

    narrative = (
        f"[{urgency}] Stage {stage}: {sc.get('label', '')}\n\n"
        f"SOFA {sofa:.1f} | Mortality risk {mortality:.1%} | "
        f"{active_count} causal links active | Dominant: {dominant}\n\n"
        f"MECHANISM: {mechanism}\n\n"
        f"TARGET: {target_link}\n\n"
        f"ACTION: {primary.upper()}"
    )
    if secondary:
        narrative += f"\nSecondary: {'; '.join(secondary[:2])}"
    if kumar:
        narrative += f"\n\nCONTEXT (Kumar 2006): {kumar}"
    if cf_benefit > 0:
        narrative += f"\n\nCOUNTERFACTUAL: Earlier intervention → {cf_benefit:.1%} mortality benefit"
    return narrative


# ── Graph Construction ────────────────────────────────────────────────────────

def build_sepsistrace_graph(
    memory_store: CausalMemoryStore,
    anthropic_api_key: Optional[str] = None,
) -> Any:
    """
    Build the LangGraph multi-agent graph.

    Returns a compiled LangGraph that can be invoked with a SepsisAgentState.
    Falls back gracefully if LangGraph or Anthropic SDK not available.
    """
    if not LANGGRAPH_AVAILABLE:
        # Return a simple callable that runs the deterministic pipeline
        return _build_fallback_pipeline(memory_store)

    # Initialize LLM
    llm = None
    if anthropic_api_key:
        try:
            llm = ChatAnthropic(
                model=CLAUDE_MODEL,
                api_key=anthropic_api_key,
                max_tokens=1024,
            )
        except Exception:
            pass

    # Bind memory_store and llm to node functions
    def temporal_node(state):
        return temporal_tracking_node(state, memory_store)

    def narrative_node(state):
        return narrative_synthesizer_node(state, llm)

    def dialogue_node(state):
        return dialogue_agent_node(state, llm)

    # Build graph
    workflow = StateGraph(SepsisAgentState)

    workflow.add_node("causal_computation", causal_computation_node)
    workflow.add_node("bayesian_inference",  bayesian_inference_node)
    workflow.add_node("temporal_tracking",   temporal_node)
    workflow.add_node("narrative_synthesis", narrative_node)
    workflow.add_node("dialogue",            dialogue_node)

    # Linear flow for standard window
    workflow.set_entry_point("causal_computation")
    workflow.add_edge("causal_computation", "bayesian_inference")
    workflow.add_edge("bayesian_inference",  "temporal_tracking")
    workflow.add_edge("temporal_tracking",   "narrative_synthesis")

    # Conditional: route to dialogue only if query present
    def route_after_narrative(state):
        return "dialogue" if state.get("dialogue_query") else END

    workflow.add_conditional_edges(
        "narrative_synthesis",
        route_after_narrative,
        {"dialogue": "dialogue", END: END},
    )
    workflow.add_edge("dialogue", END)

    return workflow.compile()


def _build_fallback_pipeline(memory_store):
    """Deterministic pipeline without LangGraph dependency."""
    def run(state: Dict) -> Dict:
        state = {**state}
        state.update(causal_computation_node(state))
        state.update(bayesian_inference_node(state))
        state.update(temporal_tracking_node(state, memory_store))
        sc = state.get("stage_classification", {})
        plan = state.get("intervention_plan", {})
        state["clinical_narrative"] = _build_fallback_narrative(state, sc, plan)
        state["dialogue_response"] = ""
        return state
    return run


# ── SepsisTrace Agent ─────────────────────────────────────────────────────────

class SepsisTraceAgent:
    """
    High-level interface to the SepsisTrace multi-agent system.
    Wraps the LangGraph graph with streaming support and result formatting.
    """

    def __init__(
        self,
        memory_dir: str = "./chroma_db",
        anthropic_api_key: Optional[str] = None,
    ):
        self.memory_store = CausalMemoryStore(persist_directory=memory_dir)
        self.graph = build_sepsistrace_graph(self.memory_store, anthropic_api_key)
        self._patient_sofa_history: Dict[str, float] = {}

    def process_window(
        self,
        patient_id: str,
        window_id: int,
        vitals: Dict,
        patient_features: Optional[Dict] = None,
        current_hour_since_onset: float = 4.0,
        antibiotics_given_hour: Optional[float] = None,
        dialogue_query: Optional[str] = None,
    ) -> Dict:
        """
        Process one hourly monitoring window for a patient.
        Returns full structured result including narrative and alerts.
        """
        previous_sofa = self._patient_sofa_history.get(patient_id, 0.0)

        initial_state: SepsisAgentState = {
            "patient_id": patient_id,
            "window_id": window_id,
            "timestamp": time.time(),
            "vitals": vitals,
            "patient_features": patient_features or {},
            "previous_sofa": previous_sofa,
            "current_hour_since_onset": current_hour_since_onset,
            "antibiotics_given_hour": antibiotics_given_hour,
            "dialogue_query": dialogue_query,
            "activation_state": None,
            "stage_classification": None,
            "bayesian_queries": None,
            "counterfactual": None,
            "hte": None,
            "causal_shap": None,
            "temporal_report": None,
            "intervention_plan": None,
            "messages": [],
            "clinical_narrative": "",
            "dialogue_response": "",
            "escalation_alert": False,
            "alert_message": "",
            "next_agent": "causal_computation",
            "error": None,
        }

        # Run the graph (or fallback pipeline)
        if callable(self.graph) and not LANGGRAPH_AVAILABLE:
            result = self.graph(initial_state)
        else:
            result = self.graph.invoke(initial_state)

        # Update SOFA history
        sofa = result.get("stage_classification", {}).get("sofa_score", 0)
        self._patient_sofa_history[patient_id] = sofa

        return result

    def ask(
        self,
        patient_id: str,
        window_id: int,
        vitals: Dict,
        question: str,
        **kwargs,
    ) -> str:
        """
        Natural language causal Q&A interface.
        Example: agent.ask(patient_id, window_id, vitals, "What's driving the lactate?")
        """
        result = self.process_window(
            patient_id=patient_id,
            window_id=window_id,
            vitals=vitals,
            dialogue_query=question,
            **kwargs,
        )
        return result.get("dialogue_response", result.get("clinical_narrative", ""))

    def get_trajectory(self, patient_id: str) -> List[Dict]:
        return self.memory_store.get_patient_trajectory(patient_id)

    def memory_stats(self) -> Dict:
        return {
            "total_windows": self.memory_store.count(),
            "total_patients": self.memory_store.patient_count(),
        }
