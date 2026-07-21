"""
SepsisTrace Ultra-Advanced Demo.

Full pipeline demonstration:
1. MIMIC-IV calibrated synthetic cohort (PatientSimulator fallback)
2. FCI latent confounder detection on patient subgraph
3. Bayesian SCM with MC uncertainty (2000 samples)
4. Causal debate (2 Claude agents argue the classification)
5. SSC 2021 guidelines RAG retrieval
6. Causal graph ASCII visualization
7. Rich terminal dashboard with live updates
8. Ablation study showing SCM contribution
9. Full evaluation metrics with bootstrap CI

Run:
    $env:PYTHONIOENCODING = "utf-8"
    $env:ANTHROPIC_API_KEY = "sk-..."
    cd C:/Users/jawahar/Desktop/AbsorbAI
    & "c:/users/jawahar/jarvis/venv/Scripts/python.exe" -m sepsis_trace.demo_advanced
"""

import os
import sys
import time

# Ensure proper encoding
if sys.stdout.encoding != "utf-8":
    import io
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")

# ── Imports ───────────────────────────────────────────────────────────────────
from sepsis_trace.agent.orchestrator import SepsisTraceAgent
from sepsis_trace.agent.debate_agent import CausalDebateAgent
from sepsis_trace.scm.sepsis_scm import SepsisStructuralCausalModel
from sepsis_trace.scm.bayesian_scm import BayesianSepsisScm
from sepsis_trace.scm.fci_discovery import FCILatentConfounderDetector
from sepsis_trace.scm.causal_graph_viz import CausalGraphVisualizer
from sepsis_trace.tools.stage_identifier import StageIdentifier
from sepsis_trace.tools.intervention_planner import InterventionPlanner
from sepsis_trace.memory.guidelines_rag import SurvivingSepsisRAG
from sepsis_trace.memory.causal_memory import CausalMemoryStore
from sepsis_trace.data.patient_simulator import PatientSimulator
from sepsis_trace.data.mimic_extractor import MimicExtractor
from sepsis_trace.evaluation.ablation import AblationRunner
from sepsis_trace.evaluation.metrics import SepsisEvaluator
from sepsis_trace.ui.dashboard import SepsisTraceDashboard

try:
    from rich.console import Console
    from rich.rule import Rule
    from rich.panel import Panel
    from rich.text import Text
    from rich import print as rprint
    RICH = True
    console = Console()
except ImportError:
    RICH = False
    console = None

API_KEY = os.getenv("ANTHROPIC_API_KEY")


def section(title: str):
    if RICH:
        console.print(Rule(f"[bold cyan]{title}[/bold cyan]"))
    else:
        print(f"\n{'='*70}\n{title}\n{'='*70}")


def info(msg: str, style: str = ""):
    if RICH:
        console.print(msg, style=style)
    else:
        print(msg)


# ── Step 1: Generate Patient ──────────────────────────────────────────────────

def demo_patient_generation():
    section("STEP 1 — MIMIC-IV Calibrated Patient Generation")
    extractor = MimicExtractor(connection_string=None)  # falls back to simulator
    records = extractor.extract_cohort(n_patients=3)
    info(f"Generated {len(records)} synthetic MIMIC-IV calibrated patients")
    for r in records:
        info(f"  Patient {r.subject_id}: age {r.age}, {r.gender}, "
             f"abx_hour={r.antibiotic_first_hour:.1f}, "
             f"SOFA_admission={r.sofa_at_admission:.1f}, "
             f"mortality={'YES' if r.outcome_mortality else 'NO'}")
    return records


# ── Step 2: FCI Discovery ─────────────────────────────────────────────────────

def demo_fci_discovery(record):
    section("STEP 2 — FCI Latent Confounder Discovery")
    trajectory = record.hourly_windows[:20]
    detector = FCILatentConfounderDetector()
    result = detector.analyse(str(record.subject_id), trajectory, alpha=0.05)

    info(f"FCI available: {result.fci_available}")
    info(f"Windows analysed: {result.n_windows}")
    if result.latent_confounders:
        info(f"[bold red]Latent confounders detected ({len(result.latent_confounders)}):[/bold red]" if RICH
             else f"Latent confounders ({len(result.latent_confounders)}):")
        for lc in result.likely_latent_confounders[:3]:
            info(f"  {lc}")
    else:
        info("No latent confounders detected — SCM structure supported by FCI")

    info(f"SCM edges confirmed: {result.scm_edges_confirmed}")
    info(f"SCM edges confounded: {result.scm_edges_confounded}")
    info(f"Recommendation: {result.recommendation}")
    return result


# ── Step 3: Bayesian SCM ─────────────────────────────────────────────────────

def demo_bayesian_scm(record, fci_result):
    section("STEP 3 — Bayesian SCM with Monte Carlo Uncertainty")
    scm = SepsisStructuralCausalModel()
    bscm = BayesianSepsisScm()

    vitals = record.hourly_windows[min(4, len(record.hourly_windows)-1)]
    state = scm.get_activation_state(
        str(record.subject_id), 4, 4.0, vitals, previous_sofa=0.0
    )

    info(f"SOFA: {state.sofa_score:.1f} | Active links: {len(state.active_links)}")
    info(f"Dominant pathway: {state.dominant_pathway}")

    # Apply FCI confidence adjustments
    if fci_result.scm_edges_confounded:
        detector = FCILatentConfounderDetector()
        detector.apply_confidence_adjustments(bscm, fci_result)
        info(f"FCI confidence adjustments applied to {len(fci_result.scm_edges_confounded)} edges")

    # Bayesian queries
    node_acts = state.node_activations
    bq = bscm.bayesian_do_query(
        "bacterial_load", node_acts.get("bacterial_load", 0.3),
        "sofa_score", node_acts, n_samples=2000
    )
    info(f"\nBayesian do-query: P(SOFA | do(bacterial_load))")
    info(f"  Mean: {bq.effect_mean:.3f} +/- {bq.effect_std:.3f}")
    info(f"  95% CI: [{bq.ci_lower_95:.3f}, {bq.ci_upper_95:.3f}]")
    info(f"  P(effect active): {bq.p_large_effect:.3f}")

    # Bayesian counterfactual
    abx_hour = record.antibiotic_first_hour or 5.0
    cf = bscm.bayesian_counterfactual(vitals, 1.0, abx_hour, n_samples=2000)
    info(f"\nBayesian counterfactual (abx hour 1 vs hour {abx_hour:.1f}):")
    sr = cf.get("sofa_reduction", {})
    mb = cf.get("mortality_benefit", {})
    info(f"  SOFA reduction: {sr.get('mean',0):.2f} [{sr.get('ci_lower_95',0):.2f}-{sr.get('ci_upper_95',0):.2f}]")
    info(f"  Mortality benefit: {mb.get('mean',0):.1%} [{mb.get('ci_lower_95',0):.1%}-{mb.get('ci_upper_95',0):.1%}]")
    info(f"  P(SOFA reduction > 1.5): {cf.get('p_sofa_reduction_gt_1',0):.2f}")
    info(f"  Interpretation: {cf.get('interpretation','')}")

    # Causal SHAP
    shap = bscm.causal_shap(vitals, node_acts, "sofa_score", n_samples=300)
    info(f"\nCausal SHAP (top 5 causal drivers of SOFA):")
    for feat, val in list(shap.items())[:5]:
        direction = "UP" if val > 0 else "DOWN"
        info(f"  {feat:<25} {direction} {abs(val):.4f}")

    # HTE
    hte = bscm.estimate_hte(
        str(record.subject_id), vitals, 1.0, abx_hour,
        {"age": record.age}
    )
    info(f"\nHeterogeneeous Treatment Effect (T4 method):")
    info(f"  Phenotype: {hte.phenotype_cluster}")
    info(f"  Individual effect: {hte.individual_effect_mean:.3f} +/- {hte.individual_effect_std:.3f}")
    info(f"  vs Population: {hte.population_effect_mean:.3f}")
    info(f"  Deviation: {hte.individual_deviation:+.3f}")

    # Posterior summary
    summary = bscm.get_posterior_summary()
    info(f"\nBayesian posterior summary (first 3 edges):")
    for edge, data in list(summary.items())[:3]:
        info(f"  {edge:<35} prior={data['prior_mean']:.3f} "
             f"posterior={data['posterior_mean']:.3f} "
             f"drift={data['drift_from_prior']:+.3f}")

    return state, bscm, shap, hte, cf


# ── Step 4: Causal Graph Visualization ───────────────────────────────────────

def demo_graph_viz(state):
    section("STEP 4 — Causal Graph Visualization")
    viz = CausalGraphVisualizer()

    # ASCII art (terminal)
    ascii_art = viz.generate_ascii(
        node_activations=state.node_activations,
        active_links=state.active_links,
        stage=state.stage,
        sofa=state.sofa_score,
        mortality_risk=state.mortality_risk,
        patient_id=state.patient_id,
    )
    print(ascii_art)

    # DOT notation (for graphviz rendering)
    dot = viz.generate_dot(
        node_activations=state.node_activations,
        active_links=state.active_links,
        stage=state.stage,
        title=f"SepsisTrace SCM | Patient {state.patient_id} | SOFA {state.sofa_score:.1f}",
    )
    info(f"\nDOT notation (pipe to graphviz for PNG):")
    info(dot[:500] + "..." if len(dot) > 500 else dot)

    # JSON state for web dashboard
    json_state = viz.generate_json_state(
        node_activations=state.node_activations,
        active_links=state.active_links,
        inactive_links=state.inactive_links,
        stage=state.stage,
        sofa=state.sofa_score,
        mortality_risk=state.mortality_risk,
    )
    info(f"\nJSON graph state: {len(json_state['nodes'])} nodes, {len(json_state['edges'])} edges")
    info(f"  Stage: {json_state['stage']} | Active links: {json_state['active_link_count']}/{json_state['total_links']}")


# ── Step 5: Guidelines RAG ───────────────────────────────────────────────────

def demo_guidelines_rag(state):
    section("STEP 5 — Surviving Sepsis Campaign 2021 Guidelines RAG")
    rag = SurvivingSepsisRAG(persist_directory="./chroma_demo_db")
    passages = rag.retrieve_for_stage(state.stage, state.dominant_pathway, n_results=2)
    info(f"Retrieved {len(passages)} relevant SSC 2021 guideline passages:")
    for p in passages:
        info(f"\n  [{p.section}] ({p.grade})")
        info(f"  {p.text[:250]}...")
        info(f"  Source: {p.citation}")

    formatted = rag.format_for_llm(passages)
    info(f"\nFormatted for LLM injection ({len(formatted)} chars)")
    return passages


# ── Step 6: Causal Debate ────────────────────────────────────────────────────

def demo_causal_debate(record, state):
    section("STEP 6 — Causal Debate (SCM Defender vs Devil's Advocate)")
    scm = SepsisStructuralCausalModel()
    bscm = BayesianSepsisScm()
    vitals = record.hourly_windows[min(4, len(record.hourly_windows)-1)]
    identifier = StageIdentifier()
    sc = identifier.classify(state)

    node_acts = state.node_activations
    bq = {
        "bacterial_to_sofa": {
            "mean": 0.8, "ci_95": [0.5, 1.1], "p_active": 0.85, "active": True
        },
        "cytokine_to_sofa": {
            "mean": 0.6, "ci_95": [0.3, 0.9], "p_active": 0.72, "active": True
        },
    }

    planner = InterventionPlanner(scm)
    plan = planner.plan(sc, state, vitals, current_hour_since_onset=4.0,
                        antibiotics_given_hour=record.antibiotic_first_hour)

    sc_dict = {
        "stage": sc.stage, "label": sc.label, "confidence": sc.confidence,
        "active_link_count": sc.active_link_count, "active_links": sc.active_links,
        "dominant_pathway": sc.dominant_pathway, "sofa_score": sc.sofa_score,
        "sofa_delta": sc.sofa_delta, "mortality_risk": sc.mortality_risk,
        "septic_shock_criteria": sc.septic_shock_criteria,
        "stage_rationale": sc.stage_rationale,
    }
    plan_dict = {
        "urgency": plan.urgency, "primary_intervention": plan.primary_intervention,
        "target_causal_link": plan.target_causal_link,
        "mechanism": plan.mechanism[:200],
        "expected_sofa_reduction": plan.expected_sofa_reduction,
        "expected_mortality_benefit_pct": plan.expected_mortality_benefit_pct,
    }

    debater = CausalDebateAgent(anthropic_api_key=API_KEY, n_rounds=2)
    result = debater.debate(
        patient_id=str(record.subject_id),
        window_id=4,
        stage_classification=sc_dict,
        bayesian_queries=bq,
        intervention_plan=plan_dict,
    )

    info(f"\nDebate result:")
    info(f"  Original stage: {result.original_stage} -> Resolved stage: {result.resolved_stage}")
    info(f"  Classification changed: {result.classification_changed}")
    info(f"  Resolved confidence: {result.resolved_confidence:.1%}")
    info(f"  Defender wins: {result.defender_won_points} | Challenger wins: {result.challenger_won_points}")
    info(f"  Summary: {result.debate_summary}")
    info(f"  Recommendation: {result.synthesized_recommendation}")
    if result.contested_claims:
        info(f"  Contested (unresolved): {result.contested_claims}")
    if result.confirmed_claims:
        info(f"  Confirmed: {result.confirmed_claims[:2]}")

    if result.rounds:
        info(f"\nRound 1 debate:")
        r = result.rounds[0]
        info(f"  Defender: {r.defender_claim[:200]}")
        info(f"  Challenger: {r.challenger_claim[:200]}")


# ── Step 7: Full Agent Pipeline ───────────────────────────────────────────────

def demo_full_agent_pipeline(record):
    section("STEP 7 — Full Multi-Agent LangGraph Pipeline")
    agent = SepsisTraceAgent(
        memory_dir="./chroma_demo_db",
        anthropic_api_key=API_KEY,
    )
    dashboard = SepsisTraceDashboard(n_patients=1)

    pid = str(record.subject_id)
    n_windows = min(8, len(record.hourly_windows))
    info(f"Running {n_windows} hourly windows for patient {pid}...")

    with dashboard.live():
        for window_id in range(n_windows):
            vitals = record.hourly_windows[window_id]
            result = agent.process_window(
                patient_id=pid,
                window_id=window_id,
                vitals=vitals,
                patient_features={"age": record.age},
                current_hour_since_onset=float(window_id),
                antibiotics_given_hour=record.antibiotic_first_hour,
            )
            dashboard.update(pid, result)
            time.sleep(0.5)

    info(f"\nFull pipeline complete.")
    info(f"Memory store: {agent.memory_stats()}")

    # Natural language dialogue demo
    if API_KEY:
        info(f"\nCausal dialogue demo:")
        last_vitals = record.hourly_windows[min(7, len(record.hourly_windows)-1)]
        answer = agent.ask(
            patient_id=pid,
            window_id=7,
            vitals=last_vitals,
            question="What is the primary causal driver of the SOFA elevation in this patient?",
            patient_features={"age": record.age},
            antibiotics_given_hour=record.antibiotic_first_hour,
        )
        info(f"Q: What is the primary causal driver of the SOFA elevation?")
        info(f"A: {answer[:500]}")


# ── Step 8: Ablation Study ───────────────────────────────────────────────────

def demo_ablation():
    section("STEP 8 — Ablation Study (SCM vs No-SCM vs No-Memory)")
    sim = PatientSimulator(seed=999)
    windows = []
    for i in range(20):
        patient = sim.generate_patient(f"ABL{i:04d}", n_hours=12)
        identifier = StageIdentifier()
        for hour in range(12):
            vitals = patient.vitals_trajectory[hour]
            qsofa = identifier.compute_qsofa(vitals)
            windows.append({
                "patient_id": f"ABL{i:04d}",
                "window_id": hour,
                "vitals": vitals,
                "true_stage": vitals.get("_true_stage", 0),
                "qsofa_positive": qsofa["positive"],
            })

    runner = AblationRunner()
    results = runner.run_full_ablation(windows, n_bootstrap=200)
    runner.print_ablation_table(results)


# ── Step 9: Evaluation ───────────────────────────────────────────────────────

def demo_evaluation():
    section("STEP 9 — Full Evaluation (30 patients, bootstrap CI)")
    sim = PatientSimulator(seed=777)
    scm = SepsisStructuralCausalModel()
    identifier = StageIdentifier()

    predictions = []
    ground_truth = []

    for i in range(30):
        patient = sim.generate_patient(f"EVAL{i:04d}", n_hours=24)
        pid = f"EVAL{i:04d}"
        prev_sofa = 0.0

        for hour in range(min(24, len(patient.vitals_trajectory))):
            vitals = patient.vitals_trajectory[hour]
            state = scm.get_activation_state(pid, hour, float(hour), vitals, prev_sofa)
            sc = identifier.classify(state)
            state.stage = sc.stage
            prev_sofa = state.sofa_score

            qsofa = identifier.compute_qsofa(vitals)
            cf = scm.counterfactual_antibiotic_timing(vitals, 1.0, patient.antibiotic_given_hour)

            predictions.append({
                "patient_id": pid, "window_id": hour,
                "predicted_stage": sc.stage,
                "escalation_alert": sc.escalation_flag,
                "counterfactual": cf,
                "qsofa_positive": qsofa["positive"],
            })
            ground_truth.append({
                "patient_id": pid, "window_id": hour,
                "true_stage": vitals.get("_true_stage", 0),
                "qsofa_positive": qsofa["positive"],
            })

    evaluator = SepsisEvaluator()
    report = evaluator.evaluate_cohort(predictions, ground_truth, n_bootstrap=500)

    info(f"\nEVALUATION RESULTS:")
    info(f"  Patients: {report.n_patients} | Windows: {report.n_windows}")
    info(f"  Overall accuracy: {report.overall_accuracy:.3f} [{report.accuracy_ci_lower:.3f}-{report.accuracy_ci_upper:.3f}]")
    info(f"\n  Per-stage metrics:")
    for m in report.per_stage_metrics:
        info(f"    Stage {m.stage}: P={m.precision:.3f} R={m.recall:.3f} F1={m.f1:.3f} (N={m.n_true})")
    info(f"\n  Lead time vs qSOFA:")
    info(f"    Median: {report.lead_time_median:.2f}h | Mean: {report.lead_time_mean:.2f}h")
    info(f"    P25: {report.lead_time_p25:.2f}h | P75: {report.lead_time_p75:.2f}h")
    info(f"    qSOFA fired first in {report.lead_time_negative_n} patients")
    info(f"\n  Counterfactual direction correct: {report.counterfactual_direction_correct:.1%}")
    info(f"  Kumar 2006 correlation: {report.kumar_correlation:.3f}")
    info(f"  False escalation rate: {report.false_escalation_rate:.1%}")
    info(f"\n  vs Epic Sepsis Model baseline: AUROC 0.63, sensitivity 33%")
    info(f"  (Wong et al., JAMA Internal Medicine 2021)")


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    if RICH:
        console.print(
            Panel(
                "[bold cyan]SepsisTrace — Ultra-Advanced Causal LLM Agent for ICU Sepsis Management[/bold cyan]\n"
                "Grounded in: Sepsis-3 (Singer 2016) | Kumar 2006 | Pearl do-calculus | DoWhy | T4 method | SSC 2021\n"
                "Components: Bayesian SCM | FCI Discovery | Causal Debate | SSC RAG | Multi-agent LangGraph | ChromaDB",
                border_style="cyan",
            )
        )
    else:
        print("="*72)
        print("SepsisTrace — Ultra-Advanced Causal LLM Agent for ICU Sepsis Management")
        print("="*72)

    records = demo_patient_generation()
    record = records[0]

    fci_result = demo_fci_discovery(record)
    state, bscm, shap, hte, cf = demo_bayesian_scm(record, fci_result)
    demo_graph_viz(state)
    demo_guidelines_rag(state)
    demo_causal_debate(record, state)
    demo_full_agent_pipeline(record)
    demo_ablation()
    demo_evaluation()

    if RICH:
        console.print(Rule("[bold green]SepsisTrace Demo Complete[/bold green]"))
    else:
        print("\n" + "="*72 + "\nSepsisTrace Demo Complete\n" + "="*72)


if __name__ == "__main__":
    main()
