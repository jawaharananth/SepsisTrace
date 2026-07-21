"""
SepsisTrace — Main Entry Point.

Usage:
    python -m sepsis_trace.main demo          # Run demo on 3 synthetic patients
    python -m sepsis_trace.main evaluate      # Run full evaluation on 100-patient cohort
    python -m sepsis_trace.main ablation      # Run ablation study
    python -m sepsis_trace.main ask           # Interactive causal Q&A session
    python -m sepsis_trace.main patient P001  # Run single patient simulation

Environment variables:
    ANTHROPIC_API_KEY  — required for LLM narrative synthesis
    SEPSISTRACE_DB     — ChromaDB directory (default: ./chroma_db)
"""

import os
import sys
import time
import json
from typing import Optional

try:
    from rich.console import Console
    from rich.table import Table
    from rich.panel import Panel
    from rich.progress import Progress, SpinnerColumn, TextColumn, BarColumn
    from rich.text import Text
    from rich.columns import Columns
    from rich import print as rprint
    RICH_AVAILABLE = True
except ImportError:
    RICH_AVAILABLE = False

from .agent.orchestrator import SepsisTraceAgent
from .data.patient_simulator import PatientSimulator
from .evaluation.ablation import AblationRunner
from .evaluation.metrics import SepsisEvaluator


console = Console() if RICH_AVAILABLE else None


def _print(msg: str, style: str = ""):
    if RICH_AVAILABLE and console:
        console.print(msg, style=style)
    else:
        print(msg)


def _print_window_result(result: Dict, window_id: int):
    """Pretty-print one monitoring window result."""
    sc   = result.get("stage_classification", {})
    plan = result.get("intervention_plan", {})
    bq   = result.get("bayesian_queries", {})
    hte  = result.get("hte", {})
    shap = result.get("causal_shap", {})
    temp = result.get("temporal_report", {})
    narr = result.get("clinical_narrative", "")

    stage  = sc.get("stage", 0)
    urgency = plan.get("urgency", "MONITOR")

    STAGE_COLORS = {0: "green", 1: "yellow", 2: "orange3", 3: "red"}
    URGENCY_COLORS = {"MONITOR": "green", "ROUTINE": "blue", "URGENT": "yellow", "IMMEDIATE": "bold red"}

    color = STAGE_COLORS.get(stage, "white")
    u_color = URGENCY_COLORS.get(urgency, "white")

    if not RICH_AVAILABLE:
        print(f"\n{'='*70}")
        print(f"WINDOW {window_id:03d} | Stage {stage} | SOFA {sc.get('sofa_score', 0):.1f} | {urgency}")
        print(f"Active links: {sc.get('active_link_count', 0)}")
        print(f"Dominant pathway: {sc.get('dominant_pathway', '')}")
        print(f"Mortality risk: {sc.get('mortality_risk', 0):.1%}")
        print(f"\nClinical Narrative:\n{narr}")
        if result.get("escalation_alert"):
            print(f"\n!!! ESCALATION ALERT: {result.get('alert_message', '')}")
        return

    # Rich output
    stage_text = Text(f"Stage {stage}: {sc.get('label', '')}", style=f"bold {color}")
    urgency_text = Text(f"[{urgency}]", style=f"bold {u_color}")

    console.rule(f"[bold]Window {window_id:03d}[/bold]", style=color)

    # Summary row
    summary = Table(show_header=False, box=None, padding=(0, 2))
    summary.add_column(style="bold")
    summary.add_column()
    summary.add_row("Stage",    f"[{color}]{stage}[/{color}] — {sc.get('label', '')}")
    summary.add_row("Urgency",  f"[{u_color}]{urgency}[/{u_color}]")
    summary.add_row("SOFA",     f"{sc.get('sofa_score', 0):.1f} (delta {sc.get('sofa_delta', 0):+.1f}/hr)")
    summary.add_row("Mortality",f"{sc.get('mortality_risk', 0):.1%}")
    summary.add_row("Pathway",  sc.get("dominant_pathway", ""))
    summary.add_row("Links",    f"{sc.get('active_link_count', 0)} active")
    if sc.get("septic_shock_criteria"):
        summary.add_row("[bold red]SHOCK[/bold red]", "Sepsis-3 septic shock criteria met")
    console.print(summary)

    # Bayesian queries
    if bq:
        bq_table = Table(title="Bayesian Do-Calculus Queries", show_lines=True)
        bq_table.add_column("Query", style="cyan")
        bq_table.add_column("Effect", justify="right")
        bq_table.add_column("95% CI", justify="right")
        bq_table.add_column("P(active)", justify="right")
        for qname, qdata in bq.items():
            bq_table.add_row(
                qname,
                f"{qdata.get('mean', 0):.3f}",
                f"[{qdata.get('ci_95', [0,0])[0]:.3f}, {qdata.get('ci_95', [0,0])[1]:.3f}]",
                f"{qdata.get('p_active', 0):.2f}",
            )
        console.print(bq_table)

    # Causal SHAP top 5
    if shap:
        shap_items = list(shap.items())[:5]
        shap_table = Table(title="Causal SHAP Attribution (Top 5)", show_lines=True)
        shap_table.add_column("Feature", style="cyan")
        shap_table.add_column("Causal Contribution", justify="right")
        shap_table.add_column("Direction", justify="center")
        for feat, val in shap_items:
            direction = "↑ SOFA" if val > 0 else "↓ SOFA"
            color_s = "red" if val > 0 else "green"
            shap_table.add_row(feat, f"{val:.4f}", f"[{color_s}]{direction}[/{color_s}]")
        console.print(shap_table)

    # HTE
    if hte:
        console.print(Panel(
            f"Phenotype: [bold]{hte.get('phenotype_cluster', '')}[/bold]\n"
            f"Individual effect: {hte.get('individual_effect_mean', 0):.3f} "
            f"± {hte.get('individual_effect_std', 0):.3f}\n"
            f"vs. Population: {hte.get('population_effect_mean', 0):.3f} "
            f"(deviation: {hte.get('individual_deviation', 0):+.3f})\n"
            f"CI: [{hte.get('ci_lower', 0):.3f}, {hte.get('ci_upper', 0):.3f}]",
            title="Heterogeneous Treatment Effect (T4 Method)",
            border_style="blue",
        ))

    # Narrative
    if narr:
        console.print(Panel(narr, title="Clinical Narrative", border_style="green"))

    # Escalation alert
    if result.get("escalation_alert"):
        console.print(Panel(
            f"[bold red]{result.get('alert_message', '')}[/bold red]",
            title="⚠ ESCALATION ALERT",
            border_style="red",
        ))

    # Temporal
    if temp and temp.get("has_prior_state"):
        delta = temp.get("delta", {})
        if delta:
            trend = temp.get("trajectory_trend", "unknown")
            trend_color = {"deteriorating": "red", "stable": "yellow", "improving": "green"}.get(trend, "white")
            console.print(
                f"Temporal: Trend [{trend_color}]{trend}[/{trend_color}] | "
                f"Windows: {temp.get('windows_monitored', 1)} | "
                f"SOFA delta: {delta.get('sofa_delta', 0):+.2f}"
            )


def run_demo(api_key: Optional[str] = None):
    """Demo: 3 synthetic patients, 12 hourly windows each."""
    _print("\n[bold cyan]SepsisTrace — Causal LLM Agent for ICU Sepsis Management[/bold cyan]" if RICH_AVAILABLE
           else "\nSepsisTrace — Causal LLM Agent for ICU Sepsis Management")
    _print("Literature grounding: Sepsis-3 (Singer 2016), Kumar 2006, DoWhy (Sharma 2020)\n")

    sim = PatientSimulator(seed=42)
    agent = SepsisTraceAgent(
        memory_dir="./chroma_demo_db",
        anthropic_api_key=api_key,
    )

    DEMO_PATIENTS = [
        {"id": "DEMO001", "abx_delay": 1.5,  "label": "Early antibiotic (good outcome)"},
        {"id": "DEMO002", "abx_delay": 6.0,  "label": "Delayed antibiotic (moderate)"},
        {"id": "DEMO003", "abx_delay": 12.0, "label": "Very delayed (critical)"},
    ]

    for demo in DEMO_PATIENTS:
        _print(f"\n{'='*80}")
        _print(f"Patient {demo['id']}: {demo['label']}")
        _print(f"Antibiotic delay: {demo['abx_delay']} hours (Kumar 2006: +"
               f"{demo['abx_delay'] * 7.6:.1f}% mortality vs. hour-1 administration)")
        _print(f"{'='*80}")

        patient = sim.generate_patient(demo["id"], n_hours=24, antibiotic_delay_hours=demo["abx_delay"])

        for window_id in range(0, 12):  # 12-hour monitoring window
            vitals = patient.vitals_trajectory[window_id]
            result = agent.process_window(
                patient_id=demo["id"],
                window_id=window_id,
                vitals=vitals,
                patient_features={
                    "age": patient.age,
                    "immunocompromised": "immunosuppressed" in patient.comorbidities,
                    "baseline_sofa": 0.0,
                },
                current_hour_since_onset=float(window_id),
                antibiotics_given_hour=patient.antibiotic_given_hour,
            )
            _print_window_result(result, window_id)
            time.sleep(0.1)  # brief pause between windows

    # Memory stats
    stats = agent.memory_stats()
    _print(f"\nMemory store: {stats['total_windows']} windows, {stats['total_patients']} patients")


def run_evaluation(api_key: Optional[str] = None, n_patients: int = 50):
    """Full evaluation on synthetic cohort."""
    _print(f"\nRunning evaluation on {n_patients}-patient synthetic cohort...")

    sim = PatientSimulator(seed=123)
    agent = SepsisTraceAgent(memory_dir="./chroma_eval_db", anthropic_api_key=api_key)

    predictions = []
    ground_truth = []

    if RICH_AVAILABLE:
        with Progress(
            SpinnerColumn(),
            TextColumn("[progress.description]{task.description}"),
            BarColumn(),
            TextColumn("[progress.percentage]{task.percentage:>3.0f}%"),
        ) as progress:
            task = progress.add_task("Processing patients...", total=n_patients)
            for i in range(n_patients):
                _process_eval_patient(sim, agent, i, predictions, ground_truth)
                progress.update(task, advance=1)
    else:
        for i in range(n_patients):
            _process_eval_patient(sim, agent, i, predictions, ground_truth)
            if i % 10 == 0:
                print(f"  {i}/{n_patients} patients processed...")

    evaluator = SepsisEvaluator()
    report = evaluator.evaluate_cohort(predictions, ground_truth, n_bootstrap=500)

    _print(f"\n{'='*60}")
    _print("EVALUATION RESULTS")
    _print(f"{'='*60}")
    _print(f"Patients:  {report.n_patients}")
    _print(f"Windows:   {report.n_windows}")
    _print(f"Accuracy:  {report.overall_accuracy:.3f} [{report.accuracy_ci_lower:.3f}–{report.accuracy_ci_upper:.3f}]")
    _print(f"\nPer-Stage Metrics:")
    for m in report.per_stage_metrics:
        _print(f"  Stage {m.stage}: P={m.precision:.3f} R={m.recall:.3f} F1={m.f1:.3f} (N={m.n_true})")
    _print(f"\nLead time vs qSOFA:")
    _print(f"  Median: {report.lead_time_median:.2f}h | Mean: {report.lead_time_mean:.2f}h")
    _print(f"  P25: {report.lead_time_p25:.2f}h | P75: {report.lead_time_p75:.2f}h")
    _print(f"  qSOFA fired first in {report.lead_time_negative_n} patients")
    _print(f"\nCounterfactual direction correct: {report.counterfactual_direction_correct:.1%}")
    _print(f"Kumar correlation: {report.kumar_correlation:.3f}")
    _print(f"False escalation rate: {report.false_escalation_rate:.1%}")


def _process_eval_patient(sim, agent, i, predictions, ground_truth):
    patient_id = f"EVAL{i+1:04d}"
    patient = sim.generate_patient(patient_id, n_hours=24)
    prev_sofa = 0.0

    for hour in range(min(24, len(patient.vitals_trajectory))):
        vitals = patient.vitals_trajectory[hour]
        true_stage = vitals.get("_true_stage", 0)

        # qSOFA ground truth
        from .tools.stage_identifier import StageIdentifier
        sid = StageIdentifier()
        qsofa = sid.compute_qsofa(vitals)

        result = agent.process_window(
            patient_id=patient_id,
            window_id=hour,
            vitals=vitals,
            patient_features={"age": patient.age},
            current_hour_since_onset=float(hour),
            antibiotics_given_hour=patient.antibiotic_given_hour,
        )

        pred_stage = result.get("stage_classification", {}).get("stage", 0)
        cf = result.get("counterfactual", {})

        predictions.append({
            "patient_id": patient_id,
            "window_id": hour,
            "predicted_stage": pred_stage,
            "escalation_alert": result.get("escalation_alert", False),
            "counterfactual": cf,
            "qsofa_positive": qsofa["positive"],
        })
        ground_truth.append({
            "patient_id": patient_id,
            "window_id": hour,
            "true_stage": true_stage,
            "qsofa_positive": qsofa["positive"],
        })


def run_ablation(n_patients: int = 30):
    """Run ablation study."""
    _print("\nRunning ablation study...")

    sim = PatientSimulator(seed=999)
    windows = []
    for i in range(n_patients):
        patient = sim.generate_patient(f"ABL{i:04d}", n_hours=12)
        for hour in range(12):
            vitals = patient.vitals_trajectory[hour]
            qsofa = StageIdentifier().compute_qsofa(vitals)
            windows.append({
                "patient_id": f"ABL{i:04d}",
                "window_id": hour,
                "vitals": vitals,
                "true_stage": vitals.get("_true_stage", 0),
                "qsofa_positive": qsofa["positive"],
            })

    from .tools.stage_identifier import StageIdentifier
    runner = AblationRunner()
    results = runner.run_full_ablation(windows, n_bootstrap=200)
    runner.print_ablation_table(results)


def run_interactive(api_key: Optional[str] = None):
    """Interactive causal Q&A session."""
    _print("\nSepsisTrace Interactive Causal Dialogue")
    _print("Generate a patient and ask causal questions about their trajectory.\n")

    sim = PatientSimulator(seed=77)
    agent = SepsisTraceAgent(memory_dir="./chroma_interactive_db", anthropic_api_key=api_key)

    patient = sim.generate_patient("INTERACTIVE001", n_hours=24, antibiotic_delay_hours=5.0)
    _print(f"Patient: Age {patient.age}, {patient.infection_source} sepsis, "
           f"antibiotics at hour {patient.antibiotic_given_hour:.1f}")

    # Run first 6 windows to build trajectory
    for hour in range(6):
        agent.process_window(
            patient_id="INTERACTIVE001",
            window_id=hour,
            vitals=patient.vitals_trajectory[hour],
            patient_features={"age": patient.age},
            current_hour_since_onset=float(hour),
            antibiotics_given_hour=patient.antibiotic_given_hour,
        )

    _print("\nTrajectory loaded (6 hours). Ask causal questions:")
    _print("Examples: 'What is driving the lactate elevation?'")
    _print("          'What would happen if antibiotics had been given at hour 1?'")
    _print("          'Why did SOFA worsen in the last hour?'")
    _print("Type 'quit' to exit.\n")

    while True:
        try:
            question = input("Clinician: ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if question.lower() in ("quit", "exit", "q"):
            break
        if not question:
            continue

        answer = agent.ask(
            patient_id="INTERACTIVE001",
            window_id=6,
            vitals=patient.vitals_trajectory[5],
            question=question,
            patient_features={"age": patient.age},
            antibiotics_given_hour=patient.antibiotic_given_hour,
        )
        _print(f"\nSepsisTrace: {answer}\n")


def main():
    api_key = os.getenv("ANTHROPIC_API_KEY")
    command = sys.argv[1] if len(sys.argv) > 1 else "demo"

    if command == "demo":
        run_demo(api_key)
    elif command == "evaluate":
        n = int(sys.argv[2]) if len(sys.argv) > 2 else 50
        run_evaluation(api_key, n)
    elif command == "ablation":
        n = int(sys.argv[2]) if len(sys.argv) > 2 else 30
        run_ablation(n)
    elif command == "ask":
        run_interactive(api_key)
    else:
        print(f"Unknown command: {command}")
        print("Usage: python -m sepsis_trace.main [demo|evaluate|ablation|ask]")
        sys.exit(1)


if __name__ == "__main__":
    main()
