"""
SepsisTrace FastAPI Web Dashboard Server.
Run: & "c:/users/jawahar/jarvis/venv/Scripts/python.exe" -m sepsis_trace.server
Open: http://localhost:8000
"""

import json
import os
import sys
from pathlib import Path
from typing import Dict, List

from fastapi import FastAPI
from fastapi.responses import HTMLResponse, JSONResponse
from fastapi.middleware.cors import CORSMiddleware

from .data.patient_simulator import PatientSimulator
from .scm.sepsis_scm import SepsisStructuralCausalModel
from .scm.bayesian_scm import BayesianSepsisScm
from .tools.stage_identifier import StageIdentifier
from .tools.intervention_planner import InterventionPlanner
from .scm.causal_graph_viz import CausalGraphVisualizer
from .evaluation.ablation import AblationRunner

app = FastAPI(title="SepsisTrace")
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])

# ── Global state ──────────────────────────────────────────────────────────────
_sim = PatientSimulator(seed=42)
_scm = SepsisStructuralCausalModel()
_bscm = BayesianSepsisScm()
_stage = StageIdentifier()
_planner = InterventionPlanner(_scm)
_viz = CausalGraphVisualizer()

_cohort = None
_results_cache: Dict[str, List[Dict]] = {}


def _get_cohort():
    global _cohort
    if _cohort is None:
        _cohort = _sim.generate_cohort(n_patients=5, n_hours_per_patient=24)
    return _cohort


def _process_patient(patient):
    pid = str(patient.patient_id)
    abx_hour = patient.antibiotic_given_hour or 4.0
    windows = []
    prev_sofa = 0.0
    for i, vitals in enumerate(patient.vitals_trajectory[:12]):
        state = _scm.get_activation_state(pid, i, float(i), vitals, prev_sofa)
        sc = _stage.classify(state)
        state.stage = sc.stage
        acts = state.node_activations

        # Bayesian do-query: treatment_node, treatment_value, outcome_node, activations
        bq = _bscm.bayesian_do_query("bacterial_load", 1.0, "sofa_score", acts)

        # Counterfactual: vitals, intervention_hour, actual_hour
        target_hour = max(1.0, abx_hour - 1.0)
        cf_raw = _bscm.bayesian_counterfactual(vitals, target_hour, abx_hour)

        plan = _planner.plan(sc, state, vitals,
                             current_hour_since_onset=float(i),
                             antibiotics_given_hour=patient.antibiotic_given_hour)

        # causal_shap: vitals, activations
        shap = _bscm.causal_shap(vitals, acts)

        # estimate_hte: patient_id, vitals, intervention_hour, actual_hour, patient_features
        hte = _bscm.estimate_hte(pid, vitals, target_hour, abx_hour,
                                  {"age": patient.age, "immunocompromised": False})

        active_link_dict = {lk: 0.8 for lk in state.active_links}
        inactive_link_dict = {lk: 0.05 for lk in state.inactive_links}
        graph_json = _viz.generate_json_state(
            acts, active_link_dict, inactive_link_dict,
            sc.stage, sc.sofa_score, sc.mortality_risk,
        )

        # cf_raw is a nested dict from bayesian_counterfactual
        _sr = cf_raw.get("sofa_reduction", {}) if isinstance(cf_raw, dict) else {}
        _mb = cf_raw.get("mortality_benefit", {}) if isinstance(cf_raw, dict) else {}
        cf_sofa_mean = _sr.get("mean", 0)
        cf_sofa_lo   = _sr.get("ci_lower_95", 0)
        cf_sofa_hi   = _sr.get("ci_upper_95", 0)
        cf_mort      = _mb.get("mean", 0)

        windows.append({
            "hour": i,
            "stage": sc.stage,
            "sofa": round(sc.sofa_score, 2),
            "mortality_risk": round(sc.mortality_risk, 3),
            "urgency": plan.urgency,
            "dominant_pathway": sc.dominant_pathway,
            "active_link_count": sc.active_link_count,
            "intervention": plan.primary_intervention,
            "mechanism": plan.mechanism[:120],
            "node_activations": {k: round(v, 3) for k, v in acts.items()},
            "active_links": state.active_links,
            "bayesian": {
                "mean": round(bq.effect_mean, 3),
                "ci_lower": round(bq.ci_lower_95, 3),
                "ci_upper": round(bq.ci_upper_95, 3),
                "p_active": round(bq.p_large_effect, 3),
            },
            "counterfactual": {
                "hours_earlier": round(abx_hour - target_hour, 1),
                "sofa_reduction_mean": round(cf_sofa_mean, 2),
                "sofa_reduction_ci_lower": round(cf_sofa_lo, 2),
                "sofa_reduction_ci_upper": round(cf_sofa_hi, 2),
                "mortality_benefit_mean": round(cf_mort, 3),
            },
            "causal_shap": {k: round(v, 3) for k, v in list(shap.items())[:6]},
            "hte": {
                "individual_effect": round(hte.individual_effect_mean, 3),
                "population_effect": round(hte.population_effect_mean, 3),
                "phenotype": hte.phenotype_cluster,
            },
            "graph": graph_json,
        })
        prev_sofa = sc.sofa_score
    return windows


@app.get("/")
def index():
    html_path = Path(__file__).parent / "static" / "index.html"
    return HTMLResponse(html_path.read_text(encoding="utf-8"))


@app.get("/api/patients")
def get_patients():
    cohort = _get_cohort()
    return JSONResponse([
        {
            "id": str(p.patient_id),
            "age": p.age,
            "sex": p.sex,
            "abx_hour": round(p.antibiotic_given_hour or 0, 1),
            "survived": p.survived,
            "infection_source": p.infection_source,
            "n_windows": min(12, len(p.vitals_trajectory)),
        }
        for p in cohort
    ])


@app.get("/api/patient/{patient_id}")
def get_patient_data(patient_id: str):
    cohort = _get_cohort()
    patient = next((p for p in cohort if str(p.patient_id) == patient_id), None)
    if not patient:
        return JSONResponse({"error": "not found"}, status_code=404)
    if patient_id not in _results_cache:
        _results_cache[patient_id] = _process_patient(patient)
    return JSONResponse({
        "patient_id": patient_id,
        "age": patient.age,
        "sex": patient.sex,
        "abx_hour": patient.antibiotic_given_hour,
        "survived": patient.survived,
        "infection_source": patient.infection_source,
        "windows": _results_cache[patient_id],
    })


@app.get("/api/ablation")
def get_ablation():
    abl = AblationRunner()
    cohort = _sim.generate_cohort(n_patients=20, n_hours_per_patient=12)
    results = abl.run_full_ablation(cohort)
    return JSONResponse([
        {
            "condition": r.condition_name,
            "description": r.description[:60],
            "accuracy": round(r.accuracy, 3),
            "ci_lower": round(r.ci_lower_95, 3),
            "ci_upper": round(r.ci_upper_95, 3),
            "vs_full": round(r.accuracy_vs_full, 3),
        }
        for r in results
    ])


if __name__ == "__main__":
    import uvicorn
    uvicorn.run("sepsis_trace.server:app", host="0.0.0.0", port=8000, reload=False)
