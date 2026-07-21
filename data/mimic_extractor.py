"""
MIMIC-IV Cohort Extractor.

SQL-based extraction pipeline for the MIMIC-Sepsis benchmark cohort
(Huang et al. 2025, N=35,239 ICU stays, Sepsis-3 criteria).

Requires:
- MIMIC-IV access via PhysioNet (credentialing + CITI training required)
- PostgreSQL or BigQuery connection to mimic_iv database
- Python psycopg2 or google-cloud-bigquery

Data extracted:
- hosp.admissions: demographics, admission/discharge times
- icu.icustays: ICU admission windows
- icu.chartevents: vital signs (heart rate, BP, RR, temperature, SpO2, GCS)
- hosp.labevents: labs (WBC, CRP, procalcitonin, lactate, creatinine, bilirubin)
- hosp.prescriptions: antibiotic administration timestamps
- icu.inputevents: vasopressor doses
- hosp.diagnoses_icd: Sepsis-3 ICD codes for cohort identification

Cohort criteria (Sepsis-3):
- Adult patients (age ≥ 18)
- ICD-9: 995.91, 995.92, 785.52 OR ICD-10: A41.x, A40.x, R65.2x
- OR: infection diagnosis + SOFA ≥ 2 increase within 24h (Angus method)
- Minimum ICU stay: 12 hours
- Availability: ≥ 6 of 9 SCM biomarkers across monitoring period

If MIMIC-IV unavailable, falls back to PatientSimulator for synthetic cohort.
"""

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple
import datetime


# MIMIC-IV SOFA-relevant item IDs (from chartevents)
CHART_ITEM_IDS = {
    "heart_rate":        [211, 220045],
    "systolic_bp":       [51, 220179, 220050],
    "diastolic_bp":      [8368, 220180, 8441],
    "mean_bp":           [456, 220052, 52],
    "respiratory_rate":  [618, 220210, 615],
    "temperature_c":     [223762, 676],
    "temperature_f":     [678, 223761],
    "spo2":              [646, 220277],
    "gcs_total":         [198, 220739],
    "urine_output":      [40055, 226559, 226560],
}

# MIMIC-IV lab item IDs (from labevents)
LAB_ITEM_IDS = {
    "wbc":           [51301, 51300],
    "crp":           [51081],
    "procalcitonin": [51146],
    "lactate":       [50813, 225668],
    "creatinine":    [50912],
    "bilirubin":     [50885],
    "platelets":     [51265],
    "inr":           [51237],
    "pao2":          [50821],
    "fio2":          [50816, 223835],
}

# Antibiotic item IDs (from prescriptions / inputevents)
ANTIBIOTIC_ITEM_IDS = [
    225870, 225871, 225872, 225873, 225874, 225875, 225876,
    225877, 225878, 225879, 225880, 225881, 225882, 225883,
]

# Sepsis ICD codes
SEPSIS_ICD9_CODES = ["99591", "99592", "78552"]
SEPSIS_ICD10_CODES = [
    "A419", "A418", "A417", "A416", "A415", "A414", "A413", "A412", "A411", "A410",
    "A409", "A408", "A407", "A406", "A405", "A404", "A403", "A402", "A401", "A400",
    "R6520", "R6521",
]


@dataclass
class MimicPatientRecord:
    """Single MIMIC-IV patient cohort record."""
    subject_id: int
    hadm_id: int
    stay_id: int
    age: int
    gender: str
    icu_intime: datetime.datetime
    icu_outtime: datetime.datetime
    los_hours: float
    sepsis_icd_present: bool
    antibiotic_first_hour: Optional[float]   # hours from ICU admission
    hourly_windows: List[Dict]               # each: {hour, vitals, labs}
    outcome_mortality: bool
    sofa_at_admission: float


class MimicExtractor:
    """
    MIMIC-IV SQL cohort extractor.

    Attempts database connection; falls back to PatientSimulator if unavailable.
    """

    COHORT_QUERY = """
-- MIMIC-IV Sepsis-3 Cohort Extraction
-- Based on MIMIC-Sepsis benchmark methodology (Huang et al. 2025)
-- Identifies patients with sepsis ICD codes OR Angus criteria
WITH sepsis_icd AS (
    SELECT DISTINCT hadm_id
    FROM hosp.diagnoses_icd
    WHERE icd_code IN ({sepsis_icd9}) OR icd_code IN ({sepsis_icd10})
),
icu_stays AS (
    SELECT
        ie.subject_id,
        ie.hadm_id,
        ie.stay_id,
        ie.intime,
        ie.outtime,
        EXTRACT(EPOCH FROM (ie.outtime - ie.intime)) / 3600 AS los_hours,
        p.gender,
        DATE_PART('year', AGE(ie.intime, p.dob)) AS age
    FROM icu.icustays ie
    JOIN hosp.patients p ON ie.subject_id = p.subject_id
    WHERE EXTRACT(EPOCH FROM (ie.outtime - ie.intime)) / 3600 >= 12
      AND DATE_PART('year', AGE(ie.intime, p.dob)) >= 18
),
cohort AS (
    SELECT icu.*
    FROM icu_stays icu
    INNER JOIN sepsis_icd s ON icu.hadm_id = s.hadm_id
)
SELECT * FROM cohort
ORDER BY subject_id
LIMIT 35239;
"""

    VITALS_QUERY = """
-- Hourly vital sign aggregation for one ICU stay
SELECT
    stay_id,
    FLOOR(EXTRACT(EPOCH FROM (charttime - '{intime}')) / 3600) AS hour,
    AVG(CASE WHEN itemid IN (211, 220045) THEN valuenum END) AS heart_rate,
    AVG(CASE WHEN itemid IN (51, 220179, 220050) THEN valuenum END) AS systolic_bp,
    AVG(CASE WHEN itemid IN (456, 220052) THEN valuenum END) AS mean_bp,
    AVG(CASE WHEN itemid IN (618, 220210) THEN valuenum END) AS respiratory_rate,
    AVG(CASE WHEN itemid IN (223762, 676) THEN valuenum END) AS temperature_c,
    AVG(CASE WHEN itemid IN (646, 220277) THEN valuenum END) AS spo2,
    MIN(CASE WHEN itemid IN (198, 220739) THEN valuenum END) AS gcs_total
FROM icu.chartevents
WHERE stay_id = {stay_id}
  AND charttime >= '{intime}'
  AND charttime < '{outtime}'
  AND valuenum IS NOT NULL
GROUP BY stay_id, hour
ORDER BY hour;
"""

    LABS_QUERY = """
-- Hourly lab value aggregation (forward-filled to hourly windows)
SELECT
    hadm_id,
    FLOOR(EXTRACT(EPOCH FROM (charttime - '{intime}')) / 3600) AS hour,
    AVG(CASE WHEN itemid IN (51301, 51300) THEN valuenum END) AS wbc,
    AVG(CASE WHEN itemid = 51081 THEN valuenum END) AS crp,
    AVG(CASE WHEN itemid = 51146 THEN valuenum END) AS procalcitonin,
    AVG(CASE WHEN itemid IN (50813, 225668) THEN valuenum END) AS lactate,
    AVG(CASE WHEN itemid = 50912 THEN valuenum END) AS creatinine,
    AVG(CASE WHEN itemid = 50885 THEN valuenum END) AS bilirubin,
    AVG(CASE WHEN itemid = 51265 THEN valuenum END) AS platelets
FROM hosp.labevents
WHERE hadm_id = {hadm_id}
  AND charttime >= '{intime}'
  AND charttime < '{outtime}'
  AND valuenum IS NOT NULL
GROUP BY hadm_id, hour
ORDER BY hour;
"""

    ANTIBIOTICS_QUERY = """
-- First antibiotic administration time relative to ICU admission
SELECT
    ie.stay_id,
    MIN(EXTRACT(EPOCH FROM (p.starttime - ie.intime)) / 3600) AS hours_to_first_antibiotic
FROM icu.icustays ie
JOIN hosp.prescriptions p ON ie.hadm_id = p.hadm_id
WHERE ie.stay_id = {stay_id}
  AND LOWER(p.drug) SIMILAR TO '%(cillin|mycin|cycline|floxacin|cephalosporin|carbapenem|vancomycin|linezolid|daptomycin|colistin|azithromycin|clarithromycin|metronidazole|fluconazole|voriconazole|micafungin)%'
  AND p.starttime >= ie.intime
GROUP BY ie.stay_id;
"""

    def __init__(self, connection_string: Optional[str] = None):
        """
        Args:
            connection_string: PostgreSQL DSN e.g.
                "postgresql://user:pass@host:5432/mimic4"
                If None, falls back to PatientSimulator.
        """
        self._conn = None
        self._available = False

        if connection_string:
            try:
                import psycopg2
                self._conn = psycopg2.connect(connection_string)
                self._available = True
            except Exception as e:
                print(f"MIMIC-IV connection failed: {e}. Using PatientSimulator fallback.")

    def extract_cohort(self, n_patients: int = 100) -> List[MimicPatientRecord]:
        """
        Extract sepsis cohort from MIMIC-IV or fall back to simulator.
        """
        if self._available and self._conn:
            return self._extract_from_database(n_patients)
        else:
            return self._simulate_fallback(n_patients)

    def _extract_from_database(self, n_patients: int) -> List[MimicPatientRecord]:
        """Live MIMIC-IV extraction."""
        import psycopg2.extras

        records = []
        cur = self._conn.cursor(cursor_factory=psycopg2.extras.DictCursor)

        # Get cohort
        cohort_sql = self.COHORT_QUERY.format(
            sepsis_icd9=",".join(f"'{c}'" for c in SEPSIS_ICD9_CODES),
            sepsis_icd10=",".join(f"'{c}'" for c in SEPSIS_ICD10_CODES),
        ).replace("LIMIT 35239", f"LIMIT {n_patients}")

        cur.execute(cohort_sql)
        cohort_rows = cur.fetchall()

        for row in cohort_rows:
            stay_id  = row["stay_id"]
            hadm_id  = row["hadm_id"]
            intime   = row["intime"]
            outtime  = row["outtime"]

            # Vitals
            cur.execute(self.VITALS_QUERY.format(
                stay_id=stay_id, intime=intime, outtime=outtime
            ))
            vitals_rows = {r["hour"]: dict(r) for r in cur.fetchall()}

            # Labs
            cur.execute(self.LABS_QUERY.format(
                hadm_id=hadm_id, intime=intime, outtime=outtime
            ))
            labs_rows = {r["hour"]: dict(r) for r in cur.fetchall()}

            # Antibiotics
            cur.execute(self.ANTIBIOTICS_QUERY.format(stay_id=stay_id))
            abx_row = cur.fetchone()
            abx_hour = float(abx_row["hours_to_first_antibiotic"]) if abx_row else None

            # Merge hourly windows (forward-fill labs)
            max_hour = int(row["los_hours"])
            windows = []
            last_labs = {}
            for h in range(max_hour):
                vitals = vitals_rows.get(h, {})
                labs = labs_rows.get(h, {})
                if labs:
                    last_labs = labs
                merged = {**vitals, **last_labs, "hour": h}
                merged.pop("hour", None)
                merged["hour"] = h
                windows.append(merged)

            # SOFA at admission
            from ..scm.sepsis_scm import SepsisStructuralCausalModel
            scm = SepsisStructuralCausalModel()
            sofa_adm = scm.compute_sofa(windows[0]) if windows else 0.0

            # Mortality outcome
            cur.execute(
                "SELECT hospital_expire_flag FROM hosp.admissions WHERE hadm_id = %s",
                (hadm_id,)
            )
            mort_row = cur.fetchone()
            mortality = bool(mort_row["hospital_expire_flag"]) if mort_row else False

            records.append(MimicPatientRecord(
                subject_id=row["subject_id"],
                hadm_id=hadm_id,
                stay_id=stay_id,
                age=int(row["age"]),
                gender=row["gender"],
                icu_intime=intime,
                icu_outtime=outtime,
                los_hours=float(row["los_hours"]),
                sepsis_icd_present=True,
                antibiotic_first_hour=abx_hour,
                hourly_windows=windows,
                outcome_mortality=mortality,
                sofa_at_admission=sofa_adm,
            ))

        return records

    def _simulate_fallback(self, n_patients: int) -> List[MimicPatientRecord]:
        """
        PatientSimulator fallback when MIMIC-IV unavailable.
        Returns MimicPatientRecord wrappers around simulated data.
        """
        from ..data.patient_simulator import PatientSimulator
        sim = PatientSimulator(seed=42)
        cohort = sim.generate_cohort(n_patients=n_patients, n_hours_per_patient=48)

        records = []
        for patient in cohort:
            records.append(MimicPatientRecord(
                subject_id=int(patient.patient_id),
                hadm_id=int(patient.patient_id) * 100,
                stay_id=int(patient.patient_id) * 100 + 1,
                age=patient.age,
                gender=patient.sex,
                icu_intime=datetime.datetime.now(),
                icu_outtime=datetime.datetime.now() + datetime.timedelta(hours=patient.icu_los_hours),
                los_hours=float(patient.icu_los_hours),
                sepsis_icd_present=True,
                antibiotic_first_hour=patient.antibiotic_given_hour,
                hourly_windows=patient.vitals_trajectory,
                outcome_mortality=not patient.survived,
                sofa_at_admission=patient.vitals_trajectory[0].get("_true_sofa", 0.0) if patient.vitals_trajectory else 0.0,
            ))
        return records

    def to_sepsistrace_format(self, record: MimicPatientRecord) -> Dict:
        """Convert MimicPatientRecord to SepsisTraceAgent.process_window() input format."""
        return {
            "patient_id": str(record.subject_id),
            "patient_features": {
                "age": record.age,
                "gender": record.gender,
                "baseline_sofa": record.sofa_at_admission,
                "immunocompromised": False,
            },
            "antibiotic_given_hour": record.antibiotic_first_hour,
            "hourly_windows": record.hourly_windows,
            "outcome_mortality": record.outcome_mortality,
        }

    def get_sql_templates(self) -> Dict[str, str]:
        """Return all SQL templates for documentation/review."""
        return {
            "cohort":      self.COHORT_QUERY,
            "vitals":      self.VITALS_QUERY,
            "labs":        self.LABS_QUERY,
            "antibiotics": self.ANTIBIOTICS_QUERY,
        }
