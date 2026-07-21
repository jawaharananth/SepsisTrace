"""
Surviving Sepsis Campaign Guidelines RAG.

Chunks Surviving Sepsis Campaign 2021 guidelines into ChromaDB for retrieval-
augmented generation. When the narrative synthesizer generates a recommendation,
it retrieves the 2-3 most relevant guideline sections to ground the output in
official clinical evidence — not just SCM inference.

Guidelines embedded: Surviving Sepsis Campaign International Guidelines
for Management of Sepsis and Septic Shock 2021
(Evans et al., Critical Care Medicine, 2021)

Key sections embedded:
- Hour-1 bundle: blood cultures, lactate, antibiotics, fluids, vasopressors
- Antibiotic timing: strong recommendation for ≤1 hour from recognition
- Source control: within 6-12 hours for surgical sources
- Fluid resuscitation: 30 mL/kg crystalloid for hypoperfusion
- Vasopressors: norepinephrine first-line, MAP target ≥65 mmHg
- Lactate monitoring: remeasure if initial lactate >2 mmol/L
- Corticosteroids: if vasopressor-refractory shock
- Organ support: ventilation, RRT thresholds

The RAG retriever is called by the narrative synthesizer to prepend the
2 most relevant guideline passages to the LLM prompt context. This ensures
every recommendation is backed by both (1) SCM causal inference and
(2) current SSC 2021 evidence-based guidelines.
"""

from dataclasses import dataclass
from typing import List, Optional

try:
    import chromadb
    CHROMA_AVAILABLE = True
except ImportError:
    CHROMA_AVAILABLE = False

from ..config import CHROMA_GUIDELINES_COLLECTION


# Surviving Sepsis Campaign 2021 key passages (Evans et al., Crit Care Med 2021)
# Each entry: {id, section, text, recommendation_grade, citation}
SSC_2021_PASSAGES = [
    {
        "id": "ssc_hour1_antibiotics",
        "section": "Hour-1 Bundle — Antibiotics",
        "text": (
            "We recommend that antibiotics be administered within 1 hour of sepsis "
            "and septic shock recognition (strong recommendation, moderate quality of evidence). "
            "Each hour of delay in antibiotic administration is associated with increased "
            "mortality (Kumar et al. 2006: 7.6% absolute increase per hour delay). "
            "Appropriate antimicrobial coverage should be empiric and broad-spectrum, "
            "covering all likely pathogens."
        ),
        "grade": "Strong — moderate evidence",
        "citation": "Evans et al., SSC 2021; Kumar et al. 2006",
        "stage_relevance": [1, 2, 3],
    },
    {
        "id": "ssc_hour1_lactate",
        "section": "Hour-1 Bundle — Lactate",
        "text": (
            "We recommend measuring lactate level (strong recommendation, low quality of evidence). "
            "Re-measure lactate if initial lactate is >2 mmol/L. "
            "Lactate >2 mmol/L in addition to vasopressor requirement meets Sepsis-3 "
            "definition of septic shock. Serial lactate clearance (≥10% reduction per 2 hours) "
            "is a primary resuscitation endpoint."
        ),
        "grade": "Strong — low evidence",
        "citation": "Evans et al., SSC 2021; Sepsis-3 Singer 2016",
        "stage_relevance": [2, 3],
    },
    {
        "id": "ssc_hour1_cultures",
        "section": "Hour-1 Bundle — Blood Cultures",
        "text": (
            "We recommend obtaining blood cultures before administering antibiotics "
            "if doing so does not substantially delay antimicrobial administration "
            "(best practice statement). Obtain at least 2 sets of blood cultures "
            "(aerobic and anaerobic). Procalcitonin-guided therapy can reduce antibiotic "
            "duration without worsening outcomes."
        ),
        "grade": "Best practice statement",
        "citation": "Evans et al., SSC 2021",
        "stage_relevance": [1, 2],
    },
    {
        "id": "ssc_fluid_resuscitation",
        "section": "Fluid Resuscitation",
        "text": (
            "We recommend administering 30 mL/kg IV crystalloid fluid within the first 3 hours "
            "for resuscitation of hypoperfusion-induced lactate elevation (strong recommendation, "
            "low quality of evidence). Use dynamic measures of fluid responsiveness to guide "
            "further resuscitation. Balanced crystalloids (Ringer's lactate or PlasmaLyte) "
            "preferred over normal saline to reduce AKI risk."
        ),
        "grade": "Strong — low evidence",
        "citation": "Evans et al., SSC 2021; SMART trial",
        "stage_relevance": [2, 3],
    },
    {
        "id": "ssc_vasopressors",
        "section": "Vasopressors",
        "text": (
            "We recommend norepinephrine as the first-line vasopressor (strong recommendation, "
            "moderate quality of evidence). Target MAP ≥65 mmHg. Add vasopressin (up to 0.03 U/min) "
            "to reduce norepinephrine requirements (weak recommendation). Epinephrine may be added "
            "as second-line. Avoid dopamine except in specific circumstances. "
            "Central venous access and arterial line strongly recommended when vasopressors used."
        ),
        "grade": "Strong — moderate evidence",
        "citation": "Evans et al., SSC 2021; SOAP II trial",
        "stage_relevance": [3],
    },
    {
        "id": "ssc_source_control",
        "section": "Source Control",
        "text": (
            "We recommend that a specific anatomical diagnosis of infection requiring emergent "
            "source control be identified or excluded as rapidly as possible (best practice statement). "
            "Implement source control intervention as soon as medically and logistically practical "
            "following initial resuscitation — within 6-12 hours of diagnosis for most sources. "
            "Source: intraabdominal abscess drainage, infected device removal, necrotizing fasciitis debridement."
        ),
        "grade": "Best practice statement",
        "citation": "Evans et al., SSC 2021",
        "stage_relevance": [2, 3],
    },
    {
        "id": "ssc_corticosteroids",
        "section": "Corticosteroids",
        "text": (
            "We suggest using IV hydrocortisone 200 mg/day if adequate fluid resuscitation and "
            "vasopressor therapy are unable to restore hemodynamic stability (weak recommendation, "
            "moderate quality of evidence). Corticosteroids are NOT recommended for all septic shock — "
            "only vasopressor-refractory cases. "
            "Mechanism: suppresses cytokine-mediated vasodilation and immune-mediated organ injury."
        ),
        "grade": "Weak — moderate evidence",
        "citation": "Evans et al., SSC 2021; ADRENAL trial; APROCCHSS trial",
        "stage_relevance": [3],
    },
    {
        "id": "ssc_procalcitonin_deescalation",
        "section": "Antibiotic De-escalation",
        "text": (
            "We suggest using procalcitonin levels to support shortening duration of antimicrobial "
            "therapy in sepsis patients (weak recommendation, low quality of evidence). "
            "PCT >0.5 ng/mL suggests bacterial infection; PCT <0.25 ng/mL on therapy suggests "
            "de-escalation is safe. Serial PCT reduction ≥80% from peak is associated with "
            "adequate source control and safe antibiotic discontinuation."
        ),
        "grade": "Weak — low evidence",
        "citation": "Evans et al., SSC 2021; SAPS trial",
        "stage_relevance": [1, 2],
    },
    {
        "id": "ssc_sofa_organ_support",
        "section": "Organ Support — Renal",
        "text": (
            "We suggest using continuous renal replacement therapy (CRRT) or intermittent "
            "hemodialysis (IHD) for AKI in sepsis (weak recommendation, moderate quality). "
            "CRRT preferred for hemodynamically unstable patients. AKI Stage 3 (creatinine "
            ">3× baseline OR urine output <0.3 mL/kg/hr for ≥24h OR need for RRT) typically "
            "requires intervention. Avoid nephrotoxic agents."
        ),
        "grade": "Weak — moderate evidence",
        "citation": "Evans et al., SSC 2021; AKIKI trial",
        "stage_relevance": [3],
    },
    {
        "id": "ssc_sofa_sepsis3_definition",
        "section": "Sepsis-3 Definition and SOFA",
        "text": (
            "Sepsis is defined as life-threatening organ dysfunction caused by a dysregulated "
            "host response to infection (Singer et al., JAMA 2016). Organ dysfunction is "
            "operationalized as an acute SOFA score increase of ≥2 points, representing "
            "approximately 10% in-hospital mortality. Septic shock: sepsis requiring vasopressor "
            "to maintain MAP ≥65 mmHg AND serum lactate >2 mmol/L despite adequate fluid "
            "resuscitation — hospital mortality >40%."
        ),
        "grade": "Definition",
        "citation": "Sepsis-3 Singer et al., JAMA 2016",
        "stage_relevance": [0, 1, 2, 3],
    },
    {
        "id": "ssc_antibiotic_duration",
        "section": "Antibiotic Duration",
        "text": (
            "We suggest 7-10 days of antibiotic therapy is adequate for most serious infections "
            "associated with sepsis and septic shock (weak recommendation, low quality). "
            "Shorter courses adequate for rapid source control, uncomplicated UTI, and rapid "
            "clinical response. Procalcitonin-guided de-escalation can safely reduce duration. "
            "Extended courses may be warranted for Staphylococcus aureus bacteraemia, "
            "fungal infections, or immunocompromised patients."
        ),
        "grade": "Weak — low evidence",
        "citation": "Evans et al., SSC 2021",
        "stage_relevance": [1, 2],
    },
    {
        "id": "ssc_nutrition",
        "section": "Nutrition",
        "text": (
            "We recommend against early parenteral nutrition in critically ill sepsis patients "
            "who can be fed enterally (strong recommendation, moderate quality). "
            "Early enteral nutrition within 24-48h of ICU admission is preferred. "
            "Avoid overfeeding — use permissive underfeeding or measured energy requirements."
        ),
        "grade": "Strong — moderate evidence",
        "citation": "Evans et al., SSC 2021; CALORIES trial",
        "stage_relevance": [2, 3],
    },
]


@dataclass
class GuidelinePassage:
    """Retrieved guideline passage with relevance score."""
    passage_id: str
    section: str
    text: str
    grade: str
    citation: str
    relevance_score: float


class SurvivingSepsisRAG:
    """
    ChromaDB-backed retrieval system for SSC 2021 guidelines.

    At initialization, embeds all guideline passages using ChromaDB's default
    embedding function (sentence-transformers/all-MiniLM-L6-v2).
    At query time, retrieves top-k passages most relevant to the current
    patient's stage and causal pathway.
    """

    def __init__(self, persist_directory: str = "./chroma_db"):
        if not CHROMA_AVAILABLE:
            self._client = None
            self._collection = None
            return

        self._client = chromadb.PersistentClient(path=persist_directory)
        self._collection = self._client.get_or_create_collection(
            name=CHROMA_GUIDELINES_COLLECTION,
            metadata={"hnsw:space": "cosine"},
        )
        self._ensure_populated()

    def _ensure_populated(self):
        """Load SSC 2021 passages into ChromaDB if not already loaded."""
        if self._collection is None:
            return

        existing = self._collection.count()
        if existing >= len(SSC_2021_PASSAGES):
            return

        ids = [p["id"] for p in SSC_2021_PASSAGES]
        docs = [p["text"] for p in SSC_2021_PASSAGES]
        metas = [
            {
                "section": p["section"],
                "grade": p["grade"],
                "citation": p["citation"],
                "stage_relevance": str(p["stage_relevance"]),
            }
            for p in SSC_2021_PASSAGES
        ]
        self._collection.upsert(ids=ids, documents=docs, metadatas=metas)

    def retrieve(
        self,
        query: str,
        current_stage: int,
        n_results: int = 2,
    ) -> List[GuidelinePassage]:
        """
        Retrieve most relevant SSC 2021 guideline passages for current context.

        Query is built from: stage label + dominant pathway + active links.
        Filters to passages relevant to the current stage.
        """
        if self._collection is None:
            return self._fallback_retrieve(current_stage, n_results)

        try:
            results = self._collection.query(
                query_texts=[query],
                n_results=min(n_results + 2, len(SSC_2021_PASSAGES)),
                include=["documents", "metadatas", "distances"],
            )

            passages = []
            for doc, meta, dist in zip(
                results["documents"][0],
                results["metadatas"][0],
                results["distances"][0],
            ):
                # Filter by stage relevance
                stage_rel_str = meta.get("stage_relevance", "[]")
                try:
                    stage_rel = eval(stage_rel_str)
                except Exception:
                    stage_rel = [0, 1, 2, 3]

                if current_stage not in stage_rel:
                    continue

                passages.append(GuidelinePassage(
                    passage_id="",
                    section=meta.get("section", ""),
                    text=doc,
                    grade=meta.get("grade", ""),
                    citation=meta.get("citation", ""),
                    relevance_score=round(1.0 - dist, 3),
                ))
                if len(passages) >= n_results:
                    break

            return passages if passages else self._fallback_retrieve(current_stage, n_results)

        except Exception:
            return self._fallback_retrieve(current_stage, n_results)

    def retrieve_for_stage(self, stage: int, dominant_pathway: str, n_results: int = 2) -> List[GuidelinePassage]:
        """Convenience wrapper building query from stage and pathway."""
        stage_labels = {
            0: "pre-sepsis monitoring",
            1: "infection established antibiotic timing",
            2: "inflammatory cascade organ stress fluid resuscitation",
            3: "organ dysfunction vasopressor source control corticosteroids",
        }
        query = f"{stage_labels.get(stage, '')} {dominant_pathway} sepsis management"
        return self.retrieve(query, stage, n_results)

    def _fallback_retrieve(self, stage: int, n_results: int) -> List[GuidelinePassage]:
        """Keyword-based fallback without ChromaDB."""
        relevant = [
            p for p in SSC_2021_PASSAGES
            if stage in p.get("stage_relevance", [])
        ][:n_results]

        return [
            GuidelinePassage(
                passage_id=p["id"],
                section=p["section"],
                text=p["text"],
                grade=p["grade"],
                citation=p["citation"],
                relevance_score=0.9,
            )
            for p in relevant
        ]

    def format_for_llm(self, passages: List[GuidelinePassage]) -> str:
        """Format retrieved passages for LLM context injection."""
        if not passages:
            return ""
        lines = ["=== SURVIVING SEPSIS CAMPAIGN 2021 GUIDELINES (RETRIEVED) ==="]
        for p in passages:
            lines.append(f"\n[{p.section}] ({p.grade})")
            lines.append(p.text)
            lines.append(f"Source: {p.citation}")
        return "\n".join(lines)
