"""
Longitudinal Causal Memory using ChromaDB.

Stores hourly causal activation states as vector embeddings, enabling:
1. Dominant driver shift detection across monitoring windows
2. Pathway evolution narrative generation
3. Retrospective causal trajectory analysis

Why ChromaDB over raw database:
We store causal ACTIVATION STATES (which SCM edges are active, at what strength)
as embedding vectors — not raw vital signs. This means similarity search finds
patients whose CAUSAL MECHANISMS match, not just whose vitals are similar.
Two patients with identical heart rates but different active causal pathways
are correctly treated as dissimilar.

This is the capability that distinguishes SepsisTrace from point-in-time
prediction systems. By tracking causal state evolution over time, TemporalTracker
can detect when the dominant driver shifts from inflammatory (cytokine→organ) to
circulatory (lactate→SOFA) — a clinically critical transition that raw vital
sign monitoring misses because both states can produce similar qSOFA scores.
"""

import json
import numpy as np
from typing import Dict, List, Optional, Tuple
from dataclasses import dataclass, asdict

try:
    import chromadb
    from chromadb.config import Settings
    CHROMA_AVAILABLE = True
except ImportError:
    CHROMA_AVAILABLE = False

from ..scm.sepsis_scm import CausalActivationState
from ..config import CHROMA_MEMORY_COLLECTION, CAUSAL_EFFECT_SIZES


@dataclass
class CausalDelta:
    """
    Causal state change between two consecutive monitoring windows.
    The delta is what drives TemporalTracker escalation decisions.
    """
    patient_id: str
    from_window: int
    to_window: int
    time_delta_hours: float

    # Link-level changes
    newly_active_links: List[str]           # links that crossed threshold this window
    newly_inactive_links: List[str]         # links that dropped below threshold
    strengthened_links: Dict[str, float]    # link: delta_strength (positive)
    weakened_links: Dict[str, float]        # link: delta_strength (negative)

    # Pathway-level changes
    dominant_pathway_changed: bool
    previous_dominant: str
    current_dominant: str

    # Stage change
    stage_changed: bool
    previous_stage: int
    current_stage: int
    stage_direction: str                    # "escalation" | "improvement" | "stable"

    # SOFA trajectory
    sofa_delta: float
    sofa_trend: str                         # "worsening" | "stable" | "improving"

    # Aggregate shift magnitude
    total_activation_delta: float           # L2 norm of activation vector difference
    escalation_alert: bool                  # True if shift magnitude > threshold


class CausalMemoryStore:
    """
    ChromaDB-backed longitudinal causal memory.

    Each document in ChromaDB represents one hourly monitoring window for one patient.
    The embedding vector is derived from the causal activation state — ordered activations
    of all SCM nodes — so semantic similarity in embedding space = similarity in causal mechanism.

    Document structure:
        id:        f"{patient_id}_window_{window_id}"
        embedding: [node_activations in canonical SCM order + active_link_vector]
        metadata:  {patient_id, window_id, timestamp, stage, dominant_pathway, sofa_score, ...}
        document:  JSON dump of full CausalActivationState
    """

    # Canonical node order for embedding vectors (must be stable)
    NODE_ORDER = [
        "infection_source", "bacterial_load", "immune_activation", "cytokine_level",
        "wbc", "crp", "procalcitonin", "lactate", "creatinine", "bilirubin",
        "sofa_score", "mortality_risk",
    ]
    LINK_ORDER = sorted(f"{s}->{t}" for s, t in CAUSAL_EFFECT_SIZES.keys())

    def __init__(self, persist_directory: str = "./chroma_db"):
        if not CHROMA_AVAILABLE:
            raise RuntimeError(
                "chromadb not installed. Run: pip install chromadb"
            )
        self._client = chromadb.PersistentClient(path=persist_directory)
        self._collection = self._client.get_or_create_collection(
            name=CHROMA_MEMORY_COLLECTION,
            metadata={"hnsw:space": "cosine"},
        )

    # ── Embedding ─────────────────────────────────────────────────────────

    def _state_to_embedding(self, state: CausalActivationState) -> List[float]:
        """
        Convert CausalActivationState to a fixed-length embedding vector.

        Vector = [node_activations (12 dims)] + [link_strengths (14 dims)] + [sofa_norm, mortality]
        Total: 28 dimensions — small, fast, interpretable.
        """
        # Node activations in canonical order
        node_vec = [state.node_activations.get(n, 0.0) for n in self.NODE_ORDER]

        # Active link strengths
        all_links = {**state.active_links, **state.inactive_links}
        link_vec = [all_links.get(lk, 0.0) for lk in self.LINK_ORDER]

        # Scalar features
        scalar = [
            state.sofa_score / 24.0,       # normalize
            state.mortality_risk,
            float(state.stage) / 3.0,
        ]

        return node_vec + link_vec + scalar

    # ── Store ─────────────────────────────────────────────────────────────

    def store(self, state: CausalActivationState) -> str:
        """
        Persist one causal activation state snapshot.
        Returns the document ID.
        """
        doc_id = f"{state.patient_id}_w{state.window_id:04d}"
        embedding = self._state_to_embedding(state)

        # Metadata must be flat (ChromaDB constraint)
        metadata = {
            "patient_id":       state.patient_id,
            "window_id":        state.window_id,
            "timestamp":        state.timestamp,
            "stage":            state.stage,
            "dominant_pathway": state.dominant_pathway,
            "sofa_score":       state.sofa_score,
            "sofa_delta":       state.sofa_delta,
            "mortality_risk":   state.mortality_risk,
            "active_link_count": len(state.active_links),
            "missingness_rate": state.missingness_rate,
            "confidence":       state.confidence,
        }

        # Full state as JSON document
        document = json.dumps({
            "patient_id":      state.patient_id,
            "window_id":       state.window_id,
            "timestamp":       state.timestamp,
            "active_links":    state.active_links,
            "inactive_links":  state.inactive_links,
            "node_activations": state.node_activations,
            "stage":           state.stage,
            "dominant_pathway": state.dominant_pathway,
            "sofa_score":      state.sofa_score,
            "sofa_delta":      state.sofa_delta,
            "mortality_risk":  state.mortality_risk,
        })

        self._collection.upsert(
            ids=[doc_id],
            embeddings=[embedding],
            metadatas=[metadata],
            documents=[document],
        )
        return doc_id

    # ── Retrieve ──────────────────────────────────────────────────────────

    def get_previous_state(
        self, patient_id: str, current_window_id: int
    ) -> Optional[Dict]:
        """
        Retrieve the most recent prior causal state for this patient.
        Uses metadata filter (exact patient_id match) + selects window_id = current - 1.
        """
        if current_window_id == 0:
            return None

        target_id = f"{patient_id}_w{(current_window_id - 1):04d}"
        try:
            result = self._collection.get(
                ids=[target_id],
                include=["documents", "metadatas"],
            )
            if result["documents"] and result["documents"][0]:
                return json.loads(result["documents"][0])
        except Exception:
            pass
        return None

    def get_patient_trajectory(
        self, patient_id: str, max_windows: int = 48
    ) -> List[Dict]:
        """
        Retrieve full causal trajectory for a patient (up to max_windows hours).
        Returns list of states ordered by window_id.
        """
        results = self._collection.get(
            where={"patient_id": patient_id},
            include=["documents", "metadatas"],
        )
        if not results["documents"]:
            return []

        states = []
        for doc, meta in zip(results["documents"], results["metadatas"]):
            if doc:
                state_dict = json.loads(doc)
                state_dict["_meta"] = meta
                states.append(state_dict)

        # Sort by window_id and limit
        states.sort(key=lambda x: x.get("window_id", 0))
        return states[:max_windows]

    def find_similar_cases(
        self, state: CausalActivationState, n_results: int = 3
    ) -> List[Dict]:
        """
        Find historical cases with similar causal activation patterns.
        Used for few-shot clinical context in the LLM narrative synthesizer.
        Similarity is in CAUSAL MECHANISM space, not raw vital sign space.
        """
        embedding = self._state_to_embedding(state)
        results = self._collection.query(
            query_embeddings=[embedding],
            n_results=min(n_results, self._collection.count() or 1),
            where={"patient_id": {"$ne": state.patient_id}},  # exclude same patient
            include=["documents", "metadatas", "distances"],
        )

        similar = []
        for doc, meta, dist in zip(
            results["documents"][0],
            results["metadatas"][0],
            results["distances"][0],
        ):
            if doc:
                similar.append({
                    "state": json.loads(doc),
                    "metadata": meta,
                    "similarity": round(1.0 - dist, 3),
                })
        return similar

    # ── Stats ─────────────────────────────────────────────────────────────

    def count(self) -> int:
        return self._collection.count()

    def patient_count(self) -> int:
        """Count distinct patients in memory."""
        results = self._collection.get(include=["metadatas"])
        patients = {m["patient_id"] for m in results["metadatas"] if m}
        return len(patients)
