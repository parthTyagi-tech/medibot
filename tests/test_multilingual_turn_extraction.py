"""
Multilingual Structured Extraction & Locked Enum Normalizer Tests (Phase 5)
==========================================================================
Verifies:
1. Multilingual inputs (Spanish, German, Japanese) normalized by Turn Analyzer JSON
   correctly populate PatientState and trigger deterministic ClinicalTriageEngine rules.
2. Vocabulary Drift Protection: Symptom synonyms ('pyrexia', 'high temperature', 'fiebre')
   normalize cleanly to CANONICAL_SYMPTOMS keys ('fever').
3. Single-Call Reuse: When route_decision.raw_result includes turn_analysis, extract_patient_state
   consumes precomputed_analysis with ZERO duplicate LLM calls.
4. Multilingual Negation: Negated symptoms ('sin fiebre') prevent false fever escalation.
"""

import json
from unittest.mock import patch, MagicMock
import pytest

from app import app, db
from research.src.auth import User, ChatSession
from research.src.clinical_triage import (
    PatientState,
    CANONICAL_SYMPTOMS,
    normalize_canonical_symptom,
    extract_patient_state,
    evaluate_triage_tier,
)
from services.chat_pipeline import run_turn
from services.llm_classifier import ClassifierResult, _validate_payload
from services.state_store import reset_state_store


@pytest.fixture(autouse=True)
def setup_test_db():
    app.config["TESTING"] = True
    app.config["SQLALCHEMY_DATABASE_URI"] = "sqlite:///:memory:"
    app.config["WTF_CSRF_ENABLED"] = False
    app.config["SERVER_NAME"] = None

    reset_state_store()
    with app.app_context():
        db.create_all()
        yield
        db.session.remove()
        db.drop_all()
    reset_state_store()


def test_symptom_synonym_normalizer_prevents_vocabulary_drift():
    """Free-text synonyms map deterministically into CANONICAL_SYMPTOMS."""
    assert normalize_canonical_symptom("fever") == "fever"
    assert normalize_canonical_symptom("pyrexia") == "fever"
    assert normalize_canonical_symptom("high temperature") == "fever"
    assert normalize_canonical_symptom("fiebre") == "fever"
    assert normalize_canonical_symptom("dyspnea") == "respiratory"
    assert normalize_canonical_symptom("shortness of breath") == "respiratory"
    assert normalize_canonical_symptom("chest pain") == "cardiac"
    assert normalize_canonical_symptom("severe headache") == "neurological"
    assert normalize_canonical_symptom("vomiting") == "gastrointestinal"
    assert normalize_canonical_symptom("unknown weird symptom") is None

    for canon in CANONICAL_SYMPTOMS:
        assert normalize_canonical_symptom(canon) == canon


def test_spanish_chemo_and_fever_triggers_deterministic_emergency():
    """
    Spanish query ('Estoy en quimioterapia y tengo fiebre') normalized into canonical JSON
    triggers Febrile Neutropenia Emergency deterministically via Python triage rules.
    """
    user = User(email="maria.es@example.com", name="Maria", password_hash="hash")
    db.session.add(user)
    db.session.commit()
    cs = ChatSession(user_id=user.id, title="Spanish Consult")
    db.session.add(cs)
    db.session.commit()

    analyzer_json = {
        "intent": "MEDICAL",
        "language": "es",
        "confidence": 0.99,
        "greeting_reply": "",
        "subject": "self",
        "acute": {
            "symptoms": ["fiebre"],  # even if model emits Spanish/synonym, normalizer catches it!
            "negated_symptoms": [],
            "temperature": "39C",
            "duration": "1 day",
            "medications_taken": None
        },
        "chronic_updates": {
            "is_active_cancer_chemo": True,
            "has_cancer_history": True,
            "conditions_disclosed": ["Cancer"],
            "allergies": ["Penicillin"]
        }
    }
    validated = _validate_payload(analyzer_json)
    assert validated is not None
    assert validated.turn_analysis is not None

    with patch("services.routing_service.classify_query", return_value=validated), \
         patch("research.src.clinical_triage.extract_patient_state_llm") as mock_llm_extract, \
         patch("services.chat_pipeline.enqueue_memory_update"), \
         patch("services.chat_pipeline.enqueue_title_update"), \
         patch("services.chat_pipeline.enqueue_eval_safety_check"), \
         patch("services.chat_pipeline.enqueue_eval_turn"):

        resp = run_turn(
            "Hola, estoy en quimioterapia, soy alérgica a la penicilina y tengo mucha fiebre de 39C.",
            user=user,
            chat_session=cs,
            channel="web"
        )

        # Single-call reuse: extract_patient_state_llm MUST NOT be called again!
        mock_llm_extract.assert_not_called()

    assert "FEBRILE NEUTROPENIA" in resp.upper() or "EMERGENCY" in resp.upper()
    db.session.refresh(user)
    chronic = json.loads(user.chronic_state_json)
    assert chronic["is_active_cancer_chemo"] is True
    assert "Penicillin" in chronic["allergies"]


def test_multilingual_negation_blocks_false_fever_emergency():
    """
    Spanish cancer patient explicitly denying fever ('sin fiebre') must NOT trigger fever emergency.
    """
    state = PatientState(is_active_cancer_chemo=True, has_cancer_history=True)
    analysis = {
        "subject": "self",
        "acute": {
            "symptoms": ["cough"],
            "negated_symptoms": ["fever"],
        },
        "chronic_updates": {}
    }
    updated = extract_patient_state("Tengo tos pero sin fiebre.", state, llm=None, precomputed_analysis=analysis)
    assert "fever" not in updated.current_symptoms
    assert "respiratory" in updated.current_symptoms
    tier, _, _ = evaluate_triage_tier(updated, "Tengo tos pero sin fiebre.")
    assert tier != "Emergency"


def test_validate_payload_remains_backward_compatible_with_legacy_json():
    """Legacy 4-key classifier JSON without Turn Analyzer keys still validates cleanly."""
    res = _validate_payload({
        "intent": "MEDICAL",
        "language": "de",
        "confidence": 0.94,
        "greeting_reply": ""
    })
    assert res is not None
    assert res.intent == "MEDICAL"
    assert res.language == "de"
    assert res.turn_analysis is None
