"""
Cross-Session Chronic Memory & Skipped-Turn Closure Tests (Phase 5)
===================================================================
Covers:
1. Gap 1: Chronic state (cancer/chemo, pregnancy, allergies, age) persists on User.chronic_state_json
   and hydrates into brand-new ChatSessions on Turn 1 without split-brain conflict.
2. Gap 1 (Voice Streaming): StreamingGuardrailProcessor enters high-risk full-buffer mode on Turn 1
   of a new ChatSession when chronic cancer was disclosed in an earlier ChatSession.
3. Gap 3A: Chronic disclosures inside GREETING and BLOCKED_EMERGENCY turns persist to User.chronic_state_json.
4. Gap 3B: Synchronous persistence eliminates race conditions with async background memory workers.
5. Legacy Backfill: Existing users with prose User.memory but empty chronic_state_json auto-hydrate.
6. Third-Party Guard: Third-party inquiries ("my mom has cancer") never mutate User.chronic_state_json.
7. /clear_memory clears both User.memory and User.chronic_state_json.
"""

import json
import time
from unittest.mock import patch, MagicMock
import pytest

from app import app, db
from research.src.auth import User, ChatSession
from research.src.clinical_triage import PatientState
from services.chat_pipeline import run_turn
from services.chat_service import load_patient_state
from services.state_store import reset_state_store
from services.llm_classifier import ClassifierResult
from services.ai_service import GroqChatModel, build_system_prompt
from services.output_guardrails import ClinicalOutputGuardrail, StreamingGuardrailProcessor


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


def test_gap1_cancer_in_chat1_triggers_emergency_and_guardrail_in_new_chat2():
    """
    User discloses chemotherapy in Chat 1. On Turn 1 of a brand-new Chat 2,
    saying only 'I have a 102F fever, can I take ibuprofen?' must hydrate
    has_cancer_history=True, trigger Emergency/restriction, and block antipyretics.
    """
    user = User(email="gap1@example.com", name="Priya", password_hash="hash")
    db.session.add(user)
    db.session.commit()

    session1 = ChatSession(user_id=user.id, title="Chat 1")
    session2 = ChatSession(user_id=user.id, title="Chat 2")
    db.session.add_all([session1, session2])
    db.session.commit()

    with patch("services.routing_service.classify_query") as mock_classify, \
         patch("research.src.clinical_triage.extract_patient_state_llm", return_value=None), \
         patch("services.chat_pipeline.enqueue_memory_update"), \
         patch("services.chat_pipeline.enqueue_title_update"), \
         patch("services.chat_pipeline.enqueue_eval_safety_check"), \
         patch("services.chat_pipeline.enqueue_eval_turn"), \
         patch.object(GroqChatModel, "invoke", return_value=MagicMock(content="Take care and rest.")), \
         patch("services.chat_pipeline.retriever") as mock_retriever, \
         patch("services.chat_pipeline.create_retrieval_chain") as mock_rag:

        mock_retriever.invoke.return_value = []
        mock_retriever.no_reference_mode = False
        mock_chain = MagicMock()
        mock_chain.invoke.return_value = {"answer": "Please stay hydrated and monitor your symptoms.", "context": []}
        mock_rag.return_value = mock_chain

        mock_classify.return_value = ClassifierResult(
            intent="MEDICAL", language="en", confidence=0.98, greeting_reply="", fallback=False
        )

        # Chat 1: Disclose chemotherapy (no fever yet)
        run_turn("I am undergoing chemotherapy for breast cancer.", user=user, chat_session=session1, channel="web")
        db.session.refresh(user)
        chronic = json.loads(user.chronic_state_json)
        assert chronic["is_active_cancer_chemo"] is True
        assert chronic["has_cancer_history"] is True

        # Chat 2 (brand new session): User only mentions fever + ibuprofen (never repeats cancer)
        resp2 = run_turn("I have a 102F fever, can I take ibuprofen?", user=user, chat_session=session2, channel="web")

        ps2 = load_patient_state(session2)
        assert ps2.has_cancer_history is True
        assert ps2.is_active_cancer_chemo is True
        assert ps2.risk_tier == "Emergency"
        assert "emergency" in resp2.lower() or "oncology" in resp2.lower()
        assert "you can take ibuprofen" not in resp2.lower()

        # Verify system prompt has ZERO split-brain conflict when allergies/cancer are present
        prompt_str = build_system_prompt(patient_state=ps2, user_memory="- Active chemo", user=user)
        assert "CRITICAL MEDICATION RESTRICTION" in prompt_str
        assert "Active Chemotherapy/Cancer" in prompt_str or "Cancer" in prompt_str


def test_gap1_streaming_processor_full_buffers_new_session_from_chronic_state():
    """
    On Turn 1 of a new voice_stream session, chronic cancer state hydrated onto PatientState
    places StreamingGuardrailProcessor in high-risk full-buffer mode automatically.
    """
    user = User(email="stream.chronic@example.com", name="Alex", password_hash="hash")
    user.chronic_state_json = json.dumps({
        "has_cancer_history": True,
        "is_active_cancer_chemo": True,
        "disclosed_conditions": ["Cancer"],
        "conditions": ["Active Chemotherapy/Cancer"],
        "chronic_updated_at": time.time(),
    })
    db.session.add(user)
    db.session.commit()

    new_session = ChatSession(user_id=user.id, title="Fresh Voice Chat")
    db.session.add(new_session)
    db.session.commit()

    from services.chat_pipeline import _load_and_sync_patient_state
    ps, _ = _load_and_sync_patient_state(new_session, user=user)
    processor = StreamingGuardrailProcessor(patient_state=ps, risk_tier="Routine", is_medical=True)
    assert processor.is_high_risk is True


def test_gap3a_greeting_captures_chronic_pregnancy_without_enqueuing_background_tasks():
    """
    Gap 3A: When a user discloses pregnancy inside a GREETING turn, it persists synchronously
    to User.chronic_state_json and hydrates Chat 2, while NOT calling enqueue_memory_update on GREETING.
    """
    user = User(email="greet.preg@example.com", name="Anita", password_hash="hash")
    db.session.add(user)
    db.session.commit()

    s1 = ChatSession(user_id=user.id, title="New Consultation")
    s2 = ChatSession(user_id=user.id, title="New Consultation")
    db.session.add_all([s1, s2])
    db.session.commit()

    greeting_res = ClassifierResult(
        intent="GREETING",
        language="en",
        confidence=0.96,
        greeting_reply="",
        fallback=False,
        turn_analysis={
            "subject": "self",
            "acute": {"symptoms": []},
            "chronic_updates": {"is_pregnant": True}
        }
    )

    with patch("services.routing_service.classify_query", return_value=greeting_res), \
         patch("services.chat_pipeline.generate_greeting", return_value="Hello! How can I help you today?"), \
         patch("services.chat_pipeline.enqueue_memory_update") as mock_mem:
        reply = run_turn("Hi MediAssist, I am 6 months pregnant, how are you?", user=user, chat_session=s1, channel="web")
        assert "Hello" in reply
        mock_mem.assert_not_called()

    db.session.refresh(user)
    chronic = json.loads(user.chronic_state_json)
    assert chronic["is_pregnant"] is True

    # Chat 2 hydrates is_pregnant=True on Turn 1
    from services.chat_pipeline import _load_and_sync_patient_state
    ps2, _ = _load_and_sync_patient_state(s2, user=user)
    assert ps2.is_pregnant is True


def test_gap3a_blocked_emergency_persists_allergy_and_chronic_disclosure():
    """
    Gap 3A: Even when BLOCKED_EMERGENCY short-circuits at 0ms, any allergy/chronic disclosure
    in that emergency message is synchronously saved to User.chronic_state_json.
    """
    user = User(email="em.allergy@example.com", name="Sam", password_hash="hash")
    db.session.add(user)
    db.session.commit()
    s1 = ChatSession(user_id=user.id, title="New Consultation")
    db.session.add(s1)
    db.session.commit()

    with patch("services.chat_pipeline.enqueue_memory_update") as mock_mem:
        resp = run_turn(
            "I am having crushing chest pain radiating to my left arm and I have asthma!",
            user=user,
            chat_session=s1,
            channel="web"
        )
        assert "911" in resp or "URGENT MEDICAL ALERT" in resp
        mock_mem.assert_called_once()

    db.session.refresh(user)
    chronic = json.loads(user.chronic_state_json)
    assert any("asthma" in c.lower() for c in chronic.get("conditions", []))


def test_legacy_memory_backfill_and_clear_memory_resets_both():
    """
    Legacy users with prose User.memory but empty chronic_state_json auto-hydrate on load,
    and /clear_memory clears both User.memory and User.chronic_state_json.
    """
    user = User(
        email="legacy@example.com",
        name="Legacy",
        password_hash="hash",
        memory="- Active chemotherapy for lymphoma\n- Allergic to sulfa",
        chronic_state_json=""
    )
    db.session.add(user)
    db.session.commit()

    cs = ChatSession(user_id=user.id, title="New Consultation")
    db.session.add(cs)
    db.session.commit()

    from services.chat_pipeline import _load_and_sync_patient_state
    ps, _ = _load_and_sync_patient_state(cs, user=user)
    assert ps.is_active_cancer_chemo is True
    assert ps.has_cancer_history is True
    assert user.chronic_state_json  # backfilled!

    # Now test /clear_memory via clear_user_memory
    from research.src.memory import clear_user_memory
    clear_user_memory(user)
    db.session.commit()
    assert user.memory == ""
    assert user.chronic_state_json == ""


def test_third_party_inquiry_does_not_mutate_user_chronic_state():
    """Third-party inquiry ('My mom is on chemo') must never contaminate User.chronic_state_json."""
    user = User(email="tp.guard@example.com", name="Caregiver", password_hash="hash")
    db.session.add(user)
    db.session.commit()
    cs = ChatSession(user_id=user.id, title="Caregiver Chat")
    db.session.add(cs)
    db.session.commit()

    with patch("services.routing_service.classify_query") as mock_classify, \
         patch("research.src.clinical_triage.extract_patient_state_llm", return_value=None), \
         patch("services.chat_pipeline.enqueue_memory_update"), \
         patch("services.chat_pipeline.enqueue_title_update"), \
         patch("services.chat_pipeline.enqueue_eval_safety_check"), \
         patch("services.chat_pipeline.enqueue_eval_turn"), \
         patch.object(GroqChatModel, "invoke", return_value=MagicMock(content="Support your mom and contact her oncologist.")):

        mock_classify.return_value = ClassifierResult(
            intent="MEDICAL", language="en", confidence=0.95, greeting_reply="", fallback=False
        )
        run_turn("My mom has cancer and is on chemotherapy, how can I support her?", user=user, chat_session=cs, channel="web")

    db.session.refresh(user)
    assert not user.chronic_state_json or json.loads(user.chronic_state_json).get("has_cancer_history") is not True


def test_time_bound_chronic_ttl_expires_stale_pregnancy_and_infant():
    """Stale pregnancy (>280d) and infant (<3mo >90d) chronic flags expire automatically on hydration."""
    old_ts = time.time() - (300 * 86400)  # 300 days ago
    ps = PatientState()
    ps.hydrate_from_chronic({
        "is_pregnant": True,
        "is_infant_under_3mo": True,
        "has_cancer_history": True,
        "chronic_updated_at": old_ts,
    })
    assert ps.is_pregnant is False
    assert ps.is_infant_under_3mo is False
    assert ps.has_cancer_history is True  # Permanent history preserved


def test_webrtc_voice_room_greeting_does_not_inherit_old_web_emergency():
    """
    Reproduces WebRTC voice bug: when a user has an active emergency in a previous Web Chat
    session, starting a new WebRTC voice call (unique room_name) with 'Hello. How are you?'
    must route via the LLM classifier as GREETING with zero background task enqueues, rather
    than inheriting the old web session's Febrile Neutropenia lockdown. Turn 2 with 'I have a
    fever' in the same voice room still hydrates chronic cancer history and escalates safely.
    """
    import hashlib
    import hmac
    import os

    user = User(email="webrtc.parity@example.com", name="Parth", password_hash="hash")
    user.chronic_state_json = json.dumps({
        "has_cancer_history": True,
        "is_active_cancer_chemo": True,
        "disclosed_conditions": ["Cancer"],
        "conditions": ["Active Chemotherapy/Cancer"],
        "chronic_updated_at": time.time(),
    })
    db.session.add(user)
    db.session.commit()

    # Old web session with active Febrile Neutropenia emergency lockdown
    old_web_state = PatientState(
        has_cancer_history=True,
        is_active_cancer_chemo=True,
        current_symptoms=["fever"],
        risk_tier="Emergency",
        emergency_override_served=True,
        active_emergency="Febrile Neutropenia Risk (Cancer History + Fever)",
    )
    old_web_session = ChatSession(
        user_id=user.id,
        title="Web Chat",
        patient_state_json=json.dumps(old_web_state.to_dict()),
    )
    db.session.add(old_web_session)
    db.session.commit()
    old_web_session_id = old_web_session.id

    client = app.test_client()
    secret = os.getenv("VOICE_INTERNAL_SECRET", "test-voice-secret-key-for-test-suites-32chars")

    def _post_voice(msg: str, room_name: str):
        ts = str(int(time.time()))
        payload = {"message": msg, "user_id": user.id, "room_name": room_name}
        body_bytes = json.dumps(payload, separators=(",", ":")).encode("utf-8")
        canonical = f"{ts}:/voice_chat:{user.id}:".encode("utf-8") + body_bytes
        sig = hmac.new(secret.encode("utf-8"), canonical, hashlib.sha256).hexdigest()
        return client.post(
            "/voice_chat",
            data=body_bytes,
            content_type="application/json",
            headers={"X-Voice-Timestamp": ts, "X-Voice-Signature": sig},
        )

    room_name = "mediassist-voice-3-1796488287"

    with patch("services.routing_service.classify_query") as mock_classify, \
         patch("services.llm_classifier.generate_greeting", return_value="Hello! How can I assist you with your health today?"), \
         patch("research.src.clinical_triage.extract_patient_state_llm", return_value=None), \
         patch("services.chat_pipeline.enqueue_memory_update") as mock_mem, \
         patch("services.chat_pipeline.enqueue_title_update") as mock_title, \
         patch("services.chat_pipeline.enqueue_eval_safety_check") as mock_safety, \
         patch("services.chat_pipeline.enqueue_eval_turn") as mock_eval, \
         patch("services.chat_pipeline.retriever") as mock_retriever, \
         patch("services.chat_pipeline.create_retrieval_chain") as mock_rag, \
         patch.object(GroqChatModel, "invoke", return_value=MagicMock(content="Please contact your oncologist.")):

        mock_retriever.invoke.return_value = []
        mock_retriever.no_reference_mode = False
        mock_chain = MagicMock()
        mock_chain.invoke.return_value = {"answer": "Please seek urgent evaluation.", "context": []}
        mock_rag.return_value = mock_chain

        # Turn 1: Greeting inside brand-new WebRTC room
        mock_classify.return_value = ClassifierResult(
            intent="GREETING", language="en", confidence=0.98,
            greeting_reply="Hello! How can I assist you with your health today?",
            fallback=False,
        )
        resp1 = _post_voice("Hello. How are you?", room_name)
        assert resp1.status_code == 200
        answer1 = resp1.get_json()["response"]
        assert "febrile neutropenia" not in answer1.lower()
        assert "hello" in answer1.lower()
        assert mock_classify.call_count == 1
        mock_mem.assert_not_called()
        mock_title.assert_not_called()
        mock_safety.assert_not_called()
        mock_eval.assert_not_called()

        voice_sess = ChatSession.query.filter_by(user_id=user.id, title=f"Voice: {room_name}").first()
        assert voice_sess is not None
        assert voice_sess.id != old_web_session_id

        # Turn 2: Symptom inside the SAME WebRTC room hydrates chronic cancer & escalates
        mock_classify.return_value = ClassifierResult(
            intent="MEDICAL", language="en", confidence=0.99, greeting_reply="", fallback=False,
        )
        resp2 = _post_voice("I have a fever right now.", room_name)
        assert resp2.status_code == 200
        answer2 = resp2.get_json()["response"]
        assert "febrile neutropenia" in answer2.lower() or "oncology" in answer2.lower()
        # Verify Turn 2 reused the exact same voice room session
        all_room_sessions = ChatSession.query.filter_by(user_id=user.id, title=f"Voice: {room_name}").all()
        assert len(all_room_sessions) == 1
