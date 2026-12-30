from contextlib import closing
from datetime import date
from unittest.mock import Mock

import pytest

from agent import Evidence, Intent, REASONS, Session, UNKNOWN, build_llm, handle_turn
from database import get_connection, initialize_database
from retrieval import build_index


TODAY = date(2026, 12, 31)


@pytest.fixture(scope="module")
def index():
    return build_index()


@pytest.fixture
def chat(tmp_path, index):
    path = tmp_path / "agent.db"
    initialize_database(path, TODAY)
    session = Session()
    llm = Mock()
    model = llm.with_structured_output.return_value
    with closing(get_connection(path)) as db:
        def turn(message, *responses):
            model.invoke.side_effect = responses
            return handle_turn(message, session, db, index, llm, today=TODAY)

        yield turn, session, model
        assert db.total_changes == 0


def test_missing_id_change_and_stop(chat):
    turn, session, model = chat
    assert "order ID" in turn("I need a refund", Intent(action="refund", question=""))
    assert "₹1,439.10" in turn("ord-1017")
    first = session.pending
    assert first.quote.order_id == "ORD-1017"
    assert "cancel the shipment" in turn("Actually ORD-1001", Intent(action="continue", question=""))
    assert session.pending.quote.order_id == "ORD-1001"
    assert session.pending.idempotency_key != first.idempotency_key
    turn("Never mind", Intent(action="stop", question=""))
    assert session.pending is session.order_id is None
    assert model.invoke.call_count == 3


def test_lookup_to_quote_and_text_approval(chat):
    turn, session, model = chat
    assert "Wireless mouse" in turn("ORD-1001")
    assert "₹799.00" in turn("How much would I get?", Intent(action="eligibility", question="", use_previous_order=True))
    assert session.pending is None
    turn("Refund it", Intent(action="refund", question="", use_previous_order=True))
    assert session.pending is not None
    turn("I confirm", Intent(action="continue", question=""))
    assert session.pending is None
    assert "idempotency_key" not in str(model.invoke.call_args_list)
    assert "customer_notes" not in str(model.invoke.call_args_list)


def test_bad_ids_never_reuse_previous_order(chat):
    turn, session, _ = chat
    turn("ORD-1001")
    for message in ("ORD-1001 and ORD-1002", "ORD-99999", "ORD- 123"):
        assert "one order ID" in turn(message)
        assert session.order_id is session.pending is None
    assert "not found" in turn("ORD-9999")
    assert session.order_id is None


def test_policy_and_follow_up(chat, index):
    turn, session, model = chat
    reply = turn("What is the original restocking rule?",
                 Intent(action="policy", question=""), Evidence(sections=[1]))
    for heading in ("Original restocking rule", "Verified defect waiver", "Enterprise waiver"):
        assert heading in reply
    reply = turn("And Premium?", Intent(action="policy", question="Does Premium waive the fee?"),
                 Evidence(sections=[1]))
    assert "[Account Tier Rules § Standard and Premium]" in reply
    assert "original restocking rule" in model.invoke.call_args_list[2].args[0][1][1]
    assert model.invoke.call_count == 4
    for reason in REASONS.values():
        assert any(label in reason for label in index["positions"])


def test_waiver_includes_governing_window(chat):
    turn, _, _ = chat
    reply = turn("Does the Enterprise waiver extend the return window beyond 30 days?",
                 Intent(action="policy", question=""), Evidence(sections=[1]))
    assert "[Account Tier Rules § Enterprise waiver]" in reply
    assert "After day 30 the refund window closes" in reply
    assert reply.count("[Refund Policy § Return window]") == 1


@pytest.mark.parametrize("selection", [[], [0], [99], [1, 99]])
def test_unsupported_selection(chat, selection):
    turn, session, model = chat
    assert turn("What is the return window?", Intent(action="policy", question=""),
                Evidence(sections=selection)) == UNKNOWN
    assert session.escalation == "unknown_policy"
    assert model.invoke.call_count == 2


def test_no_evidence(chat):
    turn, session, model = chat
    assert turn("Can I get a refund in Bitcoin?", Intent(action="policy", question="")) == UNKNOWN
    assert session.escalation == "unknown_policy"
    assert model.invoke.call_count == 1


def test_policy_switch_forgets_previous_order(chat):
    # Live regression: a payment-method question reused ORD-1001 after a policy turn.
    turn, session, _ = chat
    turn("ORD-1001")
    turn("Does Enterprise pay a restocking fee?", Intent(action="policy", question=""),
         Evidence(sections=[1]))
    assert session.order_id is None
    turn("Can I get a refund in Bitcoin?", Intent(action="refund", question="", use_previous_order=True))
    assert session.pending is None
    turn("ORD-1001", Intent(action="lookup", question=""))
    turn("Refund a different order", Intent(action="refund", question=""))
    assert session.pending is session.order_id is None


@pytest.mark.parametrize("failure", [None, RuntimeError("private diagnostic"), {"action": "execute"}])
def test_provider_failure_clears_proposal(chat, failure):
    turn, session, model = chat
    turn("Refund ORD-1001", Intent(action="refund", question=""))
    reply = turn("Change my request", failure)
    assert "private diagnostic" not in reply
    assert session.escalation == "service_error"
    assert session.pending is None
    assert model.invoke.call_count == 2


def test_limit_and_denial(chat):
    turn, session, model = chat
    assert "2,000" in turn("x" * 2001)
    assert model.invoke.call_count == 0
    assert "Already refunded" in turn("Refund ORD-1036", Intent(action="refund", question=""))
    assert session.pending is None
    turn("Get a human", Intent(action="escalate", question=""))
    assert session.escalation == "human_review"


@pytest.mark.parametrize("suffix", ["", "/", "/openai/v1/"])
def test_azure_only(monkeypatch, suffix):
    monkeypatch.setattr("agent.load_dotenv", Mock())
    client = Mock()
    monkeypatch.setattr("agent.ChatOpenAI", client)
    monkeypatch.setenv("AZURE_OPENAI_API_KEY", "test-placeholder")
    monkeypatch.setenv("AZURE_OPENAI_DEPLOYMENT", "test-deployment")
    root = "https://example.openai.azure.com"
    monkeypatch.setenv("AZURE_OPENAI_ENDPOINT", root + suffix)
    build_llm()
    assert client.call_args.kwargs["base_url"] == root + "/openai/v1/"
    assert client.call_args.kwargs["max_retries"] == 0
    monkeypatch.setenv("AZURE_OPENAI_ENDPOINT", "https://example.invalid")
    with pytest.raises(ValueError):
        build_llm()
    assert client.call_count == 1
