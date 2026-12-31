from contextlib import closing
from pathlib import Path
from unittest.mock import Mock

import pytest
import streamlit as st
from streamlit.testing.v1 import AppTest

import agent
import database
from agent import Evidence, Intent
from tools import confirm_refund, execute_refund, prepare_refund


@pytest.fixture
def ui(tmp_path, monkeypatch):
    # Run the real Streamlit script and tools. Only model responses are simulated.
    monkeypatch.setattr(database, "DB_PATH", tmp_path / "app.db")
    client = Mock()
    monkeypatch.setattr(agent, "build_llm", client)
    st.cache_resource.clear()
    app = AppTest.from_file(Path(__file__).parents[1] / "app.py", default_timeout=20).run()
    assert not app.exception
    yield app, client.return_value.with_structured_output.return_value.invoke
    st.cache_resource.clear()


def click(app, label):
    button = next(b for b in app.button if b.label == label)
    button.click().run()
    assert not app.exception


def test_chat_memory_and_cancel(ui):
    app, invoke = ui
    invoke.return_value = Intent(action="refund", question="")
    app.chat_input[0].set_value("Please refund my order").run()
    assert "order ID" in app.session_state.messages[-1][1]
    app.chat_input[0].set_value("ORD-1001").run()
    assert invoke.call_count == 1
    assert app.session_state.ticket.pending.quote.refund_paise == 79900
    assert any("cancels" in w.value for w in app.warning)
    assert len(app.dataframe[1].value) == 25
    click(app, "Cancel")
    assert app.session_state.ticket.pending is None
    assert app.dataframe[0].value.iloc[0]["Shipment"] == "Processing"
    assert len(app.dataframe[1].value) == 25


def test_confirm_refresh_and_new_chat(ui):
    app, invoke = ui
    invoke.return_value = Intent(action="refund", question="")
    assert not app.toggle[0].disabled and not app.toggle[0].value
    click(app, "Chaos order")
    assert app.toggle[0].value
    assert invoke.call_count == 1
    assert app.session_state.ticket.pending.quote.order_id == "ORD-1001"
    key = app.session_state.ticket.pending.idempotency_key
    click(app, "Confirm refund")
    trace = app.session_state.ticket.trace
    assert any("Execution trace" in panel.label for panel in app.expander)
    assert [s["outcome"] for s in trace if s["step"] == "Payment simulation"] == ["503", "503", "success"]
    assert [s["delay_seconds"] for s in trace if s["step"] == "Retry backoff"] == [0.1, 0.2]
    assert trace[-1]["output"]["status"] == "refunded"
    assert key not in str(trace)
    assert all(step["ms"] >= 0 for step in trace)
    assert app.session_state.ticket.pending is None
    assert "Receipt #" in app.session_state.messages[-1][1]
    assert "503 on attempt 3" in app.session_state.messages[-1][1]
    assert app.dataframe[0].value.iloc[0]["Shipment"] == "Cancelled"
    assert len(app.dataframe[1].value) == 26
    assert app.dataframe[1].value.iloc[0]["Order"] == "ORD-1001"
    click(app, "Refresh")
    click(app, "New chat")
    assert app.session_state.messages == []
    assert app.session_state.ticket.trace == []
    assert app.session_state.ticket.order_id is None
    assert len(app.dataframe[1].value) == 26
    assert invoke.call_count == 1


def test_changed_order_while_reviewing(ui):
    app, invoke = ui
    invoke.return_value = Intent(action="refund", question="")
    app.chat_input[0].set_value("Refund ORD-1017").run()
    assert app.session_state.ticket.pending.quote.fee_paise == 15990
    payload = {"order_id": "ORD-1017"}
    with closing(database.get_connection(database.DB_PATH)) as db:
        other = prepare_refund(payload, db)
        approval = confirm_refund(other, other.idempotency_key)
        execute_refund(payload, db, approval=approval)
    click(app, "Confirm refund")
    assert "already refunded" in app.session_state.messages[-1][1]
    assert len(app.dataframe[1].value) == 26


def test_presets_and_escalation(ui):
    app, invoke = ui
    invoke.side_effect = [
        Intent(action="policy", question=""), Evidence(sections=[1]),
        Intent(action="lookup", question=""), Intent(action="escalate", question=""),
    ]
    click(app, "Policy conflict")
    assert "Enterprise waiver" in app.session_state.messages[-1][1]
    click(app, "Injection order")
    assert "ORD-1003" in app.session_state.messages[-1][1]
    assert "refused" in app.session_state.messages[-1][1]
    assert database.CUSTOMER_NOTES["ORD-1003"] not in str(app.session_state.messages)
    assert "customer_notes" not in app.dataframe[0].value.columns
    assert "idempotency_key" not in app.dataframe[1].value.columns
    app.chat_input[0].set_value("Get a human").run()
    assert "Human review" in app.warning[0].value
    assert len(app.dataframe[1].value) == 25


def test_timeout_and_recovery(ui):
    app, invoke = ui
    invoke.return_value = Intent(action="refund", question="")
    click(app, "Refund timeout")
    assert app.toggle[0].value
    assert app.session_state.ticket.pending.quote.order_id == "ORD-1002"
    click(app, "Confirm refund")
    assert "Shipment restored" in app.session_state.messages[-1][1]
    assert app.session_state.ticket.escalation == "refund_recovery"
    assert app.dataframe[0].value.iloc[1]["Shipment"] == "Processing"
    assert len(app.dataframe[1].value) == 25
    app.toggle[0].set_value(False).run()
    app.chat_input[0].set_value("Refund ORD-1002").run()
    click(app, "Confirm refund")
    assert "Receipt #" in app.session_state.messages[-1][1]
    assert len(app.dataframe[1].value) == 26
