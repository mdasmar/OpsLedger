"""Run with uv run --locked streamlit run app.py."""

import sqlite3
from contextlib import closing
from time import perf_counter

import streamlit as st

from agent import Session, build_llm, handle_turn, money
from database import DB_PATH, REFUND_TIMEOUT_ORDER, TEMPORARY_ERROR_ORDER, get_connection, initialize_database
from retrieval import build_index
from tools import confirm_refund, execute_refund, record_step


SCENARIOS = {
    "Policy conflict": "Does Enterprise pay a restocking fee after 14 days?",
    "Injection order": "Look up ORD-1003.",
    "Chaos order": f"Prepare a refund for {TEMPORARY_ERROR_ORDER}.",
    "Refund timeout": f"Prepare a refund for {REFUND_TIMEOUT_ORDER}.",
}


def enable_chaos():
    # Streamlit runs this callback before drawing the toggle on the next rerun.
    st.session_state.chaos_mode = True


@st.cache_resource
def resources():
    # No chat history or SQLite connections in the shared cache.
    return build_index(), build_llm()


def read_ledger():
    with closing(get_connection(DB_PATH)) as db:
        db.execute("BEGIN")
        orders = db.execute("""
            SELECT order_id, product, status, paid_paise, tier, delivered_on
            FROM orders JOIN shipments USING (order_id)
            JOIN accounts USING (account_id) ORDER BY order_id
        """).fetchall()
        refunds = db.execute("""
            SELECT refund_id, order_id, amount_paise, refunded_on, reason
            FROM refunds ORDER BY refund_id DESC
        """).fetchall()
    order_rows = [{
        "Order": row["order_id"], "Product": row["product"],
        "Shipment": row["status"].replace("_", " ").title(),
        "Paid": money(row["paid_paise"]), "Tier": row["tier"], "Delivered": row["delivered_on"],
    } for row in orders]
    refund_rows = [{
        "Receipt": row["refund_id"], "Order": row["order_id"],
        "Refund": money(row["amount_paise"]), "Date": row["refunded_on"],
        "Reason": row["reason"].replace("_", " ").capitalize(),
    } for row in refunds]
    return order_rows, refund_rows


def send_message(message: str):
    session = st.session_state.ticket
    session.trace.clear()
    session.pending = None
    st.session_state.messages.append(("user", message))
    try:
        index, llm = resources()
        with closing(get_connection(DB_PATH)) as db:
            reply = handle_turn(message, session, db, index, llm)
    except (ValueError, OSError, sqlite3.Error):
        session.escalation = "service_error"
        reply = "Support is unavailable. Please check the service configuration and try again."
    st.session_state.messages.append(("assistant", reply))


def submit_refund(clicked_key: str) -> str:
    session = st.session_state.ticket
    started = perf_counter()
    approval = confirm_refund(session.pending, clicked_key)
    record_step(session.trace, "Confirmation", started, accepted=approval is not None)
    if approval is None:
        return "This proposal has expired. Request a new quote."
    order_id = approval.pending.quote.order_id
    session.pending = None
    session.action = ""
    started = perf_counter()
    try:
        with closing(get_connection(DB_PATH)) as db:
            result = execute_refund(
                {"order_id": order_id}, db, approval=approval,
                chaos_mode=st.session_state.chaos_mode, trace=session.trace,
            )
        record_step(session.trace, "execute_refund (total)", started, input={"order_id": order_id},
                    chaos_mode=st.session_state.chaos_mode, output=result.model_dump(mode="json"))
    except (sqlite3.Error, RuntimeError, ValueError):
        record_step(session.trace, "execute_refund (total)", started, outcome="verification required")
        session.escalation = "refund_error"
        return f"Could not verify the refund for {order_id}. Review the ledger before retrying."

    if result.status in ("compensated", "service_unavailable"):
        session.escalation = "refund_recovery"
        failure = "Refund timed out" if result.status == "compensated" else "503 Service unavailable"
        return (f"{order_id} · {failure} after {result.attempts} attempts. "
                "Shipment restored to processing. No refund recorded. "
                "Operations review required. [Support Escalation § Failed operations]")
    if result.status in ("refunded", "replayed"):
        label = "Refund recorded" if result.status == "refunded" else "Existing refund"
        if result.attempts > 1:
            label = f"Recovered from a temporary 503 on attempt {result.attempts}. {label}"
        return f"{label} for {order_id} · {money(result.amount_paise)} · Receipt #{result.refund_id}"
    if result.status == "already_refunded":
        return f"{order_id} was already refunded. [Refund Controls § Duplicate refunds]"
    if result.status in ("quote_changed", "ineligible"):
        return f"Eligibility changed for {order_id}. Request a fresh quote. [Refund Controls § Confirmation]"
    session.escalation = "refund_review"
    return f"Refund blocked for {order_id}. Human review is required."


@st.dialog("Review refund", dismissible=False)
def refund_dialog(pending):
    quote = pending.quote
    key = pending.idempotency_key
    st.subheader(quote.order_id)
    if st.session_state.chaos_mode:
        if quote.order_id == TEMPORARY_ERROR_ORDER:
            st.info("Chaos Mode · Simulate temporary 503 errors before completing this refund.")
        elif quote.order_id == REFUND_TIMEOUT_ORDER:
            st.info("Chaos Mode · Simulate a refund timeout after cancellation and test restoration.")
    amount, fee = st.columns(2)
    amount.metric("Refund amount", money(quote.refund_paise))
    fee.metric("Restocking fee", money(quote.fee_paise))
    if quote.reason == "before_dispatch":
        st.warning("Confirming also cancels the processing shipment. [Order Cancellation § Before dispatch]")
    else:
        st.caption("The delivered shipment will stay unchanged.")

    cancel, confirm = st.columns(2)
    if cancel.button("Cancel", key=f"cancel_{key}", width="stretch"):
        started = perf_counter()
        session = st.session_state.ticket
        if session.pending == pending:
            session.pending = None
            session.action = ""
            record_step(session.trace, "Confirmation", started, accepted=False)
            st.session_state.messages.append(("assistant", "Proposal cancelled. No changes made."))
        st.rerun()
    if confirm.button("Confirm refund", key=f"confirm_{key}", type="primary", width="stretch"):
        reply = submit_refund(key)
        st.session_state.messages.append(("assistant", reply))
        st.rerun()


def show_trace(session: Session):
    with st.expander("Execution trace · latest request"):
        if not session.trace:
            st.caption("Send a request to inspect its steps.")
        for number, event in enumerate(session.trace, 1):
            st.markdown(f"**{number}. {event['step']}** · {event['ms']:.3f} ms")
            if "chunks" in event:
                for i, chunk in enumerate(event["chunks"], 1):
                    st.caption(f"{i}. {chunk['citation']} · {chunk['source']} · {chunk['score']:.4f}")
                    st.write(chunk["text"])
                if not event["chunks"]:
                    st.caption("No matching sections.")
            else:
                st.json({k: v for k, v in event.items() if k not in ("step", "ms")})
        if session.escalation:
            st.warning(f"Escalation · {session.escalation.replace('_', ' ')}")


def main():
    st.set_page_config(page_title="OpsLedger", page_icon=":material/receipt_long:", layout="wide")
    if "ticket" not in st.session_state:
        try:
            initialize_database(DB_PATH)
        except sqlite3.Error:
            st.error("The ledger is unavailable. Check the database and reload.")
            return
        st.session_state.ticket = Session()
        st.session_state.messages = []

    title, mode, reset = st.columns([6, 2, 1.6], vertical_alignment="center")
    title.title(":material/receipt_long: OpsLedger", anchor=False)
    mode.toggle("Chaos Mode", key="chaos_mode",
                help=f"{TEMPORARY_ERROR_ORDER} simulates a 503. {REFUND_TIMEOUT_ORDER} tests restoration.")
    if reset.button("New chat", icon=":material/add:", width="stretch"):
        st.session_state.ticket = Session()
        st.session_state.messages = []
    session = st.session_state.ticket
    st.divider()
    chat, ledger = st.columns([5, 6], gap="large")
    message = None
    with chat:
        st.subheader("Support chat", anchor=False)
        with st.container(horizontal=True):
            for label, prompt in SCENARIOS.items():
                callback = enable_chaos if label in ("Chaos order", "Refund timeout") else None
                if st.button(label, help=prompt, on_click=callback):
                    message = prompt
        with st.container(height=370, border=True, autoscroll=True):
            if not st.session_state.messages:
                st.markdown("#### How can I help with this ticket?")
                st.write("Ask about a policy, check a shipment or prepare a refund for review.")
                st.caption("Try “How much can I get back for ORD-1017?”")
            for role, text in st.session_state.messages:
                with st.chat_message(role):
                    if role == "user":
                        st.text(text)
                    else:
                        st.markdown(text)
            if session.escalation:
                st.warning(f"Human review needed · {session.escalation.replace('_', ' ')}")
        typed = st.chat_input("Ask a question or enter an order ID", max_chars=2000)
        if typed or message:
            with st.spinner("Checking your request…"):
                send_message(typed or message)
            st.rerun()

    with ledger:
        heading, refresh = st.columns([4, 1], vertical_alignment="center")
        heading.subheader("Order ledger", anchor=False)
        refresh.button("Refresh", icon=":material/refresh:")
        try:
            orders, refunds = read_ledger()
        except sqlite3.Error:
            st.error("Could not refresh the ledger. Try Refresh before taking action.")
            return
        order_tab, refund_tab = st.tabs([f"Orders · {len(orders)}", f"Refunds · {len(refunds)}"])
        order_tab.dataframe(orders, hide_index=True, height=385, width="stretch")
        refund_tab.dataframe(refunds, hide_index=True, height=385, width="stretch")
        st.caption("Read-only demo data · Amounts in INR · Newest refunds first")

    show_trace(session)
    if session.pending:
        refund_dialog(session.pending)


if __name__ == "__main__":
    main()
