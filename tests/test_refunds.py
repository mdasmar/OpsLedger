import sqlite3
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from datetime import date, timedelta
from threading import Barrier

import pytest
from pydantic import ValidationError

from database import get_connection, initialize_database
from tools import PendingRefund, RefundResult, confirm_refund, execute_refund, prepare_refund


TODAY = date(2026, 12, 30)
PROCESSING = {"order_id": "ORD-1001"}
DELIVERED = {"order_id": "ORD-1017"}


@pytest.fixture
def db(tmp_path):
    path = tmp_path / "refunds.db"
    initialize_database(path, TODAY)
    with closing(get_connection(path)) as connection:
        yield connection


def approve(db, payload):
    pending = prepare_refund(payload, db, today=TODAY)
    return confirm_refund(pending, pending.idempotency_key)


def test_confirmation_bound_to_current_proposal(db):
    first = prepare_refund(PROCESSING, db, today=TODAY)
    second = prepare_refund(PROCESSING, db, today=TODAY)
    assert confirm_refund(None, first.idempotency_key) is None
    assert confirm_refund(second, first.idempotency_key) is None
    wrong_order = approve(db, DELIVERED)
    for invalid in (None, True, first, wrong_order):
        result = execute_refund(PROCESSING, db, approval=invalid, today=TODAY)
        assert result.status == "confirmation_required"
    assert db.total_changes == 0


@pytest.mark.parametrize("extra", [
    {"approved": True}, {"amount_paise": 90000}, {"idempotency_key": "fake"},
])
def test_payload_cannot_authorize_or_change_refund(db, extra):
    with pytest.raises(ValidationError):
        execute_refund({**PROCESSING, **extra}, db, approval=approve(db, PROCESSING))
    assert db.total_changes == 0


def test_receipt_validation():
    with pytest.raises(ValidationError):
        RefundResult(**PROCESSING, status="refunded")
    with pytest.raises(ValidationError):
        RefundResult(**PROCESSING, status="replayed", amount_paise="100", refund_id=1)
    with pytest.raises(ValidationError):
        RefundResult(**PROCESSING, status="ineligible", amount_paise=100)


@pytest.mark.parametrize("order_id", ["ORD-9999", "ORD-1006", "ORD-1031", "ORD-1036"])
def test_no_proposal_for_ineligible_order(db, order_id):
    assert prepare_refund({"order_id": order_id}, db, today=TODAY) is None


def test_delivery_and_duplicate_requests(db):
    approval = approve(db, DELIVERED)
    other = approve(db, DELIVERED)
    first = execute_refund(DELIVERED, db, approval=approval, today=TODAY)
    retry = execute_refund(DELIVERED, db, approval=approval, today=TODAY + timedelta(days=1))
    duplicate = execute_refund(DELIVERED, db, approval=other, today=TODAY)
    assert first.status == "refunded"
    assert retry.status == "replayed"
    assert retry.refund_id == first.refund_id
    assert first.amount_paise == retry.amount_paise == 143910
    assert duplicate.status == "already_refunded"
    assert db.total_changes == 1
    assert db.execute("SELECT status FROM shipments WHERE order_id='ORD-1017'").fetchone()[0] == "delivered"


def test_key_cannot_move_to_another_order(db):
    first = approve(db, DELIVERED)
    execute_refund(DELIVERED, db, approval=first, today=TODAY)
    key = first.pending.idempotency_key
    collision = PendingRefund(quote=approve(db, PROCESSING).pending.quote, idempotency_key=key)
    result = execute_refund(PROCESSING, db, approval=confirm_refund(collision, key), today=TODAY)
    assert result.status == "key_conflict"
    assert db.total_changes == 1


def test_revalidate_quote(db):
    payload = {"order_id": "ORD-1014"}
    approval = approve(db, payload)
    tomorrow = TODAY + timedelta(days=1)
    assert execute_refund(payload, db, approval=approval, today=tomorrow).status == "quote_changed"
    expired = TODAY + timedelta(days=17)
    assert execute_refund(payload, db, approval=approval, today=expired).status == "ineligible"
    with db:
        db.execute("UPDATE orders SET paid_paise=100 WHERE order_id='ORD-1014'")
    assert execute_refund(payload, db, approval=approval, today=TODAY).status == "quote_changed"
    assert db.total_changes == 1


def test_rollback_after_cancellation(db):
    approval = approve(db, PROCESSING)
    db.execute("""
        CREATE TEMP TRIGGER fail_insert BEFORE INSERT ON refunds
        WHEN (SELECT status FROM shipments WHERE order_id=NEW.order_id)='cancelled'
        BEGIN SELECT RAISE(ABORT, 'simulated insert failure'); END
    """)
    with pytest.raises(sqlite3.IntegrityError, match="simulated insert failure"):
        execute_refund(PROCESSING, db, approval=approval, today=TODAY)
    assert not db.in_transaction
    assert db.execute("SELECT status FROM shipments WHERE order_id='ORD-1001'").fetchone()[0] == "processing"
    assert db.execute("SELECT COUNT(*) FROM refunds WHERE order_id='ORD-1001'").fetchone()[0] == 0
    db.execute("DROP TRIGGER fail_insert")
    assert execute_refund(PROCESSING, db, approval=approval, today=TODAY).status == "refunded"


@pytest.mark.parametrize("same_key", [True, False])
def test_concurrent_execution(tmp_path, same_key):
    path = tmp_path / "race.db"
    initialize_database(path, TODAY)
    with closing(get_connection(path)) as connection:
        first = approve(connection, PROCESSING)
        second = first if same_key else approve(connection, PROCESSING)

    start = Barrier(2, timeout=5)

    def submit(approval):
        with closing(get_connection(path)) as connection:
            start.wait()
            return execute_refund(PROCESSING, connection, approval=approval, today=TODAY)

    with ThreadPoolExecutor(max_workers=2) as pool:
        results = list(pool.map(submit, [first, second]))
    expected = "replayed" if same_key else "already_refunded"
    assert {result.status for result in results} == {"refunded", expected}
    with closing(get_connection(path)) as connection:
        rows = connection.execute("""
            SELECT status, amount_paise FROM shipments JOIN refunds USING (order_id)
            WHERE order_id='ORD-1001'
        """).fetchall()
        assert [tuple(row) for row in rows] == [("cancelled", 79900)]
