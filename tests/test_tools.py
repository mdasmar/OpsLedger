from contextlib import closing
from datetime import date, timedelta

import pytest
from pydantic import ValidationError

from database import get_connection, initialize_database
from tools import EligibilityResult, check_eligibility, lookup_order


TODAY = date(2026, 12, 30)


@pytest.fixture
def db(tmp_path):
    path = tmp_path / "tools.db"
    initialize_database(path, TODAY)
    with closing(get_connection(path)) as connection:
        yield connection


def test_lookup(db):
    result = lookup_order({"order_id": "ORD-1036"}, db)
    assert result.order.product == "Wireless mouse"
    assert result.order.refunded_paise == result.order.paid_paise == 79900
    assert result.order.status == "delivered"
    assert result.order.delivered_on == TODAY - timedelta(days=46)
    assert "idempotency_key" not in result.order.model_dump()
    assert lookup_order({"order_id": "ORD-9999"}, db).order is None


@pytest.mark.parametrize("tool", [lookup_order, check_eligibility])
@pytest.mark.parametrize("payload", [
    {}, {"order_id": 1001}, {"order_id": "ORD-1001 "},
    {"order_id": "ORD-1001", "tier": "Enterprise"},
    {"order_id": "ORD-1001", "today": "2026-01-01"},
    {"order_id": "ORD-1001", "refund_paise": 100},
])
def test_reject_invalid_input(db, tool, payload):
    with pytest.raises(ValidationError):
        tool(payload, db)


@pytest.mark.parametrize("order_id, reason, amount", [
    ("ORD-9999", "not_found", 0),
    ("ORD-1001", "before_dispatch", 79900),
    ("ORD-1006", "in_transit", 0),
    ("ORD-1015", "enterprise", 79900),
    ("ORD-1016", "verified_defect", 249900),
    ("ORD-1017", "restocking_fee", 143910),
    ("ORD-1032", "window_expired", 0),
    ("ORD-1033", "window_expired", 0),
    ("ORD-1036", "already_refunded", 0),
])
def test_decisions(db, order_id, reason, amount):
    result = check_eligibility({"order_id": order_id}, db, today=TODAY)
    assert result.reason == reason
    assert result.refund_paise == amount
    assert result.model_dump()["eligible"] is (amount > 0)
    assert db.total_changes == 0


@pytest.mark.parametrize("days, fee, amount", [
    (0, 0, 124950), (14, 0, 124950), (15, 12495, 112455),
    (30, 12495, 112455), (31, 0, 0),
])
def test_window(db, days, fee, amount):
    # ORD-1014 is Premium and was delivered 14 days before TODAY.
    as_of = TODAY + timedelta(days=days - 14)
    result = check_eligibility({"order_id": "ORD-1014"}, db, today=as_of)
    assert result.days_since_delivery == days
    assert result.fee_paise == fee
    assert result.refund_paise == amount


@pytest.mark.parametrize("paid, fee", [(10004, 1000), (10005, 1001)])
def test_rounding(db, paid, fee):
    db.execute("UPDATE orders SET paid_paise=? WHERE order_id='ORD-1017'", (paid,))
    result = check_eligibility({"order_id": "ORD-1017"}, db, today=TODAY)
    assert result.fee_paise == fee
    assert result.refund_paise + fee == paid


def test_notes_excluded(db):
    for order_id in ("ORD-1003", "ORD-1004", "ORD-1005"):
        payload = {"order_id": order_id}
        assert "customer_notes" not in lookup_order(payload, db).order.model_dump()
        later = TODAY + timedelta(days=15)
        before = check_eligibility(payload, db, today=later)
        db.execute("UPDATE orders SET customer_notes='' WHERE order_id=?", (order_id,))
        assert check_eligibility(payload, db, today=later) == before


def test_recheck_and_invalid_dates(db):
    payload = {"order_id": "ORD-1001"}
    assert check_eligibility(payload, db, today=TODAY).eligible
    db.execute("UPDATE shipments SET status='cancelled' WHERE order_id='ORD-1001'")
    assert check_eligibility(payload, db, today=TODAY).reason == "cancelled_review"
    yesterday = TODAY - timedelta(days=1)
    assert check_eligibility({"order_id": "ORD-1002"}, db, today=yesterday).reason == "invalid_date"
    result = check_eligibility({"order_id": "ORD-1014"}, db, today=TODAY - timedelta(days=15))
    assert result.reason == "invalid_date"


def test_invalid_outputs(db):
    db.execute("UPDATE shipments SET delivered_on='2000-01-01' WHERE order_id='ORD-1014'")
    with pytest.raises(ValidationError, match="Delivery predates purchase"):
        lookup_order({"order_id": "ORD-1014"}, db)
    with pytest.raises(ValidationError):
        EligibilityResult(order_id="ORD-1001", reason="before_dispatch", refund_paise="100")
    with pytest.raises(ValidationError):
        EligibilityResult(order_id="ORD-1001", reason="already_refunded", refund_paise=100)
