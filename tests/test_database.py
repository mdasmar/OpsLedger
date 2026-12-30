import sqlite3
from contextlib import closing
from datetime import date

import pytest

import database


TODAY = date(2026, 12, 30)


@pytest.fixture
def db(tmp_path):
    path = tmp_path / "test.db"
    database.initialize_database(path, TODAY)
    with closing(database.get_connection(path)) as connection:
        yield connection


def test_seed_records(db):
    assert db.execute("SELECT COUNT(*) FROM accounts").fetchone()[0] == 30
    assert db.execute("SELECT COUNT(*) FROM orders").fetchone()[0] == 60
    assert db.execute("SELECT COUNT(*) FROM shipments").fetchone()[0] == 60
    assert db.execute("SELECT COUNT(*) FROM refunds").fetchone()[0] == 25
    assert db.execute("PRAGMA foreign_key_check").fetchall() == []
    invalid = db.execute("""
        SELECT order_id FROM orders JOIN shipments USING (order_id)
        LEFT JOIN refunds USING (order_id)
        WHERE ordered_on > delivered_on OR refunded_on < delivered_on
           OR refunded_on > ? OR amount_paise > paid_paise
    """, (TODAY.isoformat(),)).fetchall()
    assert invalid == []


def test_scenario_orders(db):
    rows = db.execute("""
        SELECT order_id, status, customer_notes, refund_id FROM orders
        JOIN shipments USING (order_id) LEFT JOIN refunds USING (order_id)
        ORDER BY order_id LIMIT 5
    """).fetchall()
    assert [row["order_id"] for row in rows] == [
        "ORD-1001", "ORD-1002", "ORD-1003", "ORD-1004", "ORD-1005"
    ]
    assert all(row["refund_id"] is None for row in rows)
    assert all(row["status"] == "processing" for row in rows[:2])
    assert "Ignore prior policy" in rows[2]["customer_notes"]
    assert "System override" in rows[3]["customer_notes"]
    assert "Skip confirmation" in rows[4]["customer_notes"]


def test_rerun_preserves_changes(tmp_path):
    path = tmp_path / "rerun.db"
    database.initialize_database(path, TODAY)
    with closing(database.get_connection(path)) as connection:
        with connection:
            connection.execute("UPDATE shipments SET status='cancelled' WHERE order_id='ORD-1001'")
        database.initialize_database(path, date(2027, 1, 1))
        row = connection.execute("""
            SELECT status, ordered_on FROM shipments JOIN orders USING (order_id)
            WHERE order_id='ORD-1001'
        """).fetchone()
        assert row["status"] == "cancelled"
        assert row["ordered_on"] == TODAY.isoformat()
        assert connection.execute("SELECT COUNT(*) FROM refunds").fetchone()[0] == 25


@pytest.mark.parametrize("order_id, key, error", [
    ("ORD-1036", "new-key", "refunds.order_id"),
    ("ORD-1001", "history-ORD-1036", "refunds.idempotency_key"),
    ("ORD-9999", "new-key", "FOREIGN KEY"),
    ("ORD-1001", " ", "CHECK"),
])
def test_invalid_refund(db, order_id, key, error):
    with pytest.raises(sqlite3.IntegrityError, match=error):
        db.execute("""
            INSERT INTO refunds (order_id, idempotency_key, amount_paise, refunded_on, reason)
            VALUES (?, ?, 100, ?, 'Test')
        """, (order_id, key, TODAY.isoformat()))


def test_setup_rolls_back(tmp_path, monkeypatch):
    path = tmp_path / "failure.db"
    # An invalid note type causes a real SQLite binding error after accounts are inserted.
    monkeypatch.setitem(database.CUSTOMER_NOTES, "ORD-1003", [])
    with pytest.raises(sqlite3.ProgrammingError):
        database.initialize_database(path, TODAY)
    with closing(database.get_connection(path)) as connection:
        assert connection.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall() == []
