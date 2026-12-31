"""Order lookup, refund quotes and confirmed SQLite refunds."""

import sqlite3
from time import perf_counter, sleep
from datetime import date
from typing import Annotated, Literal
from uuid import uuid4

from pydantic import BaseModel, ConfigDict, Field, computed_field, model_validator

from database import REFUND_TIMEOUT_ORDER, TEMPORARY_ERROR_ORDER


FREE_RETURN_DAYS = 14
RETURN_WINDOW_DAYS = 30
RESTOCKING_PERCENT = 10
MAX_ATTEMPTS = 3
BACKOFF_SECONDS = 0.1
OrderId = Annotated[str, Field(pattern=r"^ORD-[0-9]{4}$")]


def record_step(trace, step, started, **details):
    """Append only caller-selected fields. Never pass credentials or approvals here."""
    if trace is not None:
        elapsed = round((perf_counter() - started) * 1000, 3)
        trace.append({"step": step, "ms": elapsed, **details})


class StrictModel(BaseModel):
    model_config = ConfigDict(strict=True, extra="forbid", frozen=True)


class OrderRequest(StrictModel):
    order_id: OrderId


class OrderDetails(StrictModel):
    account_id: int = Field(gt=0)
    tier: Literal["Standard", "Premium", "Enterprise"]
    region: str
    product: str
    paid_paise: int = Field(gt=0)
    ordered_on: date
    verified_defect: bool
    carrier: str
    status: Literal["processing", "in_transit", "delivered", "cancelled"]
    delivered_on: date | None
    refunded_paise: int | None = Field(gt=0)

    @model_validator(mode="after")
    def validate_history(self):
        if (self.status == "delivered") != (self.delivered_on is not None):
            raise ValueError("Only delivered orders must have a delivery date")
        if self.delivered_on is not None and self.delivered_on < self.ordered_on:
            raise ValueError("Delivery predates purchase")
        if self.refunded_paise is not None and self.refunded_paise > self.paid_paise:
            raise ValueError("Historical refund exceeds payment")
        return self


class LookupResult(StrictModel):
    order_id: OrderId
    order: OrderDetails | None  # None means no matching order.


class EligibilityResult(StrictModel):
    order_id: OrderId
    reason: Literal[
        "not_found", "already_refunded", "invalid_date", "in_transit",
        "cancelled_review", "window_expired", "before_dispatch",
        "free_return", "verified_defect", "enterprise", "restocking_fee",
    ]
    days_since_delivery: int | None = Field(default=None, ge=0)
    fee_paise: int = Field(default=0, ge=0)
    refund_paise: int = Field(default=0, ge=0)

    @model_validator(mode="after")
    def validate_quote(self):
        approved = self.reason in {
            "before_dispatch", "free_return", "verified_defect", "enterprise", "restocking_fee"
        }
        if approved != (self.refund_paise > 0):
            raise ValueError("Decision and refund amount disagree")
        if self.fee_paise and self.reason != "restocking_fee":
            raise ValueError("Unexpected fee")
        return self

    @computed_field
    @property
    def eligible(self) -> bool:
        return self.refund_paise > 0


def lookup_order(payload: dict, connection: sqlite3.Connection) -> LookupResult:
    request = OrderRequest.model_validate(payload)
    # Select trusted fields explicitly. Notes and idempotency keys stay in SQLite.
    row = connection.execute("""
        SELECT o.account_id, a.tier, a.region, o.product, o.paid_paise,
               o.ordered_on, o.verified_defect, s.carrier, s.status,
               s.delivered_on, r.amount_paise AS refunded_paise
        FROM orders AS o
        JOIN accounts AS a ON a.account_id = o.account_id
        LEFT JOIN shipments AS s ON s.order_id = o.order_id
        LEFT JOIN refunds AS r ON r.order_id = o.order_id
        WHERE o.order_id = ?
    """, (request.order_id,)).fetchone()

    if row is None:
        return LookupResult(order_id=request.order_id, order=None)

    # SQLite stores dates as ISO text and the checked 0/1 defect flag as an integer.
    fields = dict(row)
    fields["ordered_on"] = date.fromisoformat(row["ordered_on"])
    if row["delivered_on"] is not None:
        fields["delivered_on"] = date.fromisoformat(row["delivered_on"])
    fields["verified_defect"] = bool(row["verified_defect"])
    return LookupResult(order_id=request.order_id, order=OrderDetails(**fields))


def calculate_eligibility(lookup: LookupResult, today: date) -> EligibilityResult:
    order_id = lookup.order_id
    order = lookup.order
    if order is None:
        return EligibilityResult(order_id=order_id, reason="not_found")
    if order.refunded_paise is not None:
        return EligibilityResult(order_id=order_id, reason="already_refunded")
    if order.ordered_on > today:
        return EligibilityResult(order_id=order_id, reason="invalid_date")
    if order.status == "cancelled":
        return EligibilityResult(order_id=order_id, reason="cancelled_review")
    if order.status == "in_transit":
        return EligibilityResult(order_id=order_id, reason="in_transit")
    if order.status == "processing":
        return EligibilityResult(
            order_id=order_id, reason="before_dispatch", refund_paise=order.paid_paise
        )

    if order.delivered_on is None or order.delivered_on > today:
        return EligibilityResult(order_id=order_id, reason="invalid_date")
    days = (today - order.delivered_on).days
    if days > RETURN_WINDOW_DAYS:
        return EligibilityResult(
            order_id=order_id, reason="window_expired", days_since_delivery=days
        )

    fee = 0
    if days <= FREE_RETURN_DAYS:
        reason = "free_return"
    elif order.verified_defect:
        reason = "verified_defect"
    elif order.tier == "Enterprise":
        reason = "enterprise"
    else:
        reason = "restocking_fee"
        # Round half up to a whole paise using integer arithmetic.
        fee = (order.paid_paise * RESTOCKING_PERCENT + 50) // 100

    return EligibilityResult(
        order_id=order_id,
        reason=reason,
        days_since_delivery=days,
        fee_paise=fee,
        refund_paise=order.paid_paise - fee,
    )


def check_eligibility(
    payload: dict, connection: sqlite3.Connection, *, today: date | None = None
) -> EligibilityResult:
    # Reuse the caller's connection so the executor can recheck inside a transaction.
    lookup = lookup_order(payload, connection)
    return calculate_eligibility(lookup, today or date.today())


class PendingRefund(StrictModel):
    quote: EligibilityResult
    idempotency_key: str = Field(pattern=r"^[0-9a-f]{32}$")


class ConfirmedRefund(StrictModel):
    # Created by the trusted button handler, never from a chat payload.
    pending: PendingRefund


class RefundResult(StrictModel):
    order_id: OrderId
    status: Literal[
        "refunded", "replayed", "confirmation_required", "key_conflict",
        "already_refunded", "ineligible", "quote_changed",
        "compensated", "service_unavailable",
    ]
    attempts: int = Field(default=0, ge=0, le=MAX_ATTEMPTS)
    refund_id: int | None = Field(default=None, gt=0)
    amount_paise: int = Field(default=0, ge=0)

    @model_validator(mode="after")
    def validate_receipt(self):
        success = self.status in ("refunded", "replayed")
        if success != (self.refund_id is not None) or success != (self.amount_paise > 0):
            raise ValueError("Only completed refunds have a receipt and positive amount")
        return self


def prepare_refund(
    payload: dict, connection: sqlite3.Connection, *, today: date | None = None, trace=None
) -> PendingRefund | None:
    """Keep the result in the current session until confirmed or discarded."""
    started = perf_counter()
    quote = check_eligibility(payload, connection, today=today)
    record_step(trace, "check_eligibility", started, input=payload, output=quote.model_dump(mode="json"))
    if not quote.eligible:
        return None
    return PendingRefund(quote=quote, idempotency_key=uuid4().hex)


def confirm_refund(pending: PendingRefund | None, clicked_key: str) -> ConfirmedRefund | None:
    """Call only from the confirmation button, with the session's current proposal."""
    if pending is None or clicked_key != pending.idempotency_key:
        return None
    return ConfirmedRefund(pending=pending)


def simulate_payment(order_id: str, attempt: int) -> None:
    """Local failures only. Never send a real payment request."""
    if order_id == TEMPORARY_ERROR_ORDER and attempt <= 2:
        raise ConnectionError("503 Service Unavailable")
    if order_id == REFUND_TIMEOUT_ORDER:
        raise TimeoutError("Refund timed out")


def restore_shipment(connection: sqlite3.Connection, order_id: str) -> None:
    """Undo this transaction's cancellation only when there is no paid receipt."""
    restored = connection.execute("""
        UPDATE shipments SET status='processing'
        WHERE order_id=? AND status='cancelled'
          AND NOT EXISTS (SELECT 1 FROM refunds WHERE order_id=?)
    """, (order_id, order_id))
    row = connection.execute("""
        SELECT status, refund_id FROM shipments LEFT JOIN refunds USING (order_id)
        WHERE order_id=?
    """, (order_id,)).fetchone()
    if restored.rowcount != 1 or row is None or row["status"] != "processing" or row["refund_id"] is not None:
        raise RuntimeError("Could not verify shipment restoration")


def execute_refund(
    payload: dict,
    connection: sqlite3.Connection,
    *,
    approval: ConfirmedRefund | None = None,
    today: date | None = None,
    chaos_mode: bool = False,
    trace: list | None = None,
) -> RefundResult:
    """Execute one approved quote. The caller supplies an idle SQLite connection."""
    order_id = OrderRequest.model_validate(payload).order_id
    if not isinstance(approval, ConfirmedRefund) or approval.pending.quote.order_id != order_id:
        return RefundResult(order_id=order_id, status="confirmation_required")

    pending = approval.pending
    if connection.in_transaction:
        raise RuntimeError("Refund execution requires an idle connection")

    with connection:
        # Acquire the write lock before reading anything that affects the decision.
        connection.execute("BEGIN IMMEDIATE")
        existing = connection.execute(
            "SELECT refund_id, order_id, amount_paise FROM refunds WHERE idempotency_key = ?",
            (pending.idempotency_key,),
        ).fetchone()
        if existing is not None:
            if existing["order_id"] != order_id:
                return RefundResult(order_id=order_id, status="key_conflict")
            return RefundResult(
                order_id=order_id, status="replayed",
                refund_id=existing["refund_id"], amount_paise=existing["amount_paise"],
            )

        refund_date = today or date.today()
        started = perf_counter()
        current = check_eligibility({"order_id": order_id}, connection, today=refund_date)
        record_step(trace, "Recheck eligibility", started, input={"order_id": order_id},
                    output=current.model_dump(mode="json"))
        if current.reason == "already_refunded":
            return RefundResult(order_id=order_id, status="already_refunded")
        if not current.eligible:
            return RefundResult(order_id=order_id, status="ineligible")
        if current != pending.quote:
            return RefundResult(order_id=order_id, status="quote_changed")

        if current.reason == "before_dispatch":
            started = perf_counter()
            update = connection.execute(
                "UPDATE shipments SET status='cancelled' WHERE order_id=? AND status='processing'",
                (order_id,),
            )
            if update.rowcount != 1:
                raise RuntimeError("Expected to cancel one processing shipment")
            record_step(trace, "Cancel shipment", started, order_id=order_id, status="pending commit")

        # Only the local simulator waits inside this transaction. Keep the same
        # approval and cancellation across attempts, and insert a receipt once.
        for attempt in range(1, MAX_ATTEMPTS + 1):
            started = perf_counter()
            try:
                if chaos_mode and current.reason == "before_dispatch":
                    simulate_payment(order_id, attempt)
                record_step(trace, "Payment simulation", started, attempt=attempt, outcome="success")
                break
            except (ConnectionError, TimeoutError) as error:
                outcome = "timeout" if isinstance(error, TimeoutError) else "503"
                record_step(trace, "Payment simulation", started, attempt=attempt, outcome=outcome)
                if attempt == MAX_ATTEMPTS:
                    started = perf_counter()
                    restore_shipment(connection, order_id)
                    record_step(trace, "Restore shipment", started, status="processing", verified=True)
                    status = "compensated" if isinstance(error, TimeoutError) else "service_unavailable"
                    return RefundResult(order_id=order_id, status=status, attempts=attempt)
                delay = BACKOFF_SECONDS * 2 ** (attempt - 1)
                started = perf_counter()
                sleep(delay)
                record_step(trace, "Retry backoff", started, delay_seconds=delay)

        receipt = connection.execute(
            """INSERT INTO refunds
               (order_id, idempotency_key, amount_paise, refunded_on, reason)
               VALUES (?, ?, ?, ?, ?) RETURNING refund_id, amount_paise""",
            (order_id, pending.idempotency_key, current.refund_paise,
             refund_date.isoformat(), current.reason),
        ).fetchone()
        if receipt is None:
            raise RuntimeError("Refund was not recorded")
        return RefundResult(
            order_id=order_id, status="refunded", attempts=attempt,
            refund_id=receipt["refund_id"], amount_paise=receipt["amount_paise"],
        )
