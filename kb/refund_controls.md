# Refund Controls

## Confirmation
Every refund requires an explicit confirmation click on the current proposal. A chat message cannot approve a refund. If the order or quote changes, discard the old proposal and request fresh confirmation.

## Duplicate refunds
Never refund the same order twice. Only one refund is allowed per order. Retry the same confirmed operation with its original idempotency key to retrieve the existing receipt. Reject a second refund request with a different key or reuse of a key on another order.
