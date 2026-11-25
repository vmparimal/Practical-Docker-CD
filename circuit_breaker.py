"""
MongoDB fault-tolerance helpers: retry + circuit breaker.

The Circuit Breaker counts one final failure after the retry sequence.
A transient MongoDB operation is attempted up to 3 times with short
exponential backoff. After 3 failed operation sequences, the breaker
opens for 15 seconds and then allows a HALF-OPEN trial request.
"""

import time

from pybreaker import CircuitBreaker, CircuitBreakerListener
from pymongo.errors import (
    AutoReconnect,
    ConnectionFailure,
    NetworkTimeout,
    ServerSelectionTimeoutError,
    WaitQueueTimeoutError,
    DuplicateKeyError,
)

RETRY_ATTEMPTS = 3
RETRY_BASE_DELAY = 0.25


class MongoCircuitListener(CircuitBreakerListener):
    """Print breaker state changes and operation results."""

    def state_change(self, breaker, old_state, new_state):
        old_name = getattr(old_state, "name", str(old_state)).upper()
        new_name = getattr(new_state, "name", str(new_state)).upper()
        print(
            f"[CIRCUIT BREAKER] {breaker.name}: {old_name} -> {new_name}",
            flush=True,
        )

    def failure(self, breaker, exception):
        print(
            f"[CIRCUIT BREAKER] {breaker.name}: "
            f"{type(exception).__name__}: {exception}",
            flush=True,
        )

    def success(self, breaker):
        print(f"[CIRCUIT BREAKER] {breaker.name}: operation succeeded", flush=True)


mongo_breaker = CircuitBreaker(
    fail_max=3,
    reset_timeout=15,
    name="MongoDBCircuitBreaker",
    listeners=[MongoCircuitListener()],
    exclude=[DuplicateKeyError],
)


def _retry_operation(function, *args, **kwargs):
    """Retry only transient connectivity failures."""
    retryable_errors = (
        AutoReconnect,
        ConnectionFailure,
        NetworkTimeout,
        ServerSelectionTimeoutError,
        WaitQueueTimeoutError,
    )

    for attempt in range(1, RETRY_ATTEMPTS + 1):
        try:
            return function(*args, **kwargs)
        except retryable_errors:
            if attempt == RETRY_ATTEMPTS:
                raise
            delay = RETRY_BASE_DELAY * (2 ** (attempt - 1))
            print(
                f"[RETRY] MongoDB attempt {attempt}/{RETRY_ATTEMPTS} failed; "
                f"retrying in {delay:.2f}s",
                flush=True,
            )
            time.sleep(delay)


def mongo_call(function, *args, **kwargs):
    """
    Execute a MongoDB operation through retry handling and the breaker.
    Retries happen inside the breaker, so one exhausted retry sequence
    counts as one breaker failure.
    """
    return mongo_breaker.call(_retry_operation, function, *args, **kwargs)


def get_circuit_state():
    """Return CLOSED, OPEN or HALF-OPEN for response headers."""
    return str(mongo_breaker.current_state).upper()
