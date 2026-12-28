from typing import Optional


class PrometheusError(Exception):
    """Base exception for Prometheus Quant Engine SDK."""

    def __init__(self, message: str, status_code: Optional[int] = None):
        super().__init__(message)
        self.status_code = status_code


class AuthenticationError(PrometheusError):
    """Raised when the API Key is invalid or missing (HTTP 401)."""


class PermissionDeniedError(PrometheusError):
    """Raised when the key lacks permission for the route or exceeds demo limits (HTTP 403)."""


class InsufficientCreditsError(PrometheusError):
    """Raised when the account lacks compute credits for the Escrow deduction (HTTP 402)."""


class IdempotencyConflictError(PrometheusError):
    """Raised on Idempotency-Key payload mismatch or unresolved concurrent collision (HTTP 409)."""


class APIValidationError(PrometheusError):
    """Raised when the server rejects mathematical or structural parameters (HTTP 422)."""


class RateLimitError(PrometheusError):
    """Raised when tier rate limits remain exhausted after retries (HTTP 429)."""

    def __init__(self, message: str, retry_after: Optional[float] = None):
        super().__init__(message, status_code=429)
        self.retry_after = retry_after


class EngineComputationError(PrometheusError):
    """Raised when the C++20 engine or async HPC worker fails (credits refunded)."""


class PollingTimeoutError(PrometheusError):
    """Raised when async task polling exceeds `max_wait_seconds`. Preserves `task_id`."""

    def __init__(self, message: str, task_id: str):
        super().__init__(message)
        self.task_id = task_id
