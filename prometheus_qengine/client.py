from decimal import Decimal
import logging
import random
import time
from typing import Any, Optional, Sequence, Union
import uuid

import requests

from .exceptions import (
    APIValidationError,
    AuthenticationError,
    EngineComputationError,
    IdempotencyConflictError,
    InsufficientCreditsError,
    PermissionDeniedError,
    PollingTimeoutError,
    PrometheusError,
    RateLimitError,
)
from .models import (
    AccountProfile,
    BatchSimulationRequest,
    BatchSimulationResult,
    HestonCalibrationRequest,
    HestonCalibrationResult,
    PortfolioRiskRequest,
    PortfolioRiskResult,
    SimulationPayload,
    SimulationResult,
)

logger = logging.getLogger(__name__)
logger.addHandler(logging.NullHandler())


class PrometheusClient:
    """
    Production Python client for Prometheus Quant Engine API v2.1.

    Supports all 7 engines (European, Asian, Barrier discrete/continuous, Heston QE-M / Bates,
    Multi-Asset / Desk-Grade Phoenix Autocallable, Portfolio VaR/CVaR with Student-t Copula & Euler,
    and Heston/Bates Surface Calibration), atomic `/batch` execution, automatic UUIDv4 idempotency,
    exponential backoff on HTTP 429/503/409-in-flight, and bounded async SQS/Fargate Spot polling.
    """

    def __init__(
        self,
        api_key: str,
        base_url: str = "https://api.prometheusquantengine.com/api/v1",
        timeout: int = 60,
        max_retries: int = 3,
        max_wait_seconds: float = 300.0,
    ):
        if not api_key or not api_key.strip():
            raise AuthenticationError("API Key is required to instantiate PrometheusClient.")

        self.api_key = api_key.strip()
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout
        self.max_retries = max(0, int(max_retries))
        self.max_wait_seconds = float(max_wait_seconds)

        self._session = requests.Session()
        self._session.headers.update({"X-API-Key": self.api_key})

        self.last_rate_limit: dict[str, str] = {}
        self.last_idempotency_replay: bool = False

    def __enter__(self) -> "PrometheusClient":
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        self.close()

    def close(self) -> None:
        self._session.close()

    # ------------------------------------------------------------------
    # CORE PRICING & BATCH METHODS
    # ------------------------------------------------------------------

    def price(
        self,
        option: SimulationPayload,
        idempotency_key: Optional[str] = None,
        poll_interval: float = 2.0,
        max_wait_seconds: Optional[float] = None,
    ) -> SimulationResult:
        """
        Dispatches a single simulation payload to the C++20 Engine.
        Automatically routes sync (<=15M OPS_eff) vs async SQS/Fargate Spot polling (>15M OPS_eff).
        """
        idem_key = idempotency_key or str(uuid.uuid4())
        headers = {
            "Idempotency-Key": idem_key,
            "Content-Type": "application/json",
        }
        payload = option.model_dump(mode="json", exclude_none=True)

        response = self._request_with_retry(
            "POST",
            f"{self.base_url}/simulations",
            json=payload,
            headers=headers,
        )
        data = response.json()

        if "task_id" in data:
            task_id = data["task_id"]
            logger.info("Workload offloaded to async HPC cluster. Task ID: %s", task_id)
            return self._poll_single_task(
                task_id=task_id,
                poll_interval=poll_interval,
                max_wait=self.max_wait_seconds if max_wait_seconds is None else max_wait_seconds,
            )

        return SimulationResult(**data)

    def price_batch(
        self,
        items: Union[BatchSimulationRequest, Sequence[SimulationPayload]],
        batch_label: Optional[str] = None,
        idempotency_key: Optional[str] = None,
        poll_interval: float = 2.0,
        max_wait_seconds: Optional[float] = None,
    ) -> BatchSimulationResult:
        """
        Dispatches an atomic batch of 2 to 50 heterogeneous simulations (`POST /simulations/batch`).
        Automatically handles both synchronous batch responses and asynchronous HPC batch polling.
        """
        batch_req = (
            items
            if isinstance(items, BatchSimulationRequest)
            else BatchSimulationRequest(items=list(items), batch_label=batch_label)
        )
        idem_key = idempotency_key or str(uuid.uuid4())
        headers = {
            "Idempotency-Key": idem_key,
            "Content-Type": "application/json",
        }
        payload = batch_req.model_dump(mode="json", exclude_none=True)

        response = self._request_with_retry(
            "POST",
            f"{self.base_url}/simulations/batch",
            json=payload,
            headers=headers,
        )
        data = response.json()

        if "task_id" in data:
            task_id = data["task_id"]
            logger.info("Batch offloaded to async HPC cluster. Task ID: %s", task_id)
            return self._poll_batch_task(
                task_id=task_id,
                batch_label=batch_req.batch_label,
                poll_interval=poll_interval,
                max_wait=self.max_wait_seconds if max_wait_seconds is None else max_wait_seconds,
            )

        return BatchSimulationResult(**data)

    def compute_portfolio_risk(
        self,
        request: PortfolioRiskRequest,
        idempotency_key: Optional[str] = None,
        poll_interval: float = 2.0,
        max_wait_seconds: Optional[float] = None,
    ) -> PortfolioRiskResult:
        """
        Executes multi-asset (d in [2, 100]) Gaussian / Student-t Copula VaR/CVaR,
        Euler Component Risk, and Stress Testing (`POST /risk/portfolio-var`).
        """
        idem_key = idempotency_key or str(uuid.uuid4())
        headers = {
            "Idempotency-Key": idem_key,
            "Content-Type": "application/json",
        }
        payload = request.model_dump(mode="json", exclude_none=True)

        response = self._request_with_retry(
            "POST",
            f"{self.base_url}/risk/portfolio-var",
            json=payload,
            headers=headers,
        )
        data = response.json()

        if "task_id" in data:
            task_id = data["task_id"]
            logger.info("PortfolioRisk offloaded to async HPC cluster. Task ID: %s", task_id)
            max_wait = self.max_wait_seconds if max_wait_seconds is None else max_wait_seconds
            terminal = self._poll_until_terminal(task_id, poll_interval, max_wait)
            sim_id = terminal.get("simulation_id")
            if not sim_id:
                raise EngineComputationError("PortfolioRisk task succeeded without simulation_id.")
            raw_sim = self._fetch_simulation_raw(sim_id)
            return PortfolioRiskResult.from_simulation_dict(raw_sim)

        return PortfolioRiskResult(**data)

    def calibrate_heston(
        self,
        request: HestonCalibrationRequest,
        idempotency_key: Optional[str] = None,
        poll_interval: float = 2.0,
        max_wait_seconds: Optional[float] = None,
    ) -> HestonCalibrationResult:
        """
        Calibrates Heston (5-param) or Bates (8-param) parameters to a client-supplied
        option surface via COS + OpenMP Multi-Start Levenberg-Marquardt (`POST /calibrate/heston`).
        """
        idem_key = idempotency_key or str(uuid.uuid4())
        headers = {
            "Idempotency-Key": idem_key,
            "Content-Type": "application/json",
        }
        payload = request.model_dump(mode="json", exclude_none=True)

        response = self._request_with_retry(
            "POST",
            f"{self.base_url}/calibrate/heston",
            json=payload,
            headers=headers,
        )
        data = response.json()

        if "task_id" in data:
            task_id = data["task_id"]
            logger.info("Calibration offloaded to async HPC cluster. Task ID: %s", task_id)
            max_wait = self.max_wait_seconds if max_wait_seconds is None else max_wait_seconds
            terminal = self._poll_until_terminal(task_id, poll_interval, max_wait)
            sim_id = terminal.get("simulation_id")
            if not sim_id:
                raise EngineComputationError("Calibration task succeeded without simulation_id.")
            raw_sim = self._fetch_simulation_raw(sim_id)
            return HestonCalibrationResult.from_simulation_dict(raw_sim)

        return HestonCalibrationResult(**data)


    def get_account(self) -> AccountProfile:
        """Fetches the authenticated user profile and live credit balance."""
        response = self._request_with_retry("GET", f"{self.base_url}/users/me")
        return AccountProfile(**response.json())

    def get_simulation(self, simulation_id: str) -> SimulationResult:
        """Fetches a persisted simulation record by UUID."""
        response = self._request_with_retry("GET", f"{self.base_url}/simulations/{simulation_id}")
        return SimulationResult(**response.json())

    def get_history(self, skip: int = 0, limit: int = 20) -> list[SimulationResult]:
        """Retrieves paginated simulation history."""
        response = self._request_with_retry(
            "GET",
            f"{self.base_url}/simulations",
            params={"skip": skip, "limit": limit},
        )
        return [SimulationResult(**item) for item in response.json()]

    def get_task_status(self, task_id: str) -> dict[str, Any]:
        """Queries the current status of an asynchronous HPC task once."""
        response = self._request_with_retry("GET", f"{self.base_url}/simulations/task/{task_id}")
        return response.json()

    def wait_for_task(
        self,
        task_id: str,
        poll_interval: float = 2.0,
        max_wait_seconds: Optional[float] = None,
    ) -> Union[SimulationResult, list[SimulationResult]]:
        """
        Resumes polling for a known `task_id` (e.g., after catching PollingTimeoutError).
        Returns a single SimulationResult or a list of SimulationResult for batch tasks.
        """
        max_wait = self.max_wait_seconds if max_wait_seconds is None else max_wait_seconds
        data = self._poll_until_terminal(task_id, poll_interval, max_wait)
        sim_ids = data.get("simulation_ids")
        if sim_ids and len(sim_ids) > 1:
            return [self._fetch_simulation_result(sid) for sid in sim_ids]
        sim_id = data.get("simulation_id")
        if not sim_id:
            raise EngineComputationError("Task succeeded but returned no simulation_id.")
        return self._fetch_simulation_result(sim_id)

    # ------------------------------------------------------------------
    # INTERNAL POLLING & RETRY ENGINE
    # ------------------------------------------------------------------

    def _poll_until_terminal(
        self, task_id: str, poll_interval: float, max_wait: float
    ) -> dict[str, Any]:
        deadline = time.monotonic() + max_wait
        task_url = f"{self.base_url}/simulations/task/{task_id}"

        while True:
            response = self._request_with_retry("GET", task_url)
            data = response.json()
            status = data.get("status")

            if status == "SUCCESS":
                return data
            if status in ("FAILURE", "REVOKED"):
                raise EngineComputationError(
                    data.get("message") or "C++ Engine collapsed during execution. Credits refunded."
                )

            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise PollingTimeoutError(
                    f"Task {task_id} did not finish within {max_wait:.1f}s (last status: {status}). "
                    f"Resume later with client.wait_for_task('{task_id}').",
                    task_id=task_id,
                )
            time.sleep(min(poll_interval, remaining))

    def _poll_single_task(
        self, task_id: str, poll_interval: float, max_wait: float
    ) -> SimulationResult:
        data = self._poll_until_terminal(task_id, poll_interval, max_wait)
        sim_id = data.get("simulation_id")
        if not sim_id:
            raise EngineComputationError("Task succeeded but returned no simulation_id.")
        return self._fetch_simulation_result(sim_id)

    def _poll_batch_task(
        self,
        task_id: str,
        batch_label: Optional[str],
        poll_interval: float,
        max_wait: float,
    ) -> BatchSimulationResult:
        data = self._poll_until_terminal(task_id, poll_interval, max_wait)
        sim_ids = data.get("simulation_ids") or ([data["simulation_id"]] if data.get("simulation_id") else [])
        if not sim_ids:
            raise EngineComputationError("Batch task succeeded but returned no simulation_ids.")

        results = [self._fetch_simulation_result(sid) for sid in sim_ids]
        total_ops = sum(int(r.ops_eff or 0) for r in results)
        total_cost = float(sum(Decimal(str(r.credits_cost)) for r in results))

        return BatchSimulationResult(
            batch_label=batch_label,
            total_items=len(results),
            total_ops_eff=total_ops,
            total_credits_cost=round(total_cost, 6),
            results=results,
        )

    def _fetch_simulation_raw(self, simulation_id: str, retries: int = 4) -> dict[str, Any]:
        detail_url = f"{self.base_url}/simulations/{simulation_id}"
        for attempt in range(retries):
            response = self._session.get(detail_url, timeout=self.timeout)
            self._capture_headers(response)
            if response.status_code == 404 and attempt < retries - 1:
                time.sleep(1.5)
                continue
            self._handle_http_errors(response)
            return response.json()

        raise EngineComputationError(f"Simulation {simulation_id} completed but could not be retrieved.")

    def _fetch_simulation_result(self, simulation_id: str, retries: int = 4) -> SimulationResult:
        return SimulationResult(**self._fetch_simulation_raw(simulation_id, retries=retries))

    def _request_with_retry(self, method: str, url: str, **kwargs: Any) -> requests.Response:
        attempt = 0
        while True:
            response = self._session.request(method, url, timeout=self.timeout, **kwargs)
            self._capture_headers(response)

            retryable_409 = response.status_code == 409 and "Retry-After" in response.headers
            retryable = response.status_code in (429, 503) or retryable_409

            if retryable and attempt < self.max_retries:
                delay = self._compute_retry_delay(response, attempt)
                logger.warning(
                    "Transient HTTP %s on %s %s. Retrying in %.2fs (attempt %d/%d)...",
                    response.status_code,
                    method,
                    url,
                    delay,
                    attempt + 1,
                    self.max_retries,
                )
                time.sleep(delay)
                attempt += 1
                continue

            self._handle_http_errors(response)
            return response

    def _compute_retry_delay(self, response: requests.Response, attempt: int) -> float:
        retry_after = response.headers.get("Retry-After")
        if retry_after:
            try:
                return max(0.5, min(float(retry_after), 60.0))
            except ValueError:
                pass
        base = min(2.0 ** attempt, 30.0)
        return base + random.uniform(0.1, 0.5)

    def _capture_headers(self, response: requests.Response) -> None:
        rl = {}
        for h in ("X-RateLimit-Limit", "X-RateLimit-Remaining", "X-RateLimit-Reset"):
            if h in response.headers:
                rl[h] = response.headers[h]
        if rl:
            self.last_rate_limit = rl
        self.last_idempotency_replay = (
            response.headers.get("X-Idempotency-Replay", "").lower() == "true"
        )

    def _handle_http_errors(self, response: requests.Response) -> None:
        if response.status_code < 400:
            return

        try:
            body = response.json()
            if isinstance(body, dict):
                detail = body.get("detail", response.text)
                if isinstance(detail, list) and detail and isinstance(detail[0], dict):
                    error_msg = detail[0].get("msg", str(detail))
                else:
                    error_msg = str(detail)
            else:
                error_msg = response.text
        except ValueError:
            error_msg = response.text

        code = response.status_code
        if code == 401:
            raise AuthenticationError(f"Invalid or expired API Key: {error_msg}", status_code=401)
        if code == 402:
            raise InsufficientCreditsError(f"Insufficient Compute Credits: {error_msg}", status_code=402)
        if code == 403:
            raise PermissionDeniedError(f"Forbidden: {error_msg}", status_code=403)
        if code == 409:
            raise IdempotencyConflictError(f"Idempotency conflict: {error_msg}", status_code=409)
        if code == 422:
            raise APIValidationError(f"Validation error: {error_msg}", status_code=422)
        if code == 429:
            ra = response.headers.get("Retry-After")
            ra_float = float(ra) if ra and ra.replace(".", "", 1).isdigit() else None
            raise RateLimitError(f"Rate limit exceeded: {error_msg}", retry_after=ra_float)
        if code >= 500:
            raise EngineComputationError(f"HTTP {code}: {error_msg}", status_code=code)

        raise PrometheusError(f"HTTP {code}: {error_msg}", status_code=code)
