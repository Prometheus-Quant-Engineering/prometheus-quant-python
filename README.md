# Prometheus Quant Engine: Python SDK (v2.0)

[![PyPI version](https://badge.fury.io/py/prometheus-qengine.svg)](https://badge.fury.io/py/prometheus-qengine)
[![Python Versions](https://img.shields.io/pypi/pyversions/prometheus-qengine.svg)](https://pypi.org/project/prometheus-qengine/)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](https://opensource.org/licenses/MIT)

**Prometheus Quant Engine** is a bare-metal C++20/AVX2/OpenMP cloud compute API for stochastic derivatives pricing.

This SDK abstracts synchronous routing, asynchronous AWS SQS / Fargate Spot polling, atomic Redis idempotency, rate-limit backoff, and local `OPS_eff` / Cholesky PSD validation across all 5 engines and `/batch` execution.

## Key Features (v2.0.0)

* **5 Stochastic Engines:** GBM (`EuropeanOption`, `AsianOption`, `BarrierOption` discrete & continuous Brownian Bridge), Stochastic Volatility (`HestonOption` Andersen QE-M + optional Bates Merton jumps), and Correlated Multi-Asset (`MultiAssetOption`, `AutocallableOption` for $d \in [2, 20]$ with symmetric Cross-Gammas).
* **Market-Grade Parameters:** Continuous dividend/staking/funding yields (`dividend_yield` / `dividend_yields`) and deterministic PRNG reproducibility (`seed`).
* **Atomic `/batch` Execution:** Price 2 to 50 heterogeneous contracts in one HTTP request via `client.price_batch(...)` with a single atomic Escrow deduction.
* **Local Pre-Flight Validation:** Pure-Python Cholesky PSD validation and exact `OPS_eff` cost estimation (`option.estimate_cost()`) before hitting the network.
* **Production Resilience:** Automatic UUIDv4 `Idempotency-Key` injection, exponential backoff on HTTP `429` / `503` / `409 (IN_PROGRESS)`, and bounded `max_wait_seconds` polling with resumable `task_id`.

## Installation

```bash
pip install prometheus-qengine
```

## Authentication & Compute Metering (`OPS_eff`)

Register at [prometheusquantengine.com](https://prometheusquantengine.com) to claim **5.00 Free Compute Credits** (`500,000,000 OPS_eff`). Credits are prepaid Pay-As-You-Go and never expire (`1.000000 Cr = 100,000,000 OPS_eff`, hard cap `2B OPS_eff` per request).

## Quickstart: Heston / Bates & Multi-Asset Autocallable

```python
from prometheus_qengine import (
    PrometheusClient,
    HestonOption,
    AutocallableOption,
    OptionType,
    MultiAssetGreeksMode,
    build_equicorrelation_matrix,
)

with PrometheusClient(api_key="pmt_live_your_api_key") as client:
    # 1. Bates Jump-Diffusion Call (Andersen QE-M + Merton Jumps)
    bates = HestonOption(
        s_0=100.0,
        strike=100.0,
        time_to_maturity=1.0,
        risk_free_rate=0.05,
        dividend_yield=0.01,
        option_type=OptionType.CALL,
        v_0=0.04,
        kappa=2.0,
        theta=0.04,
        xi=0.30,
        rho=-0.70,
        lambda_j=0.5,
        mu_j=-0.10,
        sigma_j=0.15,
        n_simulations=50_000,
        m_steps=64,
        seed=42,
    )
    print(f"Estimated Cost: {bates.estimate_cost():.6f} Cr")
    res_bates = client.price(bates)
    print(f"Bates Fair Value: {res_bates.fair_value:.6f} | Feller OK: {res_bates.feller_satisfied}")

    # 2. 3-Asset Phoenix Autocallable with Full Cross-Gamma Matrix
    autocall = AutocallableOption(
        s_0=[100.0, 100.0, 100.0],
        volatilities=[0.30, 0.35, 0.40],
        dividend_yields=[0.01, 0.0, 0.02],
        corr_matrix=build_equicorrelation_matrix(3, 0.55),
        time_to_maturity=1.0,
        risk_free_rate=0.05,
        n_simulations=50_000,
        m_steps=4,
        notional=100.0,
        autocall_barrier=1.0,
        coupon_barrier=0.70,
        coupon_rate=0.03,
        ki_barrier=0.60,
        memory_coupon=True,
        greeks_mode=MultiAssetGreeksMode.FULL_CROSS_GAMMA,
        seed=123,
    )
    res_ac = client.price(autocall)
    print(f"Autocall Fair Value: {res_ac.fair_value:.4f} | AC Prob: {res_ac.autocall_probability:.2%}")
    print(res_ac.cross_gammas_df())
```

## Atomic Batch Volatility Surface (`/batch`)

```python
from prometheus_qengine import PrometheusClient, EuropeanOption, OptionType

with PrometheusClient(api_key="pmt_live_your_api_key") as client:
    items = [
        EuropeanOption(
            s_0=100.0, strike=k, volatility=0.22, time_to_maturity=1.0,
            risk_free_rate=0.05, dividend_yield=0.02, option_type=OptionType.CALL,
            n_simulations=50_000, seed=7
        )
        for k in (90.0, 95.0, 100.0, 105.0, 110.0)
    ]
    batch = client.price_batch(items, batch_label="Strike_Ladder_1Y")
    print(batch.to_pandas()[["strike", "fair_value", "delta", "gamma", "credits_cost"]])
```

## Error Handling & Resumable Polling

```python
from prometheus_qengine import (
    InsufficientCreditsError,
    PollingTimeoutError,
    RateLimitError,
)

try:
    result = client.price(option, max_wait_seconds=60)
except PollingTimeoutError as e:
    # Resume later without re-billing
    result = client.wait_for_task(e.task_id)
except RateLimitError as e:
    print(f"Rate limit exhausted. Retry after {e.retry_after}s.")
except InsufficientCreditsError:
    print("Insufficient ledger balance.")
```

## Documentation & Legal

* **Web Docs:** [prometheusquantengine.com/web-docs](https://prometheusquantengine.com/web-docs)
* **Research Papers:** [prometheusquantengine.com/papers](https://prometheusquantengine.com/papers)
* **Disclaimer:** Prometheus Quant Engine provides cloud numerical computation software and is not a broker-dealer or investment advisor.

## License

This SDK is distributed under the MIT License. See [`LICENSE`](https://github.com/Prometheus-Quant-Engineering/prometheus-quant-python/blob/main/LICENSE) for more information.