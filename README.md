# Prometheus Quant Engine: Python SDK (v2.1)

[![PyPI version](https://badge.fury.io/py/prometheus-qengine.svg)](https://badge.fury.io/py/prometheus-qengine)
[![Python Versions](https://img.shields.io/pypi/pyversions/prometheus-qengine.svg)](https://pypi.org/project/prometheus-qengine/)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](https://opensource.org/licenses/MIT)

**Prometheus Quant Engine** is a bare-metal **C++20 / AVX2 / OpenMP** cloud compute API for stochastic derivatives pricing, multi-asset portfolio risk analytics, and inverse volatility surface calibration.

This SDK abstracts synchronous routing, asynchronous AWS SQS / Fargate Spot polling, atomic Redis idempotency, rate-limit backoff, and local `OPS_eff` / Cholesky PSD validation across all **7 quantitative engines** and `/batch` execution.

## Key Features (v2.1.0)

* **7 Quantitative Engines:**
  * **GBM 1D:** `EuropeanOption`, `AsianOption` (TWAP), and `BarrierOption` (discrete AVX2 branchless & continuous Brownian Bridge).
  * **Stochastic Volatility & Jumps:** `HestonOption` (Andersen 2008 QE-M + optional Bates Merton compound Poisson jumps) with Feller condition telemetry.
  * **Correlated Multi-Asset ($d \in [2, 20]$):** `MultiAssetOption` (`Basket`, `WorstOf`, `BestOf`) and Desk-Grade `AutocallableOption` (Phoenix memory coupons, step-down `autocall_barriers` / `coupon_barriers` schedules, `non_call_periods`, `prior_unpaid_coupons`, and symmetric `FullCrossGamma` matrices).
  * **Portfolio Risk ($d \in [2, 100]$):** `PortfolioRiskRequest` with Gaussian & variance-matched Student-$t$ Copula VaR / Expected Shortfall (CVaR), exact additive Euler Component Risk, and up to 10 correlation-breakdown `StressScenario` shocks.
  * **Inverse Surface Calibration:** `HestonCalibrationRequest` fitting Heston (5-param) or Bates (8-param) to 5–100 client quotes via maturity-grouped Fang–Oosterlee COS + parallel OpenMP Multi-Start Levenberg–Marquardt, with `.to_heston_option()` workflow chaining.
* **Market-Grade Parameters:** Continuous dividend/staking/funding yields (`dividend_yield` / `dividend_yields`) and deterministic PRNG reproducibility (`seed`).
* **Atomic `/batch` Execution:** Price 2 to 50 heterogeneous option contracts in one HTTP request via `client.price_batch(...)` with a single atomic Escrow deduction.
* **Local Pre-Flight Validation:** Pure-Python Cholesky PSD validation (up to 100D) and exact Decimal `OPS_eff` cost estimation (`request.estimate_cost()`) before hitting the network.
* **Production Resilience:** Automatic UUIDv4 `Idempotency-Key` injection, exponential backoff on HTTP `429` / `503` / `409 (IN_PROGRESS)`, and bounded `max_wait_seconds` polling with resumable `task_id`.

## Installation

```bash
pip install "prometheus-qengine>=2.1.0"
```

## Authentication & Compute Metering (`OPS_eff`)

* **Free Developer Account:** Register at [prometheusquantengine.com](https://prometheusquantengine.com) to claim **1.00 Free Compute Credit (`100,000,000 OPS_eff`)**. Purchased credits are prepaid Pay-As-You-Go and never expire (`1.000000 Cr = 100,000,000 OPS_eff`, hard cap `2B OPS_eff` per request).
* **Public Demo Key (Zero Setup):** `pmt_live_public_colab_demo` is available for quick tests, strictly limited to 1D GBM (`European` and `Asian`) up to `100,000 OPS_eff` (`3 req/min` per IP; blocked on `Barrier`, `Heston`, `MultiAsset`, `PortfolioRisk`, `Calibration`, and `/batch`).

## Quickstart: Heston / Bates & Desk-Grade Multi-Asset Autocallable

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

    # 2. 3-Asset Desk-Grade Phoenix Autocallable (Step-Down + Non-Call + Full Cross-Gamma)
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
        autocall_barriers=[1.00, 0.95, 0.90, 0.85],
        coupon_barrier=0.70,
        coupon_rate=0.03,
        ki_barrier=0.60,
        memory_coupon=True,
        non_call_periods=1,
        greeks_mode=MultiAssetGreeksMode.FULL_CROSS_GAMMA,
        seed=123,
    )
    res_ac = client.price(autocall)
    print(f"Autocall Fair Value: {res_ac.fair_value:.4f} | AC Prob: {res_ac.autocall_probability:.2%}")
    print(res_ac.cross_gammas_df())
```

## Portfolio Risk (Student-t Copula VaR/CVaR + Euler) & Heston Calibration

```python
from prometheus_qengine import (
    PrometheusClient,
    PortfolioRiskRequest,
    RiskDistribution,
    StressScenario,
    HestonCalibrationRequest,
    CalibrationQuote,
    OptionType,
    build_equicorrelation_matrix,
)

with PrometheusClient(api_key="pmt_live_your_api_key") as client:
    # 1. Portfolio VaR / Expected Shortfall with Euler Decomposition & Stress Testing
    risk_req = PortfolioRiskRequest(
        positions=[500_000.0, 300_000.0, -200_000.0, 250_000.0],
        asset_names=["AAPL", "MSFT", "NVDA_SHORT", "BTC"],
        volatilities=[0.20, 0.30, 0.25, 0.55],
        corr_matrix=build_equicorrelation_matrix(4, 0.45),
        horizon_years=10.0 / 252.0,
        distribution=RiskDistribution.STUDENT_T,
        df=5.0,
        n_simulations=100_000,
        stress_scenarios=[
            StressScenario(name="Corr_Breakdown", vol_multiplier=2.0, correlation_shock=0.70, return_shock=-0.05)
        ],
        seed=2026,
    )
    risk = client.compute_portfolio_risk(risk_req)
    print(risk.components_df(confidence_level=0.99))
    print(risk.stress_df())

    # 2. Inverse Heston / Bates Volatility Surface Calibration (COS + Multi-Start LM)
    calib_req = HestonCalibrationRequest(
        s_0=100.0,
        risk_free_rate=0.05,
        dividend_yield=0.02,
        quotes=[
            CalibrationQuote(strike=85.0,  time_to_maturity=0.5, option_type=OptionType.PUT,  implied_vol=0.2294),
            CalibrationQuote(strike=92.5,  time_to_maturity=0.5, option_type=OptionType.PUT,  implied_vol=0.2119),
            CalibrationQuote(strike=100.0, time_to_maturity=0.5, option_type=OptionType.CALL, implied_vol=0.1946),
            CalibrationQuote(strike=107.5, time_to_maturity=0.5, option_type=OptionType.CALL, implied_vol=0.1781),
            CalibrationQuote(strike=115.0, time_to_maturity=0.5, option_type=OptionType.CALL, implied_vol=0.1639),
        ],
        enforce_feller=False,
        n_starts=8,
        seed=42,
    )
    cal = client.calibrate_heston(calib_req)
    print(f"RMSE={cal.rmse_iv_bps:.4f} bps | v0={cal.v_0:.4f}, kappa={cal.kappa:.3f}, theta={cal.theta:.4f}, xi={cal.xi:.3f}, rho={cal.rho:.3f}")
    # Immediately price an exotic option using the calibrated parameters:
    exotic_opt = cal.to_heston_option(strike=100.0, time_to_maturity=1.0, option_type=OptionType.CALL)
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
