from unittest.mock import MagicMock
import pytest

from prometheus_qengine import (
    AsianOption,
    AutocallableOption,
    BarrierOption,
    BarrierType,
    EuropeanOption,
    HestonOption,
    MonitoringType,
    MultiAssetGreeksMode,
    MultiAssetOption,
    MultiAssetPayoffType,
    OptionType,
    PollingTimeoutError,
    PrometheusClient,
    build_equicorrelation_matrix,
)


def _mock_response(status_code: int, json_data: dict, headers: dict | None = None) -> MagicMock:
    resp = MagicMock()
    resp.status_code = status_code
    resp.json.return_value = json_data
    resp.text = str(json_data)
    resp.headers = headers or {}
    return resp


def test_ops_eff_exact_parity_with_backend():
    eur = EuropeanOption(
        s_0=100, strike=100, volatility=0.2, time_to_maturity=1.0,
        risk_free_rate=0.05, option_type=OptionType.CALL, n_simulations=100_000,
    )
    assert eur.estimate_ops_eff() == 100_000
    assert eur.estimate_cost() == 0.001

    bar_cont = BarrierOption(
        s_0=100, strike=100, volatility=0.2, time_to_maturity=1.0,
        risk_free_rate=0.05, option_type=OptionType.CALL, n_simulations=50_000,
        m_steps=10, barrier_type=BarrierType.DOWN_AND_OUT, barrier_level=85.0,
        monitoring=MonitoringType.CONTINUOUS,
    )
    assert bar_cont.estimate_ops_eff() == 650_000

    bates = HestonOption(
        s_0=100, strike=100, time_to_maturity=1.0, risk_free_rate=0.05,
        option_type=OptionType.CALL, v_0=0.04, kappa=2.0, theta=0.04, xi=0.3, rho=-0.7,
        lambda_j=0.5, mu_j=-0.1, sigma_j=0.15, n_simulations=20_000, m_steps=64,
    )
    assert bates.is_bates is True
    assert bates.is_feller_satisfied is True
    assert bates.estimate_ops_eff() == 5_760_000

    # 3D Autocallable FullCrossGamma: d_eff = 3 * 1.10 = 3.30, w_greeks = 1.75
    # 20_000 * 4 * 3.30 * 1.75 = 462_000 exact (no IEEE-754 ceil drift to 462_001)
    ac = AutocallableOption(
        s_0=[100, 100, 100], volatilities=[0.3, 0.35, 0.4],
        corr_matrix=build_equicorrelation_matrix(3, 0.55),
        time_to_maturity=1.0, risk_free_rate=0.05, n_simulations=20_000, m_steps=4,
        greeks_mode=MultiAssetGreeksMode.FULL_CROSS_GAMMA,
    )
    assert ac.estimate_ops_eff() == 462_000
    assert ac.estimate_cost() == 0.00462


def test_local_cholesky_psd_and_cap_validation():
    non_psd = [
        [1.0, 0.9, 0.9],
        [0.9, 1.0, -0.9],
        [0.9, -0.9, 1.0],
    ]
    with pytest.raises(ValueError, match="positive semi-definite"):
        MultiAssetOption(
            s_0=[100, 100, 100], volatilities=[0.2, 0.2, 0.2],
            corr_matrix=non_psd, strike=100.0, time_to_maturity=1.0,
            risk_free_rate=0.05, n_simulations=10_000,
            payoff_type=MultiAssetPayoffType.BASKET,
        )

    with pytest.raises(ValueError, match="maximum computational cap"):
        AsianOption(
            s_0=100, strike=100, volatility=0.2, time_to_maturity=1.0,
            risk_free_rate=0.05, option_type=OptionType.CALL,
            n_simulations=10_000_000, m_steps=252,
        )


def test_retry_on_429_and_sync_price(monkeypatch):
    monkeypatch.setattr("prometheus_qengine.client.time.sleep", lambda _: None)
    client = PrometheusClient(api_key="pmt_live_test", max_retries=2)

    sim_payload = {
        "id": "11111111-1111-1111-1111-111111111111",
        "user_id": "22222222-2222-2222-2222-222222222222",
        "simulation_type": "European",
        "model_type": "GBM",
        "credits_cost": 0.0001,
        "ops_eff": 10000,
        "created_at": "2026-12-26T00:00:00Z",
        "fair_value": 10.450584,
        "delta": 0.636831,
    }
    client._session.request = MagicMock(
        side_effect=[
            _mock_response(429, {"detail": "Rate limit"}, {"Retry-After": "1"}),
            _mock_response(201, sim_payload, {"X-RateLimit-Remaining": "9", "X-Idempotency-Replay": "false"}),
        ]
    )

    opt = EuropeanOption(
        s_0=100, strike=100, volatility=0.2, time_to_maturity=1.0,
        risk_free_rate=0.05, option_type=OptionType.CALL, n_simulations=10_000,
    )
    res = client.price(opt)
    assert res.fair_value == pytest.approx(10.450584)
    assert client.last_rate_limit["X-RateLimit-Remaining"] == "9"
    assert client.last_idempotency_replay is False


def test_polling_timeout_preserves_task_id(monkeypatch):
    clock = iter([0.0, 0.5, 5.0, 10.0])
    monkeypatch.setattr("prometheus_qengine.client.time.monotonic", lambda: next(clock))
    monkeypatch.setattr("prometheus_qengine.client.time.sleep", lambda _: None)

    client = PrometheusClient(api_key="pmt_live_test")
    client._session.request = MagicMock(
        side_effect=[
            _mock_response(201, {"status": "processing", "task_id": "aaaa-bbbb", "message": "Queued"}),
            _mock_response(200, {"status": "PENDING", "message": "Queued"}),
            _mock_response(200, {"status": "STARTED", "message": "Computing"}),
        ]
    )
    opt = EuropeanOption(
        s_0=100, strike=100, volatility=0.2, time_to_maturity=1.0,
        risk_free_rate=0.05, option_type=OptionType.CALL, n_simulations=10_000,
    )
    with pytest.raises(PollingTimeoutError) as exc_info:
        client.price(opt, poll_interval=1.0, max_wait_seconds=2.0)
    assert exc_info.value.task_id == "aaaa-bbbb"

def test_v21_portfolio_risk_calibration_and_desk_autocall_ops_eff():
    from prometheus_qengine import (
        CalibrationQuote,
        HestonCalibrationRequest,
        PortfolioRiskRequest,
        RiskDistribution,
        StressScenario,
    )

    # 5D Student-t Risk + Euler + 2 Stress Scenarios: 100k * 6.0 * 1.4 * (1.25 + 1.0) = 1,890,000 exact
    risk_req = PortfolioRiskRequest(
        positions=[500_000, 300_000, -200_000, 250_000, 150_000],
        volatilities=[0.2, 0.3, 0.25, 0.35, 0.18],
        corr_matrix=build_equicorrelation_matrix(5, 0.4),
        horizon_years=10.0 / 252.0,
        distribution=RiskDistribution.STUDENT_T,
        df=5.0,
        n_simulations=100_000,
        compute_component_risk=True,
        stress_scenarios=[
            StressScenario(name="S1", vol_multiplier=2.0, correlation_shock=0.7),
            StressScenario(name="S2", vol_multiplier=1.5),
        ],
    )
    assert risk_req.estimate_ops_eff() == 1_890_000
    assert risk_req.estimate_cost() == 0.0189

    # 15-quote Heston Calibration (floor 5M) & 30-quote Bates Calibration (30 * 8 * 25k * 1.5 = 9M)
    quotes = [
        CalibrationQuote(strike=85.0 + 2.0 * i, time_to_maturity=1.0, option_type=OptionType.CALL, implied_vol=0.22)
        for i in range(15)
    ]
    cal_h = HestonCalibrationRequest(s_0=100.0, risk_free_rate=0.05, quotes=quotes, calibrate_bates=False, n_starts=8)
    assert cal_h.estimate_ops_eff() == 5_000_000
    assert cal_h.estimate_cost() == 0.05

    cal_b = HestonCalibrationRequest(s_0=100.0, risk_free_rate=0.05, quotes=quotes * 2, calibrate_bates=True, n_starts=8)
    assert cal_b.estimate_ops_eff() == 9_000_000
    assert cal_b.estimate_cost() == 0.09

    # Desk-grade Autocallable schedules validation
    ac_desk = AutocallableOption(
        s_0=[100, 100], volatilities=[0.3, 0.35],
        corr_matrix=build_equicorrelation_matrix(2, 0.5),
        time_to_maturity=1.0, risk_free_rate=0.05, n_simulations=10_000, m_steps=4,
        autocall_barriers=[1.0, 0.95, 0.90, 0.85], non_call_periods=1, prior_unpaid_coupons=2,
    )
    assert ac_desk.non_call_periods == 1
    assert ac_desk.autocall_barriers == [1.0, 0.95, 0.90, 0.85]


def test_v21_client_risk_and_calibration_async_fallback(monkeypatch):
    from prometheus_qengine import (
        CalibrationQuote,
        HestonCalibrationRequest,
        PortfolioRiskRequest,
    )

    monkeypatch.setattr("prometheus_qengine.client.time.sleep", lambda _: None)
    client = PrometheusClient(api_key="pmt_live_test")

    risk_sim_row = {
        "id": "11111111-1111-1111-1111-111111111111",
        "user_id": "22222222-2222-2222-2222-222222222222",
        "simulation_type": "PortfolioRisk",
        "model_type": "StudentT",
        "credits_cost": 0.25,
        "ops_eff": 25_000_000,
        "created_at": "2026-12-30T00:00:00Z",
        "n_simulations": 100_000,
        "time_to_maturity": 0.039683,
        "exotic_params": {"num_assets": 2, "horizon_years": 0.039683, "df": 5.0, "asset_names": ["A", "B"]},
        "exotic_outputs": {
            "num_assets": 2,
            "distribution": "StudentT",
            "expected_pnl": 100.0,
            "portfolio_volatility": 5000.0,
            "metrics": [{
                "confidence_level": 0.99,
                "var": 12000.0, "var_ci_lower": 11800.0, "var_ci_upper": 12200.0,
                "cvar": 15000.0, "cvar_ci_lower": 14700.0, "cvar_ci_upper": 15300.0,
                "component_var": [7000.0, 5000.0], "component_cvar": [9000.0, 6000.0], "marginal_cvar": [0.09, 0.06],
            }],
            "stress_results": [],
        },
    }
    client._session.request = MagicMock(
        side_effect=[
            _mock_response(201, {"status": "processing", "task_id": "aaaa-1111", "message": "Queued"}),
            _mock_response(200, {"status": "SUCCESS", "simulation_id": risk_sim_row["id"], "fair_value": 15000.0}),
        ]
    )
    client._session.get = MagicMock(return_value=_mock_response(200, risk_sim_row))

    req = PortfolioRiskRequest(
        positions=[100_000.0, 100_000.0],
        volatilities=[0.2, 0.2],
        corr_matrix=build_equicorrelation_matrix(2, 0.5),
    )
    res = client.compute_portfolio_risk(req)
    assert res.metrics[0].cvar == 15000.0
    assert list(res.components_df().index) == ["A", "B"]

    # Sync calibration response + to_heston_option helper
    cal_resp = {
        "id": "33333333-3333-3333-3333-333333333333",
        "user_id": "22222222-2222-2222-2222-222222222222",
        "simulation_type": "Calibration",
        "model_type": "Heston",
        "credits_cost": 0.05,
        "ops_eff": 5_000_000,
        "created_at": "2026-12-30T00:00:00Z",
        "v_0": 0.04, "kappa": 2.0, "theta": 0.04, "xi": 0.35, "rho": -0.7,
        "lambda_j": 0.0, "mu_j": 0.0, "sigma_j": 0.0,
        "calibrate_bates": False, "feller_satisfied": True, "converged": True,
        "iterations_total": 40, "n_starts_used": 8,
        "objective_value": 0.0, "rmse_price": 0.0, "rmse_iv_bps": 0.001, "max_abs_iv_error_bps": 0.002,
        "quotes_fit": [],
        "heston_option_template": {
            "simulation_type": "Heston", "payoff_type": "European",
            "s_0": 100.0, "risk_free_rate": 0.05, "dividend_yield": 0.02,
            "v_0": 0.04, "kappa": 2.0, "theta": 0.04, "xi": 0.35, "rho": -0.7,
            "lambda_j": 0.0, "mu_j": 0.0, "sigma_j": 0.0,
        },
    }
    client._session.request = MagicMock(return_value=_mock_response(201, cal_resp))
    q_list = [
        CalibrationQuote(strike=90.0 + 5.0 * i, time_to_maturity=1.0, option_type=OptionType.CALL, implied_vol=0.2)
        for i in range(5)
    ]
    cal = client.calibrate_heston(HestonCalibrationRequest(s_0=100.0, risk_free_rate=0.05, quotes=q_list))
    assert cal.v_0 == 0.04
    h_opt = cal.to_heston_option(strike=105.0, time_to_maturity=1.0)
    assert h_opt.rho == -0.7 and h_opt.strike == 105.0
    