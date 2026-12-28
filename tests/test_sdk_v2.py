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
