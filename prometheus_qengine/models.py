import math
from typing import Any, Literal, Optional, Union

import pandas as pd
from pydantic import BaseModel, Field, field_validator, model_validator

from .enums import (
    BarrierType,
    CalibrationTarget,
    HestonPayoffType,
    ModelType,
    MonitoringType,
    MultiAssetGreeksMode,
    MultiAssetPayoffType,
    OptionType,
    RiskDistribution,
    SimulationType,
)
from .pricing import (
    MAX_OPS_EFF_PER_REQUEST,
    compute_credits_cost,
    compute_ops_eff,
    validate_correlation_matrix_psd,
)

_MAX_PG_BIGINT = 9_223_372_036_854_775_807


def _assert_finite_list(values: list[float], field_name: str) -> None:
    for idx, val in enumerate(values):
        if not math.isfinite(val):
            raise ValueError(f"{field_name}[{idx}] must be a finite number.")


class _EstimateMixin:
    def estimate_ops_eff(self) -> int:
        return compute_ops_eff(self)

    def estimate_cost(self) -> float:
        return compute_credits_cost(self.estimate_ops_eff())


class BaseSimulationPayload(_EstimateMixin, BaseModel):
    """Base financial parameters shared by 1D GBM Monte Carlo options."""

    s_0: float = Field(..., gt=0.0, le=1e12, description="Initial Asset Price (Spot)")
    strike: float = Field(..., gt=0.0, le=1e12, description="Strike Price")
    volatility: float = Field(..., ge=0.0, le=5.0, description="Annualized Volatility (0 allowed for deterministic exact)")
    time_to_maturity: float = Field(..., ge=1e-5, le=100.0, description="Time to maturity in years (>= 1e-5)")
    risk_free_rate: float = Field(..., ge=-1.0, le=2.0, description="Annualized Risk-Free Rate")
    dividend_yield: float = Field(0.0, ge=-1.0, le=1.0, description="Continuous dividend / staking / funding yield (q)")
    option_type: OptionType
    n_simulations: int = Field(..., ge=10_000, le=1_000_000_000)
    seed: Optional[int] = Field(default=None, ge=0, le=_MAX_PG_BIGINT, description="Optional deterministic PRNG seed")
    label: Optional[str] = Field(default=None, max_length=50)

    simulation_type: SimulationType

    @model_validator(mode="after")
    def validate_ops_eff_cap(self):
        ops_eff = compute_ops_eff(self)
        if ops_eff > MAX_OPS_EFF_PER_REQUEST:
            raise ValueError(
                f"Request exceeds maximum computational cap ({MAX_OPS_EFF_PER_REQUEST:,} OPS_eff). "
                f"Requested OPS_eff={ops_eff:,}."
            )
        return self


class EuropeanOption(BaseSimulationPayload):
    simulation_type: Literal[SimulationType.EUROPEAN] = SimulationType.EUROPEAN


class AsianOption(BaseSimulationPayload):
    simulation_type: Literal[SimulationType.ASIAN] = SimulationType.ASIAN
    m_steps: int = Field(..., ge=1, le=10_000, description="Number of discrete temporal averaging steps")


class BarrierOption(BaseSimulationPayload):
    simulation_type: Literal[SimulationType.BARRIER] = SimulationType.BARRIER
    m_steps: int = Field(..., ge=1, le=10_000)
    barrier_type: BarrierType
    barrier_level: float = Field(..., gt=0.0, le=1e12)
    monitoring: MonitoringType = Field(
        default=MonitoringType.DISCRETE,
        description="'discrete' (1.0x AVX2) or 'continuous' (1.3x Brownian Bridge)",
    )

    @field_validator("monitoring", mode="before")
    @classmethod
    def normalize_monitoring(cls, v: Any) -> Any:
        return v.strip().lower() if isinstance(v, str) else v

    @model_validator(mode="after")
    def validate_barrier_logic(self):
        if self.barrier_type in (BarrierType.DOWN_AND_OUT, BarrierType.DOWN_AND_IN):
            if self.barrier_level >= self.s_0:
                raise ValueError("For Down barriers, barrier_level must be strictly below s_0.")
        elif self.barrier_type in (BarrierType.UP_AND_OUT, BarrierType.UP_AND_IN):
            if self.barrier_level <= self.s_0:
                raise ValueError("For Up barriers, barrier_level must be strictly above s_0.")
        return self


class HestonOption(_EstimateMixin, BaseModel):
    """Stochastic volatility Heston QE-M (Andersen 2008) & Bates (Merton Jumps) option."""

    simulation_type: Literal[SimulationType.HESTON] = SimulationType.HESTON
    payoff_type: HestonPayoffType = Field(default=HestonPayoffType.EUROPEAN)
    s_0: float = Field(..., gt=0.0, le=1e12)
    strike: float = Field(..., gt=0.0, le=1e12)
    time_to_maturity: float = Field(..., ge=1e-5, le=100.0)
    risk_free_rate: float = Field(..., ge=-1.0, le=2.0)
    dividend_yield: float = Field(0.0, ge=-1.0, le=1.0)
    option_type: OptionType
    n_simulations: int = Field(..., ge=10_000, le=1_000_000_000)
    m_steps: int = Field(252, ge=1, le=10_000)

    v_0: float = Field(..., ge=0.0, le=25.0, description="Initial instantaneous variance (sigma_0^2)")
    kappa: float = Field(..., ge=0.0, le=50.0, description="Mean reversion speed")
    theta: float = Field(..., ge=0.0, le=25.0, description="Long-run equilibrium variance")
    xi: float = Field(..., ge=0.0, le=10.0, description="Volatility of variance (vol-of-vol)")
    rho: float = Field(..., ge=-1.0, le=1.0, description="Spot-variance correlation")

    lambda_j: float = Field(0.0, ge=0.0, le=50.0, description="Annual Poisson jump intensity (Bates)")
    mu_j: float = Field(0.0, ge=-5.0, le=5.0, description="Mean log-jump size (Bates)")
    sigma_j: float = Field(0.0, ge=0.0, le=5.0, description="Std dev of log-jump size (Bates)")

    barrier_type: Optional[BarrierType] = None
    barrier_level: Optional[float] = Field(default=None, gt=0.0, le=1e12)
    monitoring: MonitoringType = Field(default=MonitoringType.DISCRETE)

    seed: Optional[int] = Field(default=None, ge=0, le=_MAX_PG_BIGINT)
    label: Optional[str] = Field(default=None, max_length=50)

    @property
    def is_feller_satisfied(self) -> bool:
        return self.xi <= 1e-12 or (2.0 * self.kappa * self.theta >= self.xi * self.xi)

    @property
    def is_bates(self) -> bool:
        return self.lambda_j > 0.0

    @field_validator("monitoring", mode="before")
    @classmethod
    def normalize_monitoring(cls, v: Any) -> Any:
        return v.strip().lower() if isinstance(v, str) else v

    @model_validator(mode="after")
    def validate_heston_constraints(self):
        if self.payoff_type == HestonPayoffType.BARRIER:
            if self.barrier_type is None or self.barrier_level is None:
                raise ValueError("For Heston with payoff_type='Barrier', barrier_type and barrier_level are required.")
            if self.barrier_type in (BarrierType.DOWN_AND_OUT, BarrierType.DOWN_AND_IN):
                if self.barrier_level >= self.s_0:
                    raise ValueError("For Down barriers, barrier_level must be strictly below s_0.")
            elif self.barrier_type in (BarrierType.UP_AND_OUT, BarrierType.UP_AND_IN):
                if self.barrier_level <= self.s_0:
                    raise ValueError("For Up barriers, barrier_level must be strictly above s_0.")

        ops_eff = compute_ops_eff(self)
        if ops_eff > MAX_OPS_EFF_PER_REQUEST:
            raise ValueError(
                f"Heston/Bates request exceeds maximum cap ({MAX_OPS_EFF_PER_REQUEST:,} OPS_eff). "
                f"Requested OPS_eff={ops_eff:,}."
            )
        return self


class MultiAssetOption(_EstimateMixin, BaseModel):
    """Correlated multi-asset (d in [2, 20]) Cholesky Monte Carlo payload."""

    simulation_type: Literal[SimulationType.MULTI_ASSET] = SimulationType.MULTI_ASSET
    payoff_type: MultiAssetPayoffType = Field(default=MultiAssetPayoffType.BASKET)
    s_0: list[float] = Field(..., min_length=2, max_length=20)
    s_ref: Optional[list[float]] = None
    volatilities: list[float] = Field(..., min_length=2, max_length=20)
    dividend_yields: Optional[list[float]] = None
    corr_matrix: list[list[float]]
    weights: Optional[list[float]] = None
    strike: float = Field(..., ge=0.0, le=1e12)
    time_to_maturity: float = Field(..., ge=1e-5, le=100.0)
    risk_free_rate: float = Field(..., ge=-1.0, le=2.0)
    option_type: OptionType = Field(default=OptionType.CALL)
    n_simulations: int = Field(..., ge=10_000, le=1_000_000_000)
    m_steps: int = Field(1, ge=1, le=10_000)

    notional: float = Field(100.0, gt=0.0, le=1e12)
    autocall_barrier: float = Field(1.0, gt=0.0, le=10.0)
    coupon_barrier: float = Field(0.70, gt=0.0, le=10.0)
    coupon_rate: float = Field(0.025, ge=0.0, le=5.0)
    ki_barrier: float = Field(0.60, ge=0.0, le=10.0)
    memory_coupon: bool = Field(True)
    autocall_barriers: Optional[list[float]] = Field(
        default=None,
        description="Optional step-down autocall barrier schedule of length m_steps",
    )
    coupon_barriers: Optional[list[float]] = Field(
        default=None,
        description="Optional coupon barrier schedule of length m_steps",
    )
    non_call_periods: int = Field(0, ge=0, le=9_999)
    prior_unpaid_coupons: int = Field(0, ge=0, le=1_000)
    greeks_mode: MultiAssetGreeksMode = Field(default=MultiAssetGreeksMode.FIRST_ORDER_AND_DIAG)

    seed: Optional[int] = Field(default=None, ge=0, le=_MAX_PG_BIGINT)
    label: Optional[str] = Field(default=None, max_length=50)

    @model_validator(mode="after")
    def validate_multi_asset(self):
        d = len(self.s_0)
        _assert_finite_list(self.s_0, "s_0")
        if any(x <= 0.0 or x > 1e12 for x in self.s_0):
            raise ValueError("All s_0 entries must lie in (0, 1e12].")

        if len(self.volatilities) != d:
            raise ValueError(f"volatilities length ({len(self.volatilities)}) must match s_0 length ({d}).")
        _assert_finite_list(self.volatilities, "volatilities")
        if any(v < 0.0 or v > 5.0 for v in self.volatilities):
            raise ValueError("All volatilities must lie in [0.0, 5.0].")

        if self.dividend_yields is not None:
            if len(self.dividend_yields) != d:
                raise ValueError(f"dividend_yields length ({len(self.dividend_yields)}) must match s_0 length ({d}).")
            _assert_finite_list(self.dividend_yields, "dividend_yields")
            if any(q < -1.0 or q > 1.0 for q in self.dividend_yields):
                raise ValueError("All dividend_yields must lie in [-1.0, 1.0].")

        if self.s_ref is not None:
            if len(self.s_ref) != d:
                raise ValueError(f"s_ref length ({len(self.s_ref)}) must match s_0 length ({d}).")
            _assert_finite_list(self.s_ref, "s_ref")
            if any(x <= 0.0 or x > 1e12 for x in self.s_ref):
                raise ValueError("All s_ref entries must lie in (0, 1e12].")

        if self.weights is not None:
            if len(self.weights) != d:
                raise ValueError(f"weights length ({len(self.weights)}) must match s_0 length ({d}).")
            _assert_finite_list(self.weights, "weights")
            if any(abs(w) > 1e6 for w in self.weights):
                raise ValueError("All weights must satisfy |w| <= 1e6.")
            if self.payoff_type == MultiAssetPayoffType.BASKET:
                gross = sum(abs(w) * s for w, s in zip(self.weights, self.s_0))
                if not math.isfinite(gross) or gross > 1e12:
                    raise ValueError("Basket gross weighted spot sum(|w_i| * s_0_i) must not exceed 1e12.")

        if self.payoff_type != MultiAssetPayoffType.BASKET and self.strike <= 0.0:
            raise ValueError(f"For payoff_type='{self.payoff_type.value}', strike must be strictly positive.")

        if self.payoff_type != MultiAssetPayoffType.AUTOCALLABLE and self.m_steps != 1:
            raise ValueError(f"m_steps must be 1 for terminal payoff_type='{self.payoff_type.value}'.")

        if self.payoff_type == MultiAssetPayoffType.AUTOCALLABLE:
            if self.non_call_periods >= self.m_steps:
                raise ValueError(
                    f"non_call_periods ({self.non_call_periods}) must be strictly less than m_steps ({self.m_steps})."
                )
            if self.prior_unpaid_coupons > 0 and not self.memory_coupon:
                raise ValueError("prior_unpaid_coupons > 0 requires memory_coupon=True.")
            if self.autocall_barriers is not None:
                if len(self.autocall_barriers) != self.m_steps:
                    raise ValueError(
                        f"autocall_barriers length ({len(self.autocall_barriers)}) must equal m_steps ({self.m_steps})."
                    )
                _assert_finite_list(self.autocall_barriers, "autocall_barriers")
                if any(x <= 0.0 or x > 10.0 for x in self.autocall_barriers):
                    raise ValueError("All autocall_barriers entries must lie in (0, 10].")
            if self.coupon_barriers is not None:
                if len(self.coupon_barriers) != self.m_steps:
                    raise ValueError(
                        f"coupon_barriers length ({len(self.coupon_barriers)}) must equal m_steps ({self.m_steps})."
                    )
                _assert_finite_list(self.coupon_barriers, "coupon_barriers")
                if any(x <= 0.0 or x > 10.0 for x in self.coupon_barriers):
                    raise ValueError("All coupon_barriers entries must lie in (0, 10].")
        else:
            if (
                self.autocall_barriers is not None
                or self.coupon_barriers is not None
                or self.non_call_periods > 0
                or self.prior_unpaid_coupons > 0
            ):
                raise ValueError(
                    "autocall_barriers, coupon_barriers, non_call_periods, and prior_unpaid_coupons "
                    "are only valid for payoff_type='Autocallable'."
                )

        if len(self.corr_matrix) != d:
            raise ValueError(f"corr_matrix must be a square {d}x{d} matrix.")
        validate_correlation_matrix_psd(self.corr_matrix)

        ops_eff = compute_ops_eff(self)
        if ops_eff > MAX_OPS_EFF_PER_REQUEST:
            raise ValueError(
                f"MultiAsset request exceeds maximum cap ({MAX_OPS_EFF_PER_REQUEST:,} OPS_eff). "
                f"Requested OPS_eff={ops_eff:,}."
            )
        return self


class AutocallableOption(MultiAssetOption):
    """Ergonomic Phoenix Worst-Of Autocallable option with memory coupons and European KI Put."""

    payoff_type: Literal[MultiAssetPayoffType.AUTOCALLABLE] = MultiAssetPayoffType.AUTOCALLABLE
    option_type: OptionType = Field(default=OptionType.PUT)
    strike: float = Field(1.0, gt=0.0, le=1e12)
    m_steps: int = Field(4, ge=1, le=10_000, description="Number of observation dates (e.g. 4 quarterly, 12 monthly)")


SimulationPayload = Union[
    EuropeanOption,
    AsianOption,
    BarrierOption,
    HestonOption,
    MultiAssetOption,
    AutocallableOption,
]


class BatchSimulationRequest(BaseModel):
    """Atomic batch of 2 to 50 heterogeneous simulation payloads."""

    items: list[SimulationPayload] = Field(..., min_length=2, max_length=50)
    batch_label: Optional[str] = Field(default=None, max_length=50)

    def estimate_ops_eff(self) -> int:
        return sum(item.estimate_ops_eff() for item in self.items)

    def estimate_cost(self) -> float:
        return compute_credits_cost(self.estimate_ops_eff())

    @model_validator(mode="after")
    def validate_batch_cap(self):
        total_ops = self.estimate_ops_eff()
        if total_ops > MAX_OPS_EFF_PER_REQUEST:
            raise ValueError(
                f"Batch exceeds maximum cap ({MAX_OPS_EFF_PER_REQUEST:,} OPS_eff). "
                f"Total requested OPS_eff={total_ops:,} across {len(self.items)} items."
            )
        return self


class SimulationResult(BaseModel):
    id: str
    user_id: str
    simulation_type: str
    model_type: str = ModelType.GBM.value
    credits_cost: float
    ops_eff: Optional[int] = None
    created_at: str
    label: Optional[str] = None

    s_0: Optional[float] = None
    strike: Optional[float] = None
    volatility: Optional[float] = None
    time_to_maturity: Optional[float] = None
    risk_free_rate: Optional[float] = None
    dividend_yield: Optional[float] = None
    option_type: Optional[str] = None
    n_simulations: Optional[int] = None
    m_steps: Optional[int] = None
    barrier_type: Optional[str] = None
    barrier_level: Optional[float] = None
    monitoring_type: Optional[str] = None
    seed: Optional[int] = None

    fair_value: float
    ci_lower: Optional[float] = None
    ci_upper: Optional[float] = None
    delta: Optional[float] = None
    gamma: Optional[float] = None
    vega: Optional[float] = None
    rho: Optional[float] = None
    is_gamma_stable: Optional[bool] = None
    feller_satisfied: Optional[bool] = None

    exotic_params: Optional[dict[str, Any]] = None
    exotic_outputs: Optional[dict[str, Any]] = None

    @property
    def deltas(self) -> list[Optional[float]]:
        return (self.exotic_outputs or {}).get("deltas", [])

    @property
    def gammas(self) -> list[Optional[float]]:
        return (self.exotic_outputs or {}).get("gammas", [])

    @property
    def vegas(self) -> list[Optional[float]]:
        return (self.exotic_outputs or {}).get("vegas", [])

    @property
    def cross_gammas(self) -> list[list[Optional[float]]]:
        return (self.exotic_outputs or {}).get("cross_gammas", [])

    @property
    def autocall_probability(self) -> Optional[float]:
        return (self.exotic_outputs or {}).get("autocall_probability")

    @property
    def expected_life(self) -> Optional[float]:
        return (self.exotic_outputs or {}).get("expected_life")

    def to_pandas(self) -> pd.DataFrame:
        """Transforms the simulation output into a clean 1-row Pandas DataFrame."""
        df = pd.DataFrame([self.model_dump()])
        df.set_index("id", inplace=True)
        return df

    def cross_gammas_df(self) -> pd.DataFrame:
        """Returns the symmetric d x d Cross-Gamma matrix as a labeled Pandas DataFrame."""
        mat = self.cross_gammas
        if not mat:
            return pd.DataFrame()
        labels = [f"A{i + 1}" for i in range(len(mat))]
        return pd.DataFrame(mat, index=labels, columns=labels)


class BatchSimulationResult(BaseModel):
    batch_label: Optional[str] = None
    total_items: int
    total_ops_eff: int
    total_credits_cost: float
    results: list[SimulationResult]

    def to_pandas(self) -> pd.DataFrame:
        """Flattens all batch results into a single multi-row Pandas DataFrame."""
        if not self.results:
            return pd.DataFrame()
        df = pd.DataFrame([r.model_dump() for r in self.results])
        df.set_index("id", inplace=True)
        return df


class AccountProfile(BaseModel):
    id: str
    email: str
    is_active: bool
    credits_balance: float
    has_api_key: bool
    has_premium_access: bool
    created_at: str

class StressScenario(BaseModel):
    """Shock specification for portfolio stress testing."""

    name: str = Field(..., min_length=1, max_length=60)
    vol_multiplier: float = Field(1.0, ge=0.1, le=10.0)
    correlation_shock: float = Field(0.0, ge=0.0, le=0.99)
    return_shock: float = Field(0.0, ge=-0.99, le=5.0)
    asset_return_shocks: Optional[list[float]] = None
    df_override: Optional[float] = Field(default=None, ge=2.5, le=100.0)


class PortfolioRiskRequest(_EstimateMixin, BaseModel):
    """Multi-asset (d in [2, 100]) Gaussian / Student-t Copula VaR/CVaR + Euler + Stress Testing."""

    simulation_type: Literal[SimulationType.PORTFOLIO_RISK] = SimulationType.PORTFOLIO_RISK
    positions: list[float] = Field(..., min_length=2, max_length=100)
    asset_names: Optional[list[str]] = None
    expected_returns: Optional[list[float]] = None
    volatilities: list[float] = Field(..., min_length=2, max_length=100)
    corr_matrix: list[list[float]]
    horizon_years: float = Field(1.0 / 252.0, ge=1e-5, le=100.0)
    distribution: RiskDistribution = Field(default=RiskDistribution.STUDENT_T)
    df: float = Field(5.0, ge=2.5, le=100.0)
    confidence_levels: list[float] = Field(default_factory=lambda: [0.95, 0.99], min_length=1, max_length=5)
    n_simulations: int = Field(100_000, ge=10_000, le=10_000_000)
    compute_component_risk: bool = Field(True)
    stress_scenarios: list[StressScenario] = Field(default_factory=list, max_length=10)
    seed: Optional[int] = Field(default=None, ge=0, le=_MAX_PG_BIGINT)
    label: Optional[str] = Field(default=None, max_length=50)

    @model_validator(mode="after")
    def validate_portfolio_risk(self):
        d = len(self.positions)
        _assert_finite_list(self.positions, "positions")
        gross = sum(abs(x) for x in self.positions)
        if not math.isfinite(gross) or gross > 1e13:
            raise ValueError("Total gross exposure sum(|positions|) must be finite and <= 1e13.")

        if self.asset_names is not None:
            if len(self.asset_names) != d:
                raise ValueError(f"asset_names length ({len(self.asset_names)}) must match positions length ({d}).")
            if any(not name.strip() or len(name) > 32 for name in self.asset_names):
                raise ValueError("Each asset_names entry must be 1 to 32 characters.")

        if len(self.volatilities) != d:
            raise ValueError(f"volatilities length ({len(self.volatilities)}) must match positions length ({d}).")
        _assert_finite_list(self.volatilities, "volatilities")
        if any(v < 0.0 or v > 5.0 for v in self.volatilities):
            raise ValueError("All volatilities must lie in [0.0, 5.0].")

        if self.expected_returns is not None:
            if len(self.expected_returns) != d:
                raise ValueError(
                    f"expected_returns length ({len(self.expected_returns)}) must match positions length ({d})."
                )
            _assert_finite_list(self.expected_returns, "expected_returns")
            if any(mu < -5.0 or mu > 5.0 for mu in self.expected_returns):
                raise ValueError("All expected_returns must lie in [-5.0, 5.0].")

        _assert_finite_list(self.confidence_levels, "confidence_levels")
        if any(a <= 0.5 or a > 0.9999 for a in self.confidence_levels):
            raise ValueError("All confidence_levels must lie in (0.5, 0.9999].")
        self.confidence_levels = sorted(set(self.confidence_levels))

        for sc in self.stress_scenarios:
            if sc.asset_return_shocks is not None:
                if len(sc.asset_return_shocks) != d:
                    raise ValueError(
                        f"Stress scenario '{sc.name}': asset_return_shocks length ({len(sc.asset_return_shocks)}) must match d ({d})."
                    )
                _assert_finite_list(sc.asset_return_shocks, f"stress[{sc.name}].asset_return_shocks")
                if any(sh < -0.99 or sh > 5.0 for sh in sc.asset_return_shocks):
                    raise ValueError(f"Stress scenario '{sc.name}': asset_return_shocks must lie in [-0.99, 5.0].")

        if len(self.corr_matrix) != d:
            raise ValueError(f"corr_matrix must be a square {d}x{d} matrix.")
        validate_correlation_matrix_psd(self.corr_matrix, max_assets=100)

        ops_eff = compute_ops_eff(self)
        if ops_eff > MAX_OPS_EFF_PER_REQUEST:
            raise ValueError(
                f"PortfolioRisk request exceeds maximum cap ({MAX_OPS_EFF_PER_REQUEST:,} OPS_eff). "
                f"Requested OPS_eff={ops_eff:,}."
            )
        return self


class ConfidenceRiskMetric(BaseModel):
    confidence_level: float
    var: float
    var_ci_lower: float
    var_ci_upper: float
    cvar: float
    cvar_ci_lower: float
    cvar_ci_upper: float
    component_var: list[Optional[float]] = Field(default_factory=list)
    component_cvar: list[Optional[float]] = Field(default_factory=list)
    marginal_cvar: list[Optional[float]] = Field(default_factory=list)


class StressScenarioResult(BaseModel):
    name: str
    expected_pnl: float
    portfolio_volatility: float
    confidence_levels: list[float]
    vars: list[float]
    cvars: list[float]


class PortfolioRiskResult(BaseModel):
    id: str
    user_id: str
    simulation_type: str = SimulationType.PORTFOLIO_RISK.value
    model_type: str
    credits_cost: float
    ops_eff: int
    created_at: str
    label: Optional[str] = None

    num_assets: int
    horizon_years: float
    distribution: str
    df: Optional[float] = None
    n_simulations: int
    seed: Optional[int] = None
    asset_names: Optional[list[str]] = None

    expected_pnl: float
    portfolio_volatility: float
    metrics: list[ConfidenceRiskMetric]
    stress_results: list[StressScenarioResult] = Field(default_factory=list)

    @classmethod
    def from_simulation_dict(cls, data: dict[str, Any]) -> "PortfolioRiskResult":
        """Reconstructs PortfolioRiskResult from a SimulationResponse dict (async polling path)."""
        if "metrics" in data and "expected_pnl" in data:
            return cls(**data)
        ep = data.get("exotic_params") or {}
        eo = data.get("exotic_outputs") or {}
        return cls(
            id=data["id"],
            user_id=data["user_id"],
            simulation_type=data.get("simulation_type", SimulationType.PORTFOLIO_RISK.value),
            model_type=data.get("model_type", "StudentT"),
            credits_cost=float(data.get("credits_cost", 0.0)),
            ops_eff=int(data.get("ops_eff") or 0),
            created_at=data["created_at"],
            label=data.get("label"),
            num_assets=int(eo.get("num_assets", ep.get("num_assets", 0))),
            horizon_years=float(ep.get("horizon_years", data.get("time_to_maturity", 0.0))),
            distribution=str(eo.get("distribution", ep.get("distribution", data.get("model_type", "StudentT")))),
            df=ep.get("df") if data.get("model_type") == "StudentT" else None,
            n_simulations=int(data.get("n_simulations") or 0),
            seed=data.get("seed"),
            asset_names=ep.get("asset_names"),
            expected_pnl=float(eo.get("expected_pnl", 0.0)),
            portfolio_volatility=float(eo.get("portfolio_volatility", 0.0)),
            metrics=eo.get("metrics", []),
            stress_results=eo.get("stress_results", []),
        )

    def metrics_df(self) -> pd.DataFrame:
        rows = [
            {
                "confidence_level": m.confidence_level,
                "var": m.var,
                "var_ci_lower": m.var_ci_lower,
                "var_ci_upper": m.var_ci_upper,
                "cvar": m.cvar,
                "cvar_ci_lower": m.cvar_ci_lower,
                "cvar_ci_upper": m.cvar_ci_upper,
            }
            for m in self.metrics
        ]
        return pd.DataFrame(rows)

    def components_df(self, confidence_level: Optional[float] = None) -> pd.DataFrame:
        """Returns Euler Component VaR / Component CVaR / Marginal CVaR breakdown per asset."""
        if not self.metrics:
            return pd.DataFrame()
        target = self.metrics[-1]
        if confidence_level is not None:
            for m in self.metrics:
                if abs(m.confidence_level - confidence_level) < 1e-6:
                    target = m
                    break
        names = self.asset_names or [f"A{i + 1}" for i in range(self.num_assets)]
        return pd.DataFrame(
            {
                "asset": names,
                "component_var": target.component_var,
                "component_cvar": target.component_cvar,
                "marginal_cvar": target.marginal_cvar,
            }
        ).set_index("asset")

    def stress_df(self) -> pd.DataFrame:
        if not self.stress_results:
            return pd.DataFrame()
        rows = []
        for sr in self.stress_results:
            row: dict[str, Any] = {
                "scenario": sr.name,
                "expected_pnl": sr.expected_pnl,
                "portfolio_volatility": sr.portfolio_volatility,
            }
            for alpha, v_val, c_val in zip(sr.confidence_levels, sr.vars, sr.cvars):
                pct = int(round(alpha * 100))
                row[f"var_{pct}"] = v_val
                row[f"cvar_{pct}"] = c_val
            rows.append(row)
        return pd.DataFrame(rows).set_index("scenario")


class CalibrationQuote(BaseModel):
    """Single vanilla option market quote (provide either market_price or implied_vol)."""

    strike: float = Field(..., gt=0.0, le=1e12)
    time_to_maturity: float = Field(..., ge=1e-5, le=30.0)
    option_type: OptionType
    market_price: Optional[float] = Field(default=None, gt=0.0, le=1e12)
    implied_vol: Optional[float] = Field(default=None, gt=0.0, le=5.0)
    weight: float = Field(1.0, gt=0.0, le=1000.0)

    @model_validator(mode="after")
    def validate_quote_source(self):
        if self.market_price is None and self.implied_vol is None:
            raise ValueError("Each calibration quote must provide either 'market_price' or 'implied_vol'.")
        if self.market_price is not None and self.implied_vol is not None:
            raise ValueError("Provide either 'market_price' or 'implied_vol' per quote, not both.")
        return self


class HestonCalibrationRequest(_EstimateMixin, BaseModel):
    """Inverse volatility surface calibration to Heston (5-param) or Bates (8-param) via COS + LM."""

    simulation_type: Literal[SimulationType.CALIBRATION] = SimulationType.CALIBRATION
    s_0: float = Field(..., gt=0.0, le=1e12)
    risk_free_rate: float = Field(..., ge=-1.0, le=2.0)
    dividend_yield: float = Field(0.0, ge=-1.0, le=1.0)
    quotes: list[CalibrationQuote] = Field(..., min_length=5, max_length=100)
    calibrate_bates: bool = Field(False)
    calibration_target: CalibrationTarget = Field(default=CalibrationTarget.VEGA_WEIGHTED_PRICE)
    enforce_feller: bool = Field(False)
    n_starts: int = Field(8, ge=1, le=32)
    max_iter: int = Field(50, ge=5, le=200)
    initial_guess: Optional[list[float]] = None
    seed: Optional[int] = Field(default=None, ge=0, le=_MAX_PG_BIGINT)
    label: Optional[str] = Field(default=None, max_length=50)

    @model_validator(mode="after")
    def validate_calibration(self):
        if self.calibrate_bates and len(self.quotes) < 8:
            raise ValueError("Bates calibration (8 parameters) requires at least 8 market quotes.")
        expected_p = 8 if self.calibrate_bates else 5
        if self.initial_guess is not None:
            if len(self.initial_guess) != expected_p:
                raise ValueError(
                    f"initial_guess length ({len(self.initial_guess)}) must equal {expected_p}."
                )
            _assert_finite_list(self.initial_guess, "initial_guess")
        ops_eff = compute_ops_eff(self)
        if ops_eff > MAX_OPS_EFF_PER_REQUEST:
            raise ValueError(
                f"Calibration request exceeds maximum cap ({MAX_OPS_EFF_PER_REQUEST:,} OPS_eff)."
            )
        return self


class QuoteFitResult(BaseModel):
    strike: float
    time_to_maturity: float
    option_type: str
    weight: float
    market_price: float
    model_price: float
    market_iv: float
    model_iv: float
    price_error: float
    iv_error_bps: float


class HestonCalibrationResult(BaseModel):
    id: str
    user_id: str
    simulation_type: str = SimulationType.CALIBRATION.value
    model_type: str
    credits_cost: float
    ops_eff: int
    created_at: str
    label: Optional[str] = None

    v_0: float
    kappa: float
    theta: float
    xi: float
    rho: float
    lambda_j: float = 0.0
    mu_j: float = 0.0
    sigma_j: float = 0.0

    calibrate_bates: bool
    feller_satisfied: bool
    converged: bool
    iterations_total: int
    n_starts_used: int

    objective_value: float
    rmse_price: float
    rmse_iv_bps: float
    max_abs_iv_error_bps: float

    quotes_fit: list[QuoteFitResult]
    heston_option_template: dict[str, Any]

    @classmethod
    def from_simulation_dict(cls, data: dict[str, Any]) -> "HestonCalibrationResult":
        """Reconstructs HestonCalibrationResult from a SimulationResponse dict (async polling path)."""
        if "v_0" in data and "quotes_fit" in data:
            return cls(**data)
        eo = data.get("exotic_outputs") or {}
        return cls(
            id=data["id"],
            user_id=data["user_id"],
            simulation_type=data.get("simulation_type", SimulationType.CALIBRATION.value),
            model_type=data.get("model_type", "Heston"),
            credits_cost=float(data.get("credits_cost", 0.0)),
            ops_eff=int(data.get("ops_eff") or 0),
            created_at=data["created_at"],
            label=data.get("label"),
            v_0=float(eo.get("v_0", 0.0)),
            kappa=float(eo.get("kappa", 0.0)),
            theta=float(eo.get("theta", 0.0)),
            xi=float(eo.get("xi", 0.0)),
            rho=float(eo.get("rho", 0.0)),
            lambda_j=float(eo.get("lambda_j", 0.0)),
            mu_j=float(eo.get("mu_j", 0.0)),
            sigma_j=float(eo.get("sigma_j", 0.0)),
            calibrate_bates=bool(eo.get("calibrate_bates", False)),
            feller_satisfied=bool(eo.get("feller_satisfied", False)),
            converged=bool(eo.get("converged", False)),
            iterations_total=int(eo.get("iterations_total", 0)),
            n_starts_used=int(eo.get("n_starts_used", 0)),
            objective_value=float(eo.get("objective_value", 0.0)),
            rmse_price=float(eo.get("rmse_price", 0.0)),
            rmse_iv_bps=float(eo.get("rmse_iv_bps", float(data.get("fair_value", 0.0)))),
            max_abs_iv_error_bps=float(eo.get("max_abs_iv_error_bps", 0.0)),
            quotes_fit=eo.get("quotes_fit", []),
            heston_option_template=eo.get("heston_option_template", {}),
        )

    def quotes_fit_df(self) -> pd.DataFrame:
        return pd.DataFrame([q.model_dump() for q in self.quotes_fit])

    def to_heston_option(
        self,
        strike: float,
        time_to_maturity: float,
        option_type: OptionType = OptionType.CALL,
        payoff_type: HestonPayoffType = HestonPayoffType.EUROPEAN,
        n_simulations: int = 100_000,
        m_steps: int = 128,
        **extra_kwargs: Any,
    ) -> HestonOption:
        """Builds a ready-to-price HestonOption / Bates payload using calibrated parameters."""
        tpl = dict(self.heston_option_template)
        tpl.update(
            {
                "strike": strike,
                "time_to_maturity": time_to_maturity,
                "option_type": option_type,
                "payoff_type": payoff_type,
                "n_simulations": n_simulations,
                "m_steps": m_steps,
                **extra_kwargs,
            }
        )
        return HestonOption.model_validate(tpl)
