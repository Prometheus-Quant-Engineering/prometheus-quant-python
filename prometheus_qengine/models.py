import math
from typing import Any, Literal, Optional, Union

import pandas as pd
from pydantic import BaseModel, Field, field_validator, model_validator

from .enums import (
    BarrierType,
    HestonPayoffType,
    ModelType,
    MonitoringType,
    MultiAssetGreeksMode,
    MultiAssetPayoffType,
    OptionType,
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
    time_to_maturity: float = Field(..., gt=0.0, le=100.0, description="Time to maturity in years")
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
    time_to_maturity: float = Field(..., gt=0.0, le=100.0)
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
    time_to_maturity: float = Field(..., gt=0.0, le=100.0)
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
