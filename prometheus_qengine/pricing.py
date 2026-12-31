"""
Local OPS_eff Compute Metering & Cholesky PSD Validation (v2.1).

Exact Decimal mirror of backend `src/core/pricing.py` and C++ Cholesky validators
across all 7 engines (GBM, Heston/Bates, MultiAsset, PortfolioRisk, Calibration).
"""

from decimal import Decimal, ROUND_CEILING, ROUND_HALF_UP
import math
from typing import Any, Sequence

OPS_EFF_PER_CREDIT = Decimal("100000000")
MAX_OPS_EFF_PER_REQUEST = 2_000_000_000
SYNC_THRESHOLD_OPS_EFF = 15_000_000
DEMO_MAX_OPS_EFF = 100_000
DEMO_ALLOWED_SIMULATION_TYPES = ("European", "Asian")
_QUANT_6 = Decimal("0.000001")


def _get_field(payload: Any, name: str, default: Any = None) -> Any:
    if isinstance(payload, dict):
        return payload.get(name, default)
    return getattr(payload, name, default)


def _enum_str(val: Any) -> str:
    return val.value if hasattr(val, "value") else str(val)


def compute_ops_eff(payload: Any) -> int:
    """Computes exact effective stochastic operations (OPS_eff) matching backend pricing.py."""
    sim_type = _enum_str(_get_field(payload, "simulation_type", ""))

    if sim_type == "Calibration":
        quotes = _get_field(payload, "quotes", []) or []
        n_quotes = max(len(quotes), 1)
        n_starts = max(int(_get_field(payload, "n_starts", 8) or 8), 1)
        w_cal = Decimal("1.5") if bool(_get_field(payload, "calibrate_bates", False)) else Decimal("1.0")
        raw = Decimal(n_quotes) * Decimal(n_starts) * Decimal("25000") * w_cal
        return max(5_000_000, int(raw.to_integral_value(rounding=ROUND_CEILING)))

    n = int(_get_field(payload, "n_simulations", 0))
    d = 1
    m = 1
    w_model = Decimal("1.0")
    w_greeks = Decimal("1.0")

    if sim_type == "European":
        m = 1
    elif sim_type == "Asian":
        m = int(_get_field(payload, "m_steps", 1) or 1)
    elif sim_type == "Barrier":
        m = int(_get_field(payload, "m_steps", 1) or 1)
        monitoring = _enum_str(_get_field(payload, "monitoring", "discrete") or "discrete").lower()
        if monitoring == "continuous":
            w_model = Decimal("1.3")
    elif sim_type == "Heston":
        m = int(_get_field(payload, "m_steps", 252) or 252)
        lam_j = Decimal(str(_get_field(payload, "lambda_j", 0) or 0))
        w_model = Decimal("4.5") if lam_j > 0 else Decimal("3.5")
    elif sim_type == "MultiAsset":
        s_0_vec = _get_field(payload, "s_0", []) or []
        d = max(len(s_0_vec), 1)
        payoff = _enum_str(_get_field(payload, "payoff_type", "Basket") or "Basket")
        m = int(_get_field(payload, "m_steps", 1) or 1) if payoff == "Autocallable" else 1
        gmode = _enum_str(_get_field(payload, "greeks_mode", "FirstOrderAndDiag") or "FirstOrderAndDiag")
        if gmode == "PriceOnly":
            w_greeks = Decimal("1.0")
        elif gmode == "FirstOrderAndDiag":
            w_greeks = Decimal("1.5")
        elif gmode == "FullCrossGamma":
            w_greeks = Decimal("1.0") + Decimal("0.25") * Decimal(d)
    elif sim_type == "PortfolioRisk":
        positions = _get_field(payload, "positions", []) or []
        d = max(len(positions), 1)
        m = 1
        dist = _enum_str(_get_field(payload, "distribution", "StudentT") or "StudentT")
        w_model = Decimal("1.4") if dist == "StudentT" else Decimal("1.0")
        comp = bool(_get_field(payload, "compute_component_risk", True))
        stress = _get_field(payload, "stress_scenarios", []) or []
        w_greeks = (Decimal("1.25") if comp else Decimal("1.0")) + Decimal("0.5") * Decimal(len(stress))
    else:
        raise ValueError(f"Unsupported simulation_type for OPS_eff calculation: {sim_type}")

    d_eff = Decimal(d) * (Decimal("1.0") + Decimal("0.05") * Decimal(d - 1))
    ops_exact = Decimal(n) * Decimal(m) * d_eff * w_model * w_greeks
    return int(ops_exact.to_integral_value(rounding=ROUND_CEILING))


def compute_credits_cost(ops_eff: int) -> float:
    """Converts OPS_eff to 6-decimal Compute Credits (1.000000 Cr = 100M OPS_eff)."""
    dec = (Decimal(ops_eff) / OPS_EFF_PER_CREDIT).quantize(_QUANT_6, rounding=ROUND_HALF_UP)
    return float(dec)


def build_equicorrelation_matrix(d: int, rho: float, max_assets: int = 100) -> list[list[float]]:
    """Helper to generate a d x d equicorrelation matrix with 1.0 diagonal."""
    if d < 2 or d > max_assets:
        raise ValueError(f"Dimension d must be between 2 and {max_assets}.")
    return [[1.0 if i == j else float(rho) for j in range(d)] for i in range(d)]


def validate_correlation_matrix_psd(
    corr_matrix: Sequence[Sequence[float]], max_assets: int = 20
) -> None:
    """
    Pure-Python mirror of C++ Cholesky PSD validation (`cholesky_decompose` / `cholesky_decompose_risk`).
    Raises ValueError if non-square, non-symmetric, non-unit-diagonal, or not PSD.
    """
    d = len(corr_matrix)
    if d < 2 or d > max_assets:
        raise ValueError(f"Correlation matrix dimension d must be between 2 and {max_assets}.")

    for i in range(d):
        if len(corr_matrix[i]) != d:
            raise ValueError(f"corr_matrix must be a square {d}x{d} matrix.")
        for j in range(d):
            if not math.isfinite(corr_matrix[i][j]):
                raise ValueError(f"corr_matrix[{i}][{j}] must be finite.")
        if abs(corr_matrix[i][i] - 1.0) > 1e-8:
            raise ValueError(f"Correlation matrix diagonal entry [{i}][{i}] must equal 1.0.")
        for j in range(i + 1, d):
            if abs(corr_matrix[i][j] - corr_matrix[j][i]) > 1e-8:
                raise ValueError(f"Correlation matrix must be symmetric at ({i}, {j}).")
            if abs(corr_matrix[i][j]) > 1.0 + 1e-8:
                raise ValueError(f"Correlation entry ({i}, {j}) must lie in [-1.0, 1.0].")

    L = [[0.0] * d for _ in range(d)]
    for i in range(d):
        for j in range(i):
            s = sum(L[i][k] * L[j][k] for k in range(j))
            s_ij = 0.5 * (corr_matrix[i][j] + corr_matrix[j][i])
            rem = s_ij - s
            if L[j][j] > 1e-12:
                L[i][j] = rem / L[j][j]
            elif abs(rem) <= 1e-10:
                L[i][j] = 0.0
            else:
                raise ValueError("Correlation matrix is not positive semi-definite (Cholesky failed).")
        diag_sum = sum(L[i][k] * L[i][k] for k in range(i))
        diag = corr_matrix[i][i] - diag_sum
        if diag < -1e-10:
            raise ValueError("Correlation matrix is not positive semi-definite (Cholesky failed).")
        L[i][i] = math.sqrt(diag) if diag > 1e-12 else 0.0
