from .client import PrometheusClient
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
    AsianOption,
    AutocallableOption,
    BarrierOption,
    BatchSimulationRequest,
    BatchSimulationResult,
    EuropeanOption,
    HestonOption,
    MultiAssetOption,
    SimulationResult,
)
from .pricing import (
    MAX_OPS_EFF_PER_REQUEST,
    OPS_EFF_PER_CREDIT,
    SYNC_THRESHOLD_OPS_EFF,
    build_equicorrelation_matrix,
    compute_credits_cost,
    compute_ops_eff,
    validate_correlation_matrix_psd,
)

__version__ = "2.0.0"

__all__ = [
    "__version__",
    "PrometheusClient",
    # Models
    "EuropeanOption",
    "AsianOption",
    "BarrierOption",
    "HestonOption",
    "MultiAssetOption",
    "AutocallableOption",
    "BatchSimulationRequest",
    "SimulationResult",
    "BatchSimulationResult",
    "AccountProfile",
    # Enums
    "OptionType",
    "BarrierType",
    "MonitoringType",
    "HestonPayoffType",
    "MultiAssetPayoffType",
    "MultiAssetGreeksMode",
    "SimulationType",
    "ModelType",
    # Pricing & Validation Utilities
    "OPS_EFF_PER_CREDIT",
    "MAX_OPS_EFF_PER_REQUEST",
    "SYNC_THRESHOLD_OPS_EFF",
    "compute_ops_eff",
    "compute_credits_cost",
    "build_equicorrelation_matrix",
    "validate_correlation_matrix_psd",
    # Exceptions
    "PrometheusError",
    "AuthenticationError",
    "PermissionDeniedError",
    "InsufficientCreditsError",
    "IdempotencyConflictError",
    "APIValidationError",
    "RateLimitError",
    "EngineComputationError",
    "PollingTimeoutError",
]
