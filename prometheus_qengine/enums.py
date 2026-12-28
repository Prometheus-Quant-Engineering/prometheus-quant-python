from enum import Enum


class OptionType(str, Enum):
    CALL = "Call"
    PUT = "Put"


class BarrierType(str, Enum):
    DOWN_AND_OUT = "DownAndOut"
    DOWN_AND_IN = "DownAndIn"
    UP_AND_OUT = "UpAndOut"
    UP_AND_IN = "UpAndIn"


class MonitoringType(str, Enum):
    DISCRETE = "discrete"
    CONTINUOUS = "continuous"


class HestonPayoffType(str, Enum):
    EUROPEAN = "European"
    ASIAN = "Asian"
    BARRIER = "Barrier"


class MultiAssetPayoffType(str, Enum):
    BASKET = "Basket"
    WORST_OF = "WorstOf"
    BEST_OF = "BestOf"
    AUTOCALLABLE = "Autocallable"


class MultiAssetGreeksMode(str, Enum):
    PRICE_ONLY = "PriceOnly"
    FIRST_ORDER_AND_DIAG = "FirstOrderAndDiag"
    FULL_CROSS_GAMMA = "FullCrossGamma"


class SimulationType(str, Enum):
    EUROPEAN = "European"
    ASIAN = "Asian"
    BARRIER = "Barrier"
    HESTON = "Heston"
    MULTI_ASSET = "MultiAsset"


class ModelType(str, Enum):
    GBM = "GBM"
    HESTON = "Heston"
    BATES = "Bates"
    MULTI_ASSET = "MultiAsset"
