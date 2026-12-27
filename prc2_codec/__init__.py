"""Progressive-Conditional-RCC (`prc2_codec`) core package."""
from prc2_codec.dynamic_rcc import (
    SCHED_FRACS,
    K_STAGES,
    DEFAULT_MAX_BITS,
    DEFAULT_R_CAP,
    DEFAULT_MARGIN,
    HEAD_PRC2,
    precisions,
    encode_prc2,
    decode_prc2,
    forward_train_progressive_kl,
)
from prc2_codec.model_full import FullSanaProgressiveCodec, TrainableEMA

__all__ = [
    "SCHED_FRACS",
    "K_STAGES",
    "DEFAULT_MAX_BITS",
    "DEFAULT_R_CAP",
    "DEFAULT_MARGIN",
    "HEAD_PRC2",
    "precisions",
    "encode_prc2",
    "decode_prc2",
    "forward_train_progressive_kl",
    "FullSanaProgressiveCodec",
    "TrainableEMA",
]
