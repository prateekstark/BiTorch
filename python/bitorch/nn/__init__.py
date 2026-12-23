"""BiTorch neural network modules (drop-in PyTorch `torch.nn` interface)."""

from .linear import BinaryLinear
from .conv import BinaryConv2d
from .activation import BinaryActivation, LearnableBias, RPReLU
from .blocks import BiRealBasicBlock, BinaryMLP, BinaryResNet
from .bayes import (
    BayesBinaryMixin,
    BayesBinaryLinear,
    BayesBinaryConv2d,
    binary_layers,
    set_mode,
    set_tau,
    binary_mode,
    bayes_binarize,
)
from .ste_layers import STEBinaryLinear, STEBinaryConv2d, ste_binarize
from .transformer import (
    RMSNorm,
    BinaryMultiheadAttention,
    BinaryTransformerBlock,
    BinaryTransformerEncoder,
    BinaryGPT,
)
from .retnet import (
    rotary_cos_sin,
    apply_rotary,
    retnet_log_gamma,
    BinaryRetNetConfig,
    BinaryMultiScaleRetention,
    BinaryRetNetFFN,
    BinaryRetNetBlock,
    BinaryRetNetLM,
)
from .lora import BinaryLoRALinear, apply_binary_lora

__all__ = [
    "BinaryLinear",
    "BinaryConv2d",
    "BinaryActivation",
    "LearnableBias",
    "RPReLU",
    "BiRealBasicBlock",
    "BinaryMLP",
    "BinaryResNet",
    "BayesBinaryMixin",
    "BayesBinaryLinear",
    "BayesBinaryConv2d",
    "binary_layers",
    "set_mode",
    "set_tau",
    "binary_mode",
    "bayes_binarize",
    "STEBinaryLinear",
    "STEBinaryConv2d",
    "ste_binarize",
    "RMSNorm",
    "BinaryMultiheadAttention",
    "BinaryTransformerBlock",
    "BinaryTransformerEncoder",
    "BinaryGPT",
    "rotary_cos_sin",
    "apply_rotary",
    "retnet_log_gamma",
    "BinaryRetNetConfig",
    "BinaryMultiScaleRetention",
    "BinaryRetNetFFN",
    "BinaryRetNetBlock",
    "BinaryRetNetLM",
    "BinaryLoRALinear",
    "apply_binary_lora",
]
