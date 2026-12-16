"""
BiTorch Forward-Forward & Backprop-Free Binary Learning Algorithms:
  1. Bayes-FF (Bayesian Signal-to-Noise Goodness & Uncertainty-Driven Local Learning)
  2. Delta-Surprise Local Learning for Binary RetNet 2.0
  3. Pure-Bit Hebbian-FF + Bop (True Zero-Autograd, Zero-STE 1-Bit Packed Training)
  4. CwComp-FF (Channel-Wise Competitive Binary ConvNet FF, zero negative data)
  5. Bi-PEPITA (Error-Modulated Dual-Forward 1-Bit Packed Training, zero autograd)
"""

from .bayes_ff import BayesFFLinear, BayesFFNetwork
from .delta_retnet_ff import compute_delta_surprise, DeltaSurpriseRetNetTrainer
from .hebbian_ff import PureBitHebbianFFLinear, PureBitHebbianFFNetwork
from .cwcomp_ff import CwCompBinaryConv2d, CwCompBinaryCNN
from .pepita import BiPEPITALinear, BiPEPITANetwork

__all__ = [
    "BayesFFLinear",
    "BayesFFNetwork",
    "compute_delta_surprise",
    "DeltaSurpriseRetNetTrainer",
    "PureBitHebbianFFLinear",
    "PureBitHebbianFFNetwork",
    "CwCompBinaryConv2d",
    "CwCompBinaryCNN",
    "BiPEPITALinear",
    "BiPEPITANetwork",
]
