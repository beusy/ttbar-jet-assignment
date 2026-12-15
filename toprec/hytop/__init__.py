"""Graph neural network pipeline for top-quark reconstruction."""
import os

# Let unsupported ops on Apple-silicon GPUs fall back to CPU instead of crashing.
os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")

__version__ = "0.1.0"
