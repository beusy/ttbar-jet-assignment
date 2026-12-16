"""Jet assignment in semileptonic top-quark pair events."""
import os

# Operations missing on Apple GPUs run on the CPU. PyTorch reads this when it is imported.
os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")
