import os

# PyTorch reads this on first cuBLAS use, which can precede the deterministic KGFM tests.
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
