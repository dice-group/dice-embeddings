import os

import pytest

# PyTorch reads this on first cuBLAS use, which can precede the deterministic KGFM tests.
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")


@pytest.fixture
def two_threads():
    from dicee.synthetic_kg.determinism import THREADS, torch_threads

    with torch_threads(THREADS):
        yield
