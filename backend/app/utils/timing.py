import time
from contextlib import contextmanager
from typing import Generator


@contextmanager
def timer() -> Generator[dict, None, None]:
    """Context manager for timing code execution blocks."""
    metrics = {"elapsed_ms": 0.0}
    start = time.perf_counter()
    try:
        yield metrics
    finally:
        metrics["elapsed_ms"] = (time.perf_counter() - start) * 1000.0
