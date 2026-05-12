import time
from contextlib import contextmanager

@contextmanager
def timer():
    """Context manager to measure execution time."""
    start = time.perf_counter()
    yield lambda: time.perf_counter() - start
