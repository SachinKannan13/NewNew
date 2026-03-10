import time
from collections import defaultdict


class MetricsRegistry:
    def __init__(self):
        self._counters: dict[str, int] = defaultdict(int)
        self._latency_sum: dict[str, float] = defaultdict(float)
        self._latency_count: dict[str, int] = defaultdict(int)

    def incr(self, name: str, value: int = 1) -> None:
        self._counters[name] += value

    def observe_latency_ms(self, name: str, value_ms: float) -> None:
        self._latency_sum[name] += value_ms
        self._latency_count[name] += 1

_metrics = MetricsRegistry()


def get_metrics() -> MetricsRegistry:
    return _metrics


class timer:
    def __init__(self, metric_name: str):
        self.metric_name = metric_name
        self.start = 0.0

    def __enter__(self):
        self.start = time.perf_counter()
        return self

    def __exit__(self, exc_type, exc, tb):
        elapsed_ms = (time.perf_counter() - self.start) * 1000.0
        _metrics.observe_latency_ms(self.metric_name, elapsed_ms)
