"""Wall-clock timing for translation stages."""

from collections import defaultdict
from contextlib import contextmanager
from time import perf_counter


class PhaseTimes:
    def __init__(self, on_phase=None, on_artifact=None):
        self.seconds = defaultdict(float)
        self.on_phase = on_phase
        self.on_artifact = on_artifact
        self.artifacts = {}

    def publish(self, name: str, data) -> None:
        """Save and optionally stream a completed stage's structured data."""
        self.artifacts[name] = data
        if self.on_artifact is not None:
            self.on_artifact(name, data)

    @contextmanager
    def measure(self, name: str):
        start = perf_counter()
        if self.on_phase is not None:
            self.on_phase(name, "start", None)
        try:
            yield
        except BaseException:
            elapsed = perf_counter() - start
            self.seconds[name] += elapsed
            if self.on_phase is not None:
                self.on_phase(name, "failed", elapsed)
            raise
        else:
            elapsed = perf_counter() - start
            self.seconds[name] += elapsed
            if self.on_phase is not None:
                self.on_phase(name, "finished", elapsed)

    def print_summary(self, total: float) -> None:
        print("\nTiming summary (wall clock):")
        for name, seconds in self.seconds.items():
            print(f"  {name}: {seconds:.2f} s")
        print(f"  Total: {total:.2f} s")
