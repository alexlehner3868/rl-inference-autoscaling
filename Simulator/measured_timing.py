"""Shared contention-dependent timing model for every trained controller."""
from Simulator.Simulator_queue import Simulator


class MeasuredSimulator(Simulator):
    def __init__(self, config, seed, service_curve):
        self.service_curve = {int(row["workers"]): row for row in service_curve}
        if not self.service_curve or any(n not in self.service_curve for n in range(1, config.max_workers + 1)):
            raise ValueError("Service curve must cover every permitted positive worker count")
        super().__init__(config, seed=seed)

    def _sample_service_ticks(self):
        return 1  # Actual service is sampled when the frame is dispatched.

    def _service_ticks_for_dispatch(self, frame):
        ready = sum(w["ready_at"] <= self.tick for w in self.workers)
        assigned = sum(w["frame"] is not None for w in self.workers)
        concurrency = max(1, min(ready, assigned + len(self.queue), max(self.service_curve)))
        settings = self.service_curve[concurrency]
        seconds = self.random.gauss(settings["mean_seconds"], settings["std_seconds"])
        return max(1, round(seconds / self.config.tick_seconds))
