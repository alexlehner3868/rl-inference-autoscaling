from __future__ import annotations

from typing import Any

import gymnasium as gym
import numpy as np
from gymnasium import spaces

from Simulator.Simulator_queue import Simulator, SimulatorConfig, calculate_reward
from agent.observation import normalize_observation


class InferenceScalingEnv(gym.Env):
    metadata = {"render_modes": []}

    REMOVE_WORKER = 0
    KEEP_CAPACITY = 1
    ADD_WORKER = 2

    ACTIONS = {
        REMOVE_WORKER: "remove",
        KEEP_CAPACITY: "hold",
        ADD_WORKER: "add",
    }

    def __init__(
        self,
        workloads: list[dict[str, Any]],
        calibration: dict[str, Any],
        initial_workers: int | None = None,
        max_workers: int | None = SimulatorConfig.max_workers,
        deadline_seconds: float = 1.0,
        queue_capacity_frames: int = 50,
        on_time_reward: float = 1.0,
        failed_frame_penalty: float = 2.0,
        worker_cost: float = 1.0,
        scaling_penalty: float = 0.25,
        normalized_observation: bool = False,
        target_actions: bool = False,
        service_time_std_seconds: float | None = None,
        startup_time_std_seconds: float | None = None,
        scaling_cooldown_seconds: float = 0.0,
        min_workers: int | None = None,
    ):
        super().__init__()

        if not workloads:
            raise ValueError("At least one workload is required")

        self.workloads = workloads
        self.calibration = calibration
        limits = calibration.get("worker_limits", {})
        initial_workers = limits.get("initial", 1) if initial_workers is None else initial_workers
        min_workers = limits.get("min", 1) if min_workers is None else min_workers
        if limits:
            max_workers = limits["max"] if max_workers is None else min(max_workers, limits["max"])
        self.initial_workers = initial_workers
        self.max_workers = max_workers
        self.min_workers = min_workers
        if min_workers < 0 or initial_workers < min_workers or (max_workers is not None and initial_workers > max_workers):
            raise ValueError("Invalid worker range")
        self.deadline_seconds = deadline_seconds
        self.queue_capacity_frames = queue_capacity_frames

        self.on_time_reward = on_time_reward
        self.failed_frame_penalty = failed_frame_penalty
        self.worker_cost = worker_cost
        self.scaling_penalty = scaling_penalty
        self.normalized_observation = normalized_observation
        self.target_actions = target_actions
        if not np.isfinite(scaling_cooldown_seconds) or scaling_cooldown_seconds < 0:
            raise ValueError("Scaling cooldown must be finite and nonnegative")
        self.scaling_cooldown_seconds = scaling_cooldown_seconds
        # Allow an immediate first decision; later changes start the cooldown timer.
        self.last_scaling_seconds = -float('inf')
        self.service_time_std_seconds = (calibration.get("service_time_std_seconds", SimulatorConfig.service_time_std_seconds) if service_time_std_seconds is None
                                         else service_time_std_seconds)
        self.startup_time_std_seconds = (calibration.get("startup_time_std_seconds", SimulatorConfig.startup_time_std_seconds) if startup_time_std_seconds is None
                                         else startup_time_std_seconds)

        if target_actions and max_workers is None:
            raise ValueError("Target actions require a maximum worker count")

        self.action_space = spaces.Discrete(max_workers - min_workers + 1 if target_actions else 3)
        if target_actions:
            # Target-action models choose a total worker count, not just add/remove/hold.
            self.ACTIONS = {i: ("target", i + min_workers) for i in range(max_workers - min_workers + 1)}

        self.observation_space = spaces.Box(
            low=np.zeros(5, dtype=np.float32),
            high=np.full(5, np.inf, dtype=np.float32),
            dtype=np.float32,
        )

        self.workload = None
        self.simulator = None
        self.total_reward = 0.0
        self.interval_index = 0

    def reset(
        self,
        *,
        seed: int | None = None,
        options: dict | None = None,
    ):
        super().reset(seed=seed)
        self.last_scaling_seconds = -float('inf')

        if options is not None and "workload_index" in options:
            workload_index = int(options["workload_index"])
        else:
            workload_index = int(
                self.np_random.integers(len(self.workloads))
            )

        if not 0 <= workload_index < len(self.workloads):
            raise ValueError("Invalid workload index")

        self.workload = self.workloads[workload_index]
        self.total_reward = 0.0
        self.interval_index = 0

        config = SimulatorConfig(
            camera_fps=self.workload["camera_fps"],
            service_seconds=self.calibration[
                "service_time_mean_seconds"
            ],
            service_time_std_seconds=self.service_time_std_seconds,
            startup_seconds=self.calibration[
                "startup_mean_seconds"
            ],
            startup_time_std_seconds=self.startup_time_std_seconds,
            deadline_seconds=self.deadline_seconds,
            decision_seconds=self.workload["decision_seconds"],
            initial_workers=self.initial_workers,
            min_serving_workers=self.min_workers,
            max_workers=self.max_workers,
            queue_capacity_frames=self.queue_capacity_frames,
        )

        noise_seed = int(self.np_random.integers(2**32)) if (self.service_time_std_seconds or self.startup_time_std_seconds) else None
        if self.calibration.get("service_curve"):
            from Simulator.measured_timing import MeasuredSimulator
            self.simulator = MeasuredSimulator(config, noise_seed, self.calibration["service_curve"])
        else:
            self.simulator = Simulator(config, seed=noise_seed)

        return self._get_observation(), {
            "workload": self.workload.get("name", "unknown"),
            "service_noise_seed": self.simulator.seed,
        }

    def step(self, action: int):
        if self.simulator is None or self.workload is None:
            raise RuntimeError("Call reset() before step()")
        if self.simulator.tick * self.simulator.config.tick_seconds >= self.workload["duration_seconds"] - 1e-9:
            raise RuntimeError("Episode has ended; call reset() before step()")

        action = int(action)

        if not self.action_space.contains(action):
            raise ValueError(f"Invalid action: {action}")

        camera_ids = self._current_camera_ids()
        before = self._counters()

        requested_action = self.ACTIONS[action]
        now = self.simulator.tick * self.simulator.config.tick_seconds
        # Enforce the same cooldown used when the quadratic policy runs on Ray Serve.
        cooling_down = now - self.last_scaling_seconds < self.scaling_cooldown_seconds - 1e-9
        if isinstance(requested_action, tuple):
            # Starting workers count toward the target; workers being retired do not.
            current_target = sum(not w['retiring'] for w in self.simulator.workers)
            requests_change = requested_action[1] != current_target
        else:
            requests_change = requested_action != 'hold'
        cooldown_blocked = cooling_down and requests_change
        result = self.simulator.step('hold' if cooldown_blocked else requested_action, camera_ids)
        if cooldown_blocked:
            self.simulator.action_counts['blocked'] += 1
        if result['applied_scaling_changes']:
            # Only an applied capacity change restarts the timer.
            self.last_scaling_seconds = now

        after = self._counters()

        on_time_frames = (
            after["on_time"] - before["on_time"]
        )

        late_frames = (
            after["late"] - before["late"]
        )

        dropped_frames = (
            after["dropped_deadline"]
            - before["dropped_deadline"]
            + after["dropped_full"]
            - before["dropped_full"]
        )

        interval_worker_seconds = (
            after["worker_seconds"]
            - before["worker_seconds"]
        )

        applied_scaling_changes = result["applied_scaling_changes"]
        scaled = applied_scaling_changes > 0

        terminated = (
            result["time_seconds"]
            >= self.workload["duration_seconds"] - 1e-9
        )

        # Charge frames still queued or processing at the end as failures too.
        terminal_unfinished = result["waiting"] + result["processing"] if terminated else 0
        reward = calculate_reward(
            on_time_frames, late_frames + dropped_frames + terminal_unfinished,
            interval_worker_seconds, float(applied_scaling_changes),
            on_time_reward=self.on_time_reward, failed_frame_penalty=self.failed_frame_penalty,
            worker_cost=self.worker_cost, scaling_penalty=self.scaling_penalty,
        )

        self.total_reward += float(reward)
        self.simulator.history[-1].update(
            reward=float(reward), total_reward=self.total_reward,
            terminal_unfinished_frames=terminal_unfinished,
            terminal_unfinished_penalty=self.failed_frame_penalty * terminal_unfinished)

        info = dict(result)

        info.update(
            workload=self.workload.get("name", "unknown"),
            on_time_frames=on_time_frames,
            late_frames=late_frames,
            dropped_frames=dropped_frames,
            interval_worker_seconds=interval_worker_seconds,
            scaled=scaled,
            reward=float(reward),
            total_reward=self.total_reward,
            terminal_unfinished_frames=terminal_unfinished,
            terminal_unfinished_penalty=self.failed_frame_penalty * terminal_unfinished,
            cooldown_blocked=cooldown_blocked,
        )

        return (
            self._get_observation(),
            float(reward),
            bool(terminated),
            False,
            info,
        )

    def _current_camera_ids(self):
        if self.simulator is None or self.workload is None:
            return ()

        time_seconds = (
            self.simulator.tick
            * self.simulator.config.tick_seconds
        )

        intervals = self.workload["intervals"]

        while (
            self.interval_index < len(intervals)
            and time_seconds
            >= intervals[self.interval_index]["end_seconds"] - 1e-9
        ):
            self.interval_index += 1

        if self.interval_index >= len(intervals):
            return ()

        return tuple(
            intervals[self.interval_index]["camera_ids"]
        )

    def _get_observation(self) -> np.ndarray:
        if self.simulator is None:
            return np.zeros(self.observation_space.shape, dtype=np.float32)

        camera_ids = self._current_camera_ids()

        if self.simulator.queue:
            oldest_arrival_tick = self.simulator.queue[0][1]

            oldest_wait_time = (
                self.simulator.tick - oldest_arrival_tick
            ) * self.simulator.config.tick_seconds
        else:
            oldest_wait_time = 0.0

        serving_workers = sum(
            worker["ready_at"] <= self.simulator.tick
            and not worker["retiring"]
            for worker in self.simulator.workers
        )

        starting_workers = sum(
            worker["ready_at"] > self.simulator.tick
            and not worker["retiring"]
            for worker in self.simulator.workers
        )

        demand_fps = (
            len(camera_ids)
            * self.simulator.config.camera_fps
        )

        observation = np.array(
            [
                len(self.simulator.queue),
                oldest_wait_time,
                demand_fps,
                serving_workers,
                starting_workers,
            ],
            dtype=np.float32,
        )
        if self.normalized_observation:
            observation = normalize_observation(observation)
        return observation

    def _counters(self):
        return {
            "on_time": self.simulator.on_time,
            "late": self.simulator.late,
            "dropped_deadline": self.simulator.dropped_deadline,
            "dropped_full": self.simulator.dropped_full,
            "worker_seconds": self.simulator.worker_seconds,
        }
