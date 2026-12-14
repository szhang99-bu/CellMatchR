"""Resource-aware tile scheduling, with a single-worker fallback."""

from __future__ import annotations

from collections import deque
from concurrent.futures import ThreadPoolExecutor, wait
from contextlib import ExitStack
from dataclasses import dataclass
from itertools import islice
import json
from math import isfinite
import platform
import subprocess
import sys
from time import monotonic, perf_counter


GIB = 1024 ** 3


def torch_device(torch):
    """Select the same available accelerator for prediction and hardware detection."""
    if torch.cuda.is_available():
        return "cuda"
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def _cpu_model_name():
    try:
        if sys.platform == "darwin":
            return subprocess.check_output(
                ["/usr/sbin/sysctl", "-n", "machdep.cpu.brand_string"],
                text=True, stderr=subprocess.DEVNULL, timeout=3,
            ).strip()
        if sys.platform == "win32":
            import winreg

            with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE,
                                r"HARDWARE\DESCRIPTION\System\CentralProcessor\0") as key:
                name, _ = winreg.QueryValueEx(key, "ProcessorNameString")
                return name.strip()
        if sys.platform.startswith("linux"):
            with open("/proc/cpuinfo", encoding="utf-8") as info:
                for line in info:
                    key, _, value = line.partition(":")
                    if key.strip() in ("model name", "Hardware") and value.strip():
                        return value.strip()
    except (OSError, subprocess.SubprocessError):
        pass
    return platform.processor() or platform.machine()


def _metal_gpu_name():
    try:
        report = subprocess.check_output(
            ["/usr/sbin/system_profiler", "SPDisplaysDataType", "-json"],
            text=True, stderr=subprocess.DEVNULL, timeout=5,
        )
        adapters = json.loads(report).get("SPDisplaysDataType", [])
        if len(adapters) == 1:
            # macOS versions expose different Metal version fields. A sole
            # adapter is unambiguous once PyTorch has confirmed MPS support.
            return adapters[0].get("sppci_model") or adapters[0].get("_name")
        metal_names = {entry.get("sppci_model") or entry.get("_name") for entry in adapters
                       if entry.get("spdisplays_metal") == "spdisplays_supported"}
        metal_names.discard(None)
        if len(metal_names) == 1:
            return next(iter(metal_names))
    except (OSError, subprocess.SubprocessError, ValueError):
        pass
    return None


def detect_hardware(torch):
    """Report system RAM and the usable GPU memory in a short-lived process."""
    import psutil

    ram = psutil.virtual_memory()
    device = torch_device(torch)
    hardware = {
        "cpu_name": _cpu_model_name(),
        "cpu_count": psutil.cpu_count(),
        "ram_total": ram.total,
        "ram_available": ram.available,
        "device": device,
    }
    try:
        if device == "cuda":
            hardware["gpu_name"] = torch.cuda.get_device_name()
            hardware["gpu_free"], hardware["gpu_total"] = torch.cuda.mem_get_info()
        elif device == "mps":
            hardware["gpu_name"] = _metal_gpu_name()
            budget = torch.mps.recommended_max_memory()
            if budget > 0:
                hardware["metal_budget"] = budget
    except (AttributeError, OSError, RuntimeError, ValueError):
        pass
    return hardware


def hardware_summary(hardware):
    cpu = hardware["cpu_name"] or "CPU model unavailable"
    if hardware["cpu_count"]:
        cpu += f" · {hardware['cpu_count']} logical cores"
    total = hardware["ram_total"] / GIB
    available = hardware["ram_available"] / GIB
    ram = f"{available:.1f} GiB available of {total:.1f} GiB"
    device = hardware["device"]
    if device == "cuda":
        gpu = f"{hardware['gpu_name']} · CUDA" if hardware.get("gpu_name") else "CUDA GPU"
        if "gpu_total" in hardware:
            gpu_memory = (f"{hardware['gpu_free'] / GIB:.1f} GiB free of "
                          f"{hardware['gpu_total'] / GIB:.1f} GiB VRAM")
        else:
            gpu_memory = "VRAM reading unavailable"
    elif device == "mps":
        gpu = f"{hardware['gpu_name']} · Metal" if hardware.get("gpu_name") else "Apple Metal"
        gpu_memory = "Shares system RAM"
        if "metal_budget" in hardware:
            gpu_memory += f" · {hardware['metal_budget'] / GIB:.1f} GiB recommended budget"
    else:
        gpu = "CPU mode"
        gpu_memory = "Unavailable in CPU mode"
    return cpu, ram, gpu, gpu_memory


@dataclass(frozen=True)
class AccelerationLimits:
    cpu_percent: float
    ram_bytes: int | None
    gpu_bytes: int | None

    @classmethod
    def from_config(cls, config):
        if not config.get("seg_dynamic_acceleration"):
            return None

        def limit(key, default, title, maximum=None):
            value = str(config.get(key, default)).strip()
            if not value and maximum is None:
                return None
            try:
                number = float(value)
                if isfinite(number) and number > 0 and (maximum is None or number <= maximum):
                    return number if maximum else max(1, int(number * GIB))
            except (ValueError, OverflowError):
                pass
            suffix = "above 0 and at most 100%" if maximum else "above zero, or leave it blank for Auto"
            raise ValueError(f"Set {title} {suffix}.")

        return cls(
            limit("seg_acceleration_cpu_percent", "85", "the CPU limit", 100),
            limit("seg_acceleration_ram_gib", "", "the system RAM limit"),
            limit("seg_acceleration_gpu_gib", "", "the GPU memory limit"),
        )


@dataclass(frozen=True)
class Usage:
    cpu: float
    ram: int
    ram_available: int
    ram_budget: int
    gpu: int = 0
    gpu_available: int = 0


class ResourceMonitor:
    """Read total system load and the memory used by the selected accelerator."""

    def __init__(self, limits, device, torch, *, metal_usage=None):
        import psutil

        self.limits = limits
        self.device = device
        self.torch = torch
        self.psutil = psutil
        self.logical_cpus = psutil.cpu_count() or 1
        self.metal_usage = (metal_usage or torch.mps.driver_allocated_memory
                            if device == "mps" else None)
        self.psutil.cpu_percent()

    def sample(self):
        cpu = self.psutil.cpu_percent()
        ram = self.psutil.virtual_memory()
        ram_budget = min(self.limits.ram_bytes or int(ram.total * .85), ram.total)
        gpu = gpu_available = 0
        if self.device == "cuda":
            free, total = self.torch.cuda.mem_get_info()
            gpu = total - free
            budget = min(self.limits.gpu_bytes or int(total * .9), total)
            gpu_available = min(free, budget - gpu)
        elif self.device == "mps":
            recommended = self.torch.mps.recommended_max_memory()
            gpu = self.metal_usage()
            if recommended <= 0 or gpu is None:
                raise RuntimeError("Metal memory telemetry is unavailable")
            budget = min(self.limits.gpu_bytes or recommended, recommended)
            gpu_available = min(ram.available, budget - gpu)
        return Usage(cpu, ram.total - ram.available, ram.available, ram_budget, gpu, gpu_available)


class AdaptiveTileWorkers:
    """Grow gradually and yield predictions in the original stitching order."""

    SAMPLE_SECONDS = 2
    HEADROOM_SAMPLES = 3

    def __init__(self, monitor, baseline, primary, create_model, release_cache):
        self.monitor, self.baseline = monitor, baseline
        self.models = [primary]
        self.extra_resources = []
        self.create_model, self.release_cache = create_model, release_cache
        self.executor = ThreadPoolExecutor(max_workers=monitor.logical_cpus, thread_name_prefix="segmentation")
        self.last_sample = float("-inf")
        self.headroom_samples = 0
        self.serial = False
        self.ram_per_worker = .5 * GIB
        self.gpu_per_worker = .5 * GIB
        self.cpu_per_worker = 5.
        print(f"[ACCELERATION] Starting with one worker ({monitor.device.upper()}). "
              f"CPU target {monitor.limits.cpu_percent:g}%, "
              f"system RAM target {baseline.ram_budget / GIB:.1f} GiB.", flush=True)
        if monitor.device != "cpu":
            print(f"[ACCELERATION] Initial GPU memory headroom {baseline.gpu_available / GIB:.1f} GiB.",
                  flush=True)

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.executor.shutdown(wait=True, cancel_futures=True)
        self._resize(1)

    def _resize(self, count):
        if count == len(self.models):
            return
        while len(self.models) > count:
            self.models.pop()
            self.extra_resources.pop().close()
        self.release_cache()
        print(f"[ACCELERATION] Continuing with {count} worker(s).", flush=True)

    def _fallback(self, reason):
        self.serial = True
        self._resize(1)
        print(f"[ACCELERATION] Using one worker. {reason}", flush=True)

    def _capacity(self, remaining, warmed, worker_limit):
        now = monotonic()
        if self.serial or now - self.last_sample < self.SAMPLE_SECONDS:
            return
        self.last_sample = now
        try:
            load = self.monitor.sample()
        except (AttributeError, OSError, RuntimeError, ValueError) as exc:
            self._fallback(f"Resource measurements unavailable: {exc}")
            return

        workers = len(self.models)
        ram_headroom = min(load.ram_budget - load.ram, load.ram_available)
        gpu_limited = self.monitor.device != "cpu"
        if workers == 1 and warmed:
            # The first model's observed footprint informs later admissions.
            self.ram_per_worker = max(self.ram_per_worker, (load.ram - self.baseline.ram) * 1.25)
            self.gpu_per_worker = max(self.gpu_per_worker, (load.gpu - self.baseline.gpu) * 1.25)
            self.cpu_per_worker = max(self.cpu_per_worker, load.cpu - self.baseline.cpu)
        over_budget = (load.cpu >= self.monitor.limits.cpu_percent or ram_headroom < .25 * GIB
                       or (gpu_limited and load.gpu_available < .25 * GIB))
        can_add = (warmed and remaining > workers and workers < worker_limit
                   and load.cpu + self.cpu_per_worker < self.monitor.limits.cpu_percent
                   and ram_headroom > self.ram_per_worker + .25 * GIB
                   and (not gpu_limited or load.gpu_available > self.gpu_per_worker + .25 * GIB))
        self.headroom_samples = self.headroom_samples + 1 if can_add else 0
        if over_budget and workers > 1:
            self._resize(workers - 1)
        elif self.headroom_samples >= self.HEADROOM_SAMPLES:
            self.headroom_samples = 0
            try:
                with ExitStack() as resources:
                    self.models.append(self.create_model(resources))
                    self.extra_resources.append(resources.pop_all())
            except Exception as exc:
                self._fallback(f"An additional model could not start: {exc}")
            else:
                print(f"[ACCELERATION] Using {len(self.models)} workers "
                      f"(CPU {load.cpu:.0f}%, RAM headroom {ram_headroom / GIB:.1f} GiB"
                      + (f", GPU headroom {load.gpu_available / GIB:.1f} GiB)." if gpu_limited else ")."),
                      flush=True)

    def map_ordered(self, predict, coordinates):
        """Keep at most one tile per worker in flight and commit in tile order."""
        queue = iter(coordinates)
        remaining, inferred = len(coordinates), 0
        worker_limit = self.monitor.logical_cpus
        timings = {}
        while remaining:
            self._capacity(remaining, inferred >= 2, worker_limit)
            if self.serial:
                for coord in queue:
                    yield coord, predict(coord, self.models[0])
                return
            batch = list(islice(queue, len(self.models)))
            started = perf_counter()
            futures = [self.executor.submit(predict, coord, model)
                       for coord, model in zip(batch, self.models)]
            wait(futures)
            elapsed = perf_counter() - started
            if len(futures) == 1:
                results = [futures[0].result()]
            else:
                errors = [str(future.exception()) for future in futures if future.exception() is not None]
                results = [future.result() if future.exception() is None else None for future in futures]
                # Release the failed tasks' tracebacks before unloading their models.
                futures.clear()
                if errors:
                    self._fallback(f"Parallel tile failed; retrying with one worker: {errors[0]}")
            for coord, prediction in zip(batch, results):
                if prediction is None:
                    prediction = predict(coord, self.models[0])
                inferred += prediction[0] != "skipped_empty"
                yield coord, prediction
            remaining -= len(batch)
            width = len(batch)
            if (not self.serial and width == len(self.models)
                    and all(result[0] != "skipped_empty" for result in results)):
                history = timings.setdefault(width, deque(maxlen=5))
                history.append(elapsed)
                previous = timings.get(width - 1, ())
                if width > 1 and len(history) >= 4 and len(previous) >= 4 and remaining:
                    # Ignore the first wave at a new width and compare recent
                    # prediction time per tile, excluding model startup.
                    current_time = sum(list(history)[-3:])
                    previous_time = sum(list(previous)[-3:])
                    if current_time >= 1 and current_time / width >= previous_time / (width - 1):
                        worker_limit = width - 1
                        self._resize(worker_limit)
                        print("[ACCELERATION] More workers did not improve tile throughput. "
                              "Keeping the faster worker count for this channel.", flush=True)


if __name__ == "__main__":
    import torch

    print(json.dumps(detect_hardware(torch)))
