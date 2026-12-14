"""Check resource admission, safe retry, and deterministic tile assembly."""

import itertools
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import numpy as np

from cellmatchr.segmentation_acceleration import (
    AccelerationLimits, AdaptiveTileWorkers, GIB, ResourceMonitor, Usage, _metal_gpu_name,
    detect_hardware, hardware_summary,
)


class AccelerationTests(unittest.TestCase):
    def test_single_metal_adapter_does_not_require_metal_version_metadata(self):
        report = '{"SPDisplaysDataType": [{"sppci_model": "Apple M5 Max"}]}'
        with patch("cellmatchr.segmentation_acceleration.subprocess.check_output", return_value=report):
            self.assertEqual(_metal_gpu_name(), "Apple M5 Max")

    def test_detected_cuda_hardware_shows_ram_and_physical_vram(self):
        torch = SimpleNamespace(cuda=SimpleNamespace(
            is_available=lambda: True, get_device_name=lambda: "Test CUDA GPU",
            mem_get_info=lambda: (19 * GIB, 24 * GIB),
        ))
        with (
            patch("psutil.virtual_memory", return_value=SimpleNamespace(total=64 * GIB, available=40 * GIB)),
            patch("psutil.cpu_count", return_value=24),
            patch("cellmatchr.segmentation_acceleration._cpu_model_name", return_value="Test CPU"),
        ):
            cpu, ram, gpu, memory = hardware_summary(detect_hardware(torch))
        self.assertEqual(cpu, "Test CPU · 24 logical cores")
        self.assertEqual(ram, "40.0 GiB available of 64.0 GiB")
        self.assertEqual(gpu, "Test CUDA GPU · CUDA")
        self.assertEqual(memory, "19.0 GiB free of 24.0 GiB VRAM")

    def test_detected_metal_budget_is_labeled_as_shared_memory(self):
        torch = SimpleNamespace(
            cuda=SimpleNamespace(is_available=lambda: False),
            backends=SimpleNamespace(mps=SimpleNamespace(is_available=lambda: True)),
            mps=SimpleNamespace(recommended_max_memory=lambda: 27 * GIB),
        )
        with (
            patch("psutil.virtual_memory", return_value=SimpleNamespace(total=32 * GIB, available=16 * GIB)),
            patch("cellmatchr.segmentation_acceleration._cpu_model_name", return_value="Test CPU"),
            patch("cellmatchr.segmentation_acceleration._metal_gpu_name", return_value="Test Apple GPU"),
        ):
            _, ram, gpu, memory = hardware_summary(detect_hardware(torch))
            torch.backends.mps.is_available = lambda: False
            _, _, cpu_mode, cpu_memory = hardware_summary(detect_hardware(torch))
        self.assertEqual(ram, "16.0 GiB available of 32.0 GiB")
        self.assertEqual(gpu, "Test Apple GPU · Metal")
        self.assertEqual(memory, "Shares system RAM · 27.0 GiB recommended budget")
        self.assertEqual(cpu_mode, "CPU mode")
        self.assertEqual(cpu_memory, "Unavailable in CPU mode")

    def test_off_by_default_and_invalid_limits(self):
        self.assertIsNone(AccelerationLimits.from_config({"seg_acceleration_cpu_percent": "invalid"}))
        config = {"seg_dynamic_acceleration": True, "seg_acceleration_cpu_percent": "72.5",
                  "seg_acceleration_ram_gib": "30"}
        self.assertEqual(AccelerationLimits.from_config(config), AccelerationLimits(72.5, 30 * GIB, None))
        with self.assertRaisesRegex(ValueError, "GPU memory limit"):
            AccelerationLimits.from_config(dict(config, seg_acceleration_gpu_gib="nan"))

    def test_discrete_and_unified_memory_budgets(self):
        limits = AccelerationLimits(85, 24 * GIB, 9 * GIB)
        torch = SimpleNamespace(
            cuda=SimpleNamespace(mem_get_info=lambda: (10 * GIB, 16 * GIB)),
            mps=SimpleNamespace(recommended_max_memory=lambda: 12 * GIB,
                                driver_allocated_memory=lambda: 4 * GIB),
        )
        ram = SimpleNamespace(total=24 * GIB, available=2 * GIB)
        with patch("psutil.virtual_memory", return_value=ram):
            discrete = ResourceMonitor(limits, "cuda", torch).sample()
            unified = ResourceMonitor(limits, "mps", torch).sample()
            cpu = ResourceMonitor(limits, "cpu", torch).sample()
        self.assertEqual((discrete.gpu, discrete.gpu_available), (6 * GIB, 3 * GIB))
        self.assertEqual((unified.gpu, unified.gpu_available), (4 * GIB, 2 * GIB))
        self.assertEqual((cpu.gpu, cpu.gpu_available), (0, 0))

    def run_tiles(self, loads, predict, *, logical_cpus=8, tiles=16):
        limits = AccelerationLimits(85, None, None)
        monitor = SimpleNamespace(device="cuda", limits=limits, logical_cpus=logical_cpus,
                                  sample=Mock(side_effect=loads))
        baseline = Usage(10, 5 * GIB, 25 * GIB, 28 * GIB, 1 * GIB, 20 * GIB)
        stopped = []
        created = Mock()
        ids = itertools.count(1)

        def start(stack):
            worker = next(ids)
            created(worker)
            stack.callback(stopped.append, worker)
            return worker

        with patch("cellmatchr.segmentation_acceleration.monotonic", side_effect=itertools.count(0, 3)):
            with AdaptiveTileWorkers(monitor, baseline, 0, start, lambda: None) as pool:
                results = list(pool.map_ordered(predict, list(range(tiles))))
        self.assertEqual([index for index, _ in results], list(range(tiles)))
        self.assertEqual(len(stopped), created.call_count)
        return [result for _, result in results], created.call_count

    def test_sustained_headroom_adds_workers_and_pressure_removes_them(self):
        idle = Usage(25, 7 * GIB, 23 * GIB, 28 * GIB, 3 * GIB, 16 * GIB)
        busy = Usage(93, 7 * GIB, 23 * GIB, 28 * GIB, 3 * GIB, 16 * GIB)
        results, count = self.run_tiles(itertools.chain([idle] * 7, itertools.repeat(busy)),
                                        lambda coord, worker: ("predicted", worker))
        self.assertEqual(count, 1)
        self.assertEqual(results[:4], [("predicted", 0)] * 4)
        self.assertIn(("predicted", 1), results)
        self.assertEqual(results[-1], ("predicted", 0))

    def test_low_headroom_keeps_one_worker(self):
        limited = Usage(20, 7 * GIB, 23 * GIB, 28 * GIB, 3 * GIB, 200_000_000)
        results, count = self.run_tiles(itertools.repeat(limited), lambda coord, worker: ("predicted", worker))
        self.assertEqual(count, 0)
        self.assertEqual(set(results), {("predicted", 0)})

    def test_parallel_failure_retries_the_failed_tile_only(self):
        idle = Usage(20, 7 * GIB, 23 * GIB, 28 * GIB, 3 * GIB, 16 * GIB)
        attempted = []

        def predict(coord, worker):
            attempted.append((coord, worker))
            if worker:
                raise RuntimeError("out of device memory")
            return "predicted", coord

        results, count = self.run_tiles(itertools.repeat(idle), predict)
        self.assertEqual(count, 1)
        self.assertEqual([result[1] for result in results], list(range(16)))
        self.assertEqual(len(attempted), 17)

    def test_extra_worker_is_released_when_throughput_drops(self):
        idle = Usage(20, 7 * GIB, 23 * GIB, 28 * GIB, 3 * GIB, 16 * GIB)
        durations = itertools.chain([.2] * 4, [.55] * 4, itertools.repeat(.2))
        clock = itertools.chain.from_iterable((0, duration) for duration in durations)
        with patch("cellmatchr.segmentation_acceleration.perf_counter", side_effect=clock):
            results, count = self.run_tiles(itertools.repeat(idle),
                                            lambda coord, worker: ("predicted", worker),
                                            logical_cpus=2, tiles=22)
        self.assertEqual(count, 1)
        self.assertIn(("predicted", 1), results)
        self.assertEqual(results[12:], [("predicted", 0)] * 10)

    def test_parallel_tile_masks_match_serial_stitching(self):
        from cellmatchr import segmentation as seg

        class Model:
            def eval(self, pixels, **_):
                from scipy.ndimage import label

                return (label(pixels > 10)[0],)

        cells = np.zeros((200, 300), dtype=np.uint16)
        cells[25:37, 48:66] = 100
        cells[75:94, 125:160] = 100
        cells[155:177, 240:280] = 100
        model = Model()
        models = (None, None, model, None, None)
        idle = Usage(20, 2 * GIB, 20 * GIB, 22 * GIB)
        monitor = SimpleNamespace(device="cpu", limits=AccelerationLimits(85, None, None), logical_cpus=8,
                                  sample=lambda: idle)
        with patch.multiple(seg, PREPROCESS_MODE="native", MIN_OBJECT_SIZE=1,
                            MAX_OBJECT_SIZE=0, RAW_MEAN_MIN=0, SKIP_EMPTY_TILES=False):
            expected = seg.segment_by_tiling(None, None, cells, (64, 64), (8, 8), 2,
                                           cellpose_model=model)
            with patch("cellmatchr.segmentation_acceleration.monotonic", side_effect=itertools.count(0, 3)):
                start = Mock(side_effect=lambda _: (None, None, Model(), None, None))
                with AdaptiveTileWorkers(monitor, idle, models, start, lambda: None) as pool:
                    result = seg.segment_by_tiling(None, None, cells, (64, 64), (8, 8), 2,
                                                  cellpose_model=model, acceleration=pool)
                self.assertGreater(start.call_count, 0)
        np.testing.assert_array_equal(result, expected)


if __name__ == "__main__":
    unittest.main()
