#!/usr/bin/env python3
import re
import subprocess
import tempfile
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
GPG = SRC / "gpg"


class L2ScheduleTest(unittest.TestCase):
    @unittest.skipUnless(GPG.exists(), "OfflineReducer gpg is not built")
    def test_l2_uses_bounded_cpu_wait_and_emits_ordered_events(self):
        with tempfile.TemporaryDirectory(dir=Path(__file__).parent) as tmp:
            output = Path(tmp) / "out"
            config = Path(tmp) / "l2.config"
            config.write_text(f"""output_folder {output}
output_override 1
is_simulation 1
batch_size 128
input_H 299
input_W 299
num_threads 128
is_inception 1
nn_model_input_file {ROOT / 'data/Inception/Inceptionv3.txt'}
hook_profiling_file {ROOT.parent / 'OnlineTrainer/pre_profiling/hook_profiling.txt'}
use_hook_profiling 1
stat_output_file sim_result
is_UVM 1
use_prefetch 1
enable_ssd_path 0
eviction_policy LRU
migration_policy L2
can_offload_global_weight 0
can_get_unknown_tensor 0
system_latency_us 45
CPU_PCIe_bandwidth_GBps 17.5
CPU_memory_line_GB 128
GPU_memory_size_GB 10
GPU_frequency_GHz 1.0
GPU_PCIe_bandwidth_GBps 17.5
GPU_malloc_uspB 0.0000005
GPU_free_uspB 0
SSD_PCIe_bandwidth_GBps 3.2
SSD_read_latency_us 12
SSD_write_latency_us 16
SSD_latency_us 20
PCIe_latency_us 3
PCIe_batch_size_page 64
delta_parameter 1
extra_wait_budget_ratio 0.05
""", encoding="utf-8")
            with (ROOT / "data/Inception/Inceptionv3.txt").open() as model:
                proc = subprocess.run(
                    [str(GPG), str(config)], cwd=SRC, stdin=model,
                    capture_output=True, text=True, timeout=60,
                )
            self.assertEqual(proc.returncode, 0, proc.stdout + proc.stderr)

            stats = (output / "statistics/mem_estimate.config").read_text(encoding="utf-8")
            match = re.search(
                r"\[L2-SUMMARY\] estimated_stall_us=([0-9.eE+-]+) budget_us=([0-9.eE+-]+)",
                stats,
            )
            self.assertIsNotNone(match)
            stall, budget = map(float, match.groups())
            self.assertGreater(stall, 0.0)
            self.assertLessEqual(stall, budget + 1e-3)

            events = (output / "statistics/prefetch.config").read_text(encoding="utf-8")
            self.assertNotIn("In_ssd", events)
            self.assertIn("In_cpu", events)
            # Every migrated tensor must preserve the full CPU lifecycle.
            phases = {
                ("Not_Known", "In_gpu"): 0,
                ("In_gpu", "In_cpu"): 1,
                ("In_cpu", "In_cpu"): 2,
                ("In_cpu", "In_gpu"): 3,
                ("In_gpu", "In_gpu"): 4,
                ("In_gpu", "Not_present"): 5,
            }
            lifecycles = {}
            pattern = re.compile(r"Issued Time: (\d+) Tensor: (\d+) From: (\w+), To: (\w+)")
            for line in events.splitlines():
                match = pattern.match(line)
                self.assertIsNotNone(match, line)
                time, tensor_id, source, target = match.groups()
                lifecycles.setdefault(int(tensor_id), []).append(
                    (int(time), phases[(source, target)])
                )
            complete = 0
            for lifecycle in lifecycles.values():
                self.assertEqual(lifecycle, sorted(lifecycle))
                if len(lifecycle) in (5, 6):
                    self.assertEqual([phase for _, phase in lifecycle[:5]], [0, 1, 2, 3, 4])
                    if len(lifecycle) == 6:
                        self.assertEqual(lifecycle[5][1], 5)
                    complete += 1
            self.assertGreater(complete, 0)


if __name__ == "__main__":
    unittest.main()
