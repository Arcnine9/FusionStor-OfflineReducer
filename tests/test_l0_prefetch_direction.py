#!/usr/bin/env python3
import re
import subprocess
import tempfile
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
GPG = SRC / "gpg"


class L0PrefetchDirectionTest(unittest.TestCase):
    @unittest.skipUnless(GPG.exists(), "OfflineReducer gpg is not built")
    def test_tensor379_prefetch_is_on_backward_hook(self):
        with tempfile.TemporaryDirectory(dir=Path(__file__).parent) as tmp:
            output = Path(tmp) / "out"
            config = Path(tmp) / "l0.config"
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
migration_policy AscendHook
can_offload_global_weight 0
can_get_unknown_tensor 0
system_latency_us 45
CPU_PCIe_bandwidth_GBps 17.5
CPU_memory_line_GB 128
GPU_memory_size_GB 14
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
extra_wait_budget_ratio 0.0
""", encoding="utf-8")
            with (ROOT / "data/Inception/Inceptionv3.txt").open() as model:
                proc = subprocess.run(
                    [str(GPG), str(config)], cwd=SRC, stdin=model,
                    capture_output=True, text=True, timeout=60,
                )
            self.assertEqual(proc.returncode, 0, proc.stdout + proc.stderr)
            events = (output / "statistics/prefetch.config").read_text(encoding="utf-8")
            pattern = re.compile(r"Issued Time: (\d+) Tensor: (\d+) From: (\w+), To: (\w+)")
            backward_prefetch = []
            for line in events.splitlines():
                time, tensor_id, source, target = pattern.match(line).groups()
                if (source, target) in (("In_cpu", "In_gpu"), ("In_ssd", "In_gpu")):
                    self.assertGreater(int(time), 313, line)
                    if int(tensor_id) == 379:
                        backward_prefetch.append(int(time))
            # tensor379 regressed L0 NaN: H2D used to be emitted at FWD 252.
            self.assertTrue(backward_prefetch)
            self.assertGreaterEqual(min(backward_prefetch), 314)


if __name__ == "__main__":
    unittest.main()
