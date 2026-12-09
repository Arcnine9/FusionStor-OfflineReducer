# L2 自适应 NPU-CPU 迁移策略

L2 在 L0（`AscendHook`，只选择能被计算完全覆盖的迁移）和 L1（`UNLIMITED`，
不考虑同步开销地尽量迁移）之间做显存/性能折中。

## 算法

每次选择候选前，调度器根据当前显存曲线、已占用 PCIe 带宽和剩余等待预算重新
评估所有未处理区间：

1. **L0 兼容候选优先**：满足原有安全时间和带宽条件的迁移保持零同步等待，
   并沿用 L0 的超阈值显存收益排序；
2. **有界等待候选**：若阈值仍未满足，D2H 在下一 hook 等待并释放，H2D 选择
   理想预取点；分别估算 D2H/H2D 的链路排队和传输缺口，合计为该候选的同步
   等待时间；
3. **收益/等待比择优**：有等待候选按“超阈值显存面积（byte·us）/等待时间”
   排序，只有预计等待不超过剩余预算才可选；
4. **预算硬约束**：所有已选候选的估算等待之和不超过
   `extra_wait_budget_ratio × 整次迭代计算时间`。达到显存阈值或无可行候选时停止。

L2 当前只生成 NPU↔CPU 事件，即使配置 `enable_ssd_path 1` 也不会选择 SSD。
旧版二次预取回移只检查单个 hook，可能把其他 hook 推过阈值，因此 L2 保留已经
计分的预取点，不再执行该回移。

## 配置

```text
migration_policy        L2
extra_wait_budget_ratio 0.05
enable_ssd_path         0
```

`ADAPTIVE` 是 `L2` 的别名。比例为 0 时只接受零等待方案；比例 0.05 表示最多
允许增加基线迭代时间的 5%。预算是**调度模型估算值**，真实性能仍需通过
OnlineTrainer 的逐步指标验证。

## 输出与验证

`statistics/mem_estimate.config` 包含：

```text
[L2] tensor=... estimated_stall_ms=... remaining_budget_ms=...
[L2-SUMMARY] estimated_stall_us=... budget_us=... max_single_stall_us=... ...
```

`statistics/prefetch.config` 在原有事件之外，新增 `In_gpu -> Not_present` 的
末次消费释放事件，使在线显存曲线与离线生命周期一致。

## 预取方向约束（所有策略）

反向消费者的预取必须落在反向 hook。`clamp_prefetch_to_backward()` 将
`original_prefetch_index` 下限设为 `N+2`，因为实际 H2D 在
`original_prefetch_index-1` 发起；二次预取回移也遵守该下界。前向复用则保留
FWD H2D，由 OnlineTrainer 的 pre-forward launch/wait 执行。
`tests/test_l0_prefetch_direction.py` 覆盖 tensor379 的 L0 NaN 回归。

```bash
cd OfflineReducer
make -C src -j4
/usr/bin/python tests/test_l2_schedule.py
```

测试覆盖：低阈值下确实使用等待预算、累计等待不越界、只走 CPU 路径，以及每个
迁移张量的 `extract → d2h → wait_d2h → h2d → wait_h2d → release` 顺序。

若给定预算不足以达到目标阈值，`peak_bytes` 会高于 `target_bytes`；这表示该
显存/延迟组合不可行，应提高等待预算或显存阈值，而不是把未达标方案当成最优解。
