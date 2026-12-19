# tpt-llm-scale

Fault-tolerant, decentralised 3D parallelism for [tpt-llm](../../README.md), currently as an **in-process simulation**. Nodes are values in a `SimCluster`, collectives operate on their buffers, and faults are injected on a schedule.

Part of the tpt-llm workspace. Status: early. Nothing here is networked. The tpt-tessera transport was dropped: its public trait is a photonics layer, not peer-to-peer networking.

## What it provides

- **Quorum-gated all-reduce**: `SimCluster::all_reduce_sum` ignores dropped nodes and proceeds only when `has_quorum` holds.
- **Data parallelism**: `assign_shards` recomputes shard ownership each step. When a node is dropped its shards move to the survivors, and training does not halt.
- **Tensor parallelism**: `tensor_parallel_matmul`, a column split of a matmul.
- **Pipeline parallelism**: `pipeline_forward`, a microbatched chain of stages.
- **Simulations**: `simulate_data_parallel` (with a `DpConfig` and `FaultPlan`) and `simulate_heterogeneous` (with `Heterogeneity`), which models per-node speeds, a per-step deadline, straggler exclusion, and speed-aware shard assignment.

Tensor and pipeline parallelism are each checked against the unsplit computation.

## Usage

The CLI exposes the data-parallel simulation:

```sh
cargo run -p tpt-llm --release -- scale simulate --world 4 --quorum 3 --steps 20 --drop 5:2
```

`--drop STEP:RANK` schedules a node dropout. The flag can be repeated.

From Rust:

```rust
use tpt_llm_scale::SimCluster;

let cluster = SimCluster::new(4, 3); // world size, quorum
assert!(cluster.has_quorum());
```

## Limitations

- In-process only. There is no real peer-to-peer path.
- Heterogeneity and deadlines are simulated, not measured on hardware.

## Features

None. Depends on `tpt-llm-core` and `tpt-llm-rt`.

## Related crates

- [tpt-llm-core](../tpt-llm-core/README.md): the `DistributedContext` and collective-error types this crate is designed around.
- [tpt-llm-rt](../tpt-llm-rt/README.md): the RNG used for simulated faults and speeds.

## Licence

Dual-licensed under [MIT](../../LICENSE-MIT) or [Apache-2.0](../../LICENSE-APACHE), at your option.
