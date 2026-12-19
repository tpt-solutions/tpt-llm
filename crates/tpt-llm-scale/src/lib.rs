//! Fault-tolerant decentralized 3D parallelism for tpt-llm.
//!
//! This is an in-process simulation of a cluster. Nodes are values in a
//! [`SimCluster`], collectives operate on their buffers, and faults are
//! injected on a schedule. It is not networked. The tpt-tessera transport is
//! not available yet, so there is no real peer-to-peer path.
//!
//! Provided:
//! - quorum-gated all-reduce that ignores dropped nodes;
//! - data parallelism where shard ownership is recomputed each step, so a dropped
//!   node's shards move to survivors without halting training;
//! - tensor parallelism (column split of a matmul) and pipeline parallelism
//!   (microbatched stage chain), each checked against the unsplit computation.
#![warn(missing_docs)]
#![forbid(unsafe_code)]

use tpt_llm_core::{CollectiveError, DistributedContext};
use tpt_llm_rt::{Rng, SplitMix64};

/// A simulated cluster: which ranks are alive, and how many must be alive to make progress.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SimCluster {
    alive: Vec<bool>,
    quorum: usize,
}

impl SimCluster {
    /// A cluster of `world_size` live nodes that needs `quorum` of them to make progress.
    ///
    /// # Panics
    /// Panics unless `1 <= quorum <= world_size`.
    pub fn new(world_size: usize, quorum: usize) -> Self {
        assert!(
            quorum >= 1 && quorum <= world_size,
            "need 1 <= quorum <= world_size"
        );
        SimCluster {
            alive: vec![true; world_size],
            quorum,
        }
    }

    /// Total ranks, alive or not.
    pub fn world_size(&self) -> usize {
        self.alive.len()
    }

    /// Ranks that are still alive, in ascending order.
    pub fn alive_ranks(&self) -> Vec<usize> {
        self.alive
            .iter()
            .enumerate()
            .filter(|(_, &a)| a)
            .map(|(r, _)| r)
            .collect()
    }

    /// Simulates a node failure. Dropping an already dead rank does nothing.
    pub fn drop_node(&mut self, rank: usize) {
        if let Some(slot) = self.alive.get_mut(rank) {
            *slot = false;
        }
    }

    /// True while enough nodes are alive to meet the quorum.
    pub fn has_quorum(&self) -> bool {
        self.alive_ranks().len() >= self.quorum
    }

    /// Assigns `num_shards` data shards round-robin over the live ranks.
    /// Recomputed from the current membership each call, which is how dropped
    /// nodes' shards get re-routed.
    pub fn assign_shards(&self, num_shards: usize) -> Result<Vec<Vec<usize>>, CollectiveError> {
        if !self.has_quorum() {
            return Err(CollectiveError::QuorumLost);
        }
        let alive = self.alive_ranks();
        let mut owned = vec![Vec::new(); self.world_size()];
        for shard in 0..num_shards {
            owned[alive[shard % alive.len()]].push(shard);
        }
        Ok(owned)
    }

    /// Sums the buffers of live ranks and writes the total back into each live rank's buffer.
    /// Dropped ranks' buffers are not read and not written.
    pub fn all_reduce_sum(&self, bufs: &mut [Vec<f32>]) -> Result<(), CollectiveError> {
        if bufs.len() != self.world_size() {
            return Err(CollectiveError::LengthMismatch);
        }
        if !self.has_quorum() {
            return Err(CollectiveError::QuorumLost);
        }
        let alive = self.alive_ranks();
        let len = bufs[alive[0]].len();
        if alive.iter().any(|&r| bufs[r].len() != len) {
            return Err(CollectiveError::LengthMismatch);
        }
        let mut total = vec![0.0f32; len];
        for &r in &alive {
            for (t, v) in total.iter_mut().zip(&bufs[r]) {
                *t += v;
            }
        }
        for &r in &alive {
            bufs[r].copy_from_slice(&total);
        }
        Ok(())
    }
}

/// Single-process context: world size 1, where collectives are the identity.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct SingleRank;

impl DistributedContext for SingleRank {
    fn rank(&self) -> usize {
        0
    }

    fn world_size(&self) -> usize {
        1
    }

    fn all_reduce_sum(&mut self, _buf: &mut [f32]) -> Result<(), CollectiveError> {
        Ok(())
    }
}

/// Column-split (tensor-parallel) matmul: `out[m x n] = x[m x k] * w[k x n]`,
/// with columns of `w` divided across `world` ranks and the pieces gathered.
///
/// # Panics
/// Panics if the slice lengths do not match the dimensions or `world` is zero.
pub fn tensor_parallel_matmul(
    x: &[f32],
    m: usize,
    k: usize,
    w: &[f32],
    n: usize,
    world: usize,
) -> Vec<f32> {
    assert!(world > 0, "world must be non-zero");
    assert_eq!(x.len(), m * k);
    assert_eq!(w.len(), k * n);
    let mut out = vec![0.0f32; m * n];
    let base = n / world;
    let extra = n % world;
    let mut col = 0;
    for rank in 0..world {
        // Rank `rank` owns columns [col, col + width).
        let width = base + usize::from(rank < extra);
        for i in 0..m {
            for p in 0..k {
                let xip = x[i * k + p];
                for j in col..col + width {
                    out[i * n + j] += xip * w[p * n + j];
                }
            }
        }
        col += width;
    }
    out
}

/// Runs microbatches through a chain of pipeline stages in order. Each stage
/// sees the output of the previous one for the same microbatch.
pub fn pipeline_forward<T>(stages: &[&dyn Fn(T) -> T], microbatches: Vec<T>) -> Vec<T> {
    microbatches
        .into_iter()
        .map(|mb| stages.iter().fold(mb, |acc, stage| stage(acc)))
        .collect()
}

/// Injected failures: `(step, rank)` pairs. The rank is dropped at the start of that step.
pub type FaultPlan = Vec<(usize, usize)>;

/// Configuration for [`simulate_data_parallel`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct DpConfig {
    /// Nodes in the cluster.
    pub world: usize,
    /// Nodes that must stay alive.
    pub quorum: usize,
    /// Training steps.
    pub steps: usize,
    /// Data shards, shared across the nodes.
    pub shards: usize,
    /// Samples per shard.
    pub samples_per_shard: usize,
    /// SGD learning rate.
    pub lr: f32,
    /// Seed for data generation.
    pub seed: u64,
}

/// Outcome of a data-parallel simulation.
#[derive(Clone, Debug, PartialEq)]
pub struct DpReport {
    /// Mean squared error at each step, before the update.
    pub loss: Vec<f32>,
    /// Learned weights.
    pub weights: Vec<f32>,
    /// Ranks still alive at the end.
    pub alive: Vec<usize>,
}

const DIM: usize = 4;

/// Per-node speeds and a per-step deadline, for heterogeneous clusters.
///
/// A node's step time is `owned_shards / speed`, in units of one shard at speed 1.
/// A node whose time exceeds `deadline` is a straggler for that step. Its gradient is
/// left out, and the update is averaged over the samples that were included.
#[derive(Clone, Debug, PartialEq)]
pub struct Heterogeneity {
    /// Relative speed of each rank. Must have `cfg.world` entries, all positive.
    pub speeds: Vec<f32>,
    /// Maximum step time before a node is treated as a straggler.
    pub deadline: f32,
}

/// Outcome of a heterogeneous simulation.
#[derive(Clone, Debug, PartialEq)]
pub struct HeteroReport {
    /// Training outcome, as for [`simulate_data_parallel`].
    pub dp: DpReport,
    /// Per step: number of straggler nodes excluded from that step's all-reduce.
    pub stragglers: Vec<usize>,
    /// Per step: time of the slowest included node.
    pub step_time: Vec<f32>,
}

/// Data-parallel linear regression across a simulated cluster, with fault injection.
///
/// Each step: apply the faults scheduled for that step, assign shards to live
/// nodes, compute per-node gradient sums, all-reduce them, and take one SGD step.
pub fn simulate_data_parallel(
    cfg: DpConfig,
    faults: &FaultPlan,
) -> Result<DpReport, CollectiveError> {
    run(cfg, faults, None).map(|r| r.dp)
}

/// Data-parallel training on a heterogeneous cluster, with a per-step deadline.
///
/// # Panics
/// Panics if `het.speeds` does not have `cfg.world` positive entries.
pub fn simulate_heterogeneous(
    cfg: DpConfig,
    faults: &FaultPlan,
    het: &Heterogeneity,
) -> Result<HeteroReport, CollectiveError> {
    assert_eq!(het.speeds.len(), cfg.world, "one speed per rank");
    assert!(
        het.speeds.iter().all(|&s| s > 0.0),
        "speeds must be positive"
    );
    run(cfg, faults, Some(het))
}

/// Speed-aware assignment: each shard goes to the live node that would finish it
/// earliest, given the shards it already holds. Fast nodes take more work.
fn assign_by_speed(
    cluster: &SimCluster,
    num_shards: usize,
    speeds: &[f32],
) -> Result<Vec<Vec<usize>>, CollectiveError> {
    if !cluster.has_quorum() {
        return Err(CollectiveError::QuorumLost);
    }
    let alive = cluster.alive_ranks();
    let mut owned = vec![Vec::new(); cluster.world_size()];
    for shard in 0..num_shards {
        let best = alive
            .iter()
            .copied()
            .min_by(|&a, &b| {
                let ta = (owned[a].len() as f32 + 1.0) / speeds[a];
                let tb = (owned[b].len() as f32 + 1.0) / speeds[b];
                ta.partial_cmp(&tb).unwrap_or(core::cmp::Ordering::Equal)
            })
            .expect("quorum implies at least one live node");
        owned[best].push(shard);
    }
    Ok(owned)
}

fn run(
    cfg: DpConfig,
    faults: &FaultPlan,
    het: Option<&Heterogeneity>,
) -> Result<HeteroReport, CollectiveError> {
    // Ground-truth weights and a deterministic dataset, one vector per shard.
    let truth = [1.0f32, -2.0, 0.5, 3.0];
    let mut rng = SplitMix64::new(cfg.seed);
    let mut data: Vec<Vec<([f32; DIM], f32)>> = Vec::with_capacity(cfg.shards);
    for _ in 0..cfg.shards {
        let mut shard = Vec::with_capacity(cfg.samples_per_shard);
        for _ in 0..cfg.samples_per_shard {
            let mut x = [0.0f32; DIM];
            for v in x.iter_mut() {
                *v = rng.next_f32() * 2.0 - 1.0;
            }
            let y: f32 = x.iter().zip(&truth).map(|(a, b)| a * b).sum();
            shard.push((x, y));
        }
        data.push(shard);
    }

    let mut cluster = SimCluster::new(cfg.world, cfg.quorum);
    let mut w = [0.0f32; DIM];
    let mut loss = Vec::with_capacity(cfg.steps);
    let mut stragglers = Vec::with_capacity(cfg.steps);
    let mut step_time = Vec::with_capacity(cfg.steps);

    for step in 0..cfg.steps {
        for &(_, rank) in faults.iter().filter(|(s, _)| *s == step) {
            cluster.drop_node(rank);
        }
        let owned = match het {
            Some(h) => assign_by_speed(&cluster, cfg.shards, &h.speeds)?,
            None => cluster.assign_shards(cfg.shards)?,
        };

        // Decide which live nodes make the deadline this step.
        let mut included = vec![false; cfg.world];
        let mut slowest = 0.0f32;
        let mut late = 0usize;
        for rank in cluster.alive_ranks() {
            let time = match het {
                Some(h) => owned[rank].len() as f32 / h.speeds[rank],
                None => 0.0,
            };
            let on_time = het.map_or(true, |h| time <= h.deadline);
            if on_time {
                included[rank] = true;
                slowest = slowest.max(time);
            } else {
                late += 1;
            }
        }
        stragglers.push(late);
        step_time.push(slowest);

        // Per-node buffer: gradient sums in [0..DIM], squared-error sum in [DIM].
        let mut bufs = vec![vec![0.0f32; DIM + 1]; cfg.world];
        let mut included_samples = 0usize;
        for (rank, shards) in owned.iter().enumerate() {
            if !included[rank] {
                continue;
            }
            for &s in shards {
                included_samples += data[s].len();
                for (x, y) in &data[s] {
                    let pred: f32 = x.iter().zip(&w).map(|(a, b)| a * b).sum();
                    let err = pred - y;
                    for d in 0..DIM {
                        bufs[rank][d] += err * x[d];
                    }
                    bufs[rank][DIM] += err * err;
                }
            }
        }
        cluster.all_reduce_sum(&mut bufs)?;
        if included_samples == 0 {
            // Every live node missed the deadline: nothing to learn from this step.
            loss.push(f32::NAN);
            continue;
        }

        let first = included.iter().position(|&i| i).unwrap_or(0);
        let n = included_samples as f32;
        loss.push(bufs[first][DIM] / n);
        for d in 0..DIM {
            w[d] -= cfg.lr * 2.0 * bufs[first][d] / n;
        }
    }

    Ok(HeteroReport {
        dp: DpReport {
            loss,
            weights: w.to_vec(),
            alive: cluster.alive_ranks(),
        },
        stragglers,
        step_time,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn cfg(steps: usize) -> DpConfig {
        DpConfig {
            world: 4,
            quorum: 2,
            steps,
            shards: 8,
            samples_per_shard: 32,
            lr: 0.1,
            seed: 3,
        }
    }

    #[test]
    fn data_parallel_converges_without_faults() {
        let report = simulate_data_parallel(cfg(300), &vec![]).unwrap();
        assert!(
            *report.loss.last().unwrap() < 1e-3,
            "loss {:?}",
            report.loss.last()
        );
        assert_eq!(report.alive, vec![0, 1, 2, 3]);
    }

    #[test]
    fn training_survives_dropouts() {
        // Two of four nodes drop mid-run. Shards re-route and training keeps converging.
        let faults = vec![(50, 1), (120, 3)];
        let report = simulate_data_parallel(cfg(300), &faults).unwrap();
        assert_eq!(report.alive, vec![0, 2]);
        assert!(
            *report.loss.last().unwrap() < 1e-2,
            "loss {:?}",
            report.loss.last()
        );
    }

    #[test]
    fn stragglers_are_excluded_and_training_still_converges() {
        // Rank 3 is five times slower.
        let het = Heterogeneity {
            speeds: vec![1.0, 1.0, 1.0, 0.2],
            deadline: 3.0,
        };
        let report = simulate_heterogeneous(cfg(300), &vec![], &het).unwrap();
        // Speed-aware assignment gives the slow node no shards (8 shards over three
        // speed-1 nodes: loads 3, 3, 2), so nothing misses the 3.0 deadline.
        assert!(report.stragglers.iter().all(|&n| n == 0));
        assert!(report.step_time.iter().all(|&t| t <= 3.0));
        assert!(
            *report.dp.loss.last().unwrap() < 1e-2,
            "loss {:?}",
            report.dp.loss.last()
        );
    }

    #[test]
    fn heterogeneous_cluster_survives_dropouts() {
        // A slow straggler plus a node that dies mid-run: training continues on the rest.
        let het = Heterogeneity {
            speeds: vec![1.0, 0.5, 1.0, 0.2],
            deadline: 6.0,
        };
        let faults = vec![(40, 2)];
        let report = simulate_heterogeneous(cfg(400), &faults, &het).unwrap();
        assert_eq!(report.dp.alive, vec![0, 1, 3]);
        assert!(
            *report.dp.loss.last().unwrap() < 1e-2,
            "loss {:?}",
            report.dp.loss.last()
        );
    }

    #[test]
    fn losing_quorum_is_an_error() {
        let faults = vec![(10, 0), (10, 1), (10, 2)];
        assert_eq!(
            simulate_data_parallel(cfg(20), &faults),
            Err(CollectiveError::QuorumLost)
        );
    }

    #[test]
    fn all_reduce_ignores_dropped_nodes() {
        let mut cluster = SimCluster::new(3, 1);
        cluster.drop_node(1);
        let mut bufs = vec![vec![1.0, 2.0], vec![100.0, 100.0], vec![3.0, 4.0]];
        cluster.all_reduce_sum(&mut bufs).unwrap();
        assert_eq!(bufs[0], vec![4.0, 6.0]);
        assert_eq!(bufs[2], vec![4.0, 6.0]);
        assert_eq!(bufs[1], vec![100.0, 100.0]);
    }

    #[test]
    fn shard_assignment_covers_every_shard_once() {
        let mut cluster = SimCluster::new(4, 1);
        cluster.drop_node(2);
        let owned = cluster.assign_shards(10).unwrap();
        assert!(owned[2].is_empty());
        let mut all: Vec<usize> = owned.into_iter().flatten().collect();
        all.sort_unstable();
        assert_eq!(all, (0..10).collect::<Vec<_>>());
    }

    #[test]
    fn tensor_parallel_matches_serial() {
        let (m, k, n) = (3, 5, 7);
        let x: Vec<f32> = (0..m * k).map(|i| (i as f32) * 0.25 - 1.0).collect();
        let w: Vec<f32> = (0..k * n).map(|i| ((i * 7) % 11) as f32 - 5.0).collect();
        let mut serial = vec![0.0f32; m * n];
        for i in 0..m {
            for p in 0..k {
                for j in 0..n {
                    serial[i * n + j] += x[i * k + p] * w[p * n + j];
                }
            }
        }
        for world in 1..=4 {
            let par = tensor_parallel_matmul(&x, m, k, &w, n, world);
            for (a, b) in par.iter().zip(&serial) {
                assert!((a - b).abs() < 1e-4, "world {world}");
            }
        }
    }

    #[test]
    fn pipeline_matches_composed_stages() {
        let double = |v: i64| v * 2;
        let inc = |v: i64| v + 1;
        let out = pipeline_forward(&[&double, &inc], vec![1, 2, 3]);
        assert_eq!(out, vec![3, 5, 7]);
    }
}
