use crate::domain::DomainError;
use crate::rng::SplitMix64;

/// Configuration for the deterministic Isolation Forest anomaly detector.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct IsolationForestConfig {
    pub n_trees: usize,
    pub sample_size: usize,
    pub seed: u64,
}

impl Default for IsolationForestConfig {
    fn default() -> Self {
        Self {
            n_trees: 100,
            sample_size: 256,
            seed: 42,
        }
    }
}

impl IsolationForestConfig {
    pub fn validate(&self) -> Result<(), DomainError> {
        if self.n_trees == 0 {
            return Err(DomainError::InvalidParameter {
                name: "n_trees",
                reason: "must be > 0",
            });
        }
        if self.sample_size == 0 {
            return Err(DomainError::InvalidParameter {
                name: "sample_size",
                reason: "must be > 0",
            });
        }
        Ok(())
    }
}

/// Average path length of an unsuccessful search in a BST of size `n`.
pub fn avg_path_length(n: usize) -> f64 {
    const EULER_MASCHERONI: f64 = 0.577_215_664_901_532_9;
    const EXACT_HARMONIC_CUTOFF: usize = 10_000;

    if n <= 1 {
        0.0
    } else if n == 2 {
        1.0
    } else {
        let harmonic: f64 = if n <= EXACT_HARMONIC_CUTOFF {
            (1..n).map(|i| 1.0 / (i as f64)).sum()
        } else {
            let nm1 = (n - 1) as f64;
            nm1.ln() + EULER_MASCHERONI + 1.0 / (2.0 * nm1)
        };
        let nf = n as f64;
        2.0 * harmonic - (2.0 * (nf - 1.0) / nf)
    }
}

/// Compact pooled node stored contiguously inside `IsolationForest::nodes`.
#[derive(Debug, Clone, Copy)]
struct IsoNode {
    split_val: f64,
    split_feat: u32,
    left: u32,
    right: u32,
    size: u32,
    is_leaf: bool,
}

impl IsoNode {
    fn leaf(size: usize) -> Result<Self, DomainError> {
        let size_u32 = u32::try_from(size).map_err(|_| DomainError::InvalidParameter {
            name: "sample_size",
            reason: "leaf size exceeds u32 arena limit",
        })?;
        Ok(Self {
            split_val: 0.0,
            split_feat: 0,
            left: 0,
            right: 0,
            size: size_u32,
            is_leaf: true,
        })
    }

    fn internal(
        split_feat: usize,
        split_val: f64,
        left: u32,
        right: u32,
    ) -> Result<Self, DomainError> {
        let feat_u32 = u32::try_from(split_feat).map_err(|_| DomainError::InvalidParameter {
            name: "n_features",
            reason: "feature index exceeds u32 arena limit",
        })?;
        Ok(Self {
            split_val,
            split_feat: feat_u32,
            left,
            right,
            size: 0,
            is_leaf: false,
        })
    }
}

/// Deterministic Isolation Forest model backed by a contiguous pooled node arena.
#[derive(Debug, Clone)]
pub struct IsolationForest {
    n_features: usize,
    effective_sample_size: usize,
    norm_factor: f64,
    nodes: Vec<IsoNode>,
    tree_roots: Vec<u32>,
}

impl IsolationForest {
    pub fn fit(data: &[Vec<f64>], config: &IsolationForestConfig) -> Result<Self, DomainError> {
        config.validate()?;
        if data.is_empty() {
            return Err(DomainError::EmptyInput("isolation forest training data"));
        }
        let n_features = data[0].len();
        if n_features == 0 {
            return Err(DomainError::InvalidParameter {
                name: "n_features",
                reason: "feature vectors must not be empty",
            });
        }
        if u32::try_from(n_features).is_err() {
            return Err(DomainError::InvalidParameter {
                name: "n_features",
                reason: "feature count exceeds u32 arena limit",
            });
        }
        for row in data {
            if row.len() != n_features {
                return Err(DomainError::InvalidParameter {
                    name: "n_features",
                    reason: "all feature vectors must share the same length",
                });
            }
            for &val in row {
                if !val.is_finite() {
                    return Err(DomainError::NonFiniteValue {
                        field: "feature",
                        value: val,
                    });
                }
            }
        }

        let effective_sample_size = config.sample_size.min(data.len());
        let height_limit = if effective_sample_size <= 1 {
            0
        } else {
            (effective_sample_size as f64).log2().ceil() as usize
        };
        let norm_factor = avg_path_length(effective_sample_size);

        if (config.n_trees as u128) > (u32::MAX as u128) + 1 {
            return Err(DomainError::InvalidParameter {
                name: "n_trees",
                reason: "requested tree count exceeds u32 arena node address space",
            });
        }

        let mut tree_roots = Vec::new();
        tree_roots.try_reserve_exact(config.n_trees).map_err(|_| {
            DomainError::InvalidParameter {
                name: "n_trees",
                reason: "requested tree count exceeds allocatable capacity",
            }
        })?;

        let est_nodes = config
            .n_trees
            .checked_mul(effective_sample_size.saturating_mul(2))
            .ok_or(DomainError::InvalidParameter {
                name: "n_trees",
                reason: "arena node count overflow",
            })?;
        let mut nodes = Vec::new();
        nodes
            .try_reserve_exact(est_nodes.min(config.n_trees.saturating_mul(64)))
            .map_err(|_| DomainError::InvalidParameter {
                name: "n_trees",
                reason: "arena capacity exceeds allocatable memory",
            })?;

        let mut rng = SplitMix64::new(config.seed);
        let mut all_indices: Vec<usize> = (0..data.len()).collect();

        for _ in 0..config.n_trees {
            // Partial Fisher-Yates draws `effective_sample_size` unique indices deterministically.
            for i in 0..effective_sample_size {
                let remaining = all_indices.len() - i;
                let j = i + rng.next_usize_bounded(remaining);
                all_indices.swap(i, j);
            }
            let sample = &all_indices[..effective_sample_size];
            let root = build_node(
                &mut nodes,
                data,
                sample,
                n_features,
                0,
                height_limit,
                &mut rng,
            )?;
            tree_roots.push(root);
        }

        Ok(Self {
            n_features,
            effective_sample_size,
            norm_factor,
            nodes,
            tree_roots,
        })
    }

    pub fn tree_count(&self) -> usize {
        self.tree_roots.len()
    }

    pub fn node_count(&self) -> usize {
        self.nodes.len()
    }

    pub fn effective_sample_size(&self) -> usize {
        self.effective_sample_size
    }

    pub fn score(&self, point: &[f64]) -> Result<f64, DomainError> {
        if point.len() != self.n_features {
            return Err(DomainError::InvalidParameter {
                name: "point",
                reason: "point length does not match fitted feature dimension",
            });
        }
        for &val in point {
            if !val.is_finite() {
                return Err(DomainError::NonFiniteValue {
                    field: "point",
                    value: val,
                });
            }
        }
        if self.norm_factor <= 0.0 {
            return Ok(0.0);
        }
        let total_path: f64 = self
            .tree_roots
            .iter()
            .map(|&root| path_length(&self.nodes, root, point))
            .sum();
        let mean_path = total_path / (self.tree_roots.len() as f64);
        Ok(2.0_f64.powf(-mean_path / self.norm_factor).clamp(0.0, 1.0))
    }

    pub fn score_batch(&self, points: &[Vec<f64>]) -> Result<Vec<f64>, DomainError> {
        let mut scores = Vec::with_capacity(points.len());
        for pt in points {
            scores.push(self.score(pt)?);
        }
        Ok(scores)
    }
}

fn push_node(nodes: &mut Vec<IsoNode>, node: IsoNode) -> Result<u32, DomainError> {
    let idx = u32::try_from(nodes.len()).map_err(|_| DomainError::InvalidParameter {
        name: "n_trees",
        reason: "arena node index overflow",
    })?;
    nodes
        .try_reserve(1)
        .map_err(|_| DomainError::InvalidParameter {
            name: "n_trees",
            reason: "arena growth allocation failed",
        })?;
    nodes.push(node);
    Ok(idx)
}

fn build_node(
    nodes: &mut Vec<IsoNode>,
    data: &[Vec<f64>],
    indices: &[usize],
    n_features: usize,
    depth: usize,
    height_limit: usize,
    rng: &mut SplitMix64,
) -> Result<u32, DomainError> {
    if depth >= height_limit || indices.len() <= 1 {
        return push_node(nodes, IsoNode::leaf(indices.len())?);
    }

    let mut candidate_feats: Vec<(usize, f64, f64)> = Vec::new();
    for (feat, &first) in data[indices[0]].iter().enumerate().take(n_features) {
        let mut min_v = first;
        let mut max_v = first;
        for &idx in &indices[1..] {
            let v = data[idx][feat];
            if v < min_v {
                min_v = v;
            }
            if v > max_v {
                max_v = v;
            }
        }
        if max_v > min_v {
            candidate_feats.push((feat, min_v, max_v));
        }
    }

    if candidate_feats.is_empty() {
        return push_node(nodes, IsoNode::leaf(indices.len())?);
    }

    let pick = rng.next_usize_bounded(candidate_feats.len());
    let (split_feat, min_v, max_v) = candidate_feats[pick];
    let raw_split = rng.next_f64_range(min_v, max_v);
    let split_val = if raw_split > min_v && raw_split <= max_v {
        raw_split
    } else {
        max_v
    };

    let mut left_idx = Vec::with_capacity(indices.len());
    let mut right_idx = Vec::with_capacity(indices.len());
    for &idx in indices {
        if data[idx][split_feat] < split_val {
            left_idx.push(idx);
        } else {
            right_idx.push(idx);
        }
    }

    if left_idx.is_empty() || right_idx.is_empty() {
        return push_node(nodes, IsoNode::leaf(indices.len())?);
    }

    let left = build_node(
        nodes,
        data,
        &left_idx,
        n_features,
        depth + 1,
        height_limit,
        rng,
    )?;
    let right = build_node(
        nodes,
        data,
        &right_idx,
        n_features,
        depth + 1,
        height_limit,
        rng,
    )?;
    push_node(
        nodes,
        IsoNode::internal(split_feat, split_val, left, right)?,
    )
}

fn path_length(nodes: &[IsoNode], root: u32, point: &[f64]) -> f64 {
    let mut idx = root as usize;
    let mut depth = 0.0_f64;
    loop {
        let node = nodes[idx];
        if node.is_leaf {
            return depth + avg_path_length(node.size as usize);
        }
        depth += 1.0;
        idx = if point[node.split_feat as usize] < node.split_val {
            node.left as usize
        } else {
            node.right as usize
        };
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn outlier_scores_higher_than_inlier() {
        let mut data: Vec<Vec<f64>> = (0..64)
            .map(|i| {
                let t = (i as f64) * 0.05;
                vec![t.sin() * 0.2, t.cos() * 0.2]
            })
            .collect();
        data.push(vec![12.0, -10.0]);
        let cfg = IsolationForestConfig {
            n_trees: 80,
            sample_size: 64,
            seed: 7,
        };
        let forest = IsolationForest::fit(&data, &cfg).unwrap();
        let inlier = forest.score(&[0.0, 0.0]).unwrap();
        let outlier = forest.score(&[12.0, -10.0]).unwrap();
        assert!(outlier > inlier + 0.15, "outlier={outlier} inlier={inlier}");
        assert_eq!(forest.tree_count(), 80);
        assert!(forest.node_count() >= 80);
        assert!(forest.node_count() <= 80 * 2 * 64);
    }

    #[test]
    fn constant_features_and_large_sample_size() {
        let data = vec![vec![3.0, 3.0]; 10];
        let cfg = IsolationForestConfig {
            n_trees: 16,
            sample_size: 256,
            seed: 1,
        };
        let forest = IsolationForest::fit(&data, &cfg).unwrap();
        assert_eq!(forest.effective_sample_size(), 10);
        assert_eq!(forest.node_count(), 16);
        let score = forest.score(&[3.0, 3.0]).unwrap();
        assert!((0.0..=1.0).contains(&score));
    }

    #[test]
    fn rejects_unallocatable_tree_count_without_panic() {
        let data = vec![vec![0.0, 1.0], vec![1.0, 0.0]];
        let cfg = IsolationForestConfig {
            n_trees: usize::MAX,
            sample_size: 2,
            seed: 1,
        };
        assert!(matches!(
            IsolationForest::fit(&data, &cfg),
            Err(DomainError::InvalidParameter {
                name: "n_trees",
                ..
            })
        ));
    }

    #[test]
    fn adjacent_floats_still_partition_cleanly() {
        let a = 1.0_f64;
        let b = f64::from_bits(a.to_bits() + 1);
        let data = vec![vec![a], vec![b]];
        let cfg = IsolationForestConfig {
            n_trees: 16,
            sample_size: 2,
            seed: 3,
        };
        let forest = IsolationForest::fit(&data, &cfg).unwrap();
        let sa = forest.score(&[a]).unwrap();
        let sb = forest.score(&[b]).unwrap();
        assert!((sa - 0.5).abs() < 1e-12, "expected depth 1 split, got {sa}");
        assert!((sb - 0.5).abs() < 1e-12, "expected depth 1 split, got {sb}");
    }

    #[cfg(target_pointer_width = "64")]
    #[test]
    fn rejects_tree_count_above_u32_arena_address_space() {
        let data = vec![vec![0.0, 1.0], vec![1.0, 0.0]];
        let cfg = IsolationForestConfig {
            n_trees: (u32::MAX as usize) + 2,
            sample_size: 2,
            seed: 1,
        };
        assert!(matches!(
            IsolationForest::fit(&data, &cfg),
            Err(DomainError::InvalidParameter {
                name: "n_trees",
                ..
            })
        ));
    }
}
