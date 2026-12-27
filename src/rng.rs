/// Deterministic SplitMix64 pseudorandom number generator.
///
/// Used across tree construction and sampling so outputs are reproducible
/// across platforms and worker configurations.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SplitMix64 {
    state: u64,
}

impl SplitMix64 {
    pub const fn new(seed: u64) -> Self {
        Self { state: seed }
    }

    pub fn next_u64(&mut self) -> u64 {
        self.state = self.state.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.state;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }

    /// Uniform floating-point sample in `[0.0, 1.0)`.
    pub fn next_f64_unit(&mut self) -> f64 {
        let bits = self.next_u64() >> 11;
        (bits as f64) * (1.0 / ((1u64 << 53) as f64))
    }

    /// Uniform floating-point sample in `[lo, hi)` (returns `lo` when `lo == hi`).
    pub fn next_f64_range(&mut self, lo: f64, hi: f64) -> f64 {
        let u = self.next_f64_unit();
        let span = hi - lo;
        if span.is_finite() {
            lo + span * u
        } else {
            lo * (1.0 - u) + hi * u
        }
    }

    /// Unbiased uniform integer in `0..bound` using rejection sampling.
    pub fn next_usize_bounded(&mut self, bound: usize) -> usize {
        if bound <= 1 {
            return 0;
        }
        let b = bound as u64;
        let threshold = 0u64.wrapping_sub(b) % b;
        loop {
            let r = self.next_u64();
            if r >= threshold {
                return (r % b) as usize;
            }
        }
    }

    /// Deterministic in-place Fisher-Yates shuffle.
    pub fn shuffle<T>(&mut self, slice: &mut [T]) {
        if slice.len() <= 1 {
            return;
        }
        for i in (1..slice.len()).rev() {
            let j = self.next_usize_bounded(i + 1);
            slice.swap(i, j);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn golden_vectors_seed_zero() {
        let mut rng = SplitMix64::new(0);
        assert_eq!(rng.next_u64(), 0xe220_a839_7b1d_cdaf);
        assert_eq!(rng.next_u64(), 0x6e78_9e6a_a1b9_65f4);
        assert_eq!(rng.next_u64(), 0x06c4_5d18_8009_454f);
    }

    #[test]
    fn unit_and_bounded_ranges() {
        let mut rng = SplitMix64::new(42);
        for _ in 0..1000 {
            let u = rng.next_f64_unit();
            assert!((0.0..1.0).contains(&u));
            let b = rng.next_usize_bounded(7);
            assert!(b < 7);
        }
        assert_eq!(rng.next_usize_bounded(0), 0);
        assert_eq!(rng.next_usize_bounded(1), 0);
    }

    #[test]
    fn shuffle_is_deterministic() {
        let mut a: Vec<usize> = (0..16).collect();
        let mut b = a.clone();
        SplitMix64::new(99).shuffle(&mut a);
        SplitMix64::new(99).shuffle(&mut b);
        assert_eq!(a, b);
        assert_ne!(a, (0..16).collect::<Vec<_>>());
    }
}
