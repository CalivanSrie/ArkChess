// Copyright 2026–2027 Natthaphak Phongsakhot (ArkadianHaus)
// SPDX-License-Identifier: GPL-3.0-or-later
use crate::kernels::{Activations, Kernel, Native, Row, Tail, GROUP, GROUPS, L2, L3};
use crate::nnue::{HIDDEN, OUTPUT_BUCKETS, SCALE};

const L1_WEIGHTS: usize = OUTPUT_BUCKETS * L2 * HIDDEN;
const FLOATS: usize = OUTPUT_BUCKETS * (L2 + L3 * L2 + L3 + L3 + 1);
pub const TAIL_BYTES: usize = L1_WEIGHTS + FLOATS * 4;

struct Bucket<K: Kernel> {
    l1w: Box<[K::Weights; GROUPS]>,
    tail: Tail,
}

pub struct Layers<K: Kernel = Native> {
    buckets: Vec<Bucket<K>>,
}

impl<K: Kernel> Layers<K> {
    pub fn from_bytes(bytes: &[u8]) -> Result<Self, String> {
        let wrong_size = || "Invalid NNUE file: wrong size of the output layers".to_string();
        if bytes.len() != TAIL_BYTES {
            return Err(wrong_size());
        }
        let (l1w, floats) = bytes.split_at(L1_WEIGHTS);
        let floats: Vec<f32> = floats
            .as_chunks::<4>()
            .0
            .iter()
            .map(|&b| f32::from_le_bytes(b))
            .collect();
        if !floats.iter().all(|v| v.is_finite()) {
            return Err("Invalid NNUE file: output layer value is not finite".to_string());
        }
        let (l1b, rest) = floats.split_at(OUTPUT_BUCKETS * L2);
        let (l2w, rest) = rest.split_at(OUTPUT_BUCKETS * L3 * L2);
        let (l2b, rest) = rest.split_at(OUTPUT_BUCKETS * L3);
        let (l3w, l3b) = rest.split_at(OUTPUT_BUCKETS * L3);

        let buckets = (0..OUTPUT_BUCKETS)
            .map(|b| {
                let packed: Vec<K::Weights> = (0..GROUPS)
                    .map(|g| {
                        K::pack(std::array::from_fn(|k| {
                            let output = b * L2 + k / GROUP;
                            l1w[output * HIDDEN + g * GROUP + k % GROUP] as i8
                        }))
                    })
                    .collect();
                Ok(Bucket {
                    l1w: packed.try_into().map_err(|_| wrong_size())?,
                    tail: Tail {
                        l1b: std::array::from_fn(|j| l1b[b * L2 + j]),
                        l2w: std::array::from_fn(|i| {
                            Row(std::array::from_fn(|j| l2w[(b * L3 + j) * L2 + i]))
                        }),
                        l2b: Row(std::array::from_fn(|j| l2b[b * L3 + j])),
                        l3w: Row(std::array::from_fn(|j| l3w[b * L3 + j])),
                        l3b: l3b[b],
                    },
                })
            })
            .collect::<Result<_, String>>()?;
        Ok(Self { buckets })
    }

    #[inline]
    pub fn evaluate(&self, stm: &[i16; HIDDEN], nstm: &[i16; HIDDEN], bucket: usize) -> i32 {
        let bucket = &self.buckets[bucket];
        let mut input = Activations::zeroed();
        K::activate(stm, nstm, &mut input);
        let sums = K::multiply(&input, &bucket.l1w);
        (K::finish(&sums, &bucket.tail) * SCALE as f32) as i32
    }
}

#[cfg(test)]
pub mod tests {
    use super::*;
    use crate::kernels::portable::Portable;
    use crate::kernels::tests::Xorshift64;

    pub fn random_tail(seed: u64) -> Vec<u8> {
        let mut rng = Xorshift64(seed);
        let mut bytes: Vec<u8> = (0..L1_WEIGHTS)
            .map(|_| (rng.next() % 41) as i8 as u8)
            .map(|b| b.wrapping_sub(20))
            .collect();
        for _ in 0..FLOATS {
            bytes.extend(rng.float(0.5).to_le_bytes());
        }
        bytes
    }

    struct Reference {
        l1w: Vec<i8>,
        floats: Vec<f32>,
    }

    impl Reference {
        fn new(tail: &[u8]) -> Self {
            Self {
                l1w: tail[..L1_WEIGHTS].iter().map(|&b| b as i8).collect(),
                floats: tail[L1_WEIGHTS..]
                    .as_chunks::<4>()
                    .0
                    .iter()
                    .map(|&b| f32::from_le_bytes(b))
                    .collect(),
            }
        }

        fn evaluate(&self, stm: &[i16; HIDDEN], nstm: &[i16; HIDDEN], bucket: usize) -> f64 {
            let act = |v: i16| v.clamp(0, 255) as i64;
            let input: Vec<i64> = [stm, nstm]
                .into_iter()
                .flat_map(|acc| (0..512).map(move |i| (act(acc[i]) * act(acc[i + 512])) >> 9))
                .collect();
            let square = |v: f64| v.clamp(0.0, 1.0).powi(2);
            let l1b = &self.floats[..128];
            let l2w = &self.floats[128..128 + 4096];
            let l2b = &self.floats[4224..4224 + 256];
            let l3w = &self.floats[4480..4480 + 256];
            let l3b = &self.floats[4736..];
            let first: Vec<f64> = (0..16)
                .map(|j| {
                    let out = bucket * 16 + j;
                    let row = &self.l1w[out * 1024..(out + 1) * 1024];
                    let sum: i64 = input.iter().zip(row).map(|(&x, &w)| x * w as i64).sum();
                    square(sum as f64 * 512.0 / (255.0 * 255.0 * 64.0) + l1b[out] as f64)
                })
                .collect();
            let value: f64 = (0..32)
                .map(|j| {
                    let out = bucket * 32 + j;
                    let row = &l2w[out * 16..(out + 1) * 16];
                    let sum: f64 = first.iter().zip(row).map(|(&x, &w)| x * w as f64).sum();
                    square(sum + l2b[out] as f64) * l3w[out] as f64
                })
                .sum();
            (value + l3b[bucket] as f64) * 400.0
        }
    }

    #[test]
    fn evaluation_matches_a_plain_reference_in_every_bucket() {
        let tail = random_tail(0x51AB_77E1);
        let layers: Layers = Layers::from_bytes(&tail).expect("random layers");
        let portable: Layers<Portable> = Layers::from_bytes(&tail).expect("random layers");
        let reference = Reference::new(&tail);
        let mut rng = Xorshift64(0xC0FF_EE11);
        let mut distinct = std::collections::HashSet::new();
        for round in 0..400 {
            let bucket = round % OUTPUT_BUCKETS;
            let zeros = [0, 50, 90, 100][round / 8 % 4];
            let (stm, nstm) = (rng.side(zeros), rng.side(zeros));
            let got = layers.evaluate(&stm, &nstm, bucket);
            assert_eq!(got, portable.evaluate(&stm, &nstm, bucket));
            let want = reference.evaluate(&stm, &nstm, bucket);
            assert!(
                (got as f64 - want).abs() < 1.01,
                "bucket {bucket}: {got} against {want}"
            );
            distinct.insert(got);
        }
        assert!(distinct.len() > 50, "evaluation hardly changes");
    }

    #[test]
    fn rejects_wrong_size_and_values_that_are_not_finite() {
        assert!(Layers::<Native>::from_bytes(&vec![0; TAIL_BYTES - 1]).is_err());
        for bad in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
            let mut tail = vec![0; TAIL_BYTES];
            tail[TAIL_BYTES - 4..].copy_from_slice(&bad.to_le_bytes());
            assert!(Layers::<Native>::from_bytes(&tail).is_err());
        }
    }
}
