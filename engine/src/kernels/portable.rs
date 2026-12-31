// Copyright 2026–2027 Natthaphak Phongsakhot (ArkadianHaus)
// SPDX-License-Identifier: GPL-3.0-or-later
use super::{Activations, Kernel, Tail, BLOCK, FT_SHIFT, GROUP, GROUPS, HALF, L1_SCALE, L2};
use crate::nnue::{HIDDEN, QA};

pub struct Portable;

#[inline]
fn screlu(v: f32) -> f32 {
    let v = v.clamp(0.0, 1.0);
    v * v
}

impl Kernel for Portable {
    type Weights = [i8; L2 * GROUP];

    fn pack(weights: [i8; L2 * GROUP]) -> Self::Weights {
        weights
    }

    fn activate(stm: &[i16; HIDDEN], nstm: &[i16; HIDDEN], out: &mut Activations) {
        let clipped = |v: i16| i32::from(v).clamp(0, QA);
        let halves = out.values.as_flattened_mut().as_chunks_mut::<HALF>().0;
        for (acc, half) in [stm, nstm].into_iter().zip(halves) {
            let (left, right) = acc.split_at(HALF);
            for ((o, &a), &b) in half.iter_mut().zip(left).zip(right) {
                *o = ((clipped(a) * clipped(b)) >> FT_SHIFT) as u8;
            }
        }
        for (mask, block) in out.masks.iter_mut().zip(out.values.as_chunks::<BLOCK>().0) {
            *mask = 0;
            for (bit, values) in block.iter().enumerate() {
                *mask |= u8::from(*values != [0; GROUP]) << bit;
            }
        }
    }

    fn multiply(input: &Activations, weights: &[Self::Weights; GROUPS]) -> [i32; L2] {
        let mut sums = [0i32; L2];
        for (values, weights) in input.values.iter().zip(weights) {
            if *values == [0; GROUP] {
                continue;
            }
            for (sum, w) in sums.iter_mut().zip(weights.as_chunks::<GROUP>().0) {
                for (&v, &w) in values.iter().zip(w) {
                    *sum += i32::from(v) * i32::from(w);
                }
            }
        }
        sums
    }

    fn finish(sums: &[i32; L2], tail: &Tail) -> f32 {
        let mut l2 = tail.l2b.0;
        for ((&sum, &bias), weights) in sums.iter().zip(&tail.l1b).zip(&tail.l2w) {
            let x = screlu(sum as f32 * L1_SCALE + bias);
            for (out, &w) in l2.iter_mut().zip(&weights.0) {
                *out += x * w;
            }
        }
        let mut lanes = [0f32; 8];
        let value_chunks = l2.as_chunks::<8>().0;
        let weight_chunks = tail.l3w.0.as_chunks::<8>().0;
        for (values, weights) in value_chunks.iter().zip(weight_chunks) {
            for ((lane, &v), &w) in lanes.iter_mut().zip(values).zip(weights) {
                *lane += screlu(v) * w;
            }
        }
        let [a, b, c, d, e, f, g, h] = lanes;
        tail.l3b + (((a + e) + (b + f)) + ((c + g) + (d + h)))
    }

    fn screlu_dot(
        stm: &[i16; HIDDEN],
        nstm: &[i16; HIDDEN],
        w_stm: &[i16; HIDDEN],
        w_nstm: &[i16; HIDDEN],
    ) -> i64 {
        let mut lanes = [0i32; 16];
        for (acc, weights) in [(stm, w_stm), (nstm, w_nstm)] {
            let pairs = acc
                .as_chunks::<16>()
                .0
                .iter()
                .zip(weights.as_chunks::<16>().0);
            for (values, weights) in pairs {
                for ((lane, &v), &w) in lanes.iter_mut().zip(values).zip(weights) {
                    let v = v.clamp(0, QA as i16);
                    *lane += i32::from(v * w) * i32::from(v);
                }
            }
        }
        lanes.iter().map(|&lane| i64::from(lane)).sum()
    }
}
