// Copyright 2026–2027 Natthaphak Phongsakhot (ArkadianHaus)
// SPDX-License-Identifier: GPL-3.0-or-later
use std::arch::aarch64::*;

use super::{Activations, Kernel, Tail, BLOCKS, FT_SHIFT, GROUP, GROUPS, HALF, L1_SCALE, L2};
use crate::nnue::{HIDDEN, QA};

pub struct Neon;

#[repr(C, align(64))]
#[derive(Clone, Copy)]
pub struct Weights([i8; L2 * GROUP]);

impl Kernel for Neon {
    type Weights = Weights;

    fn pack(weights: [i8; L2 * GROUP]) -> Weights {
        Weights(weights)
    }

    #[inline]
    fn activate(stm: &[i16; HIDDEN], nstm: &[i16; HIDDEN], out: &mut Activations) {
        unsafe { activate(stm, nstm, out) }
    }

    #[inline]
    fn multiply(input: &Activations, weights: &[Weights; GROUPS]) -> [i32; L2] {
        unsafe { multiply(input, weights) }
    }

    #[inline]
    fn finish(sums: &[i32; L2], tail: &Tail) -> f32 {
        unsafe { finish(sums, tail) }
    }

    #[inline]
    fn screlu_dot(
        stm: &[i16; HIDDEN],
        nstm: &[i16; HIDDEN],
        w_stm: &[i16; HIDDEN],
        w_nstm: &[i16; HIDDEN],
    ) -> i64 {
        unsafe { screlu_dot(stm, nstm, w_stm, w_nstm) }
    }
}

#[inline]
unsafe fn capped(acc: &[i16; HIDDEN], at: usize) -> int16x8_t {
    vminq_s16(vld1q_s16(acc.as_ptr().add(at)), vdupq_n_s16(QA as i16))
}

#[inline]
unsafe fn clipped(acc: &[i16; HIDDEN], at: usize) -> int16x8_t {
    vmaxq_s16(capped(acc, at), vdupq_n_s16(0))
}

#[inline]
unsafe fn product(acc: &[i16; HIDDEN], at: usize) -> int16x8_t {
    let left = vshlq_n_s16::<{ 15 - FT_SHIFT }>(clipped(acc, at));
    vqdmulhq_s16(left, capped(acc, at + HALF))
}

#[inline]
unsafe fn activate(stm: &[i16; HIDDEN], nstm: &[i16; HIDDEN], out: &mut Activations) {
    let bits = [
        vld1q_u32([1, 2, 4, 8].as_ptr()),
        vld1q_u32([16, 32, 64, 128].as_ptr()),
    ];
    let bytes = out.values.as_mut_ptr().cast::<u8>();
    for (block, mask) in out.masks.iter_mut().enumerate() {
        let acc = if block < BLOCKS / 2 { stm } else { nstm };
        let mut used = vdupq_n_u32(0);
        for (part, &bits) in bits.iter().enumerate() {
            let at = block % (BLOCKS / 2) * 32 + 16 * part;
            let values = vqmovun_high_s16(vqmovun_s16(product(acc, at)), product(acc, at + 8));
            vst1q_u8(bytes.add(32 * block + 16 * part), values);
            let groups = vreinterpretq_u32_u8(values);
            used = vorrq_u32(used, vandq_u32(vtstq_u32(groups, groups), bits));
        }
        *mask = vaddvq_u32(used) as u8;
    }
}

#[cfg(target_feature = "dotprod")]
#[target_feature(enable = "dotprod")]
#[inline]
unsafe fn multiply(input: &Activations, weights: &[Weights; GROUPS]) -> [i32; L2] {
    let mut totals = [vdupq_n_s32(0); 4];
    let mut list = [0u8; GROUPS];
    for &group in input.active(&mut list) {
        let values = vreinterpretq_s8_s32(vdupq_n_s32(input.group(group)));
        let w = weights[usize::from(group)].0.as_ptr();
        for (k, total) in totals.iter_mut().enumerate() {
            *total = vdotq_s32(*total, values, vld1q_s8(w.add(16 * k)));
        }
    }
    let mut sums = [0i32; L2];
    for (k, &total) in totals.iter().enumerate() {
        vst1q_s32(sums.as_mut_ptr().add(4 * k), total);
    }
    sums
}

#[cfg(not(target_feature = "dotprod"))]
#[inline]
unsafe fn multiply(input: &Activations, weights: &[Weights; GROUPS]) -> [i32; L2] {
    let mut pairs = [[vdupq_n_s32(0); 2]; 4];
    let mut list = [0u8; GROUPS];
    for &group in input.active(&mut list) {
        let values = vreinterpretq_s8_s32(vdupq_n_s32(input.group(group)));
        let w = weights[usize::from(group)].0.as_ptr();
        for (k, [low, high]) in pairs.iter_mut().enumerate() {
            let w = vld1q_s8(w.add(16 * k));
            *low = vpadalq_s16(*low, vmull_s8(vget_low_s8(values), vget_low_s8(w)));
            *high = vpadalq_s16(*high, vmull_high_s8(values, w));
        }
    }
    let mut sums = [0i32; L2];
    for (k, &[low, high]) in pairs.iter().enumerate() {
        vst1q_s32(sums.as_mut_ptr().add(4 * k), vpaddq_s32(low, high));
    }
    sums
}

#[inline]
unsafe fn screlu(v: float32x4_t) -> float32x4_t {
    let v = vminq_f32(vmaxq_f32(v, vdupq_n_f32(0.0)), vdupq_n_f32(1.0));
    vmulq_f32(v, v)
}

#[inline]
unsafe fn finish(sums: &[i32; L2], tail: &Tail) -> f32 {
    let mut l1 = [0f32; L2];
    for at in [0, 4, 8, 12] {
        let sum = vcvtq_f32_s32(vld1q_s32(sums.as_ptr().add(at)));
        let scaled = vmulq_f32(sum, vdupq_n_f32(L1_SCALE));
        let bias = vld1q_f32(tail.l1b.as_ptr().add(at));
        vst1q_f32(l1.as_mut_ptr().add(at), screlu(vaddq_f32(scaled, bias)));
    }

    let mut l2 = [vdupq_n_f32(0.0); 8];
    for (k, out) in l2.iter_mut().enumerate() {
        *out = vld1q_f32(tail.l2b.0.as_ptr().add(4 * k));
    }
    for (&x, row) in l1.iter().zip(&tail.l2w) {
        let x = vdupq_n_f32(x);
        for (k, out) in l2.iter_mut().enumerate() {
            let w = vld1q_f32(row.0.as_ptr().add(4 * k));
            *out = vaddq_f32(*out, vmulq_f32(x, w));
        }
    }

    let mut lanes = [vdupq_n_f32(0.0); 2];
    for (k, &v) in l2.iter().enumerate() {
        let w = vld1q_f32(tail.l3w.0.as_ptr().add(4 * k));
        lanes[k % 2] = vaddq_f32(lanes[k % 2], vmulq_f32(screlu(v), w));
    }
    let mut parts = [0f32; 4];
    vst1q_f32(parts.as_mut_ptr(), vaddq_f32(lanes[0], lanes[1]));
    tail.l3b + ((parts[0] + parts[1]) + (parts[2] + parts[3]))
}

#[inline]
unsafe fn screlu_dot(
    stm: &[i16; HIDDEN],
    nstm: &[i16; HIDDEN],
    w_stm: &[i16; HIDDEN],
    w_nstm: &[i16; HIDDEN],
) -> i64 {
    let mut sums = [[vdupq_n_s32(0); 2]; 2];
    for (acc, weights) in [(stm, w_stm), (nstm, w_nstm)] {
        for at in (0..HIDDEN).step_by(16) {
            for (k, [low, high]) in sums.iter_mut().enumerate() {
                let v = clipped(acc, at + 8 * k);
                let scaled = vmulq_s16(v, vld1q_s16(weights.as_ptr().add(at + 8 * k)));
                *low = vmlal_s16(*low, vget_low_s16(scaled), vget_low_s16(v));
                *high = vmlal_high_s16(*high, scaled, v);
            }
        }
    }
    sums.as_flattened()
        .iter()
        .map(|&sum| vaddlvq_s32(sum))
        .sum()
}
