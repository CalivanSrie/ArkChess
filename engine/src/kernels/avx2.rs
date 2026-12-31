// Copyright 2026–2027 Natthaphak Phongsakhot (ArkadianHaus)
// SPDX-License-Identifier: GPL-3.0-or-later
use std::arch::x86_64::*;

use super::{Activations, Kernel, Tail, BLOCKS, FT_SHIFT, GROUP, GROUPS, HALF, L1_SCALE, L2};
use crate::nnue::{HIDDEN, QA};

pub struct Avx2;

#[repr(C, align(64))]
#[derive(Clone, Copy)]
pub struct Weights([i8; L2 * GROUP]);

impl Kernel for Avx2 {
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

#[target_feature(enable = "avx2")]
#[inline]
unsafe fn clipped(acc: &[i16; HIDDEN], at: usize) -> __m256i {
    let v = _mm256_loadu_si256(acc.as_ptr().add(at).cast::<__m256i>());
    let floor = _mm256_max_epi16(v, _mm256_setzero_si256());
    _mm256_min_epi16(floor, _mm256_set1_epi16(QA as i16))
}

#[target_feature(enable = "avx2")]
#[inline]
unsafe fn product(acc: &[i16; HIDDEN], at: usize) -> __m256i {
    let left = _mm256_slli_epi16::<{ 16 - FT_SHIFT }>(clipped(acc, at));
    _mm256_mulhi_epi16(left, clipped(acc, at + HALF))
}

#[target_feature(enable = "avx2")]
#[inline]
unsafe fn activate(stm: &[i16; HIDDEN], nstm: &[i16; HIDDEN], out: &mut Activations) {
    let blocks = out.values.as_mut_ptr().cast::<__m256i>();
    for (block, mask) in out.masks.iter_mut().enumerate() {
        let acc = if block < BLOCKS / 2 { stm } else { nstm };
        let at = block % (BLOCKS / 2) * 32;
        let packed = _mm256_packus_epi16(product(acc, at), product(acc, at + 16));
        let values = _mm256_permute4x64_epi64::<0b11_01_10_00>(packed);
        _mm256_store_si256(blocks.add(block), values);
        let empty = _mm256_cmpeq_epi32(values, _mm256_setzero_si256());
        *mask = !(_mm256_movemask_ps(_mm256_castsi256_ps(empty)) as u8);
    }
}

#[target_feature(enable = "avx2")]
#[inline]
unsafe fn multiply(input: &Activations, weights: &[Weights; GROUPS]) -> [i32; L2] {
    let ones = _mm256_set1_epi16(1);
    let mut low = _mm256_setzero_si256();
    let mut high = _mm256_setzero_si256();
    let mut list = [0u8; GROUPS];
    for &group in input.active(&mut list) {
        let values = _mm256_set1_epi32(input.group(group));
        let w = weights[usize::from(group)].0.as_ptr().cast::<__m256i>();
        let a = _mm256_maddubs_epi16(values, _mm256_load_si256(w));
        let b = _mm256_maddubs_epi16(values, _mm256_load_si256(w.add(1)));
        low = _mm256_add_epi32(low, _mm256_madd_epi16(a, ones));
        high = _mm256_add_epi32(high, _mm256_madd_epi16(b, ones));
    }
    let mut sums = [0i32; L2];
    _mm256_storeu_si256(sums.as_mut_ptr().cast::<__m256i>(), low);
    _mm256_storeu_si256(sums.as_mut_ptr().add(8).cast::<__m256i>(), high);
    sums
}

#[target_feature(enable = "avx2")]
#[inline]
unsafe fn screlu(v: __m256) -> __m256 {
    let v = _mm256_min_ps(_mm256_max_ps(v, _mm256_setzero_ps()), _mm256_set1_ps(1.0));
    _mm256_mul_ps(v, v)
}

#[target_feature(enable = "avx2")]
#[inline]
unsafe fn finish(sums: &[i32; L2], tail: &Tail) -> f32 {
    let mut l1 = [0f32; L2];
    for at in [0, 8] {
        let sum = _mm256_loadu_si256(sums.as_ptr().add(at).cast::<__m256i>());
        let scaled = _mm256_mul_ps(_mm256_cvtepi32_ps(sum), _mm256_set1_ps(L1_SCALE));
        let bias = _mm256_loadu_ps(tail.l1b.as_ptr().add(at));
        _mm256_storeu_ps(l1.as_mut_ptr().add(at), screlu(_mm256_add_ps(scaled, bias)));
    }

    let mut l2 = [_mm256_setzero_ps(); 4];
    for (k, out) in l2.iter_mut().enumerate() {
        *out = _mm256_load_ps(tail.l2b.0.as_ptr().add(8 * k));
    }
    for (&x, row) in l1.iter().zip(&tail.l2w) {
        let x = _mm256_set1_ps(x);
        for (k, out) in l2.iter_mut().enumerate() {
            let w = _mm256_load_ps(row.0.as_ptr().add(8 * k));
            *out = _mm256_add_ps(*out, _mm256_mul_ps(x, w));
        }
    }

    let mut lanes = _mm256_setzero_ps();
    for (k, &v) in l2.iter().enumerate() {
        let w = _mm256_load_ps(tail.l3w.0.as_ptr().add(8 * k));
        lanes = _mm256_add_ps(lanes, _mm256_mul_ps(screlu(v), w));
    }
    let folded = _mm_add_ps(
        _mm256_castps256_ps128(lanes),
        _mm256_extractf128_ps::<1>(lanes),
    );
    let mut parts = [0f32; 4];
    _mm_storeu_ps(parts.as_mut_ptr(), folded);
    tail.l3b + ((parts[0] + parts[1]) + (parts[2] + parts[3]))
}

#[target_feature(enable = "avx2")]
#[inline]
unsafe fn screlu_dot(
    stm: &[i16; HIDDEN],
    nstm: &[i16; HIDDEN],
    w_stm: &[i16; HIDDEN],
    w_nstm: &[i16; HIDDEN],
) -> i64 {
    let mut sums = [_mm256_setzero_si256(); 2];
    for (acc, weights) in [(stm, w_stm), (nstm, w_nstm)] {
        for at in (0..HIDDEN).step_by(32) {
            for (k, sum) in sums.iter_mut().enumerate() {
                let v = clipped(acc, at + 16 * k);
                let w = _mm256_loadu_si256(weights.as_ptr().add(at + 16 * k).cast::<__m256i>());
                let scaled = _mm256_mullo_epi16(v, w);
                *sum = _mm256_add_epi32(*sum, _mm256_madd_epi16(scaled, v));
            }
        }
    }
    let mut lanes = [[0i32; 8]; 2];
    for (lane, &sum) in lanes.iter_mut().zip(&sums) {
        _mm256_storeu_si256(lane.as_mut_ptr().cast::<__m256i>(), sum);
    }
    lanes.as_flattened().iter().map(|&v| i64::from(v)).sum()
}
