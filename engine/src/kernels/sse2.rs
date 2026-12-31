// Copyright 2026–2027 Natthaphak Phongsakhot (ArkadianHaus)
// SPDX-License-Identifier: GPL-3.0-or-later
use std::arch::x86_64::*;

use super::{Activations, Kernel, Tail, BLOCKS, FT_SHIFT, GROUP, GROUPS, HALF, L1_SCALE, L2};
use crate::nnue::{HIDDEN, QA};

pub struct Sse2;

#[repr(C, align(64))]
#[derive(Clone, Copy)]
pub struct Weights([i16; L2 * GROUP]);

impl Kernel for Sse2 {
    type Weights = Weights;

    fn pack(weights: [i8; L2 * GROUP]) -> Weights {
        Weights(weights.map(i16::from))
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
unsafe fn clipped(acc: &[i16; HIDDEN], at: usize) -> __m128i {
    let v = _mm_loadu_si128(acc.as_ptr().add(at).cast::<__m128i>());
    let floor = _mm_max_epi16(v, _mm_setzero_si128());
    _mm_min_epi16(floor, _mm_set1_epi16(QA as i16))
}

#[inline]
unsafe fn product(acc: &[i16; HIDDEN], at: usize) -> __m128i {
    let left = _mm_slli_epi16::<{ 16 - FT_SHIFT }>(clipped(acc, at));
    _mm_mulhi_epi16(left, clipped(acc, at + HALF))
}

#[inline]
unsafe fn activate(stm: &[i16; HIDDEN], nstm: &[i16; HIDDEN], out: &mut Activations) {
    let parts = out.values.as_mut_ptr().cast::<__m128i>();
    for (block, mask) in out.masks.iter_mut().enumerate() {
        let acc = if block < BLOCKS / 2 { stm } else { nstm };
        let mut empty = 0;
        for part in 0..2 {
            let at = block % (BLOCKS / 2) * 32 + 16 * part;
            let values = _mm_packus_epi16(product(acc, at), product(acc, at + 8));
            _mm_store_si128(parts.add(2 * block + part), values);
            let zeros = _mm_cmpeq_epi32(values, _mm_setzero_si128());
            empty |= _mm_movemask_ps(_mm_castsi128_ps(zeros)) << (4 * part);
        }
        *mask = !(empty as u8);
    }
}

#[inline]
unsafe fn multiply(input: &Activations, weights: &[Weights; GROUPS]) -> [i32; L2] {
    let mut pairs = [_mm_setzero_si128(); 8];
    let mut list = [0u8; GROUPS];
    for &group in input.active(&mut list) {
        let bytes = _mm_cvtsi32_si128(input.group(group));
        let words = _mm_unpacklo_epi8(bytes, _mm_setzero_si128());
        let values = _mm_unpacklo_epi64(words, words);
        let w = weights[usize::from(group)].0.as_ptr().cast::<__m128i>();
        for (k, pair) in pairs.iter_mut().enumerate() {
            let products = _mm_madd_epi16(values, _mm_load_si128(w.add(k)));
            *pair = _mm_add_epi32(*pair, products);
        }
    }
    let mut sums = [0i32; L2];
    for (k, [a, b]) in pairs.as_chunks::<2>().0.iter().enumerate() {
        let (a, b) = (_mm_castsi128_ps(*a), _mm_castsi128_ps(*b));
        let even = _mm_castps_si128(_mm_shuffle_ps::<0b10_00_10_00>(a, b));
        let odd = _mm_castps_si128(_mm_shuffle_ps::<0b11_01_11_01>(a, b));
        let out = sums.as_mut_ptr().add(4 * k).cast::<__m128i>();
        _mm_storeu_si128(out, _mm_add_epi32(even, odd));
    }
    sums
}

#[inline]
unsafe fn screlu(v: __m128) -> __m128 {
    let v = _mm_min_ps(_mm_max_ps(v, _mm_setzero_ps()), _mm_set1_ps(1.0));
    _mm_mul_ps(v, v)
}

#[inline]
unsafe fn finish(sums: &[i32; L2], tail: &Tail) -> f32 {
    let mut l1 = [0f32; L2];
    for at in [0, 4, 8, 12] {
        let sum = _mm_loadu_si128(sums.as_ptr().add(at).cast::<__m128i>());
        let scaled = _mm_mul_ps(_mm_cvtepi32_ps(sum), _mm_set1_ps(L1_SCALE));
        let bias = _mm_loadu_ps(tail.l1b.as_ptr().add(at));
        _mm_storeu_ps(l1.as_mut_ptr().add(at), screlu(_mm_add_ps(scaled, bias)));
    }

    let mut l2 = [_mm_setzero_ps(); 8];
    for (k, out) in l2.iter_mut().enumerate() {
        *out = _mm_load_ps(tail.l2b.0.as_ptr().add(4 * k));
    }
    for (&x, row) in l1.iter().zip(&tail.l2w) {
        let x = _mm_set1_ps(x);
        for (k, out) in l2.iter_mut().enumerate() {
            let w = _mm_load_ps(row.0.as_ptr().add(4 * k));
            *out = _mm_add_ps(*out, _mm_mul_ps(x, w));
        }
    }

    let mut lanes = [_mm_setzero_ps(); 2];
    for (k, &v) in l2.iter().enumerate() {
        let w = _mm_load_ps(tail.l3w.0.as_ptr().add(4 * k));
        lanes[k % 2] = _mm_add_ps(lanes[k % 2], _mm_mul_ps(screlu(v), w));
    }
    let mut parts = [0f32; 4];
    _mm_storeu_ps(parts.as_mut_ptr(), _mm_add_ps(lanes[0], lanes[1]));
    tail.l3b + ((parts[0] + parts[1]) + (parts[2] + parts[3]))
}

#[inline]
unsafe fn screlu_dot(
    stm: &[i16; HIDDEN],
    nstm: &[i16; HIDDEN],
    w_stm: &[i16; HIDDEN],
    w_nstm: &[i16; HIDDEN],
) -> i64 {
    let mut sums = [_mm_setzero_si128(); 4];
    for (acc, weights) in [(stm, w_stm), (nstm, w_nstm)] {
        for at in (0..HIDDEN).step_by(32) {
            for (k, sum) in sums.iter_mut().enumerate() {
                let v = clipped(acc, at + 8 * k);
                let w = _mm_loadu_si128(weights.as_ptr().add(at + 8 * k).cast::<__m128i>());
                let scaled = _mm_mullo_epi16(v, w);
                *sum = _mm_add_epi32(*sum, _mm_madd_epi16(scaled, v));
            }
        }
    }
    let mut lanes = [[0i32; 4]; 4];
    for (lane, &sum) in lanes.iter_mut().zip(&sums) {
        _mm_storeu_si128(lane.as_mut_ptr().cast::<__m128i>(), sum);
    }
    lanes.as_flattened().iter().map(|&v| i64::from(v)).sum()
}
