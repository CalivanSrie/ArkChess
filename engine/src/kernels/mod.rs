// Copyright 2026–2027 Natthaphak Phongsakhot (ArkadianHaus)
// SPDX-License-Identifier: GPL-3.0-or-later
use crate::nnue::{HIDDEN, QA};

#[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
pub mod avx2;
#[cfg(target_arch = "aarch64")]
pub mod neon;
#[cfg(any(test, not(any(target_arch = "x86_64", target_arch = "aarch64"))))]
pub mod portable;
#[cfg(all(target_arch = "x86_64", any(test, not(target_feature = "avx2"))))]
pub mod sse2;

#[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
pub use avx2::Avx2 as Native;
#[cfg(target_arch = "aarch64")]
pub use neon::Neon as Native;
#[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
pub use portable::Portable as Native;
#[cfg(all(target_arch = "x86_64", not(target_feature = "avx2")))]
pub use sse2::Sse2 as Native;

pub const L2: usize = 16;
pub const L3: usize = 32;
pub const GROUP: usize = 4;
pub const GROUPS: usize = HIDDEN / GROUP;
const HALF: usize = HIDDEN / 2;
const BLOCK: usize = 8;
const BLOCKS: usize = GROUPS / BLOCK;
const FT_SHIFT: i32 = 9;
const QL1: i32 = 64;
const L1_SCALE: f32 = (1 << FT_SHIFT) as f32 / (QA * QA * QL1) as f32;

const _: () = assert!(L2 == 16 && L3 == 32 && GROUP == 4);
const _: () = assert!(HALF == BLOCK * GROUP * (BLOCKS / 2));
const _: () = assert!(GROUPS <= u8::MAX as usize + 1);
const _: () = assert!((QA * QA) >> FT_SHIFT == 127);
const _: () = assert!(QA << (16 - FT_SHIFT) <= i16::MAX as i32);
const _: () = assert!(2 * 127 * 128 <= i16::MAX as i32);
const _: () = assert!(GROUPS as i64 * GROUP as i64 * 127 * 128 < 1 << f32::MANTISSA_DIGITS);

#[repr(C, align(64))]
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct Activations {
    values: [[u8; GROUP]; GROUPS],
    masks: [u8; BLOCKS],
}

#[repr(C, align(64))]
#[derive(Clone, Copy)]
pub struct Row(pub [f32; L3]);

#[repr(C, align(64))]
pub struct Tail {
    pub l1b: [f32; L2],
    pub l2w: [Row; L2],
    pub l2b: Row,
    pub l3w: Row,
    pub l3b: f32,
}

pub trait Kernel {
    type Weights: Copy;

    fn pack(weights: [i8; L2 * GROUP]) -> Self::Weights;

    fn activate(stm: &[i16; HIDDEN], nstm: &[i16; HIDDEN], out: &mut Activations);

    fn multiply(input: &Activations, weights: &[Self::Weights; GROUPS]) -> [i32; L2];

    fn finish(sums: &[i32; L2], tail: &Tail) -> f32;

    fn screlu_dot(
        stm: &[i16; HIDDEN],
        nstm: &[i16; HIDDEN],
        w_stm: &[i16; HIDDEN],
        w_nstm: &[i16; HIDDEN],
    ) -> i64;
}

const fn slot_tables() -> ([u64; 256], [u8; 256]) {
    let mut slots = [0u64; 256];
    let mut counts = [0u8; 256];
    let mut mask = 0usize;
    while mask < 256 {
        let mut bit = 0u32;
        while bit < u8::BITS {
            if mask >> bit & 1 == 1 {
                slots[mask] |= (bit as u64) << (8 * counts[mask] as u32);
                counts[mask] += 1;
            }
            bit += 1;
        }
        mask += 1;
    }
    (slots, counts)
}

static SLOTS: [u64; 256] = slot_tables().0;
static COUNTS: [u8; 256] = slot_tables().1;

impl Activations {
    #[inline]
    pub const fn zeroed() -> Self {
        Self {
            values: [[0; GROUP]; GROUPS],
            masks: [0; BLOCKS],
        }
    }

    #[inline(always)]
    fn active<'a>(&self, list: &'a mut [u8; GROUPS]) -> &'a [u8] {
        let mut len = 0usize;
        for (block, &mask) in self.masks.iter().enumerate() {
            let first = block as u64 * 0x0808_0808_0808_0808;
            let slots = SLOTS[usize::from(mask)] + first;
            list[len..len + BLOCK].copy_from_slice(&slots.to_le_bytes());
            len += usize::from(COUNTS[usize::from(mask)]);
        }
        &list[..len]
    }

    #[inline(always)]
    fn group(&self, group: u8) -> i32 {
        i32::from_ne_bytes(self.values[usize::from(group)])
    }
}

#[cfg(test)]
pub mod tests {
    use super::portable::Portable;
    use super::*;

    pub struct Xorshift64(pub u64);

    impl Xorshift64 {
        pub fn next(&mut self) -> u64 {
            self.0 ^= self.0 << 13;
            self.0 ^= self.0 >> 7;
            self.0 ^= self.0 << 17;
            self.0
        }

        pub fn float(&mut self, limit: f32) -> f32 {
            ((self.next() >> 40) as f32 / (1u64 << 23) as f32 - 1.0) * limit
        }

        pub fn side(&mut self, zero_percent: u64) -> [i16; HIDDEN] {
            std::array::from_fn(|_| {
                if self.next() % 100 < zero_percent {
                    -((self.next() % 400) as i16)
                } else {
                    (self.next() % 400) as i16
                }
            })
        }

        fn tail(&mut self, limit: f32) -> Tail {
            Tail {
                l1b: std::array::from_fn(|_| self.float(limit)),
                l2w: std::array::from_fn(|_| Row(std::array::from_fn(|_| self.float(limit)))),
                l2b: Row(std::array::from_fn(|_| self.float(limit))),
                l3w: Row(std::array::from_fn(|_| self.float(limit))),
                l3b: self.float(limit),
            }
        }

        fn weights(&mut self, shift: usize) -> Vec<[i8; L2 * GROUP]> {
            (0..GROUPS)
                .map(|_| std::array::from_fn(|_| self.next() as i8 >> shift))
                .collect()
        }
    }

    fn packed<K: Kernel>(weights: &[[i8; L2 * GROUP]]) -> Box<[K::Weights; GROUPS]> {
        let packed: Vec<K::Weights> = weights.iter().map(|&w| K::pack(w)).collect();
        packed.try_into().ok().expect("one entry for every group")
    }

    fn activated<K: Kernel>(stm: &[i16; HIDDEN], nstm: &[i16; HIDDEN]) -> Activations {
        let mut out = Activations {
            values: [[0xA5; GROUP]; GROUPS],
            masks: [0x5A; BLOCKS],
        };
        K::activate(stm, nstm, &mut out);
        out
    }

    fn matches_portable<K: Kernel>() {
        let mut rng = Xorshift64(0xDEAD_BEEF);
        for round in 0..200 {
            let zeros = [0, 40, 80, 88, 97, 100][round % 6];
            let (stm, nstm) = (rng.side(zeros), rng.side(zeros));
            let input = activated::<Portable>(&stm, &nstm);
            assert!(activated::<K>(&stm, &nstm) == input, "round {round}");

            let weights = rng.weights(round % 7);
            let sums = Portable::multiply(&input, &packed::<Portable>(&weights));
            assert_eq!(K::multiply(&input, &packed::<K>(&weights)), sums);

            let tail = rng.tail([0.02, 0.5, 2.0][round % 3]);
            let want = Portable::finish(&sums, &tail);
            assert_eq!(K::finish(&sums, &tail).to_bits(), want.to_bits());

            let old: [[i16; HIDDEN]; 2] =
                std::array::from_fn(|_| std::array::from_fn(|_| (rng.next() % 257) as i16 - 128));
            assert_eq!(
                K::screlu_dot(&stm, &nstm, &old[0], &old[1]),
                Portable::screlu_dot(&stm, &nstm, &old[0], &old[1])
            );
        }
    }

    fn handles_the_edges_of_the_clipped_range<K: Kernel>() {
        let edges = [
            i16::MIN,
            -256,
            -1,
            0,
            1,
            2,
            15,
            16,
            22,
            23,
            32,
            127,
            128,
            254,
            255,
            256,
            i16::MAX,
        ];
        for shift in 0..edges.len() {
            let side: [i16; HIDDEN] = std::array::from_fn(|i| {
                let step = if i < HALF { 0 } else { shift };
                edges[(i % HALF + step) % edges.len()]
            });
            let got = activated::<K>(&side, &side);
            for i in 0..HALF {
                let (a, b) = (i32::from(side[i]), i32::from(side[i + HALF]));
                let want = (a.clamp(0, QA) * b.clamp(0, QA)) >> FT_SHIFT;
                for at in [i, i + HALF] {
                    assert_eq!(
                        i32::from(got.values[at / GROUP][at % GROUP]),
                        want,
                        "{a} {b}"
                    );
                }
            }
        }
    }

    fn uses_exactly_the_groups_in_the_masks<K: Kernel>() {
        let mut rng = Xorshift64(0x0BAD_CAFE);
        let weights = rng.weights(0);
        let (fast, plain) = (packed::<K>(&weights), packed::<Portable>(&weights));
        for mask in 0..=u8::MAX {
            let mut input = Activations::zeroed();
            for block in 0..BLOCKS {
                let mask = mask.rotate_left(block as u32 % 8);
                input.masks[block] = mask;
                for bit in 0..BLOCK {
                    if mask >> bit & 1 == 1 {
                        let only = (rng.next() % 5) as usize;
                        input.values[block * BLOCK + bit] = std::array::from_fn(|k| {
                            if only == k || only == GROUP {
                                (rng.next() % 127) as u8 + 1
                            } else {
                                0
                            }
                        });
                    }
                }
            }
            let mut list = [0u8; GROUPS];
            let active: Vec<usize> = input.active(&mut list).iter().map(|&g| g.into()).collect();
            let want: Vec<usize> = (0..GROUPS)
                .filter(|&g| input.values[g] != [0; GROUP])
                .collect();
            assert_eq!(active, want, "mask {mask:08b}");
            assert_eq!(
                K::multiply(&input, &fast),
                Portable::multiply(&input, &plain)
            );
        }
    }

    fn extreme_weights_do_not_overflow<K: Kernel>() {
        let full = activated::<K>(&[i16::MAX; HIDDEN], &[i16::MAX; HIDDEN]);
        assert!(full.values.as_flattened().iter().all(|&v| v == 127));
        assert!(full.masks.iter().all(|&m| m == u8::MAX));
        for weight in [i8::MIN, i8::MAX] {
            let weights = vec![[weight; L2 * GROUP]; GROUPS];
            let want = 127 * i32::from(weight) * HIDDEN as i32;
            assert_eq!(K::multiply(&full, &packed::<K>(&weights)), [want; L2]);
        }
        for weight in [-128i16, 128] {
            let weights = [weight; HIDDEN];
            let want = 2 * HIDDEN as i64 * i64::from(QA * QA) * i64::from(weight);
            let side = [i16::MAX; HIDDEN];
            assert_eq!(K::screlu_dot(&side, &side, &weights, &weights), want);
        }
    }

    fn keeps_the_recorded_values<K: Kernel>() {
        let mut rng = Xorshift64(0x5EED_0F2A);
        let mut hash = 0xCBF2_9CE4_8422_2325u64;
        for round in 0..64 {
            let zeros = [0, 50, 88, 95][round % 4];
            let input = activated::<K>(&rng.side(zeros), &rng.side(zeros));
            let sums = K::multiply(&input, &packed::<K>(&rng.weights(round % 7)));
            let value = K::finish(&sums, &rng.tail(0.7));
            for part in sums.iter().map(|&s| s as u32).chain([value.to_bits()]) {
                hash = (hash ^ u64::from(part)).wrapping_mul(0x0100_0000_01B3);
            }
        }
        assert_eq!(hash, 0x9B0B_0A08_355A_5739, "{hash:#018x}");
    }

    fn check_all<K: Kernel>() {
        matches_portable::<K>();
        handles_the_edges_of_the_clipped_range::<K>();
        uses_exactly_the_groups_in_the_masks::<K>();
        extreme_weights_do_not_overflow::<K>();
        keeps_the_recorded_values::<K>();
    }

    #[test]
    fn portable_kernel_is_exact() {
        check_all::<Portable>();
    }

    #[test]
    fn native_kernel_gives_the_same_bits_as_the_portable_one() {
        check_all::<Native>();
    }

    #[cfg(target_arch = "x86_64")]
    #[test]
    fn sse2_kernel_gives_the_same_bits_as_the_portable_one() {
        check_all::<super::sse2::Sse2>();
    }
}
