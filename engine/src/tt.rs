use std::sync::atomic::{AtomicU64, AtomicU8, Ordering};
use std::sync::{Mutex, MutexGuard, PoisonError};

use crate::movegen::Move;
use crate::search::Histories;

pub const BOUND_NONE: u8 = 0;
pub const BOUND_UPPER: u8 = 1;
pub const BOUND_LOWER: u8 = 2;
pub const BOUND_EXACT: u8 = 3;

pub const MATE_SCORE: i32 = 32000;
pub const MATE_THRESHOLD: i32 = 31000;
pub const TB_WIN: i32 = MATE_THRESHOLD - 1;
pub const TB_WIN_IN_MAX_PLY: i32 = TB_WIN - crate::search::MAX_PLY as i32;

const BUCKET_SIZE: usize = 4;
const BOUND_SHIFT: u32 = 56;
const AGE_SHIFT: u32 = 58;
const BYTES_PER_MB: usize = 1024 * 1024;

#[derive(Copy, Clone, Debug)]
pub struct TTEntry {
    pub mv: Move,
    pub score: i16,
    pub eval: i16,
    pub depth: u8,
    pub bound: u8,
    pub age: u8,
}

struct AtomicTTEntry {
    key: AtomicU64,
    data: AtomicU64,
}

impl AtomicTTEntry {
    fn new() -> Self {
        Self {
            key: AtomicU64::new(0),
            data: AtomicU64::new(0),
        }
    }
}

#[repr(align(64))]
struct Bucket {
    entries: [AtomicTTEntry; BUCKET_SIZE],
}

impl Bucket {
    fn new() -> Self {
        Self {
            entries: [
                AtomicTTEntry::new(),
                AtomicTTEntry::new(),
                AtomicTTEntry::new(),
                AtomicTTEntry::new(),
            ],
        }
    }
}

pub struct TranspositionTable {
    buckets: Vec<Bucket>,
    age: AtomicU8,
    histories: Mutex<Vec<Option<Box<Histories>>>>,
}

#[inline]
fn pack_data(mv: Move, score: i16, eval: i16, depth: u8, bound: u8, age: u8) -> u64 {
    (mv.0 as u64)
        | ((score as u16 as u64) << 16)
        | ((eval as u16 as u64) << 32)
        | ((depth as u64) << 48)
        | (((bound & 0x3) as u64) << BOUND_SHIFT)
        | (((age & 0x3F) as u64) << AGE_SHIFT)
}

#[inline]
fn unpack_data(data: u64) -> TTEntry {
    TTEntry {
        mv: Move((data & 0xFFFF) as u16),
        score: ((data >> 16) & 0xFFFF) as u16 as i16,
        eval: ((data >> 32) & 0xFFFF) as u16 as i16,
        depth: ((data >> 48) & 0xFF) as u8,
        bound: ((data >> BOUND_SHIFT) & 0x3) as u8,
        age: ((data >> AGE_SHIFT) & 0x3F) as u8,
    }
}

#[inline]
fn ply_offset(ply: usize) -> i32 {
    i32::try_from(ply).unwrap_or(i32::MAX)
}

#[inline]
pub fn score_to_tt(score: i32, ply: usize) -> i16 {
    let p = ply_offset(ply);
    let adjusted = if score > MATE_SCORE {
        TB_WIN_IN_MAX_PLY - 1
    } else if score < -MATE_SCORE {
        -(TB_WIN_IN_MAX_PLY - 1)
    } else if score >= MATE_THRESHOLD {
        score.saturating_add(p).clamp(MATE_THRESHOLD, MATE_SCORE)
    } else if score <= -MATE_THRESHOLD {
        score.saturating_sub(p).clamp(-MATE_SCORE, -MATE_THRESHOLD)
    } else if score >= TB_WIN_IN_MAX_PLY {
        score.saturating_add(p).clamp(TB_WIN_IN_MAX_PLY, TB_WIN)
    } else if score <= -TB_WIN_IN_MAX_PLY {
        score.saturating_sub(p).clamp(-TB_WIN, -TB_WIN_IN_MAX_PLY)
    } else {
        score
    };
    adjusted as i16
}

#[inline]
pub fn score_from_tt(score: i16, ply: usize) -> i32 {
    let p = ply_offset(ply);
    let s = (score as i32).clamp(-MATE_SCORE, MATE_SCORE);
    if s >= MATE_THRESHOLD {
        s.saturating_sub(p).clamp(MATE_THRESHOLD, MATE_SCORE)
    } else if s <= -MATE_THRESHOLD {
        s.saturating_add(p).clamp(-MATE_SCORE, -MATE_THRESHOLD)
    } else if s >= TB_WIN_IN_MAX_PLY {
        s.saturating_sub(p).clamp(TB_WIN_IN_MAX_PLY, TB_WIN)
    } else if s <= -TB_WIN_IN_MAX_PLY {
        s.saturating_add(p).clamp(-TB_WIN, -TB_WIN_IN_MAX_PLY)
    } else {
        s
    }
}

impl TranspositionTable {
    pub fn new(mb: usize) -> Self {
        Self::try_new(mb).unwrap_or_else(|_| Self::minimal())
    }

    pub fn try_new(mb: usize) -> Result<Self, String> {
        let bytes = mb
            .max(1)
            .checked_mul(BYTES_PER_MB)
            .ok_or_else(|| format!("Hash size {} MB is too large for this platform", mb))?;
        let num_buckets = (bytes / std::mem::size_of::<Bucket>()).max(1);
        let mut buckets: Vec<Bucket> = crate::hugepage::reserve(num_buckets)
            .map_err(|e| format!("Failed to allocate {} MB hash table: {}", mb, e))?;
        buckets.extend((0..num_buckets).map(|_| Bucket::new()));
        Ok(Self {
            buckets,
            age: AtomicU8::new(0),
            histories: Mutex::new(Vec::new()),
        })
    }

    pub fn minimal() -> Self {
        Self {
            buckets: vec![Bucket::new()],
            age: AtomicU8::new(0),
            histories: Mutex::new(Vec::new()),
        }
    }

    fn lock_histories(&self) -> MutexGuard<'_, Vec<Option<Box<Histories>>>> {
        self.histories
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
    }

    pub fn take_histories(&self, tid: usize) -> Box<Histories> {
        let kept = self.lock_histories().get_mut(tid).and_then(Option::take);
        kept.unwrap_or_else(Histories::new)
    }

    pub fn store_histories(&self, tid: usize, histories: Box<Histories>) {
        let mut slots = self.lock_histories();
        if slots.len() <= tid {
            slots.resize_with(tid + 1, || None);
        }
        slots[tid] = Some(histories);
    }

    pub fn clear(&self) {
        for bucket in &self.buckets {
            for entry in &bucket.entries {
                entry.key.store(0, Ordering::Relaxed);
                entry.data.store(0, Ordering::Relaxed);
            }
        }
        self.age.store(0, Ordering::Relaxed);
        self.lock_histories().clear();
    }

    pub fn new_search(&self) {
        let prev = self.age.load(Ordering::Relaxed);
        self.age
            .store((prev.wrapping_add(1)) & 0x3F, Ordering::Relaxed);
    }

    #[inline]
    fn bucket_index(&self, hash: u64) -> usize {
        ((hash as u128 * self.buckets.len() as u128) >> 64) as usize
    }

    #[inline(always)]
    pub fn prefetch(&self, hash: u64) {
        #[cfg(target_arch = "x86_64")]
        {
            use std::arch::x86_64::{_mm_prefetch, _MM_HINT_T0};
            let bucket: *const Bucket = &self.buckets[self.bucket_index(hash)];
            unsafe { _mm_prefetch::<_MM_HINT_T0>(bucket.cast::<i8>()) };
        }
        #[cfg(not(target_arch = "x86_64"))]
        let _ = hash;
    }

    #[inline]
    pub fn probe(&self, hash: u64) -> Option<TTEntry> {
        let bucket = &self.buckets[self.bucket_index(hash)];
        for slot in &bucket.entries {
            let d = slot.data.load(Ordering::Relaxed);
            let k = slot.key.load(Ordering::Relaxed);
            if (k ^ d) == hash {
                let entry = unpack_data(d);
                if entry.bound != BOUND_NONE {
                    return Some(entry);
                }
            }
        }
        None
    }

    #[inline]
    #[allow(clippy::too_many_arguments)]
    pub fn store(
        &self,
        hash: u64,
        mv: Move,
        score: i32,
        eval: i32,
        depth: u8,
        bound: u8,
        ply: usize,
    ) {
        let cur_age = self.age.load(Ordering::Relaxed);
        let bucket = &self.buckets[self.bucket_index(hash)];

        let mut replace_idx = 0usize;
        let mut lowest_priority = i32::MAX;

        for (i, slot) in bucket.entries.iter().enumerate() {
            let d = slot.data.load(Ordering::Relaxed);
            let k = slot.key.load(Ordering::Relaxed);
            let entry = unpack_data(d);

            if entry.bound == BOUND_NONE {
                replace_idx = i;
                break;
            }

            if (k ^ d) == hash {
                let keep_mv = if mv.0 != 0 { mv } else { entry.mv };
                if bound == BOUND_EXACT
                    || depth as i32 + 4 >= entry.depth as i32
                    || entry.age != cur_age
                {
                    let packed = pack_data(
                        keep_mv,
                        score_to_tt(score, ply),
                        eval.clamp(i16::MIN as i32 + 1, i16::MAX as i32) as i16,
                        depth,
                        bound,
                        cur_age,
                    );
                    slot.key.store(hash ^ packed, Ordering::Relaxed);
                    slot.data.store(packed, Ordering::Relaxed);
                }
                return;
            }

            let age_diff = (cur_age.wrapping_sub(entry.age) & 0x3F) as i32;
            let priority = entry.depth as i32 - 8 * age_diff;
            if priority < lowest_priority {
                lowest_priority = priority;
                replace_idx = i;
            }
        }

        let packed = pack_data(
            mv,
            score_to_tt(score, ply),
            eval.clamp(i16::MIN as i32 + 1, i16::MAX as i32) as i16,
            depth,
            bound,
            cur_age,
        );
        let slot = &bucket.entries[replace_idx];
        slot.key.store(hash ^ packed, Ordering::Relaxed);
        slot.data.store(packed, Ordering::Relaxed);
    }

    pub fn hashfull(&self) -> u32 {
        let cur_age = self.age.load(Ordering::Relaxed);
        let sample_buckets = self.buckets.len().min(250);
        let mut used = 0u32;
        let mut total = 0u32;

        for bucket in &self.buckets[..sample_buckets] {
            for slot in &bucket.entries {
                total += 1;
                let d = slot.data.load(Ordering::Relaxed);
                let entry = unpack_data(d);
                if entry.bound != BOUND_NONE && entry.age == cur_age {
                    used += 1;
                }
            }
        }

        (used * 1000).checked_div(total).unwrap_or(0)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn impossible_sizes_fail_gracefully() {
        assert!(TranspositionTable::try_new(usize::MAX).is_err());
        assert!(TranspositionTable::try_new(usize::MAX / BYTES_PER_MB).is_err());
    }

    #[test]
    fn tt_scores_roundtrip_and_never_overflow() {
        for ply in [0usize, 1, 7, 63, 127] {
            for score in [-500, 0, 123, 30000, -30000, TB_WIN_IN_MAX_PLY - 1] {
                assert_eq!(score_from_tt(score_to_tt(score, ply), ply), score);
            }
            for dist in [0i32, 1, 5, 40] {
                let win = MATE_SCORE - ply as i32 - dist;
                assert_eq!(score_from_tt(score_to_tt(win, ply), ply), win);
                assert_eq!(score_from_tt(score_to_tt(-win, ply), ply), -win);
                let stored = score_to_tt(win, ply);
                assert_eq!(score_from_tt(stored, 0), MATE_SCORE - dist);
            }
        }
        for huge in [209_709_602, i32::MAX, MATE_SCORE + 1, 32_500] {
            for ply in [0usize, 100, usize::MAX] {
                let stored = score_to_tt(huge, ply) as i32;
                assert!(stored > 0 && stored < MATE_THRESHOLD);
                let neg = score_to_tt(-huge, ply) as i32;
                assert!(neg < 0 && neg > -MATE_THRESHOLD);
                assert!(score_from_tt(stored as i16, ply).abs() < MATE_THRESHOLD);
            }
        }
        assert_eq!(score_to_tt(i32::MIN, 0) as i32, -(TB_WIN_IN_MAX_PLY - 1));
        for raw in [i16::MIN, i16::MIN + 1, i16::MAX, 31_500, -31_500] {
            for ply in [0usize, 200, usize::MAX] {
                let s = score_from_tt(raw, ply);
                assert!((-MATE_SCORE..=MATE_SCORE).contains(&s));
            }
        }
        assert_eq!(score_to_tt(MATE_SCORE - 1, usize::MAX) as i32, MATE_SCORE);
    }

    #[test]
    fn tb_scores_follow_ply_and_stay_in_tb_range() {
        for ply in [0usize, 1, 7, 63, 127] {
            for dist in [0i32, 1, 5, 40] {
                let win = TB_WIN - ply as i32 - dist;
                if win < TB_WIN_IN_MAX_PLY {
                    continue;
                }
                assert_eq!(score_from_tt(score_to_tt(win, ply), ply), win);
                assert_eq!(score_from_tt(score_to_tt(-win, ply), ply), -win);
                let stored = score_to_tt(win, ply);
                assert_eq!(score_from_tt(stored, 0), TB_WIN - dist);
                assert_eq!(score_from_tt(score_to_tt(-win, ply), 0), -(TB_WIN - dist));
            }
        }
        for score in [TB_WIN, TB_WIN_IN_MAX_PLY, TB_WIN - 1] {
            for (store_ply, read_ply) in [(0usize, 127usize), (127, 0), (200, 0), (0, usize::MAX)] {
                for s in [score, -score] {
                    let out = score_from_tt(score_to_tt(s, store_ply), read_ply);
                    assert!(out.abs() >= TB_WIN_IN_MAX_PLY, "{} {}", s, out);
                    assert!(out.abs() <= TB_WIN, "{} {}", s, out);
                    assert_eq!(out.signum(), s.signum());
                }
            }
        }
        assert_eq!(
            score_to_tt(TB_WIN_IN_MAX_PLY - 1, 50) as i32,
            TB_WIN_IN_MAX_PLY - 1
        );
        assert_eq!(
            score_from_tt((TB_WIN_IN_MAX_PLY - 1) as i16, 50),
            TB_WIN_IN_MAX_PLY - 1
        );
    }

    #[test]
    fn out_of_range_scores_never_enter_the_tb_band() {
        for huge in [MATE_SCORE + 1, 32_500, 209_709_602, i32::MAX] {
            for ply in [0usize, 1, 100, usize::MAX] {
                let stored = score_to_tt(huge, ply) as i32;
                assert_eq!(stored, TB_WIN_IN_MAX_PLY - 1);
                let neg = score_to_tt(-huge, ply) as i32;
                assert_eq!(neg, -(TB_WIN_IN_MAX_PLY - 1));
                for read_ply in [0usize, 1, 127] {
                    assert!(score_from_tt(stored as i16, read_ply) < TB_WIN_IN_MAX_PLY);
                    assert!(score_from_tt(neg as i16, read_ply) > -TB_WIN_IN_MAX_PLY);
                }
            }
        }
        assert_eq!(score_to_tt(i32::MIN, 0) as i32, -(TB_WIN_IN_MAX_PLY - 1));
    }

    #[test]
    fn small_tables_allocate_and_hashfull_is_zero() {
        let tt = TranspositionTable::try_new(1).expect("1 MB table");
        assert_eq!(
            tt.buckets.len(),
            BYTES_PER_MB / std::mem::size_of::<Bucket>()
        );
        assert_eq!(tt.hashfull(), 0);
        assert_eq!(TranspositionTable::minimal().buckets.len(), 1);
    }
}
