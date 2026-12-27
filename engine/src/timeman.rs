use std::sync::{Arc, OnceLock};
use std::time::{Duration, Instant};

use crate::bitboard::WHITE;
use crate::tt::{MATE_SCORE, MATE_THRESHOLD};

pub const DEFAULT_MOVE_OVERHEAD_MS: u64 = 30;
pub const MAX_SEARCH_DEPTH: u32 = 128;
const MAX_TIME_MS: u64 = 1_000_000_000_000;
const POLL_INTERVAL: u64 = 1024;
const CLOCK_POLL_INTERVAL: u64 = 256;

#[derive(Debug, Default)]
pub struct PonderState {
    hit: OnceLock<Instant>,
}

impl PonderState {
    pub fn ponderhit(&self) {
        let _ = self.hit.set(Instant::now());
    }

    #[inline]
    pub fn is_pondering(&self) -> bool {
        self.hit.get().is_none()
    }
}

#[derive(Clone, Debug, Default)]
pub struct SearchLimits {
    pub ponder: Option<Arc<PonderState>>,
    pub multipv: usize,
    pub wtime: Option<u64>,
    pub btime: Option<u64>,
    pub winc: Option<u64>,
    pub binc: Option<u64>,
    pub movestogo: Option<u64>,
    pub movetime: Option<u64>,
    pub depth: Option<u32>,
    pub nodes: Option<u64>,
    pub mate: Option<u32>,
    pub infinite: bool,
    pub move_overhead: u64,
}

pub struct TimeManager {
    start: Instant,
    soft_limit: Option<Duration>,
    hard_limit: Option<Duration>,
    pub max_depth: u32,
    pub max_nodes: Option<u64>,
    mate_moves: Option<u32>,
    has_clock: bool,
    ponder: Option<Arc<PonderState>>,
}

impl TimeManager {
    pub fn new(limits: &SearchLimits, side: usize) -> Self {
        let max_depth = limits
            .depth
            .unwrap_or(MAX_SEARCH_DEPTH)
            .clamp(1, MAX_SEARCH_DEPTH);
        let max_nodes = limits.nodes;

        let clamp_ms = |v: Option<u64>| v.map(|ms| ms.min(MAX_TIME_MS));
        let move_overhead = limits.move_overhead.min(MAX_TIME_MS);

        let (soft_limit, hard_limit, has_clock) = if limits.infinite {
            (None, None, false)
        } else if let Some(mt) = clamp_ms(limits.movetime) {
            let eff = mt.saturating_sub(move_overhead).max(1);
            let dur = Duration::from_millis(eff);
            (Some(dur), Some(dur), false)
        } else {
            let my_time = clamp_ms(if side == WHITE {
                limits.wtime
            } else {
                limits.btime
            });
            let my_inc = clamp_ms(if side == WHITE {
                limits.winc
            } else {
                limits.binc
            })
            .unwrap_or(0);

            if let Some(t) = my_time {
                let remaining = t.saturating_sub(move_overhead);
                if remaining == 0 {
                    let dur = Duration::from_millis(1);
                    (Some(dur), Some(dur), true)
                } else if let Some(mtg) = limits.movestogo {
                    let mtg = mtg.max(1);
                    let base = remaining / mtg + (my_inc * 3) / 4;
                    let soft = ((base * 85) / 100)
                        .min((remaining * 60) / 100)
                        .clamp(1, remaining);
                    let hard = ((base * 250) / 100)
                        .min((remaining * 80) / 100)
                        .clamp(soft, remaining);
                    (
                        Some(Duration::from_millis(soft)),
                        Some(Duration::from_millis(hard)),
                        true,
                    )
                } else {
                    let base = remaining / 25 + (my_inc * 3) / 4;
                    let soft = ((base * 75) / 100).min(remaining / 3).clamp(1, remaining);
                    let hard = ((base * 300) / 100)
                        .min((remaining * 70) / 100)
                        .clamp(soft, remaining);
                    (
                        Some(Duration::from_millis(soft)),
                        Some(Duration::from_millis(hard)),
                        true,
                    )
                }
            } else {
                (None, None, false)
            }
        };

        Self {
            start: Instant::now(),
            soft_limit,
            hard_limit,
            max_depth,
            max_nodes,
            mate_moves: limits.mate.filter(|&m| m > 0),
            has_clock,
            ponder: limits.ponder.clone(),
        }
    }

    #[inline]
    fn clock_elapsed(&self) -> Option<Duration> {
        match &self.ponder {
            None => Some(self.start.elapsed()),
            Some(p) => p.hit.get().map(Instant::elapsed),
        }
    }

    #[inline]
    pub fn mate_limit_reached(&self, score: i32) -> bool {
        match self.mate_moves {
            Some(m) => score >= MATE_THRESHOLD && i64::from(MATE_SCORE - score) <= 2 * i64::from(m),
            None => false,
        }
    }

    #[inline]
    pub fn elapsed(&self) -> Duration {
        self.start.elapsed()
    }

    #[inline]
    pub fn has_clock_limit(&self) -> bool {
        self.has_clock
    }

    #[inline]
    pub fn uses_dynamic_soft(&self) -> bool {
        self.has_clock
    }

    #[inline]
    pub fn soft_limit_reached(&self) -> bool {
        match self.soft_limit {
            Some(limit) => self.clock_elapsed().is_some_and(|e| e >= limit),
            None => false,
        }
    }

    #[inline]
    pub fn soft_limit_scaled_reached(&self, scale: f64) -> bool {
        let base = match self.soft_limit {
            Some(limit) => limit,
            None => return false,
        };
        let scale = if scale.is_nan() { 1.0 } else { scale.max(0.0) };
        let scaled_secs = base.as_secs_f64() * scale;
        let limit_secs = match self.hard_limit {
            Some(hard) => scaled_secs.min(hard.as_secs_f64()),
            None => scaled_secs,
        };
        self.clock_elapsed()
            .is_some_and(|e| e.as_secs_f64() >= limit_secs)
    }

    pub fn poll_interval(&self) -> u64 {
        if self.hard_limit.is_some() {
            CLOCK_POLL_INTERVAL
        } else {
            POLL_INTERVAL
        }
    }

    #[inline]
    pub fn hard_limit_reached(&self) -> bool {
        match self.hard_limit {
            Some(limit) => self.clock_elapsed().is_some_and(|e| e >= limit),
            None => false,
        }
    }

    #[inline]
    pub fn nodes_limit_reached(&self, nodes: u64) -> bool {
        match self.max_nodes {
            Some(limit) => nodes >= limit,
            None => false,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::bitboard::BLACK;

    #[test]
    fn huge_clock_values_do_not_overflow() {
        for movestogo in [None, Some(1), Some(u64::MAX)] {
            let limits = SearchLimits {
                wtime: Some(u64::MAX),
                btime: Some(u64::MAX),
                winc: Some(u64::MAX),
                binc: Some(u64::MAX),
                movestogo,
                move_overhead: u64::MAX,
                ..SearchLimits::default()
            };
            for side in [WHITE, BLACK] {
                let tm = TimeManager::new(&limits, side);
                assert!(tm.has_clock_limit());
                assert!(tm.soft_limit.unwrap() <= tm.hard_limit.unwrap());
            }
        }
        let limits = SearchLimits {
            wtime: Some(u64::MAX / 2),
            winc: Some(u64::MAX / 2),
            ..SearchLimits::default()
        };
        let tm = TimeManager::new(&limits, WHITE);
        assert!(tm.hard_limit.unwrap() <= Duration::from_millis(MAX_TIME_MS));
        let limits = SearchLimits {
            movetime: Some(u64::MAX),
            ..SearchLimits::default()
        };
        assert!(TimeManager::new(&limits, WHITE).hard_limit.is_some());
    }

    #[test]
    fn mate_limit_counts_moves_not_plies() {
        let limits = SearchLimits {
            mate: Some(2),
            ..SearchLimits::default()
        };
        let tm = TimeManager::new(&limits, WHITE);
        assert!(tm.soft_limit.is_none() && tm.hard_limit.is_none());
        assert!(tm.mate_limit_reached(MATE_SCORE - 1));
        assert!(tm.mate_limit_reached(MATE_SCORE - 3));
        assert!(!tm.mate_limit_reached(MATE_SCORE - 5));
        assert!(!tm.mate_limit_reached(-(MATE_SCORE - 1)));
        assert!(!tm.mate_limit_reached(500));
        for mate in [None, Some(0)] {
            let limits = SearchLimits {
                mate,
                ..SearchLimits::default()
            };
            assert!(!TimeManager::new(&limits, WHITE).mate_limit_reached(MATE_SCORE - 1));
        }
        let limits = SearchLimits {
            mate: Some(u32::MAX),
            ..SearchLimits::default()
        };
        assert!(TimeManager::new(&limits, WHITE).mate_limit_reached(MATE_THRESHOLD));
    }

    #[test]
    fn ponder_suspends_clock_until_ponderhit() {
        let ponder = Arc::new(PonderState::default());
        let limits = SearchLimits {
            movetime: Some(40),
            move_overhead: 0,
            ponder: Some(Arc::clone(&ponder)),
            ..SearchLimits::default()
        };
        let tm = TimeManager::new(&limits, WHITE);
        std::thread::sleep(Duration::from_millis(80));
        assert!(ponder.is_pondering());
        assert!(!tm.soft_limit_reached());
        assert!(!tm.soft_limit_scaled_reached(1.0));
        assert!(!tm.hard_limit_reached());
        ponder.ponderhit();
        assert!(!ponder.is_pondering());
        assert!(!tm.hard_limit_reached());
        std::thread::sleep(Duration::from_millis(60));
        assert!(tm.soft_limit_reached());
        assert!(tm.soft_limit_scaled_reached(1.0));
        assert!(tm.hard_limit_reached());

        let plain = SearchLimits {
            movetime: Some(1),
            move_overhead: 0,
            ..SearchLimits::default()
        };
        let tm = TimeManager::new(&plain, WHITE);
        std::thread::sleep(Duration::from_millis(5));
        assert!(tm.hard_limit_reached());
    }
}
