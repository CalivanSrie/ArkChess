// Copyright 2026–2027 Natthaphak Phongsakhot (ArkadianHaus)
// SPDX-License-Identifier: GPL-3.0-or-later

use std::io::{self, Write};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::OnceLock;
use std::time::Duration;

use crate::bitboard::{
    bishop_attacks, king_attacks, knight_attacks, pawn_attacks, rook_attacks, sq_bb, Bitboard,
    BISHOP, BLACK, KING, KNIGHT, PAWN, QUEEN, ROOK, WHITE,
};
use crate::board::Board;
use crate::eval;
use crate::movegen::{
    generate_legal, generate_legal_noisy, has_legal_move, Move, FLAG_EP, MAX_MOVES,
};
use crate::nnue::{AccumulatorStack, NnueNetwork};
use crate::syzygy::{piece_count, RootMove, Tablebases};
use crate::timeman::{SearchLimits, TimeManager};
use crate::tt::{
    score_from_tt, TTEntry, TranspositionTable, BOUND_EXACT, BOUND_LOWER, BOUND_UPPER, MATE_SCORE,
    MATE_THRESHOLD, TB_WIN, TB_WIN_IN_MAX_PLY,
};
use crate::zobrist::ZOBRIST;

pub const MAX_PLY: usize = 128;
pub const MOVE_NULL: Move = Move(0);
const NULL_MOVE_SENTINEL: u64 = 0;
const NO_PIECE: usize = 6;
const RULE50_SAFE_HALFMOVE: u16 = 90;
const STOP_POLL_INTERVAL: Duration = Duration::from_millis(1);

const INF: i32 = 32500;
const EVAL_NONE: i32 = -INF - 1;
const _: () = assert!(EVAL_NONE > i16::MIN as i32 && MAX_EVAL < i16::MAX as i32);
const MAX_EVAL: i32 = 30000;
const MAX_HISTORY: i32 = 16384;
const _: () = assert!(MAX_HISTORY <= i16::MAX as i32);

const CORR_SIZE: usize = 16384;
const CORR_GRAIN: i32 = 256;
const CORR_WEIGHT_SCALE: i32 = 256;
const CORR_MAX: i32 = CORR_GRAIN * 64;
const CORR_PAWN_SHARE: i32 = 160;
const CORR_NON_PAWN_SHARE: i32 = 48;
const CORR_SHARE_SCALE: i32 = 256;
const NON_PAWN_KEYS: [(usize, u64); 5] = [
    (KNIGHT, 0x9E37_79B9_7F4A_7C15),
    (BISHOP, 0xC2B2_AE3D_27D4_EB4F),
    (ROOK, 0x1656_67B1_9E37_79F9),
    (QUEEN, 0xD6E8_FEB8_6659_FD93),
    (KING, 0xA076_1D64_78BD_642F),
];

const CONT_HIST_SIZE: usize = 12 * 64 * 12 * 64;
const PLY_MOVE_NONE: (u16, u16) = (u16::MAX, 0);
const HISTORY_PRUNE_PER_DEPTH: i32 = 3500;
const PROBCUT_MIN_DEPTH: i32 = 5;
const PROBCUT_MARGIN: i32 = 200;

const SEE_VALUES: [i32; 6] = [100, 320, 330, 500, 900, 20000];
const MVV_LVA_VALUES: [i32; 6] = [100, 320, 330, 500, 900, 10000];

const SCORE_TT: i32 = 1_000_000_000;
const SCORE_GOOD_CAP: i32 = 500_000_000;
const SCORE_PROMO: i32 = 400_000_000;
const SCORE_KILLER_1: i32 = 300_000_000;
const SCORE_KILLER_2: i32 = 290_000_000;
const SCORE_COUNTERMOVE: i32 = 280_000_000;
const SCORE_BAD_CAP: i32 = -500_000_000;

#[inline]
pub const fn is_capture(mv: Move) -> bool {
    (mv.flag() & 4) != 0
}

#[inline]
fn mix64(mut z: u64) -> u64 {
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

#[inline]
fn pawn_key(board: &Board) -> u64 {
    let wp = board.pieces[PAWN] & board.colors[WHITE];
    let bp = board.pieces[PAWN] & board.colors[BLACK];
    mix64(wp) ^ mix64(bp.rotate_left(17) ^ 0x9E37_79B9_7F4A_7C15)
}

#[inline]
fn pawn_corr_idx(board: &Board) -> usize {
    (pawn_key(board) as usize) & (CORR_SIZE - 1)
}

#[inline]
fn non_pawn_corr_idx(board: &Board, color: usize) -> usize {
    let own = board.colors[color];
    let key = NON_PAWN_KEYS.iter().fold(0u64, |key, &(kind, factor)| {
        key ^ (board.pieces[kind] & own).wrapping_mul(factor)
    });
    (mix64(key) as usize) & (CORR_SIZE - 1)
}

#[derive(Clone, Copy)]
struct CorrIndex {
    side: usize,
    pawn: usize,
    non_pawn: [usize; 2],
}

impl CorrIndex {
    #[inline]
    fn new(board: &Board) -> Self {
        Self {
            side: board.side,
            pawn: pawn_corr_idx(board),
            non_pawn: [
                non_pawn_corr_idx(board, WHITE),
                non_pawn_corr_idx(board, BLACK),
            ],
        }
    }
}

#[inline]
fn piece_code(board: &Board, mv: Move) -> usize {
    board.side * 6 + ((board.mailbox[mv.from()] as usize) % 6)
}

#[inline]
fn captured_kind(board: &Board, mv: Move) -> usize {
    if mv.flag() == FLAG_EP {
        PAWN
    } else {
        (board.mailbox[mv.to()] as usize) % 6
    }
}

#[inline]
fn cont_hist_index(prev_pc: usize, prev_to: usize, pc: usize, to: usize) -> usize {
    ((prev_pc * 64 + prev_to) * 12 + pc) * 64 + to
}

#[inline]
fn has_non_pawn_material(board: &Board, side: usize) -> bool {
    ((board.pieces[KNIGHT] | board.pieces[BISHOP] | board.pieces[ROOK] | board.pieces[QUEEN])
        & board.colors[side])
        != 0
}

#[inline]
fn make_null_move(board: &Board) -> Board {
    let mut b = *board;
    let had_ep = b.ep.is_some();
    b.ep = None;
    b.side ^= 1;
    b.halfmove = b.halfmove.saturating_add(1);
    if b.side == WHITE {
        b.fullmove = b.fullmove.saturating_add(1);
    }
    if had_ep {
        b.hash = b.compute_hash();
    } else {
        b.hash ^= ZOBRIST.side;
    }
    b
}

#[inline]
fn fifty_move_score(board: &Board, in_check: bool, ply: usize) -> i32 {
    if in_check && generate_legal(board).as_slice().is_empty() {
        -MATE_SCORE + ply as i32
    } else {
        0
    }
}

#[inline]
fn tb_value(wdl: i32, ply: usize) -> (i32, u8) {
    let win = TB_WIN - ply as i32;
    if wdl < -1 {
        (-win, BOUND_UPPER)
    } else if wdl > 1 {
        (win, BOUND_LOWER)
    } else {
        (2 * wdl, BOUND_EXACT)
    }
}

#[inline]
fn singular_beta(tt_score: i32, depth: i32) -> i32 {
    (tt_score - 2 * depth).max(-TB_WIN_IN_MAX_PLY + 1)
}

#[inline]
fn attackers_to(board: &Board, sq: usize, occ: Bitboard) -> Bitboard {
    let white_pawns = pawn_attacks(BLACK, sq) & board.pieces[PAWN] & board.colors[WHITE];
    let black_pawns = pawn_attacks(WHITE, sq) & board.pieces[PAWN] & board.colors[BLACK];
    let knights = knight_attacks(sq) & board.pieces[KNIGHT];
    let kings = king_attacks(sq) & board.pieces[KING];
    let diag = bishop_attacks(sq, occ) & (board.pieces[BISHOP] | board.pieces[QUEEN]);
    let orth = rook_attacks(sq, occ) & (board.pieces[ROOK] | board.pieces[QUEEN]);
    white_pawns | black_pawns | knights | kings | diag | orth
}

pub fn see_ge(board: &Board, mv: Move, threshold: i32) -> bool {
    let from = mv.from();
    let to = mv.to();
    let flag = mv.flag();

    let moving_kind = (board.mailbox[from] as usize) % 6;
    let mut value = if flag == FLAG_EP {
        SEE_VALUES[PAWN]
    } else if is_capture(mv) {
        let cap_kind = (board.mailbox[to] as usize) % 6;
        SEE_VALUES[cap_kind]
    } else {
        0
    };

    let next_victim = if mv.is_promotion() {
        let promo = mv.promo_piece();
        value += SEE_VALUES[promo] - SEE_VALUES[PAWN];
        promo
    } else {
        moving_kind
    };

    let mut balance = value - threshold;
    if balance < 0 {
        return false;
    }

    balance -= SEE_VALUES[next_victim];
    if balance >= 0 {
        return true;
    }

    let mut occ = (board.colors[WHITE] | board.colors[BLACK]) ^ sq_bb(from) | sq_bb(to);
    if flag == FLAG_EP {
        let cap_sq = if board.side == WHITE { to - 8 } else { to + 8 };
        occ ^= sq_bb(cap_sq);
    }

    let diag_sliders = board.pieces[BISHOP] | board.pieces[QUEEN];
    let orth_sliders = board.pieces[ROOK] | board.pieces[QUEEN];

    let mut attackers = attackers_to(board, to, occ) & occ;
    let mut stm = board.side ^ 1;
    let mut res = 1u8;

    loop {
        let my_attackers = attackers & board.colors[stm];
        if my_attackers == 0 {
            break;
        }

        let mut piece = PAWN;
        let mut lsb = 0u64;
        while piece <= KING {
            let bb = my_attackers & board.pieces[piece];
            if bb != 0 {
                lsb = bb.isolate_lowest_one();
                break;
            }
            piece += 1;
        }

        occ ^= lsb;
        if piece == PAWN || piece == BISHOP || piece == QUEEN {
            attackers |= bishop_attacks(to, occ) & diag_sliders;
        }
        if piece == ROOK || piece == QUEEN {
            attackers |= rook_attacks(to, occ) & orth_sliders;
        }
        attackers &= occ;

        res ^= 1;
        balance = -balance - 1 - SEE_VALUES[piece];
        if balance >= 0 {
            if piece == KING && (attackers & board.colors[stm ^ 1]) != 0 {
                res ^= 1;
            }
            break;
        }

        stm ^= 1;
    }

    res != 0
}

#[inline]
fn mvv_lva(board: &Board, mv: Move) -> i32 {
    let attacker = (board.mailbox[mv.from()] as usize) % 6;
    let victim = if mv.flag() == FLAG_EP {
        PAWN
    } else if is_capture(mv) {
        (board.mailbox[mv.to()] as usize) % 6
    } else {
        PAWN
    };
    let promo_bonus = if mv.is_promotion() {
        MVV_LVA_VALUES[mv.promo_piece()]
    } else {
        0
    };
    MVV_LVA_VALUES[victim] * 16 - MVV_LVA_VALUES[attacker] + promo_bonus
}

#[inline]
fn update_history_entry(entry: &mut i16, bonus: i32) {
    let clamped = bonus.clamp(-MAX_HISTORY, MAX_HISTORY);
    let old = i32::from(*entry);
    *entry = (old + clamped - (old * clamped.abs()) / MAX_HISTORY) as i16;
}

#[inline]
fn corr_hist_updated(entry: i32, best_score: i32, raw_eval: i32, depth: i32) -> i32 {
    let diff = (best_score - raw_eval) as i64;
    let w = (depth + 1).min(16) as i64;
    let scale = CORR_WEIGHT_SCALE as i64;
    let grain = CORR_GRAIN as i64;
    let max_corr = CORR_MAX as i64;
    let e = entry as i64;
    let updated = (e * (scale - w) + diff * grain * w) / scale;
    updated.clamp(-max_corr, max_corr) as i32
}

static LMR_TABLE: OnceLock<[[i32; 64]; 64]> = OnceLock::new();

fn lmr_table() -> &'static [[i32; 64]; 64] {
    LMR_TABLE.get_or_init(build_lmr_table)
}

fn build_lmr_table() -> [[i32; 64]; 64] {
    let mut table = [[0i32; 64]; 64];
    for (d, row) in table.iter_mut().enumerate().skip(1) {
        for (m, cell) in row.iter_mut().enumerate().skip(1) {
            let r = 0.75 + (d as f64).ln() * (m as f64).ln() / 2.25;
            *cell = r as i32;
        }
    }
    table
}

pub struct SearchResult {
    pub best_move: Move,
    pub ponder_move: Move,
    pub score: i32,
    pub depth: u32,
    pub nodes: u64,
    pub tb_hits: u64,
}

#[derive(Clone, Copy)]
pub struct TbProbe<'a> {
    pub tables: &'a Tablebases,
    pub probe_limit: usize,
}

#[derive(Clone, Copy, Default)]
struct TbContext<'a> {
    tables: Option<&'a Tablebases>,
    cardinality: usize,
    hits: Option<&'a AtomicU64>,
    root: &'a [RootMove],
}

pub struct Histories {
    countermoves: [[[Move; 64]; 6]; 2],
    quiet: [[[i16; 64]; 64]; 2],
    capture: [[[[i16; 6]; 64]; 6]; 2],
    corr: Vec<[i32; CORR_SIZE]>,
    corr_non_pawn: Vec<[[i32; CORR_SIZE]; 2]>,
    cont: Vec<i16>,
}

impl Histories {
    pub fn new() -> Box<Self> {
        Box::new(Self {
            countermoves: [[[MOVE_NULL; 64]; 6]; 2],
            quiet: [[[0; 64]; 64]; 2],
            capture: [[[[0; 6]; 64]; 6]; 2],
            corr: vec![[0; CORR_SIZE]; 2],
            corr_non_pawn: vec![[[0; CORR_SIZE]; 2]; 2],
            cont: vec![0; CONT_HIST_SIZE],
        })
    }
}

struct Worker<'a> {
    tid: usize,
    tt: &'a TranspositionTable,
    nnue: Option<&'a NnueNetwork>,
    tb: TbContext<'a>,
    external_stop: &'a AtomicBool,
    internal_stop: &'a AtomicBool,
    shared_nodes: &'a AtomicU64,
    timeman: &'a TimeManager,
    report_info: bool,

    stopped: bool,
    nodes: u64,
    nodes_since_flush: u64,
    nodes_since_poll: u64,
    poll_interval: u64,
    tb_hits_since_flush: u64,
    seldepth: usize,
    completed_depth: u32,

    acc_stack: AccumulatorStack,
    hash_history: Vec<u64>,
    root_len: usize,

    pv_table: [[Move; MAX_PLY]; MAX_PLY],
    pv_len: [usize; MAX_PLY],

    eval_stack: [i32; MAX_PLY + 4],
    ply_move: [(u16, u16); MAX_PLY + 4],
    excluded: [Move; MAX_PLY + 4],
    double_ext: [u8; MAX_PLY + 4],
    cut_node: [bool; MAX_PLY + 4],

    killers: [[Move; 2]; MAX_PLY],
    hist: Box<Histories>,
    root_nodes: [[u64; 64]; 64],
    root_nodes_total: u64,

    multipv: usize,
    pv_idx: usize,
    root_excluded: Vec<Move>,
    root_tt_move: Move,

    lmr_table: &'static [[i32; 64]; 64],
}

impl<'a> Worker<'a> {
    #[allow(clippy::too_many_arguments)]
    fn new(
        tid: usize,
        tt: &'a TranspositionTable,
        nnue: Option<&'a NnueNetwork>,
        stops: (&'a AtomicBool, &'a AtomicBool),
        shared_nodes: &'a AtomicU64,
        timeman: &'a TimeManager,
        game_hashes: &[u64],
        report_info: bool,
    ) -> Box<Self> {
        let mut hash_history = Vec::with_capacity(game_hashes.len() + MAX_PLY + 8);
        hash_history.extend_from_slice(game_hashes);
        let (external_stop, internal_stop) = stops;

        Box::new(Self {
            tid,
            tt,
            nnue,
            tb: TbContext::default(),
            external_stop,
            internal_stop,
            shared_nodes,
            timeman,
            report_info,

            stopped: false,
            nodes: 0,
            nodes_since_flush: 0,
            nodes_since_poll: 0,
            poll_interval: timeman.poll_interval(),
            tb_hits_since_flush: 0,
            seldepth: 0,
            completed_depth: 0,

            acc_stack: AccumulatorStack::new(MAX_PLY + 4),
            hash_history,
            root_len: game_hashes.len(),

            pv_table: [[MOVE_NULL; MAX_PLY]; MAX_PLY],
            pv_len: [0; MAX_PLY],

            eval_stack: [EVAL_NONE; MAX_PLY + 4],
            ply_move: [PLY_MOVE_NONE; MAX_PLY + 4],
            excluded: [MOVE_NULL; MAX_PLY + 4],
            double_ext: [0; MAX_PLY + 4],
            cut_node: [false; MAX_PLY + 4],

            killers: [[MOVE_NULL; 2]; MAX_PLY],
            hist: tt.take_histories(tid),
            root_nodes: [[0; 64]; 64],
            root_nodes_total: 0,

            multipv: 1,
            pv_idx: 0,
            root_excluded: Vec::new(),
            root_tt_move: MOVE_NULL,

            lmr_table: lmr_table(),
        })
    }

    #[inline]
    fn flush_nodes(&mut self) -> u64 {
        if self.tb_hits_since_flush > 0 {
            if let Some(hits) = self.tb.hits {
                hits.fetch_add(self.tb_hits_since_flush, Ordering::Relaxed);
            }
            self.tb_hits_since_flush = 0;
        }
        let added = self.nodes_since_flush;
        self.nodes_since_flush = 0;
        if added > 0 {
            self.shared_nodes.fetch_add(added, Ordering::Relaxed) + added
        } else {
            self.shared_nodes.load(Ordering::Relaxed)
        }
    }

    #[inline]
    fn stop_requested(&self) -> bool {
        self.external_stop.load(Ordering::Acquire) || self.internal_stop.load(Ordering::Acquire)
    }

    #[inline]
    fn check_limits(&mut self) {
        self.nodes += 1;
        self.nodes_since_flush += 1;
        self.nodes_since_poll += 1;
        if self.nodes_since_poll < self.poll_interval {
            return;
        }
        self.nodes_since_poll = 0;
        let total = self.flush_nodes();
        if self.stop_requested() {
            self.stopped = true;
            return;
        }
        let has_root_move = self.completed_depth >= 1 || self.pv_table[0][0] != MOVE_NULL;
        if self.tid == 0
            && ((has_root_move && self.timeman.hard_limit_reached())
                || (self.completed_depth >= 1 && self.timeman.nodes_limit_reached(total)))
        {
            self.internal_stop.store(true, Ordering::Release);
            self.stopped = true;
        }
    }

    #[inline]
    fn evaluate_with_tt(&mut self, board: &Board, ply: usize, tt_hit: Option<TTEntry>) -> i32 {
        match tt_hit {
            Some(entry) if entry.eval as i32 != EVAL_NONE => entry.eval as i32,
            _ => self.evaluate(board, ply),
        }
    }

    #[inline]
    fn evaluate(&mut self, board: &Board, ply: usize) -> i32 {
        let raw = match self.nnue {
            Some(net) => self.acc_stack.evaluate(net, board, ply),
            None => eval::evaluate(board),
        };
        raw.clamp(-MAX_EVAL, MAX_EVAL)
    }

    #[inline]
    fn correct_eval(&self, raw_eval: i32, idx: &CorrIndex) -> i32 {
        let h = &self.hist;
        let [white, black] = &h.corr_non_pawn[idx.side];
        let sum = h.corr[idx.side][idx.pawn] * CORR_PAWN_SHARE
            + (white[idx.non_pawn[WHITE]] + black[idx.non_pawn[BLACK]]) * CORR_NON_PAWN_SHARE;
        (raw_eval + sum / (CORR_GRAIN * CORR_SHARE_SCALE))
            .clamp(-TB_WIN_IN_MAX_PLY + 1, TB_WIN_IN_MAX_PLY - 1)
    }

    #[inline]
    fn update_corrections(&mut self, idx: &CorrIndex, best_score: i32, raw_eval: i32, depth: i32) {
        let learn = |entry: &mut i32| {
            *entry = corr_hist_updated(*entry, best_score, raw_eval, depth);
        };
        let h = &mut self.hist;
        learn(&mut h.corr[idx.side][idx.pawn]);
        learn(&mut h.corr_non_pawn[idx.side][WHITE][idx.non_pawn[WHITE]]);
        learn(&mut h.corr_non_pawn[idx.side][BLACK][idx.non_pawn[BLACK]]);
    }

    #[inline]
    fn move_before(&self, ply: usize, back: usize) -> (u16, u16) {
        if ply >= back {
            self.ply_move[ply - back]
        } else {
            PLY_MOVE_NONE
        }
    }

    #[inline]
    fn cont_hist_score(&self, prev: (u16, u16), pc: usize, to: usize) -> i32 {
        if prev.0 < 12 {
            let idx = cont_hist_index(prev.0 as usize, prev.1 as usize, pc, to);
            i32::from(self.hist.cont[idx])
        } else {
            0
        }
    }

    #[inline]
    fn update_cont_hist(&mut self, prev: (u16, u16), pc: usize, to: usize, bonus: i32) {
        if prev.0 < 12 {
            let idx = cont_hist_index(prev.0 as usize, prev.1 as usize, pc, to);
            update_history_entry(&mut self.hist.cont[idx], bonus);
        }
    }

    #[inline]
    fn capt_hist_score(&self, board: &Board, mv: Move) -> i32 {
        let moving_kind = (board.mailbox[mv.from()] as usize) % 6;
        let cap_kind = captured_kind(board, mv);
        i32::from(self.hist.capture[board.side][moving_kind][mv.to()][cap_kind])
    }

    #[inline]
    fn capture_order(&self, board: &Board, mv: Move) -> i32 {
        mvv_lva(board, mv) * 32 + self.capt_hist_score(board, mv) / 32
    }

    #[inline]
    fn quiet_hist_score(&self, board: &Board, mv: Move) -> i32 {
        i32::from(self.hist.quiet[board.side][mv.from()][mv.to()])
    }

    #[inline]
    fn quiet_order(&self, board: &Board, mv: Move, pc: usize, prev: &[(u16, u16); 3]) -> i32 {
        self.quiet_hist_score(board, mv)
            + self.cont_hist_score(prev[0], pc, mv.to())
            + self.cont_hist_score(prev[1], pc, mv.to())
            + self.cont_hist_score(prev[2], pc, mv.to()) / 2
    }

    #[inline]
    fn learn_quiet(
        &mut self,
        board: &Board,
        mv: Move,
        pc: usize,
        prev: &[(u16, u16); 3],
        bonus: i32,
    ) {
        update_history_entry(&mut self.hist.quiet[board.side][mv.from()][mv.to()], bonus);
        for &before in prev {
            self.update_cont_hist(before, pc, mv.to(), bonus);
        }
    }

    #[inline]
    fn update_capt_hist(&mut self, board: &Board, mv: Move, bonus: i32) {
        let moving_kind = (board.mailbox[mv.from()] as usize) % 6;
        let cap_kind = captured_kind(board, mv);
        update_history_entry(
            &mut self.hist.capture[board.side][moving_kind][mv.to()][cap_kind],
            bonus,
        );
    }

    #[inline]
    fn is_repetition(&self, board: &Board) -> bool {
        let len = self.hash_history.len();
        if len < 3 || board.halfmove < 4 {
            return false;
        }
        if self.hash_history[len - 1] == NULL_MOVE_SENTINEL {
            return false;
        }
        let max_back = (board.halfmove as usize).min(len - 1);
        let mut pre_root_hits = 0u32;
        for d in 1..=max_back {
            let idx = len - 1 - d;
            let h = self.hash_history[idx];
            if h == NULL_MOVE_SENTINEL {
                return false;
            }
            if d.is_multiple_of(2) && h == board.hash {
                if idx >= self.root_len {
                    return true;
                }
                pre_root_hits += 1;
                if pre_root_hits >= 2 {
                    return true;
                }
            }
        }
        false
    }

    #[inline]
    fn update_nnue_for_move(&mut self, board: &Board, mv: Move, ply: usize) {
        if self.nnue.is_some() {
            self.acc_stack.push_move(board, mv, ply);
        }
    }

    #[inline]
    fn copy_nnue_for_null(&mut self, ply: usize) {
        if self.nnue.is_some() {
            self.acc_stack.push_null(ply);
        }
    }

    #[allow(clippy::needless_range_loop)]
    fn qsearch(&mut self, board: &Board, mut alpha: i32, beta: i32, ply: usize) -> i32 {
        self.check_limits();
        if self.stopped {
            return 0;
        }

        if ply > self.seldepth {
            self.seldepth = ply;
        }

        if ply >= MAX_PLY - 1 {
            return self.evaluate(board, ply);
        }

        if eval::is_insufficient_material(board) || self.is_repetition(board) {
            return 0;
        }

        let in_check = board.in_check();
        if board.halfmove >= 100 {
            return fifty_move_score(board, in_check, ply);
        }

        let is_pv = beta - alpha > 1;

        let mut tt_move = MOVE_NULL;
        let tt_hit = self.tt.probe(board.hash);
        if let Some(entry) = tt_hit {
            tt_move = entry.mv;
            if !is_pv && board.halfmove < RULE50_SAFE_HALFMOVE {
                let tt_score = score_from_tt(entry.score, ply);
                match entry.bound {
                    BOUND_EXACT => return tt_score,
                    BOUND_LOWER if tt_score >= beta => return tt_score,
                    BOUND_UPPER if tt_score <= alpha => return tt_score,
                    _ => {}
                }
            }
        }

        let raw_eval = if in_check {
            EVAL_NONE
        } else {
            self.evaluate_with_tt(board, ply, tt_hit)
        };
        let mut stand_pat = if in_check {
            raw_eval
        } else {
            self.correct_eval(raw_eval, &CorrIndex::new(board))
        };
        if let Some(entry) = tt_hit.filter(|_| board.halfmove < RULE50_SAFE_HALFMOVE) {
            let tt_s = score_from_tt(entry.score, ply);
            if tt_s.abs() < TB_WIN_IN_MAX_PLY
                && (entry.bound == BOUND_EXACT
                    || (entry.bound == BOUND_LOWER && tt_s > stand_pat)
                    || (entry.bound == BOUND_UPPER && tt_s < stand_pat))
            {
                stand_pat = tt_s;
            }
        }

        let mut best_score = -INF;
        if !in_check {
            best_score = stand_pat;
            if best_score >= beta {
                return best_score;
            }
            if best_score > alpha {
                alpha = best_score;
            }
        }

        let moves = if in_check {
            generate_legal(board)
        } else {
            generate_legal_noisy(board)
        };
        let slice = moves.as_slice();
        if slice.is_empty() {
            if in_check {
                return -MATE_SCORE + ply as i32;
            }
            if !has_legal_move(board) {
                return 0;
            }
        }

        let mut cand_moves = [MOVE_NULL; MAX_MOVES];
        let mut cand_scores = [0i32; MAX_MOVES];
        let mut cand_len = 0usize;

        for &mv in slice {
            let score = if mv == tt_move {
                SCORE_TT
            } else if is_capture(mv) {
                SCORE_GOOD_CAP + self.capture_order(board, mv)
            } else if mv.is_promotion() {
                SCORE_PROMO + mv.promo_piece() as i32
            } else {
                self.quiet_hist_score(board, mv)
            };
            cand_moves[cand_len] = mv;
            cand_scores[cand_len] = score;
            cand_len += 1;
        }

        let mut best_move = MOVE_NULL;

        for i in 0..cand_len {
            let mut best_idx = i;
            let mut best_s = cand_scores[i];
            for j in (i + 1)..cand_len {
                if cand_scores[j] > best_s {
                    best_s = cand_scores[j];
                    best_idx = j;
                }
            }
            cand_moves.swap(i, best_idx);
            cand_scores.swap(i, best_idx);

            let mv = cand_moves[i];

            if in_check
                && best_score > -TB_WIN_IN_MAX_PLY
                && !is_capture(mv)
                && !mv.is_promotion()
                && mv != tt_move
            {
                continue;
            }

            if !in_check {
                if !mv.is_promotion() {
                    let victim_val = if mv.flag() == FLAG_EP {
                        SEE_VALUES[PAWN]
                    } else {
                        SEE_VALUES[(board.mailbox[mv.to()] as usize) % 6]
                    };
                    if alpha.abs() < TB_WIN_IN_MAX_PLY && stand_pat + victim_val + 200 < alpha {
                        continue;
                    }
                }

                if !see_ge(board, mv, 0) {
                    continue;
                }
            }

            let next_board = board.make(mv);
            self.tt.prefetch(next_board.hash);
            self.update_nnue_for_move(board, mv, ply);
            self.hash_history.push(next_board.hash);

            let score = -self.qsearch(&next_board, -beta, -alpha, ply + 1);

            self.hash_history.pop();

            if self.stopped {
                return 0;
            }

            if score > best_score {
                best_score = score;
                if score > alpha {
                    alpha = score;
                    best_move = mv;
                    if alpha >= beta {
                        break;
                    }
                }
            }
        }

        if board.halfmove < RULE50_SAFE_HALFMOVE {
            let bound = if best_score >= beta {
                BOUND_LOWER
            } else {
                BOUND_UPPER
            };
            self.tt
                .store(board.hash, best_move, best_score, raw_eval, 0, bound, ply);
        }

        best_score
    }

    #[allow(clippy::too_many_arguments)]
    fn probcut(
        &mut self,
        board: &Board,
        moves: &[Move],
        tt_move: Move,
        depth: i32,
        target: i32,
        ply: usize,
        cut_node: bool,
    ) -> Option<(Move, i32)> {
        let need = target - self.eval_stack[ply];
        let mut order = [(0i32, MOVE_NULL); MAX_MOVES];
        let mut len = 0usize;
        for &mv in moves.iter().filter(|&&mv| is_capture(mv)) {
            let score = if mv == tt_move {
                SCORE_TT
            } else {
                self.capture_order(board, mv)
            };
            order[len] = (score, mv);
            len += 1;
        }
        order[..len].sort_unstable_by_key(|&(score, _)| std::cmp::Reverse(score));

        for &(_, mv) in &order[..len] {
            if !see_ge(board, mv, need) {
                continue;
            }
            let next_board = board.make(mv);
            self.tt.prefetch(next_board.hash);
            self.update_nnue_for_move(board, mv, ply);
            self.hash_history.push(next_board.hash);
            self.ply_move[ply] = (piece_code(board, mv) as u16, mv.to() as u16);
            self.double_ext[ply + 1] = self.double_ext[ply];
            self.cut_node[ply + 1] = !cut_node;

            let mut score = -self.qsearch(&next_board, -target, -target + 1, ply + 1);
            if !self.stopped && score >= target {
                score = -self.negamax(
                    &next_board,
                    depth - 4,
                    -target,
                    -target + 1,
                    ply + 1,
                    false,
                    (board.mailbox[mv.from()] as usize) % 6,
                    mv.to(),
                );
            }
            self.hash_history.pop();
            if self.stopped {
                return None;
            }
            if score >= target {
                return Some((mv, score));
            }
        }
        None
    }

    #[allow(clippy::too_many_arguments, clippy::needless_range_loop)]
    fn negamax(
        &mut self,
        board: &Board,
        mut depth: i32,
        mut alpha: i32,
        mut beta: i32,
        ply: usize,
        prev_was_null: bool,
        prev_piece: usize,
        prev_to: usize,
    ) -> i32 {
        self.pv_len[ply] = ply;

        if ply >= MAX_PLY - 1 {
            return self.evaluate(board, ply);
        }

        let is_root = ply == 0;
        let is_pv = beta - alpha > 1;
        let cut_node = !is_pv && self.cut_node[ply];
        let in_check = board.in_check();
        let excluded = self.excluded[ply];
        let is_singular = excluded != MOVE_NULL;

        if in_check && !is_singular {
            depth += 1;
        }

        if depth <= 0 {
            return self.qsearch(board, alpha, beta, ply);
        }

        self.check_limits();
        if self.stopped {
            return 0;
        }

        if ply > self.seldepth {
            self.seldepth = ply;
        }

        if !is_root {
            if self.is_repetition(board) || eval::is_insufficient_material(board) {
                return 0;
            }
            if board.halfmove >= 100 {
                return fifty_move_score(board, in_check, ply);
            }

            alpha = alpha.max(-MATE_SCORE + ply as i32);
            beta = beta.min(MATE_SCORE - ply as i32 - 1);
            if alpha >= beta {
                return alpha;
            }
        }

        let orig_alpha = alpha;

        let mut tt_move = MOVE_NULL;
        let mut tt_score = 0;
        let tt_hit = if is_singular {
            None
        } else {
            self.tt.probe(board.hash)
        };
        if let Some(entry) = tt_hit {
            tt_move = entry.mv;
            tt_score = score_from_tt(entry.score, ply);
            if !is_pv && board.halfmove < RULE50_SAFE_HALFMOVE && entry.depth as i32 >= depth {
                match entry.bound {
                    BOUND_EXACT => return tt_score,
                    BOUND_LOWER if tt_score >= beta => return tt_score,
                    BOUND_UPPER if tt_score <= alpha => return tt_score,
                    _ => {}
                }
            }
        }
        if is_root {
            if self.root_excluded.contains(&tt_move) || !self.root_allowed(tt_move) {
                tt_move = MOVE_NULL;
            }
            if self.root_tt_move != MOVE_NULL
                && !self.root_excluded.contains(&self.root_tt_move)
                && self.root_allowed(self.root_tt_move)
            {
                tt_move = self.root_tt_move;
            }
        }

        let mut tb_floor = -INF;
        let mut tb_cap = INF;
        if !is_root
            && !is_singular
            && self.tb.cardinality > 0
            && board.halfmove == 0
            && board.castling == 0
            && piece_count(board) <= self.tb.cardinality
        {
            if let Some(wdl) = self.tb.tables.and_then(|t| t.probe_wdl(board)) {
                self.tb_hits_since_flush += 1;
                let (value, bound) = tb_value(wdl as i32, ply);
                if bound == BOUND_EXACT
                    || (bound == BOUND_LOWER && value >= beta)
                    || (bound == BOUND_UPPER && value <= alpha)
                {
                    let store_depth = (depth + 6).clamp(0, MAX_PLY as i32 - 1) as u8;
                    self.tt.store(
                        board.hash,
                        MOVE_NULL,
                        value,
                        EVAL_NONE,
                        store_depth,
                        bound,
                        ply,
                    );
                    return value;
                }
                if is_pv {
                    if bound == BOUND_LOWER {
                        tb_floor = value;
                        alpha = alpha.max(value);
                    } else {
                        tb_cap = value;
                    }
                }
            }
        }

        let raw_eval = if in_check {
            EVAL_NONE
        } else {
            self.evaluate_with_tt(board, ply, tt_hit)
        };
        let corr_idx = (!in_check).then(|| CorrIndex::new(board));
        let corrected_eval = match &corr_idx {
            Some(idx) => self.correct_eval(raw_eval, idx),
            None => raw_eval,
        };
        self.eval_stack[ply] = if in_check { EVAL_NONE } else { corrected_eval };

        let improving = if in_check {
            false
        } else if ply >= 2 && self.eval_stack[ply - 2] != EVAL_NONE {
            corrected_eval > self.eval_stack[ply - 2]
        } else if ply >= 4 && self.eval_stack[ply - 4] != EVAL_NONE {
            corrected_eval > self.eval_stack[ply - 4]
        } else {
            false
        };

        let mut static_eval = corrected_eval;
        if let Some(entry) = tt_hit {
            if tt_score.abs() < TB_WIN_IN_MAX_PLY
                && (entry.bound == BOUND_EXACT
                    || (entry.bound == BOUND_LOWER && tt_score > static_eval)
                    || (entry.bound == BOUND_UPPER && tt_score < static_eval))
            {
                static_eval = tt_score;
            }
        }

        if !is_singular
            && depth >= 4
            && tt_move == MOVE_NULL
            && board.halfmove < RULE50_SAFE_HALFMOVE
        {
            depth -= 1;
        }

        if !is_pv && !in_check && !is_singular && board.halfmove < RULE50_SAFE_HALFMOVE {
            if depth <= 7
                && beta.abs() < TB_WIN_IN_MAX_PLY
                && static_eval - 85 * (depth - improving as i32) >= beta
            {
                return beta + (static_eval - beta) / 2;
            }

            if depth <= 2 && alpha.abs() < TB_WIN_IN_MAX_PLY && static_eval + 250 * depth <= alpha {
                let q_score = self.qsearch(board, alpha, alpha + 1, ply);
                if self.stopped {
                    return 0;
                }
                if q_score <= alpha {
                    return q_score;
                }
            }

            if !prev_was_null
                && depth >= 3
                && beta.abs() < TB_WIN_IN_MAX_PLY
                && static_eval >= beta
                && has_non_pawn_material(board, board.side)
            {
                let r = 3 + depth / 3 + ((static_eval - beta) / 200).min(3);
                let null_board = make_null_move(board);
                self.copy_nnue_for_null(ply);
                self.hash_history.push(NULL_MOVE_SENTINEL);
                self.ply_move[ply] = PLY_MOVE_NONE;
                self.double_ext[ply + 1] = self.double_ext[ply];
                self.cut_node[ply + 1] = !cut_node;

                let null_score = -self.negamax(
                    &null_board,
                    depth - 1 - r,
                    -beta,
                    -beta + 1,
                    ply + 1,
                    true,
                    NO_PIECE,
                    0,
                );

                self.hash_history.pop();

                if self.stopped {
                    return 0;
                }

                if null_score >= beta {
                    return if null_score >= TB_WIN_IN_MAX_PLY {
                        beta
                    } else {
                        null_score
                    };
                }
            }
        }

        let moves = generate_legal(board);
        let slice = moves.as_slice();
        let num_moves = slice.len();
        if num_moves == 0 {
            return if in_check {
                -MATE_SCORE + ply as i32
            } else {
                0
            };
        }

        let probcut_beta = beta + PROBCUT_MARGIN - 50 * improving as i32;
        if !is_pv
            && !in_check
            && !is_singular
            && depth >= PROBCUT_MIN_DEPTH
            && beta.abs() < TB_WIN_IN_MAX_PLY
            && board.halfmove < RULE50_SAFE_HALFMOVE
            && !tt_hit.is_some_and(|e| e.depth as i32 >= depth - 3 && tt_score < probcut_beta)
        {
            let score = self.probcut(board, slice, tt_move, depth, probcut_beta, ply, cut_node);
            if self.stopped {
                return 0;
            }
            if let Some((mv, score)) = score {
                let store_depth = (depth - 3) as u8;
                self.tt.store(
                    board.hash,
                    mv,
                    score,
                    raw_eval,
                    store_depth,
                    BOUND_LOWER,
                    ply,
                );
                return if score < TB_WIN_IN_MAX_PLY {
                    score - (probcut_beta - beta)
                } else {
                    beta
                };
            }
        }

        let mut move_buf = [MOVE_NULL; MAX_MOVES];
        let mut score_buf = [0i32; MAX_MOVES];
        let mut cap_checked = [false; MAX_MOVES];

        let k1 = self.killers[ply][0];
        let k2 = self.killers[ply][1];
        let cm = if prev_piece < NO_PIECE {
            self.hist.countermoves[board.side ^ 1][prev_piece][prev_to]
        } else {
            MOVE_NULL
        };
        let prev_moves = [1, 2, 4].map(|back| self.move_before(ply, back));

        for (i, &mv) in slice.iter().enumerate() {
            move_buf[i] = mv;
            score_buf[i] = if mv == tt_move {
                SCORE_TT
            } else if is_capture(mv) {
                SCORE_GOOD_CAP + self.capture_order(board, mv)
            } else if mv.is_promotion() {
                SCORE_PROMO + mv.promo_piece() as i32
            } else if mv == k1 {
                SCORE_KILLER_1
            } else if mv == k2 {
                SCORE_KILLER_2
            } else if mv == cm {
                SCORE_COUNTERMOVE
            } else {
                self.quiet_order(board, mv, piece_code(board, mv), &prev_moves)
            };
        }

        let mut quiet_tried = [MOVE_NULL; 64];
        let mut quiet_tried_len = 0usize;
        let mut capt_tried = [MOVE_NULL; 32];
        let mut capt_tried_len = 0usize;

        let mut best_score = tb_floor;
        let mut best_move = MOVE_NULL;
        let mut moves_searched = 0usize;

        let mut idx = 0usize;
        while idx < num_moves {
            let mut best_idx = idx;
            let mut best_s = score_buf[idx];
            for j in (idx + 1)..num_moves {
                if score_buf[j] > best_s {
                    best_s = score_buf[j];
                    best_idx = j;
                }
            }
            move_buf.swap(idx, best_idx);
            score_buf.swap(idx, best_idx);
            cap_checked.swap(idx, best_idx);

            let mv = move_buf[idx];

            if mv == excluded
                || (is_root && (self.root_excluded.contains(&mv) || !self.root_allowed(mv)))
            {
                idx += 1;
                continue;
            }

            if is_capture(mv) && mv != tt_move && !cap_checked[idx] {
                cap_checked[idx] = true;
                if !see_ge(board, mv, 0) {
                    score_buf[idx] = SCORE_BAD_CAP + self.capture_order(board, mv);
                    continue;
                }
            }

            idx += 1;

            let moving_kind = (board.mailbox[mv.from()] as usize) % 6;
            let moving_pc = board.side * 6 + moving_kind;
            let is_quiet = !is_capture(mv) && !mv.is_promotion();
            let is_bad_capture = is_capture(mv) && score_buf[idx - 1] < 0;
            let is_killer_or_cm = mv == k1 || mv == k2 || mv == cm;
            let hist_score = if is_quiet {
                self.quiet_order(board, mv, moving_pc, &prev_moves)
            } else {
                0
            };

            if !is_root
                && !is_pv
                && !in_check
                && moves_searched > 0
                && best_score > -TB_WIN_IN_MAX_PLY
                && board.halfmove < RULE50_SAFE_HALFMOVE
            {
                if is_quiet {
                    if depth <= 4
                        && moves_searched
                            >= ((3 + depth * depth) as usize / if improving { 1 } else { 2 }).max(2)
                    {
                        continue;
                    }
                    if depth <= 6
                        && alpha.abs() < TB_WIN_IN_MAX_PLY
                        && static_eval + 120 * depth + 80 <= alpha
                    {
                        continue;
                    }
                    if depth <= 4 && hist_score < -HISTORY_PRUNE_PER_DEPTH * depth {
                        continue;
                    }
                    if depth <= 3 && !see_ge(board, mv, -40 * depth * depth) {
                        continue;
                    }
                } else if depth <= 5 && !see_ge(board, mv, -100 * depth) {
                    continue;
                }
            }

            let mut extension = 0i32;
            if !is_root && mv == tt_move && !is_singular && depth >= 8 {
                if let Some(tt_entry) = tt_hit {
                    if (tt_entry.bound == BOUND_LOWER || tt_entry.bound == BOUND_EXACT)
                        && tt_entry.depth as i32 >= depth - 3
                        && tt_score.abs() < TB_WIN_IN_MAX_PLY
                    {
                        let s_beta = singular_beta(tt_score, depth);
                        let s_depth = (depth - 1) / 2;

                        let saved_eval = self.eval_stack[ply];
                        self.excluded[ply] = mv;
                        let v = self.negamax(
                            board,
                            s_depth,
                            s_beta - 1,
                            s_beta,
                            ply,
                            prev_was_null,
                            prev_piece,
                            prev_to,
                        );
                        self.excluded[ply] = MOVE_NULL;
                        self.eval_stack[ply] = saved_eval;
                        self.pv_len[ply] = ply;

                        if self.stopped {
                            return 0;
                        }

                        if v < s_beta {
                            extension = 1;
                            if !is_pv && v < s_beta - 20 && self.double_ext[ply] < 6 {
                                extension = 2;
                            }
                        } else if s_beta >= beta {
                            return s_beta;
                        } else if tt_score >= beta {
                            extension = -1;
                        }
                    }
                }
            }

            let next_board = board.make(mv);
            self.tt.prefetch(next_board.hash);
            let gives_check = next_board.in_check();

            self.update_nnue_for_move(board, mv, ply);
            self.hash_history.push(next_board.hash);
            self.ply_move[ply] = (moving_pc as u16, mv.to() as u16);
            self.double_ext[ply + 1] = self.double_ext[ply] + (extension == 2) as u8;

            let nodes_before = self.nodes;
            let new_depth = (depth - 1 + extension).max(0);
            let mut score;

            if moves_searched == 0 {
                self.cut_node[ply + 1] = !is_pv && !cut_node;
                score = -self.negamax(
                    &next_board,
                    new_depth,
                    -beta,
                    -alpha,
                    ply + 1,
                    false,
                    moving_kind,
                    mv.to(),
                );
            } else {
                let mut r = 0;
                if depth >= 3 && moves_searched >= 2 && (is_quiet || is_bad_capture) && !in_check {
                    r = self.lmr_table[depth.min(63) as usize][moves_searched.min(63)];
                    if is_pv {
                        r -= 1;
                    }
                    if gives_check {
                        r -= 1;
                    }
                    if is_killer_or_cm {
                        r -= 1;
                    }
                    if !improving {
                        r += 1;
                    }
                    if cut_node {
                        r += 1;
                    }
                    if is_bad_capture {
                        r -= 1;
                    }
                    r -= (hist_score / 8192).clamp(-2, 2);
                    r = r.clamp(0, (new_depth - 1).max(0));
                }

                self.cut_node[ply + 1] = r > 0 || !cut_node;
                score = -self.negamax(
                    &next_board,
                    new_depth - r,
                    -alpha - 1,
                    -alpha,
                    ply + 1,
                    false,
                    moving_kind,
                    mv.to(),
                );

                let retry_depth = if score > best_score + 60 + 2 * new_depth {
                    new_depth + 1
                } else if score < best_score + 8 {
                    new_depth - 1
                } else {
                    new_depth
                };
                if !self.stopped && score > alpha && r > 0 && retry_depth > new_depth - r {
                    self.cut_node[ply + 1] = !cut_node;
                    score = -self.negamax(
                        &next_board,
                        retry_depth,
                        -alpha - 1,
                        -alpha,
                        ply + 1,
                        false,
                        moving_kind,
                        mv.to(),
                    );
                }

                if !self.stopped && is_pv && score > alpha {
                    self.cut_node[ply + 1] = false;
                    score = -self.negamax(
                        &next_board,
                        new_depth,
                        -beta,
                        -alpha,
                        ply + 1,
                        false,
                        moving_kind,
                        mv.to(),
                    );
                }
            }

            self.hash_history.pop();

            if self.stopped {
                return 0;
            }

            if is_root && self.tid == 0 {
                let spent = self.nodes - nodes_before;
                self.root_nodes[mv.from()][mv.to()] += spent;
                self.root_nodes_total += spent;
            }

            moves_searched += 1;

            if score > best_score {
                best_score = score;
                if score > alpha {
                    alpha = score;
                    best_move = mv;

                    self.pv_table[ply][ply] = mv;
                    let child_len = self.pv_len[ply + 1];
                    for k in (ply + 1)..child_len {
                        self.pv_table[ply][k] = self.pv_table[ply + 1][k];
                    }
                    self.pv_len[ply] = child_len;

                    if alpha >= beta {
                        let bonus = (16 * depth * depth).min(2048);
                        if is_quiet {
                            if self.killers[ply][0] != mv {
                                self.killers[ply][1] = self.killers[ply][0];
                                self.killers[ply][0] = mv;
                            }
                            if prev_piece < NO_PIECE {
                                self.hist.countermoves[board.side ^ 1][prev_piece][prev_to] = mv;
                            }
                            self.learn_quiet(board, mv, moving_pc, &prev_moves, bonus);
                            for &prev_q in &quiet_tried[..quiet_tried_len] {
                                let q_pc = piece_code(board, prev_q);
                                self.learn_quiet(board, prev_q, q_pc, &prev_moves, -bonus);
                            }
                            for &prev_c in &capt_tried[..capt_tried_len] {
                                self.update_capt_hist(board, prev_c, -bonus);
                            }
                        } else if is_capture(mv) {
                            self.update_capt_hist(board, mv, bonus);
                            for &prev_c in &capt_tried[..capt_tried_len] {
                                self.update_capt_hist(board, prev_c, -bonus);
                            }
                        }
                        break;
                    }
                }
            }

            if is_quiet {
                if quiet_tried_len < quiet_tried.len() {
                    quiet_tried[quiet_tried_len] = mv;
                    quiet_tried_len += 1;
                }
            } else if is_capture(mv) && capt_tried_len < capt_tried.len() {
                capt_tried[capt_tried_len] = mv;
                capt_tried_len += 1;
            }
        }

        if moves_searched == 0 {
            return if is_singular {
                alpha
            } else if in_check {
                -MATE_SCORE + ply as i32
            } else {
                0
            };
        }

        if is_pv {
            best_score = best_score.min(tb_cap);
        }

        if !is_singular && !(is_root && self.pv_idx > 0) && board.halfmove < RULE50_SAFE_HALFMOVE {
            let bound = if best_score >= beta {
                BOUND_LOWER
            } else if best_score > orig_alpha && best_move != MOVE_NULL {
                BOUND_EXACT
            } else {
                BOUND_UPPER
            };

            let best_is_quiet_or_null =
                best_move == MOVE_NULL || (!is_capture(best_move) && !best_move.is_promotion());
            if let Some(idx) = corr_idx.filter(|_| {
                !self.stopped
                    && best_score.abs() < TB_WIN_IN_MAX_PLY
                    && best_is_quiet_or_null
                    && !(bound == BOUND_LOWER && best_score <= corrected_eval)
                    && !(bound == BOUND_UPPER && best_score >= corrected_eval)
            }) {
                self.update_corrections(&idx, best_score, raw_eval, depth);
            }

            let store_depth = depth.clamp(0, 255) as u8;
            self.tt.store(
                board.hash,
                best_move,
                best_score,
                raw_eval,
                store_depth,
                bound,
                ply,
            );
        }

        best_score
    }

    fn iterative_deepening(&mut self, board: &Board) -> SearchResult {
        let root_moves = generate_legal(board);
        let root_slice = root_moves.as_slice();
        if root_slice.is_empty() {
            let score = if board.in_check() { -MATE_SCORE } else { 0 };
            return SearchResult {
                best_move: MOVE_NULL,
                ponder_move: MOVE_NULL,
                score,
                depth: 0,
                nodes: 0,
                tb_hits: 0,
            };
        }
        let root_count = if self.tb.root.is_empty() {
            root_slice.len()
        } else {
            self.tb.root.len()
        };

        if let Some(net) = self.nnue {
            self.acc_stack.reset(net, board);
        }

        if self.tid == 0 {
            for row in &mut self.root_nodes {
                row.fill(0);
            }
            self.root_nodes_total = 0;
        }

        let mut best_move = self.tb.root.first().map_or(root_slice[0], |m| m.mv);
        let mut best_score = 0i32;
        let mut best_pv = vec![best_move];
        let max_depth = self.timeman.max_depth;

        let mut prev_best_move = MOVE_NULL;
        let mut stability = 0usize;
        let mut prev_score: Option<i32> = None;
        let mut prev2_score: Option<i32> = None;

        let multipv = self.multipv.clamp(1, root_count);
        let mut lines: Vec<(i32, Vec<Move>)> = Vec::with_capacity(multipv);
        let mut prev_lines: Vec<(i32, Vec<Move>)> = Vec::with_capacity(multipv);
        let mut prev_depth = 0u32;

        for depth in 1..=max_depth {
            if self.stop_requested() {
                self.stopped = true;
                break;
            }

            if self.tid > 0
                && depth >= 4
                && depth < max_depth
                && (depth as usize + self.tid).is_multiple_of(3)
            {
                continue;
            }

            self.seldepth = 0;
            self.double_ext[0] = 0;
            self.root_excluded.clear();
            lines.clear();

            for pv_idx in 0..multipv {
                self.pv_idx = pv_idx;
                let center = if pv_idx == 0 {
                    Some(best_score)
                } else {
                    prev_lines.get(pv_idx).map(|line| line.0)
                };
                self.root_tt_move = previous_root_move(&prev_lines, &self.root_excluded);

                let mut alpha = -INF;
                let mut beta = INF;
                let mut delta = 16 + ((self.tid as i32) % 4) * 4;

                if let Some(c) = center.filter(|c| depth >= 5 && c.abs() < TB_WIN_IN_MAX_PLY) {
                    alpha = (c - delta).max(-INF);
                    beta = (c + delta).min(INF);
                }

                let score;
                loop {
                    let s = self.negamax(board, depth as i32, alpha, beta, 0, false, NO_PIECE, 0);
                    if self.stopped {
                        score = s;
                        break;
                    }

                    if self.pv_len[0] > 0 && self.pv_table[0][0] != MOVE_NULL {
                        self.root_tt_move = self.pv_table[0][0];
                    }

                    if s <= alpha {
                        beta = (alpha + beta) / 2;
                        alpha = (s - delta).max(-INF);
                    } else if s >= beta {
                        beta = (s + delta).min(INF);
                    } else {
                        score = s;
                        break;
                    }

                    delta = delta + delta / 2 + 5;
                    if delta >= 500 {
                        alpha = -INF;
                        beta = INF;
                    }
                }

                if self.stopped {
                    break;
                }

                if pv_idx == 0 {
                    self.completed_depth = depth;
                }

                let pv_end = self.pv_len[0];
                let line_pv = if pv_end > 0 && self.pv_table[0][0] != MOVE_NULL {
                    self.pv_table[0][..pv_end].to_vec()
                } else {
                    Vec::new()
                };
                let Some(&first) = line_pv.first() else {
                    lines.push((score, line_pv));
                    break;
                };
                self.root_excluded.push(first);
                lines.push((score, line_pv));
            }
            self.pv_idx = 0;

            if lines.is_empty() {
                break;
            }

            if multipv > 1 {
                lines.sort_by_key(|line| std::cmp::Reverse(line.0));
            }

            best_score = lines[0].0;
            if let Some(&first) = lines[0].1.first() {
                best_move = first;
                best_pv.clone_from(&lines[0].1);
            }

            if self.stopped {
                if self.tid == 0 && self.report_info {
                    let total_nodes = self.flush_nodes();
                    for (i, (score, pv)) in lines.iter().enumerate() {
                        self.print_info(board, depth, *score, total_nodes, pv, Some(i + 1));
                    }
                    let searched: Vec<Move> = lines
                        .iter()
                        .filter_map(|line| line.1.first().copied())
                        .collect();
                    let stale = prev_lines
                        .iter()
                        .filter(|line| line.1.first().is_some_and(|mv| !searched.contains(mv)));
                    for (i, (score, pv)) in
                        stale.take(multipv.saturating_sub(lines.len())).enumerate()
                    {
                        let slot = lines.len() + i + 1;
                        self.print_info(board, prev_depth, *score, total_nodes, pv, Some(slot));
                    }
                }
                break;
            }

            prev_lines.clone_from(&lines);
            prev_depth = depth;

            if self.tid == 0 {
                let total_nodes = self.flush_nodes();

                if self.report_info {
                    if self.multipv == 1 {
                        self.print_info(board, depth, best_score, total_nodes, &best_pv, None);
                    } else {
                        for (i, (score, pv)) in lines.iter().enumerate() {
                            self.print_info(board, depth, *score, total_nodes, pv, Some(i + 1));
                        }
                    }
                }

                if best_move == prev_best_move {
                    stability = (stability + 1).min(4);
                } else {
                    stability = 0;
                    prev_best_move = best_move;
                }

                if root_count == 1 && self.timeman.has_clock_limit() && depth >= 4 {
                    break;
                }

                let soft_reached = if self.timeman.uses_dynamic_soft() && depth >= 6 {
                    let root_total = self.root_nodes_total.max(1);
                    let node_frac = self.root_nodes[best_move.from()][best_move.to()] as f64
                        / root_total as f64;
                    let node_factor = ((1.5 - node_frac) * 1.35).clamp(0.5, 1.6);

                    let stab_factor: f64 = [2.0, 1.4, 1.1, 0.9, 0.8][stability];

                    let score_factor = match prev_score {
                        Some(prev)
                            if best_score.abs() < TB_WIN_IN_MAX_PLY
                                && prev.abs() < TB_WIN_IN_MAX_PLY =>
                        {
                            let mut drop = prev - best_score;
                            if let Some(prev2) = prev2_score {
                                if prev2.abs() < TB_WIN_IN_MAX_PLY {
                                    let drop2 = prev2 - best_score;
                                    drop = drop.max(drop2 / 2);
                                }
                            }
                            (1.0 + drop as f64 / 100.0).clamp(0.8, 1.5)
                        }
                        _ => 1.0,
                    };

                    let scale = (node_factor * stab_factor * score_factor).clamp(0.3, 2.5);
                    self.timeman.soft_limit_scaled_reached(scale)
                } else {
                    self.timeman.soft_limit_reached()
                };

                prev2_score = prev_score;
                prev_score = Some(best_score);

                if soft_reached
                    || self.timeman.nodes_limit_reached(total_nodes)
                    || self.timeman.mate_limit_reached(best_score)
                {
                    break;
                }
            }
        }

        if self.completed_depth == 0 && self.pv_table[0][0] != MOVE_NULL {
            best_move = self.pv_table[0][0];
        }

        let total_nodes = self.flush_nodes();
        let ponder_move = self.ponder_move(board, best_move, &best_pv);

        SearchResult {
            best_move,
            ponder_move,
            score: self.root_score(best_score, &[best_move]),
            depth: self.completed_depth,
            nodes: total_nodes,
            tb_hits: 0,
        }
    }

    #[inline]
    fn root_allowed(&self, mv: Move) -> bool {
        self.tb.root.is_empty() || self.tb.root.iter().any(|m| m.mv == mv)
    }

    fn root_score(&self, score: i32, pv: &[Move]) -> i32 {
        if score.abs() >= MATE_THRESHOLD {
            return score;
        }
        pv.first()
            .and_then(|mv| self.tb.root.iter().find(|m| m.mv == *mv))
            .map_or(score, |m| m.score)
    }

    fn ponder_move(&self, board: &Board, best_move: Move, pv: &[Move]) -> Move {
        if best_move == MOVE_NULL {
            return MOVE_NULL;
        }
        let next = board.make(best_move);
        let candidate = if pv.len() >= 2 && pv[0] == best_move {
            pv[1]
        } else {
            self.tt.probe(next.hash).map_or(MOVE_NULL, |e| e.mv)
        };
        if candidate != MOVE_NULL && generate_legal(&next).as_slice().contains(&candidate) {
            candidate
        } else {
            MOVE_NULL
        }
    }

    fn print_info(
        &self,
        board: &Board,
        depth: u32,
        score: i32,
        nodes: u64,
        pv: &[Move],
        multipv: Option<usize>,
    ) {
        let elapsed = self.timeman.elapsed();
        let time_ms = elapsed.as_millis() as u64;
        let elapsed_us = elapsed.as_micros() as u64;
        let nps = if elapsed_us > 0 {
            (nodes as u128 * 1_000_000 / elapsed_us as u128) as u64
        } else {
            nodes * 1000
        };
        let hashfull = self.tt.hashfull();
        let score = self.root_score(score, pv);

        let score_str = if score >= MATE_THRESHOLD {
            let plies = MATE_SCORE - score;
            format!("mate {}", ((plies + 1) / 2).max(1))
        } else if score <= -MATE_THRESHOLD {
            let plies = MATE_SCORE + score;
            format!("mate -{}", ((plies + 1) / 2).max(1))
        } else {
            format!("cp {}", score)
        };

        let mut pv_str = String::new();
        for (i, &mv) in pv.iter().enumerate() {
            if i > 0 {
                pv_str.push(' ');
            }
            pv_str.push_str(&board.move_to_uci(mv));
        }

        let multipv_str = match multipv {
            Some(n) => format!(" multipv {}", n),
            None => String::new(),
        };
        let tbhits_str = match self.tb.hits {
            Some(hits) => format!(" tbhits {}", hits.load(Ordering::Relaxed)),
            None => String::new(),
        };

        crate::uci::emit(format_args!(
            "info depth {} seldepth {}{} score {} nodes {} nps {} time {} hashfull {}{} pv {}",
            depth,
            self.seldepth,
            multipv_str,
            score_str,
            nodes,
            nps,
            time_ms,
            hashfull,
            tbhits_str,
            pv_str
        ));
        let _ = io::stdout().flush();
    }
}

fn previous_root_move(prev_lines: &[(i32, Vec<Move>)], excluded: &[Move]) -> Move {
    prev_lines
        .iter()
        .filter_map(|line| line.1.first().copied())
        .find(|mv| !excluded.contains(mv))
        .unwrap_or(MOVE_NULL)
}

fn wait_for_stop(stop: &AtomicBool, limits: &SearchLimits) {
    while !stop.load(Ordering::Acquire)
        && (limits.infinite || limits.ponder.as_ref().is_some_and(|p| p.is_pondering()))
    {
        std::thread::sleep(STOP_POLL_INTERVAL);
    }
}

#[allow(clippy::too_many_arguments)]
pub fn search_position(
    board: &Board,
    game_hashes: &[u64],
    tt: &TranspositionTable,
    nnue: Option<&NnueNetwork>,
    tb: Option<TbProbe<'_>>,
    limits: &SearchLimits,
    threads: usize,
    stop: &AtomicBool,
    report_info: bool,
) -> SearchResult {
    tt.new_search();
    let timeman = TimeManager::new(limits, board.side);
    let shared_nodes = AtomicU64::new(0);
    let tb_hits = AtomicU64::new(0);
    let internal_stop = AtomicBool::new(false);
    let num_threads = threads.clamp(1, 256);

    let mut cardinality = 0usize;
    let mut root_tb: Vec<RootMove> = Vec::new();
    if let Some(probe) = tb {
        cardinality = probe.probe_limit.min(probe.tables.max_pieces());
        if cardinality > 0 && board.castling == 0 && piece_count(board) <= cardinality {
            if let Some(ranking) = probe.tables.rank_root_moves(board, game_hashes) {
                tb_hits.fetch_add(ranking.probes, Ordering::Relaxed);
                if ranking.dtz || ranking.moves[0].score <= 0 {
                    cardinality = 0;
                }
                root_tb = ranking.moves;
            }
        }
    }
    let tb_ctx = TbContext {
        tables: tb.map(|p| p.tables),
        cardinality,
        hits: tb.map(|_| &tb_hits),
        root: &root_tb,
    };

    let mut result = std::thread::scope(|s| {
        let stops = (stop, &internal_stop);
        for tid in 1..num_threads {
            let tt_ref = tt;
            let nodes_ref = &shared_nodes;
            let tm_ref = &timeman;
            let board_copy = *board;
            let hashes_ref = game_hashes;

            let _ = std::thread::Builder::new()
                .stack_size(8 * 1024 * 1024)
                .spawn_scoped(s, move || {
                    if stops.0.load(Ordering::Acquire) || stops.1.load(Ordering::Acquire) {
                        return;
                    }
                    let mut worker = Worker::new(
                        tid, tt_ref, nnue, stops, nodes_ref, tm_ref, hashes_ref, false,
                    );
                    worker.tb = tb_ctx;
                    let _ = worker.iterative_deepening(&board_copy);
                    tt_ref.store_histories(tid, worker.hist);
                });
        }

        let mut main_worker = Worker::new(
            0,
            tt,
            nnue,
            stops,
            &shared_nodes,
            &timeman,
            game_hashes,
            report_info,
        );
        main_worker.multipv = limits.multipv.max(1);
        main_worker.tb = tb_ctx;
        let main_res = main_worker.iterative_deepening(board);
        tt.store_histories(0, main_worker.hist);

        internal_stop.store(true, Ordering::Release);
        wait_for_stop(stop, limits);
        main_res
    });

    result.nodes = shared_nodes.load(Ordering::Relaxed);
    result.tb_hits = tb_hits.load(Ordering::Relaxed);
    result
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::board::STARTPOS_FEN;
    use std::time::Instant;

    fn on_big_stack<F: FnOnce() + Send + 'static>(f: F) {
        std::thread::Builder::new()
            .stack_size(16 * 1024 * 1024)
            .spawn(f)
            .expect("spawn test thread")
            .join()
            .expect("test thread panicked");
    }

    #[test]
    fn limits_do_not_touch_external_stop() {
        on_big_stack(|| {
            let board = Board::from_fen(STARTPOS_FEN).expect("startpos");
            let tt = TranspositionTable::new(1);
            let stop = AtomicBool::new(false);
            let limits = SearchLimits {
                nodes: Some(3000),
                ..SearchLimits::default()
            };
            for _ in 0..3 {
                let res = search_position(
                    &board,
                    &[board.hash],
                    &tt,
                    None,
                    None,
                    &limits,
                    3,
                    &stop,
                    false,
                );
                assert_ne!(res.best_move, MOVE_NULL);
                assert!(!stop.load(Ordering::SeqCst));
            }
        });
    }

    #[test]
    fn infinite_waits_for_external_stop_even_with_limits() {
        on_big_stack(|| {
            let board = Board::from_fen(STARTPOS_FEN).expect("startpos");
            let tt = TranspositionTable::new(1);
            let stop = AtomicBool::new(false);
            let limits = SearchLimits {
                nodes: Some(2000),
                movetime: Some(10),
                infinite: true,
                ..SearchLimits::default()
            };
            let delay = Duration::from_millis(300);
            let start = Instant::now();
            let res = std::thread::scope(|s| {
                s.spawn(|| {
                    std::thread::sleep(delay);
                    stop.store(true, Ordering::SeqCst);
                });
                search_position(
                    &board,
                    &[board.hash],
                    &tt,
                    None,
                    None,
                    &limits,
                    2,
                    &stop,
                    false,
                )
            });
            assert!(start.elapsed() >= delay);
            assert_ne!(res.best_move, MOVE_NULL);
        });
    }

    fn board_after(fen: &str, moves: &[&str]) -> (Board, Vec<u64>) {
        let mut board = Board::from_fen(fen).expect("fen");
        let mut hashes = vec![board.hash];
        for &m in moves {
            let mv = board.parse_uci_move(m).expect("legal move");
            board = board.make(mv);
            hashes.push(board.hash);
        }
        (board, hashes)
    }

    fn search_depth(board: &Board, hashes: &[u64], depth: u32) -> SearchResult {
        let tt = TranspositionTable::new(16);
        let stop = AtomicBool::new(false);
        let limits = SearchLimits {
            depth: Some(depth),
            ..SearchLimits::default()
        };
        search_position(board, hashes, &tt, None, None, &limits, 1, &stop, false)
    }

    #[test]
    fn histories_survive_between_searches_until_the_table_is_cleared() {
        let (board, hashes) = board_after(STARTPOS_FEN, &["e2e4", "e7e5"]);
        let tt = TranspositionTable::new(16);
        let stop = AtomicBool::new(false);
        let limits = SearchLimits {
            depth: Some(8),
            ..SearchLimits::default()
        };
        let search = || search_position(&board, &hashes, &tt, None, None, &limits, 1, &stop, false);
        let learned = |h: &Histories| h.quiet.iter().flatten().flatten().any(|&v| v != 0);

        let first = search().nodes;
        let kept = tt.take_histories(0);
        assert!(learned(&kept));
        assert!(kept.cont.iter().any(|&v| v != 0));
        assert!(!learned(&tt.take_histories(0)));
        tt.store_histories(0, kept);
        assert!(learned(&tt.take_histories(0)));

        search();
        tt.clear();
        assert!(!learned(&tt.take_histories(0)));
        tt.clear();
        assert_eq!(search().nodes, first);
    }

    fn with_worker<R>(game_hashes: &[u64], f: impl FnOnce(&mut Worker<'_>) -> R) -> R {
        let tt = TranspositionTable::new(1);
        let external = AtomicBool::new(false);
        let internal = AtomicBool::new(false);
        let nodes = AtomicU64::new(0);
        let tm = TimeManager::new(&SearchLimits::default(), WHITE);
        let mut worker = Worker::new(
            0,
            &tt,
            None,
            (&external, &internal),
            &nodes,
            &tm,
            game_hashes,
            false,
        );
        f(&mut worker)
    }

    const MATE_CASES: [(&str, i32, u32); 3] = [
        ("6k1/5ppp/8/8/8/8/5PPP/3R2K1 w - - 0 1", 1, 6),
        ("k7/8/2K5/8/8/8/8/1R6 w - - 0 1", 3, 10),
        (
            "r2qkb1r/pp2nppp/3p4/2pNN1B1/2BnP3/3P4/PPP2PPP/R2bK2R w KQkq - 1 1",
            3,
            8,
        ),
    ];

    const NO_QUEEN_FEN: &str = "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNB1KBNR w KQkq - 0 1";

    #[test]
    fn single_pre_root_repetition_is_not_a_draw() {
        on_big_stack(|| {
            let (board, hashes) = board_after(NO_QUEEN_FEN, &["g1f3", "b8c6", "f3g1", "c6b8"]);
            let res = search_depth(&board, &hashes, 8);
            assert!(res.score < -300, "score {}", res.score);
        });
    }

    #[test]
    fn third_occurrence_via_pre_root_history_is_a_draw() {
        on_big_stack(|| {
            let moves = [
                "g1f3", "b8c6", "f3g1", "c6b8", "g1f3", "b8c6", "f3g1", "c6b8", "g1f3", "b8c6",
            ];
            let (board, hashes) = board_after(NO_QUEEN_FEN, &moves);
            let res = search_depth(&board, &hashes, 8);
            assert_eq!(res.score, 0);
            assert_eq!(res.best_move.to_uci(), "f3g1");
        });
    }

    #[test]
    fn in_tree_repetition_is_a_draw_on_first_repeat() {
        on_big_stack(|| {
            let (root, root_hashes) = board_after(STARTPOS_FEN, &[]);
            with_worker(&root_hashes, |w| {
                let mut board = root;
                for m in ["g1f3", "b8c6", "f3g1", "c6b8"] {
                    board = board.make(board.parse_uci_move(m).expect("legal"));
                    w.hash_history.push(board.hash);
                }
                assert!(!w.is_repetition(&board));
                board = board.make(board.parse_uci_move("g1f3").expect("legal"));
                w.hash_history.push(board.hash);
                assert!(w.is_repetition(&board));
            });
        });
    }

    #[test]
    fn perpetual_check_inside_search_is_a_draw() {
        on_big_stack(|| {
            let (board, hashes) = board_after("6k1/6p1/8/6KQ/1r6/q2b4/8/8 w - - 0 70", &[]);
            let res = search_depth(&board, &hashes, 12);
            assert_eq!(res.score, 0);
        });
    }

    #[test]
    fn fifty_move_rule_beats_tt_cutoff_when_in_check() {
        on_big_stack(|| {
            let (board, hashes) = board_after("4k3/8/8/8/8/8/4R3/4K3 b - - 100 80", &[]);
            assert!(board.in_check());
            with_worker(&hashes, |w| {
                w.tt.store(board.hash, MOVE_NULL, 700, 0, 60, BOUND_EXACT, 1);
                assert_eq!(w.negamax(&board, 4, -1001, -1000, 1, false, NO_PIECE, 0), 0);
                assert_eq!(w.qsearch(&board, -1001, -1000, 1), 0);
            });
        });
    }

    #[test]
    fn near_fifty_move_limit_skips_tt_cutoff_and_static_pruning() {
        on_big_stack(|| {
            let (board, hashes) = board_after("7k/8/8/8/8/8/1R6/4K3 w - - 99 80", &[]);
            with_worker(&hashes, |w| {
                assert_eq!(w.negamax(&board, 2, -1, 0, 1, false, NO_PIECE, 0), 0);
                w.tt.store(board.hash, MOVE_NULL, 700, 0, 60, BOUND_EXACT, 1);
                assert_eq!(w.negamax(&board, 4, -1, 0, 1, false, NO_PIECE, 0), 0);
                assert_eq!(w.negamax(&board, 4, 699, 700, 1, false, NO_PIECE, 0), 0);
            });
        });
    }

    #[test]
    fn delta_pruning_keeps_mating_capture_when_alpha_is_mate() {
        on_big_stack(|| {
            let (board, hashes) = board_after("3r3k/6pp/8/8/8/8/6PP/3R2K1 w - - 0 1", &[]);
            with_worker(&hashes, |w| {
                assert_eq!(
                    w.qsearch(&board, MATE_SCORE - 10, MATE_SCORE - 9, 0),
                    MATE_SCORE - 1
                );
            });
        });
    }

    #[test]
    fn fifty_move_rule_still_reports_checkmate() {
        on_big_stack(|| {
            let (board, hashes) = board_after("4k3/4Q3/4K3/8/8/8/8/8 b - - 100 80", &[]);
            with_worker(&hashes, |w| {
                w.tt.store(board.hash, MOVE_NULL, 0, 0, 60, BOUND_EXACT, 1);
                assert_eq!(
                    w.negamax(&board, 4, -INF, INF, 1, false, NO_PIECE, 0),
                    -MATE_SCORE + 1
                );
                assert_eq!(w.qsearch(&board, -INF, INF, 1), -MATE_SCORE + 1);
            });
        });
    }

    #[test]
    fn mate_positions_report_shortest_mate() {
        on_big_stack(|| {
            for (fen, plies, depth) in MATE_CASES {
                let (board, hashes) = board_after(fen, &[]);
                let res = search_depth(&board, &hashes, depth);
                assert_eq!(res.score, MATE_SCORE - plies, "{}", fen);
            }
        });
    }

    #[test]
    fn go_mate_stops_once_mate_within_limit_is_found() {
        on_big_stack(|| {
            let (board, hashes) = board_after(MATE_CASES[1].0, &[]);
            let tt = TranspositionTable::new(16);
            let stop = AtomicBool::new(false);
            let limits = SearchLimits {
                mate: Some(2),
                ..SearchLimits::default()
            };
            let res = search_position(&board, &hashes, &tt, None, None, &limits, 1, &stop, false);
            assert_eq!(res.score, MATE_SCORE - 3);
            assert!(res.depth < 20, "{}", res.depth);

            let board = Board::from_fen(STARTPOS_FEN).expect("startpos");
            let limits = SearchLimits {
                mate: Some(1),
                depth: Some(4),
                ..SearchLimits::default()
            };
            let res = search_position(
                &board,
                &[board.hash],
                &tt,
                None,
                None,
                &limits,
                1,
                &stop,
                false,
            );
            assert_eq!(res.depth, 4);
        });
    }

    #[test]
    fn hard_limit_during_first_iteration_returns_searched_move() {
        on_big_stack(|| {
            let board = Board::from_fen(STARTPOS_FEN).expect("startpos");
            let tt = TranspositionTable::new(1);
            let stop = AtomicBool::new(false);
            let limits = SearchLimits {
                movetime: Some(1),
                move_overhead: 0,
                ..SearchLimits::default()
            };
            let res = search_position(
                &board,
                &[board.hash],
                &tt,
                None,
                None,
                &limits,
                4,
                &stop,
                false,
            );
            assert_ne!(res.best_move, MOVE_NULL);
            assert!(generate_legal(&board).as_slice().contains(&res.best_move));
        });
    }

    #[test]
    fn passed_hard_limit_stops_the_search_within_a_few_hundred_nodes() {
        on_big_stack(|| {
            let board = Board::from_fen(STARTPOS_FEN).expect("startpos");
            let tt = TranspositionTable::new(1);
            let (external, internal) = (AtomicBool::new(false), AtomicBool::new(false));
            let nodes = AtomicU64::new(0);
            let limits = SearchLimits {
                movetime: Some(1),
                move_overhead: 0,
                ..SearchLimits::default()
            };
            let tm = TimeManager::new(&limits, WHITE);
            std::thread::sleep(Duration::from_millis(3));
            let mut worker = Worker::new(
                0,
                &tt,
                None,
                (&external, &internal),
                &nodes,
                &tm,
                &[board.hash],
                false,
            );
            worker.completed_depth = 1;
            worker.negamax(&board, 6, -INF, INF, 1, false, NO_PIECE, 0);
            assert!(worker.stopped);
            assert!(worker.nodes <= 256, "{} nodes", worker.nodes);
        });
    }

    #[test]
    fn correction_history_converges_to_search_bias() {
        let raised = corr_hist_updated(50 * CORR_GRAIN, 60, 0, 15);
        assert!(raised > 50 * CORR_GRAIN, "{}", raised);
        let lowered = corr_hist_updated(50 * CORR_GRAIN, 40, 0, 15);
        assert!(lowered < 50 * CORR_GRAIN, "{}", lowered);
        for (raw, best) in [(0, 40), (100, 70), (-20, -55)] {
            let mut e = 0;
            for _ in 0..500 {
                e = corr_hist_updated(e, best, raw, 15);
            }
            assert!(
                ((e / CORR_GRAIN) - (best - raw)).abs() <= 1,
                "{} {}",
                e,
                best - raw
            );
        }
        assert_eq!(corr_hist_updated(0, 30000, -30000, 15), CORR_MAX);
    }

    #[test]
    fn probcut_returns_early_on_a_winning_capture_but_not_near_the_fifty_move_limit() {
        on_big_stack(|| {
            for (halfmove, cut) in [(0, true), (90, false)] {
                let fen = format!("4k3/5ppp/8/3q4/8/2N5/5PPP/3RK3 w - - {halfmove} 80");
                let (board, hashes) = board_after(&fen, &[]);
                with_worker(&hashes, |w| {
                    let v = w.negamax(&board, 6, 199, 200, 1, false, NO_PIECE, 0);
                    assert!((200..TB_WIN_IN_MAX_PLY).contains(&v), "{}", v);
                    let stored = w.tt.probe(board.hash);
                    assert_eq!(
                        stored.map(|e| (e.depth, e.bound)),
                        cut.then_some((2, BOUND_LOWER))
                    );
                    if let Some(entry) = stored {
                        assert_eq!(entry.mv.to_uci(), "c3d5");
                    }
                });
            }
        });
    }

    #[test]
    fn qsearch_in_check_still_finds_the_only_quiet_escape() {
        on_big_stack(|| {
            let (board, hashes) = board_after("6k1/5ppp/8/8/8/8/5PPP/3r2K1 w - - 0 1", &[]);
            assert!(generate_legal(&board).as_slice().is_empty());
            with_worker(&hashes, |w| {
                assert_eq!(w.qsearch(&board, -INF, INF, 1), -MATE_SCORE + 1);
            });
            let (board, hashes) = board_after("6k1/5ppp/8/8/8/7P/5PP1/3r2K1 w - - 0 1", &[]);
            with_worker(&hashes, |w| {
                assert!(w.qsearch(&board, -INF, INF, 1) > -TB_WIN_IN_MAX_PLY);
            });
        });
    }

    #[test]
    fn non_pawn_correction_key_tracks_only_its_own_colour() {
        let start = Board::from_fen(STARTPOS_FEN).expect("fen");
        let (knight_out, _) = board_after(STARTPOS_FEN, &["g1f3"]);
        let (pawn_out, _) = board_after(STARTPOS_FEN, &["e2e4"]);
        let key = |b: &Board| [non_pawn_corr_idx(b, WHITE), non_pawn_corr_idx(b, BLACK)];
        assert_ne!(key(&start)[WHITE], key(&knight_out)[WHITE]);
        assert_eq!(key(&start)[BLACK], key(&knight_out)[BLACK]);
        assert_eq!(key(&start), key(&pawn_out));
    }

    #[test]
    fn all_correction_tables_learn_the_same_bias_and_move_the_eval_towards_it() {
        on_big_stack(|| {
            let (board, hashes) = board_after(STARTPOS_FEN, &["g1f3"]);
            with_worker(&hashes, |w| {
                let idx = CorrIndex::new(&board);
                assert_eq!(w.correct_eval(10, &idx), 10);
                for _ in 0..500 {
                    w.update_corrections(&idx, 50, 10, 15);
                }
                assert!((49..=50).contains(&w.correct_eval(10, &idx)));
                w.hist.corr[idx.side][idx.pawn] = 0;
                let without_pawns = w.correct_eval(10, &idx);
                assert!((11..49).contains(&without_pawns), "{}", without_pawns);
            });
        });
    }

    #[test]
    fn near_fifty_move_limit_does_not_write_tt_or_correction_history() {
        on_big_stack(|| {
            let (board, hashes) = board_after("7k/8/8/8/8/8/1R6/4K3 w - - 92 80", &[]);
            with_worker(&hashes, |w| {
                w.negamax(&board, 3, -INF, INF, 1, false, NO_PIECE, 0);
                assert!(w.tt.probe(board.hash).is_none());
                w.qsearch(&board, -INF, INF, 1);
                assert!(w.tt.probe(board.hash).is_none());
                assert!(w.hist.corr.iter().all(|t| t.iter().all(|&e| e == 0)));
                assert!(w
                    .hist
                    .corr_non_pawn
                    .iter()
                    .flatten()
                    .flatten()
                    .all(|&e| e == 0));
            });
            let (board, hashes) = board_after("7k/8/8/8/8/8/1R6/4K3 w - - 10 80", &[]);
            with_worker(&hashes, |w| {
                w.negamax(&board, 3, -INF, INF, 1, false, NO_PIECE, 0);
                assert!(w.tt.probe(board.hash).is_some());
            });
        });
    }

    #[test]
    fn qsearch_near_fifty_move_limit_ignores_tt_stand_pat() {
        on_big_stack(|| {
            let (board, hashes) = board_after("7k/8/8/8/8/8/1R6/4K3 w - - 99 80", &[]);
            let static_eval = eval::evaluate(&board);
            for bound in [BOUND_EXACT, BOUND_LOWER] {
                with_worker(&hashes, |w| {
                    w.tt.store(board.hash, MOVE_NULL, 2000, EVAL_NONE, 60, bound, 1);
                    assert_eq!(w.qsearch(&board, 0, 1, 1), static_eval);
                    assert_eq!(w.qsearch(&board, -INF, INF, 1), static_eval);
                });
            }
        });
    }

    #[test]
    fn singular_verification_in_check_with_single_evasion_fails_low() {
        on_big_stack(|| {
            let (board, hashes) = board_after("R6k/7p/8/8/8/8/8/6K1 b - - 0 1", &[]);
            assert!(board.in_check());
            let only = generate_legal(&board);
            assert_eq!(only.as_slice().len(), 1);
            let mv = only.as_slice()[0];
            with_worker(&hashes, |w| {
                w.excluded[1] = mv;
                assert_eq!(w.negamax(&board, 3, 99, 100, 1, false, NO_PIECE, 0), 99);
            });
        });
    }

    #[test]
    fn check_extension_is_not_applied_in_singular_verification() {
        on_big_stack(|| {
            let (board, hashes) = board_after("R6k/7p/8/8/8/8/8/6K1 b - - 0 1", &[]);
            let mv = generate_legal(&board).as_slice()[0];
            with_worker(&hashes, |w| {
                w.excluded[1] = mv;
                let v = w.negamax(&board, 0, 99, 100, 1, false, NO_PIECE, 0);
                assert!(v != 99 && v.abs() < MATE_THRESHOLD, "{}", v);
            });
            with_worker(&hashes, |w| {
                let v = w.negamax(&board, 0, 99, 100, 1, false, NO_PIECE, 0);
                assert!(v.abs() < MATE_THRESHOLD, "{}", v);
            });
        });
    }

    #[test]
    fn pv_node_re_searches_zero_window_fail_high_with_full_window() {
        on_big_stack(|| {
            let (board, hashes) = board_after(STARTPOS_FEN, &[]);
            with_worker(&hashes, |w| {
                for &mv in generate_legal(&board).as_slice() {
                    let child = board.make(mv);
                    w.tt.store(child.hash, MOVE_NULL, -5000, 0, 60, BOUND_UPPER, 1);
                }
                let v = w.negamax(&board, 3, -100, 100, 0, false, NO_PIECE, 0);
                assert!(v.abs() < 1000, "{}", v);
                assert!(generate_legal(&board)
                    .as_slice()
                    .contains(&w.pv_table[0][0]));
            });
        });
    }

    const KRK_CENTER_FEN: &str = "8/8/8/3k4/8/8/1R6/4K3 w - - 0 80";

    fn krk_center(halfmove: u16) -> (Board, Vec<u64>) {
        let (mut board, _) = board_after(KRK_CENTER_FEN, &[]);
        board.halfmove = halfmove;
        (board, vec![board.hash])
    }

    #[test]
    fn iir_is_skipped_near_fifty_move_limit_so_draw_is_seen() {
        on_big_stack(|| {
            let (board, hashes) = krk_center(90);
            with_worker(&hashes, |w| {
                assert_eq!(w.negamax(&board, 10, -INF, INF, 0, false, NO_PIECE, 0), 0);
            });
            let res = search_depth(&board, &hashes, 10);
            assert_eq!(res.score, 0);
            let (board, hashes) = krk_center(0);
            let res = search_depth(&board, &hashes, 10);
            assert!(res.score > 300, "{}", res.score);
        });
    }

    #[test]
    fn multicut_near_fifty_move_limit_still_uses_tt_score_like_stockfish() {
        on_big_stack(|| {
            let (board, hashes) = krk_center(95);
            let tt_mv = board.parse_uci_move("b2b7").expect("legal");
            with_worker(&hashes, |w| {
                w.tt.store(board.hash, tt_mv, 300, 0, 10, BOUND_EXACT, 1);
                let depth = 8;
                let s_beta = 300 - 2 * depth;
                assert_eq!(
                    w.negamax(&board, depth, -1, 0, 1, false, NO_PIECE, 0),
                    s_beta
                );
                assert!(w.tt.probe(board.hash).is_some_and(|e| e.depth == 10));
            });
        });
    }

    #[test]
    fn stored_eval_is_reused_and_missing_eval_is_computed() {
        on_big_stack(|| {
            let (board, hashes) = board_after("4k3/8/8/8/8/8/1R6/4K3 w - - 0 1", &[]);
            let static_eval = eval::evaluate(&board);
            with_worker(&hashes, |w| {
                assert_eq!(w.evaluate_with_tt(&board, 1, None), static_eval);
                for (stored, expected) in [
                    (static_eval + 77, static_eval + 77),
                    (-MAX_EVAL, -MAX_EVAL),
                    (EVAL_NONE, static_eval),
                ] {
                    w.tt.clear();
                    w.tt.store(board.hash, MOVE_NULL, 0, stored, 5, BOUND_EXACT, 1);
                    let hit = w.tt.probe(board.hash);
                    assert!(hit.is_some());
                    assert_eq!(w.evaluate_with_tt(&board, 1, hit), expected);
                }
            });
        });
    }

    #[test]
    fn qsearch_does_not_clobber_deeper_tt_entry() {
        on_big_stack(|| {
            let (board, hashes) = board_after(STARTPOS_FEN, &[]);
            with_worker(&hashes, |w| {
                w.tt.store(board.hash, MOVE_NULL, 500, 0, 10, BOUND_LOWER, 1);
                let v = w.qsearch(&board, 400, 600, 1);
                assert!(v > 400 && v < 600, "{}", v);
                let e = w.tt.probe(board.hash).expect("entry kept");
                assert_eq!(e.depth, 10);
                assert_eq!(e.bound, BOUND_LOWER);
            });
        });
    }

    #[test]
    fn qsearch_stores_only_lower_or_upper_bounds() {
        on_big_stack(|| {
            let (board, hashes) = board_after(STARTPOS_FEN, &[]);
            with_worker(&hashes, |w| {
                let v = w.qsearch(&board, -INF, INF, 1);
                let e = w.tt.probe(board.hash).expect("stored");
                assert_eq!(e.depth, 0);
                assert_eq!(e.bound, BOUND_UPPER);
                assert_eq!(score_from_tt(e.score, 1), v);
            });
            let (board, hashes) = board_after("4k3/8/8/3q4/4P3/8/8/4K3 w - - 0 1", &[]);
            with_worker(&hashes, |w| {
                let v = w.qsearch(&board, 0, 1, 1);
                assert!(v >= 1, "{}", v);
                let e = w.tt.probe(board.hash).expect("stored");
                assert_eq!(e.bound, BOUND_LOWER);
                assert_eq!(e.mv.to_uci(), "e4d5");
                assert_eq!(score_from_tt(e.score, 1), v);
            });
        });
    }

    #[test]
    fn root_orders_previous_best_move_first_without_tt_move() {
        on_big_stack(|| {
            let (board, hashes) = krk_center(0);
            for &prev_best in generate_legal(&board).as_slice() {
                with_worker(&hashes, |w| {
                    w.root_tt_move = prev_best;
                    w.negamax(&board, 1, -INF, -INF + 1, 0, false, NO_PIECE, 0);
                    assert_eq!(w.pv_table[0][0], prev_best);
                });
            }
        });
    }

    #[test]
    fn root_previous_move_is_resolved_before_iir() {
        on_big_stack(|| {
            let (board, hashes) = krk_center(0);
            let legal = generate_legal(&board);
            let n = legal.as_slice().len();
            let stale = legal.as_slice()[n - 1];
            let prev_best = legal.as_slice()[n - 2];
            with_worker(&hashes, |w| {
                w.negamax(&board, 4, -INF, INF, 0, false, NO_PIECE, 0);
                assert_eq!(w.tt.probe(board.hash).expect("stored").depth, 3);
            });
            with_worker(&hashes, |w| {
                w.pv_table[0][0] = stale;
                w.root_tt_move = prev_best;
                w.negamax(&board, 4, -INF, INF, 0, false, NO_PIECE, 0);
                assert_eq!(w.tt.probe(board.hash).expect("stored").depth, 4);
            });
            with_worker(&hashes, |w| {
                w.pv_table[0][0] = stale;
                w.root_tt_move = prev_best;
                w.negamax(&board, 1, -INF, -INF + 1, 0, false, NO_PIECE, 0);
                assert_eq!(w.pv_table[0][0], prev_best);
            });
            with_worker(&hashes, |w| {
                w.tt.store(board.hash, prev_best, 0, 0, 1, BOUND_UPPER, 0);
                w.root_excluded.push(prev_best);
                w.pv_idx = 1;
                w.root_tt_move = stale;
                w.negamax(&board, 1, -INF, -INF + 1, 0, false, NO_PIECE, 0);
                assert_eq!(w.pv_table[0][0], stale);
            });
        });
    }

    #[test]
    fn multipv_root_move_comes_from_previous_line_not_last_searched() {
        let board = Board::from_fen(STARTPOS_FEN).expect("startpos");
        let mv = |s: &str| board.parse_uci_move(s).expect("legal");
        let (a, b, c) = (mv("e2e4"), mv("d2d4"), mv("g1f3"));
        let prev = vec![(40, vec![a, b]), (30, vec![b]), (20, vec![c])];
        assert_eq!(previous_root_move(&prev, &[]), a);
        assert_eq!(previous_root_move(&prev, &[a]), b);
        assert_eq!(previous_root_move(&prev, &[b]), a);
        assert_eq!(previous_root_move(&prev, &[a, b]), c);
        assert_eq!(previous_root_move(&prev, &[c, a]), b);
        assert_eq!(previous_root_move(&prev, &[a, b, c]), MOVE_NULL);
        assert_eq!(previous_root_move(&[], &[]), MOVE_NULL);
        assert_eq!(previous_root_move(&[(0, Vec::new()), (5, vec![c])], &[]), c);
    }

    fn search_multipv(fen: &str, depth: u32, multipv: usize, threads: usize) -> SearchResult {
        let board = Board::from_fen(fen).expect("fen");
        let tt = TranspositionTable::new(16);
        let stop = AtomicBool::new(false);
        let limits = SearchLimits {
            depth: Some(depth),
            multipv,
            ..SearchLimits::default()
        };
        search_position(
            &board,
            &[board.hash],
            &tt,
            None,
            None,
            &limits,
            threads,
            &stop,
            false,
        )
    }

    #[test]
    fn multipv_one_is_identical_to_default_search() {
        on_big_stack(|| {
            for fen in [STARTPOS_FEN, KRK_CENTER_FEN, MATE_CASES[2].0] {
                let base = search_multipv(fen, 8, 0, 1);
                let one = search_multipv(fen, 8, 1, 1);
                assert_eq!(base.nodes, one.nodes, "{}", fen);
                assert_eq!(base.best_move, one.best_move, "{}", fen);
                assert_eq!(base.score, one.score, "{}", fen);
                assert_eq!(base.depth, one.depth, "{}", fen);
            }
        });
    }

    #[test]
    fn multipv_keeps_best_line_first() {
        on_big_stack(|| {
            let (fen, plies, _) = MATE_CASES[0];
            for threads in [1, 3] {
                for multipv in [3, 200] {
                    let res = search_multipv(fen, 6, multipv, threads);
                    assert_eq!(res.best_move.to_uci(), "d1d8");
                    assert_eq!(res.score, MATE_SCORE - plies);
                    assert_eq!(res.depth, 6);
                }
            }
        });
    }

    #[test]
    fn multipv_lines_are_distinct_legal_and_capped_by_legal_moves() {
        on_big_stack(|| {
            let board = Board::from_fen(MATE_CASES[0].0).expect("fen");
            let legal = generate_legal(&board);
            let legal = legal.as_slice();
            let tt = TranspositionTable::new(1);
            let external = AtomicBool::new(false);
            let internal = AtomicBool::new(false);
            let nodes = AtomicU64::new(0);
            for multipv in [3, legal.len(), legal.len() + 5] {
                let limits = SearchLimits {
                    depth: Some(5),
                    ..SearchLimits::default()
                };
                let tm = TimeManager::new(&limits, board.side);
                let mut w = Worker::new(
                    0,
                    &tt,
                    None,
                    (&external, &internal),
                    &nodes,
                    &tm,
                    &[board.hash],
                    false,
                );
                w.multipv = multipv;
                tt.clear();
                let res = w.iterative_deepening(&board);
                let expected = multipv.min(legal.len());
                assert_eq!(w.root_excluded.len(), expected);
                for (i, mv) in w.root_excluded.iter().enumerate() {
                    assert!(legal.contains(mv));
                    assert!(!w.root_excluded[..i].contains(mv));
                }
                assert_eq!(w.root_excluded[0], res.best_move);
                assert_eq!(res.best_move.to_uci(), "d1d8");
                assert_eq!(w.pv_idx, 0);
            }
        });
    }

    #[test]
    fn ponder_move_is_legal_reply_to_best_move() {
        on_big_stack(|| {
            for fen in [STARTPOS_FEN, KRK_CENTER_FEN, MATE_CASES[1].0] {
                let board = Board::from_fen(fen).expect("fen");
                let res = search_multipv(fen, 7, 1, 1);
                assert_ne!(res.ponder_move, MOVE_NULL, "{}", fen);
                let next = board.make(res.best_move);
                assert!(
                    generate_legal(&next).as_slice().contains(&res.ponder_move),
                    "{}",
                    fen
                );
            }
            let res = search_multipv(MATE_CASES[0].0, 4, 1, 1);
            assert_eq!(res.best_move.to_uci(), "d1d8");
            assert_eq!(res.ponder_move, MOVE_NULL);
        });
    }

    #[test]
    fn ponder_move_falls_back_to_tt_and_rejects_illegal() {
        on_big_stack(|| {
            let (board, hashes) = board_after(STARTPOS_FEN, &[]);
            let best = board.parse_uci_move("e2e4").expect("legal");
            let next = board.make(best);
            let reply = next.parse_uci_move("e7e5").expect("legal");
            with_worker(&hashes, |w| {
                assert_eq!(w.ponder_move(&board, best, &[best]), MOVE_NULL);
                w.tt.store(next.hash, reply, 0, 0, 5, BOUND_EXACT, 0);
                assert_eq!(w.ponder_move(&board, best, &[best]), reply);
                assert_eq!(w.ponder_move(&board, best, &[]), reply);
                assert_eq!(w.ponder_move(&board, MOVE_NULL, &[]), MOVE_NULL);
                w.tt.store(next.hash, best, 0, 0, 5, BOUND_EXACT, 0);
                assert_eq!(w.ponder_move(&board, best, &[best]), MOVE_NULL);
                assert_eq!(w.ponder_move(&board, best, &[best, best]), MOVE_NULL);
            });
        });
    }

    #[test]
    fn ponder_search_waits_for_ponderhit_or_stop() {
        on_big_stack(|| {
            let board = Board::from_fen(STARTPOS_FEN).expect("startpos");
            let tt = TranspositionTable::new(1);
            let delay = Duration::from_millis(300);
            for use_stop in [false, true] {
                let stop = AtomicBool::new(false);
                let ponder = std::sync::Arc::new(crate::timeman::PonderState::default());
                let limits = SearchLimits {
                    depth: Some(3),
                    wtime: Some(50),
                    btime: Some(50),
                    ponder: Some(std::sync::Arc::clone(&ponder)),
                    ..SearchLimits::default()
                };
                let start = Instant::now();
                let res = std::thread::scope(|s| {
                    s.spawn(|| {
                        std::thread::sleep(delay);
                        if use_stop {
                            stop.store(true, Ordering::SeqCst);
                        } else {
                            ponder.ponderhit();
                        }
                    });
                    search_position(
                        &board,
                        &[board.hash],
                        &tt,
                        None,
                        None,
                        &limits,
                        2,
                        &stop,
                        false,
                    )
                });
                assert!(start.elapsed() >= delay);
                assert_eq!(res.depth, 3);
                assert!(generate_legal(&board).as_slice().contains(&res.best_move));
            }
        });
    }

    #[test]
    fn ponder_ignores_clock_until_ponderhit() {
        on_big_stack(|| {
            let board = Board::from_fen(STARTPOS_FEN).expect("startpos");
            let tt = TranspositionTable::new(16);
            let stop = AtomicBool::new(false);
            let ponder = std::sync::Arc::new(crate::timeman::PonderState::default());
            let limits = SearchLimits {
                wtime: Some(200),
                btime: Some(200),
                move_overhead: 0,
                ponder: Some(std::sync::Arc::clone(&ponder)),
                ..SearchLimits::default()
            };
            let delay = Duration::from_millis(400);
            let hit_at = std::sync::OnceLock::new();
            let res = std::thread::scope(|s| {
                s.spawn(|| {
                    std::thread::sleep(delay);
                    let _ = hit_at.set(Instant::now());
                    ponder.ponderhit();
                });
                search_position(
                    &board,
                    &[board.hash],
                    &tt,
                    None,
                    None,
                    &limits,
                    1,
                    &stop,
                    false,
                )
            });
            let after_hit = hit_at.get().expect("ponderhit sent").elapsed();
            assert!(after_hit < Duration::from_millis(1000), "{:?}", after_hit);
            assert!(generate_legal(&board).as_slice().contains(&res.best_move));

            let plain = SearchLimits {
                ponder: None,
                ..limits.clone()
            };
            tt.clear();
            let start = Instant::now();
            let base = search_position(
                &board,
                &[board.hash],
                &tt,
                None,
                None,
                &plain,
                1,
                &stop,
                false,
            );
            assert!(start.elapsed() < delay, "{:?}", start.elapsed());
            assert!(
                res.nodes > 3 * base.nodes,
                "{} vs {}",
                res.nodes,
                base.nodes
            );
        });
    }

    fn see(fen: &str, uci: &str, threshold: i32) -> bool {
        let board = Board::from_fen(fen).expect("fen");
        let mv = board.parse_uci_move(uci).expect("legal move");
        see_ge(&board, mv, threshold)
    }

    #[test]
    fn see_ge_thresholds() {
        let free_pawn = "4k3/8/8/3p4/4P3/8/8/4K3 w - - 0 1";
        assert!(see(free_pawn, "e4d5", 100));
        assert!(!see(free_pawn, "e4d5", 101));

        let defended = "4k3/8/2p5/3p4/8/8/8/3QK3 w - - 0 1";
        assert!(!see(defended, "d1d5", 0));
        assert!(see(defended, "d1d5", -800));
        assert!(!see(defended, "d1d5", -799));

        let xray = "4k3/3r4/8/3p4/8/8/3R4/3RK3 w - - 0 1";
        assert!(see(xray, "d2d5", 100));
        assert!(!see(xray, "d2d5", 101));

        let ep = "4k3/8/8/3pP3/8/8/8/4K3 w - d6 0 1";
        assert!(see(ep, "e5d6", 100));
        assert!(!see(ep, "e5d6", 101));

        let promo = "4k3/P7/8/8/8/8/8/4K3 w - - 0 1";
        assert!(see(promo, "a7a8q", 800));
        assert!(!see(promo, "a7a8q", 801));
        let defended_promo = "1r2k3/P7/8/8/8/8/8/4K3 w - - 0 1";
        assert!(see(defended_promo, "a7a8q", -100));
        assert!(!see(defended_promo, "a7a8q", -99));

        let king_cannot_recapture = "4k3/3p4/8/8/8/8/3Q4/3RK3 w - - 0 1";
        assert!(see(king_cannot_recapture, "d2d7", 100));
        let king_recaptures = "4k3/3p4/8/8/8/8/3Q4/4K3 w - - 0 1";
        assert!(!see(king_recaptures, "d2d7", 0));
        assert!(see(king_recaptures, "d2d7", -800));

        let quiet = "4k3/8/8/1p6/8/8/8/R3K3 w - - 0 1";
        assert!(see(quiet, "a1a3", 0));
        assert!(!see(quiet, "a1a3", 1));
        assert!(!see(quiet, "a1a4", 0));
        assert!(see(quiet, "a1a4", -500));
        assert!(!see(quiet, "a1a4", -499));
    }

    #[test]
    fn null_move_hash_is_consistent() {
        for fen in [
            "4k3/8/8/8/8/8/8/R3K3 w - - 99 80",
            "rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR b KQkq e3 0 1",
            "rnbqkbnr/ppp1pppp/8/3pP3/8/8/PPPP1PPP/RNBQKBNR w KQkq d6 0 3",
        ] {
            let board = Board::from_fen(fen).expect("fen");
            let null_board = make_null_move(&board);
            assert_eq!(null_board.ep, None);
            assert_eq!(null_board.hash, null_board.compute_hash());
            let mut no_ep = board;
            no_ep.ep = None;
            assert_eq!(make_null_move(&null_board).hash, no_ep.compute_hash());
        }
    }

    const KQK_FEN: &str = "8/8/8/4k3/8/8/8/4K2Q w - - 0 1";
    const KRK_FEN: &str = "8/8/8/4k3/8/8/8/R3K3 w - - 0 1";
    const HANGING_ROOK_FEN: &str = "4k3/8/8/8/8/8/1r6/1Q2K3 w - - 0 1";

    fn syzygy_tables() -> Option<Tablebases> {
        let dir = std::env::var("ARKCHESS_SYZYGY").ok()?;
        Tablebases::load(&dir).0
    }

    fn search_tb(
        fen: &str,
        depth: u32,
        threads: usize,
        tables: &Tablebases,
        probe_limit: usize,
    ) -> SearchResult {
        let (board, hashes) = board_after(fen, &[]);
        let tt = TranspositionTable::new(16);
        let stop = AtomicBool::new(false);
        let limits = SearchLimits {
            depth: Some(depth),
            ..SearchLimits::default()
        };
        let tb = Some(TbProbe {
            tables,
            probe_limit,
        });
        search_position(
            &board, &hashes, &tt, None, tb, &limits, threads, &stop, false,
        )
    }

    #[test]
    fn tb_values_use_bounds_and_stay_below_mate() {
        assert_eq!(tb_value(2, 5), (TB_WIN - 5, BOUND_LOWER));
        assert_eq!(tb_value(-2, 5), (-(TB_WIN - 5), BOUND_UPPER));
        assert_eq!(tb_value(1, 5), (2, BOUND_EXACT));
        assert_eq!(tb_value(0, 5), (0, BOUND_EXACT));
        assert_eq!(tb_value(-1, 5), (-2, BOUND_EXACT));
        let deepest = tb_value(2, MAX_PLY - 1).0;
        assert!(deepest >= TB_WIN_IN_MAX_PLY);
        const {
            assert!(TB_WIN < MATE_THRESHOLD);
            assert!(MATE_SCORE - MAX_PLY as i32 >= MATE_THRESHOLD);
            assert!(TB_WIN_IN_MAX_PLY > MAX_EVAL + CORR_MAX / CORR_GRAIN);
        }
    }

    #[test]
    fn tablebase_root_keeps_the_win_with_any_thread_count() {
        on_big_stack(|| {
            let Some(tb) = syzygy_tables() else {
                return;
            };
            for fen in [KQK_FEN, KRK_FEN] {
                for threads in [1, 4] {
                    let res = search_tb(fen, 8, threads, &tb, 7);
                    let board = Board::from_fen(fen).expect("fen");
                    assert!(generate_legal(&board).as_slice().contains(&res.best_move));
                    let next = board.make(res.best_move);
                    assert_eq!(tb.probe_dtz(&next).map(|d| d < 0), Some(true), "{}", fen);
                    let ranking = tb.rank_root_moves(&board, &[board.hash]).expect("ranking");
                    assert!(
                        ranking.moves.iter().any(|m| m.mv == res.best_move),
                        "{}",
                        fen
                    );
                    if fen == KQK_FEN {
                        assert!(ranking.moves.len() < generate_legal(&board).len());
                    }
                    assert!(ranking.moves.iter().all(|m| m.score == TB_WIN), "{}", fen);
                    assert_eq!(res.score, TB_WIN, "{}", fen);
                    assert!(res.tb_hits >= generate_legal(&board).len() as u64);
                }
            }
        });
    }

    #[test]
    fn tablebase_draws_score_zero() {
        on_big_stack(|| {
            let Some(tb) = syzygy_tables() else {
                return;
            };
            for fen in [
                "8/8/8/4k3/8/8/8/4K3 w - - 0 1",
                "8/8/8/4k3/8/8/8/4K1N1 w - - 0 1",
            ] {
                let res = search_tb(fen, 6, 1, &tb, 7);
                assert_eq!(res.score, 0, "{}", fen);
                assert!(res.tb_hits > 0);
            }
        });
    }

    #[test]
    fn in_search_wdl_probe_scores_the_conversion() {
        on_big_stack(|| {
            let Some(tb) = syzygy_tables() else {
                return;
            };
            let (board, hashes) = board_after(HANGING_ROOK_FEN, &[]);
            let plain = search_depth(&board, &hashes, 6);
            assert!(plain.score < TB_WIN_IN_MAX_PLY);
            for threads in [1, 4] {
                let res = search_tb(HANGING_ROOK_FEN, 6, threads, &tb, 3);
                assert_eq!(res.best_move.to_uci(), "b1b2");
                assert!(res.tb_hits > 0);
                assert!(
                    res.score >= TB_WIN_IN_MAX_PLY && res.score < MATE_THRESHOLD,
                    "{}",
                    res.score
                );
            }
            let none = search_tb(HANGING_ROOK_FEN, 6, 1, &tb, 0);
            assert_eq!(none.tb_hits, 0);
            assert_eq!(none.score, plain.score);
            assert_eq!(none.nodes, plain.nodes);
        });
    }

    #[test]
    fn in_search_probe_stores_bounded_tt_entry() {
        on_big_stack(|| {
            let Some(tb) = syzygy_tables() else {
                return;
            };
            let (board, hashes) = board_after(KQK_FEN, &[]);
            let hits = AtomicU64::new(0);
            let tt = TranspositionTable::new(1);
            let external = AtomicBool::new(false);
            let internal = AtomicBool::new(false);
            let nodes = AtomicU64::new(0);
            let tm = TimeManager::new(&SearchLimits::default(), WHITE);
            let mut w = Worker::new(
                0,
                &tt,
                None,
                (&external, &internal),
                &nodes,
                &tm,
                &hashes,
                false,
            );
            w.tb = TbContext {
                tables: Some(&tb),
                cardinality: 5,
                hits: Some(&hits),
                root: &[],
            };
            let v = w.negamax(&board, 3, -100, 100, 1, false, NO_PIECE, 0);
            assert_eq!(v, TB_WIN - 1);
            let entry = w.tt.probe(board.hash).expect("tt entry");
            assert_eq!(entry.bound, BOUND_LOWER);
            assert_eq!(score_from_tt(entry.score, 1), TB_WIN - 1);
            let v = w.negamax(&board, 3, TB_WIN, TB_WIN + 1, 1, false, NO_PIECE, 0);
            assert!(v < MATE_THRESHOLD);
            w.flush_nodes();
            assert!(hits.load(Ordering::Relaxed) >= 1);
        });
    }

    #[test]
    fn singular_beta_never_reaches_the_tb_band() {
        for depth in [8, 20, 64, 127] {
            for tt_score in [-(TB_WIN_IN_MAX_PLY - 1), -30_800, -30_000, 0, 500] {
                let s_beta = singular_beta(tt_score, depth);
                assert!(
                    s_beta > -TB_WIN_IN_MAX_PLY,
                    "{} {} {}",
                    tt_score,
                    depth,
                    s_beta
                );
                assert!(s_beta <= tt_score);
            }
        }
        assert_eq!(singular_beta(100, 10), 80);
        assert_eq!(
            singular_beta(-(TB_WIN_IN_MAX_PLY - 1), 64),
            -TB_WIN_IN_MAX_PLY + 1
        );
    }

    fn tb_worker_search(
        tb: &Tablebases,
        fen: &str,
        depth: i32,
        alpha: i32,
        beta: i32,
    ) -> (i32, u64, u64) {
        let (board, hashes) = board_after(fen, &[]);
        let hits = AtomicU64::new(0);
        let tt = TranspositionTable::new(1);
        let external = AtomicBool::new(false);
        let internal = AtomicBool::new(false);
        let nodes = AtomicU64::new(0);
        let tm = TimeManager::new(&SearchLimits::default(), WHITE);
        let mut w = Worker::new(
            0,
            &tt,
            None,
            (&external, &internal),
            &nodes,
            &tm,
            &hashes,
            false,
        );
        w.tb = TbContext {
            tables: Some(tb),
            cardinality: 5,
            hits: Some(&hits),
            root: &[],
        };
        let v = w.negamax(&board, depth, alpha, beta, 1, false, NO_PIECE, 0);
        let pending = w.tb_hits_since_flush;
        w.flush_nodes();
        assert_eq!(w.tb_hits_since_flush, 0);
        (v, pending, hits.load(Ordering::Relaxed))
    }

    #[test]
    fn pv_tb_probe_sets_floor_for_wins_and_cap_for_losses() {
        on_big_stack(|| {
            let Some(tb) = syzygy_tables() else {
                return;
            };
            let (v, pending, flushed) = tb_worker_search(&tb, KQK_FEN, 4, -100, TB_WIN);
            assert!((TB_WIN - 1..MATE_THRESHOLD).contains(&v), "{}", v);
            assert!(flushed >= pending.max(1));
            let loss = "8/8/8/4k3/8/8/8/4K2Q b - - 0 1";
            let (v, _, _) = tb_worker_search(&tb, loss, 4, -TB_WIN, 100);
            assert!(v <= -(TB_WIN - 1) && v > -MATE_THRESHOLD, "{}", v);
            let (v, _, _) = tb_worker_search(&tb, KQK_FEN, 4, -100, 100);
            assert_eq!(v, TB_WIN - 1);
            let (v, _, _) = tb_worker_search(&tb, loss, 4, -100, 100);
            assert_eq!(v, -(TB_WIN - 1));
        });
    }

    #[test]
    fn tb_hits_are_batched_and_complete_at_the_end() {
        on_big_stack(|| {
            let Some(tb) = syzygy_tables() else {
                return;
            };
            for threads in [1, 4] {
                let res = search_tb(HANGING_ROOK_FEN, 7, threads, &tb, 3);
                assert!(res.tb_hits > 0);
            }
            let (board, hashes) = board_after(HANGING_ROOK_FEN, &[]);
            let hits = AtomicU64::new(0);
            let tt = TranspositionTable::new(1);
            let external = AtomicBool::new(false);
            let internal = AtomicBool::new(false);
            let nodes = AtomicU64::new(0);
            let limits = SearchLimits {
                depth: Some(6),
                ..SearchLimits::default()
            };
            let tm = TimeManager::new(&limits, WHITE);
            let mut w = Worker::new(
                0,
                &tt,
                None,
                (&external, &internal),
                &nodes,
                &tm,
                &hashes,
                false,
            );
            w.tb = TbContext {
                tables: Some(&tb),
                cardinality: 3,
                hits: Some(&hits),
                root: &[],
            };
            let res = w.iterative_deepening(&board);
            assert_eq!(res.best_move.to_uci(), "b1b2");
            assert_eq!(w.tb_hits_since_flush, 0);
            assert!(hits.load(Ordering::Relaxed) > 0);
            assert_eq!(nodes.load(Ordering::Relaxed), w.nodes);
        });
    }
}
