// Copyright 2026–2027 Natthaphak Phongsakhot (ArkadianHaus)
// SPDX-License-Identifier: GPL-3.0-or-later

use std::mem::MaybeUninit;

use crate::bitboard::{
    bishop_attacks, king_attacks, knight_attacks, pawn_attacks, pop_lsb, queen_attacks,
    rook_attacks, sq_to_str, BISHOP, FILE_A, FILE_H, KING, KNIGHT, PAWN, QUEEN, RANK_1, RANK_3,
    RANK_6, RANK_8, ROOK, WHITE,
};
use crate::board::{castle_index, Board};

pub const FLAG_QUIET: u16 = 0;
pub const FLAG_DOUBLE_PUSH: u16 = 1;
pub const FLAG_KING_CASTLE: u16 = 2;
pub const FLAG_QUEEN_CASTLE: u16 = 3;
pub const FLAG_CAPTURE: u16 = 4;
pub const FLAG_EP: u16 = 5;
pub const FLAG_PROMO_N: u16 = 8;
pub const FLAG_PROMO_B: u16 = 9;
pub const FLAG_PROMO_R: u16 = 10;
pub const FLAG_PROMO_Q: u16 = 11;
pub const FLAG_PROMO_CAP_N: u16 = 12;
pub const FLAG_PROMO_CAP_B: u16 = 13;
pub const FLAG_PROMO_CAP_R: u16 = 14;
pub const FLAG_PROMO_CAP_Q: u16 = 15;

#[derive(Copy, Clone, Debug, Default, PartialEq, Eq)]
pub struct Move(pub u16);

impl Move {
    #[inline(always)]
    pub const fn new(from: usize, to: usize, flag: u16) -> Self {
        Self((from as u16) | ((to as u16) << 6) | (flag << 12))
    }

    #[inline(always)]
    pub const fn from(self) -> usize {
        (self.0 & 0x3F) as usize
    }

    #[inline(always)]
    pub const fn to(self) -> usize {
        ((self.0 >> 6) & 0x3F) as usize
    }

    #[inline(always)]
    pub const fn flag(self) -> u16 {
        self.0 >> 12
    }

    #[inline(always)]
    pub const fn is_promotion(self) -> bool {
        (self.flag() & 8) != 0
    }

    #[inline(always)]
    pub const fn promo_piece(self) -> usize {
        ((self.flag() & 3) as usize) + KNIGHT
    }

    pub fn to_uci(self) -> String {
        let f = sq_to_str(self.from());
        let t = sq_to_str(self.to());
        let mut s = String::with_capacity(5);
        s.push(f[0] as char);
        s.push(f[1] as char);
        s.push(t[0] as char);
        s.push(t[1] as char);
        if self.is_promotion() {
            let pc = match self.promo_piece() {
                KNIGHT => 'n',
                BISHOP => 'b',
                ROOK => 'r',
                QUEEN => 'q',
                _ => unreachable!(),
            };
            s.push(pc);
        }
        s
    }
}

pub const MAX_MOVES: usize = 256;

pub struct MoveList {
    moves: [MaybeUninit<Move>; MAX_MOVES],
    len: usize,
}

impl MoveList {
    #[inline(always)]
    pub const fn new() -> Self {
        Self {
            moves: [const { MaybeUninit::uninit() }; MAX_MOVES],
            len: 0,
        }
    }

    #[inline(always)]
    pub fn push(&mut self, mv: Move) {
        if self.len < MAX_MOVES {
            self.moves[self.len].write(mv);
            self.len += 1;
        }
    }

    #[inline(always)]
    pub fn len(&self) -> usize {
        self.len
    }

    #[inline(always)]
    pub fn as_slice(&self) -> &[Move] {
        let filled = &self.moves[..self.len];
        unsafe { filled.assume_init_ref() }
    }
}

#[inline(always)]
fn span(a: usize, b: usize) -> u64 {
    let (lo, hi) = if a < b { (a, b) } else { (b, a) };
    ((2u64 << hi).wrapping_sub(1)) & !((1u64 << lo) - 1)
}

#[inline(always)]
fn push_promos(list: &mut MoveList, from: usize, to: usize, capture: bool) {
    if capture {
        list.push(Move::new(from, to, FLAG_PROMO_CAP_Q));
        list.push(Move::new(from, to, FLAG_PROMO_CAP_R));
        list.push(Move::new(from, to, FLAG_PROMO_CAP_B));
        list.push(Move::new(from, to, FLAG_PROMO_CAP_N));
    } else {
        list.push(Move::new(from, to, FLAG_PROMO_Q));
        list.push(Move::new(from, to, FLAG_PROMO_R));
        list.push(Move::new(from, to, FLAG_PROMO_B));
        list.push(Move::new(from, to, FLAG_PROMO_N));
    }
}

fn generate_pseudo_legal<const QUIETS: bool>(board: &Board) -> MoveList {
    let mut list = MoveList::new();
    let us = board.side;
    let them = us ^ 1;
    let ours = board.colors[us];
    let enemy = board.colors[them];
    let occ = ours | enemy;
    let empty = !occ;
    let quiet_to = if QUIETS { empty } else { 0 };

    let pawns = board.pieces[PAWN] & ours;
    if us == WHITE {
        let single = (pawns << 8) & empty;
        let mut quiets = single & !RANK_8 & quiet_to;
        while quiets != 0 {
            let to = pop_lsb(&mut quiets);
            list.push(Move::new(to - 8, to, FLAG_QUIET));
        }
        let mut promos = single & RANK_8;
        while promos != 0 {
            let to = pop_lsb(&mut promos);
            push_promos(&mut list, to - 8, to, false);
        }
        let mut doubles = ((single & RANK_3) << 8) & quiet_to;
        while doubles != 0 {
            let to = pop_lsb(&mut doubles);
            list.push(Move::new(to - 16, to, FLAG_DOUBLE_PUSH));
        }

        let cap_left = ((pawns & !FILE_A) << 7) & enemy;
        let mut cl = cap_left & !RANK_8;
        while cl != 0 {
            let to = pop_lsb(&mut cl);
            list.push(Move::new(to - 7, to, FLAG_CAPTURE));
        }
        let mut cl_promo = cap_left & RANK_8;
        while cl_promo != 0 {
            let to = pop_lsb(&mut cl_promo);
            push_promos(&mut list, to - 7, to, true);
        }

        let cap_right = ((pawns & !FILE_H) << 9) & enemy;
        let mut cr = cap_right & !RANK_8;
        while cr != 0 {
            let to = pop_lsb(&mut cr);
            list.push(Move::new(to - 9, to, FLAG_CAPTURE));
        }
        let mut cr_promo = cap_right & RANK_8;
        while cr_promo != 0 {
            let to = pop_lsb(&mut cr_promo);
            push_promos(&mut list, to - 9, to, true);
        }
    } else {
        let single = (pawns >> 8) & empty;
        let mut quiets = single & !RANK_1 & quiet_to;
        while quiets != 0 {
            let to = pop_lsb(&mut quiets);
            list.push(Move::new(to + 8, to, FLAG_QUIET));
        }
        let mut promos = single & RANK_1;
        while promos != 0 {
            let to = pop_lsb(&mut promos);
            push_promos(&mut list, to + 8, to, false);
        }
        let mut doubles = ((single & RANK_6) >> 8) & quiet_to;
        while doubles != 0 {
            let to = pop_lsb(&mut doubles);
            list.push(Move::new(to + 16, to, FLAG_DOUBLE_PUSH));
        }

        let cap_left = ((pawns & !FILE_A) >> 9) & enemy;
        let mut cl = cap_left & !RANK_1;
        while cl != 0 {
            let to = pop_lsb(&mut cl);
            list.push(Move::new(to + 9, to, FLAG_CAPTURE));
        }
        let mut cl_promo = cap_left & RANK_1;
        while cl_promo != 0 {
            let to = pop_lsb(&mut cl_promo);
            push_promos(&mut list, to + 9, to, true);
        }

        let cap_right = ((pawns & !FILE_H) >> 7) & enemy;
        let mut cr = cap_right & !RANK_1;
        while cr != 0 {
            let to = pop_lsb(&mut cr);
            list.push(Move::new(to + 7, to, FLAG_CAPTURE));
        }
        let mut cr_promo = cap_right & RANK_1;
        while cr_promo != 0 {
            let to = pop_lsb(&mut cr_promo);
            push_promos(&mut list, to + 7, to, true);
        }
    }

    if let Some(ep_sq) = board.ep {
        let ep = ep_sq as usize;
        let mut attackers = pawn_attacks(them, ep) & pawns;
        while attackers != 0 {
            let from = pop_lsb(&mut attackers);
            list.push(Move::new(from, ep, FLAG_EP));
        }
    }

    let mut knights = board.pieces[KNIGHT] & ours;
    while knights != 0 {
        let from = pop_lsb(&mut knights);
        let attacks = knight_attacks(from) & !ours;
        let mut quiets = attacks & quiet_to;
        while quiets != 0 {
            let to = pop_lsb(&mut quiets);
            list.push(Move::new(from, to, FLAG_QUIET));
        }
        let mut caps = attacks & enemy;
        while caps != 0 {
            let to = pop_lsb(&mut caps);
            list.push(Move::new(from, to, FLAG_CAPTURE));
        }
    }

    let mut bishops = board.pieces[BISHOP] & ours;
    while bishops != 0 {
        let from = pop_lsb(&mut bishops);
        let attacks = bishop_attacks(from, occ) & !ours;
        let mut quiets = attacks & quiet_to;
        while quiets != 0 {
            let to = pop_lsb(&mut quiets);
            list.push(Move::new(from, to, FLAG_QUIET));
        }
        let mut caps = attacks & enemy;
        while caps != 0 {
            let to = pop_lsb(&mut caps);
            list.push(Move::new(from, to, FLAG_CAPTURE));
        }
    }

    let mut rooks = board.pieces[ROOK] & ours;
    while rooks != 0 {
        let from = pop_lsb(&mut rooks);
        let attacks = rook_attacks(from, occ) & !ours;
        let mut quiets = attacks & quiet_to;
        while quiets != 0 {
            let to = pop_lsb(&mut quiets);
            list.push(Move::new(from, to, FLAG_QUIET));
        }
        let mut caps = attacks & enemy;
        while caps != 0 {
            let to = pop_lsb(&mut caps);
            list.push(Move::new(from, to, FLAG_CAPTURE));
        }
    }

    let mut queens = board.pieces[QUEEN] & ours;
    while queens != 0 {
        let from = pop_lsb(&mut queens);
        let attacks = queen_attacks(from, occ) & !ours;
        let mut quiets = attacks & quiet_to;
        while quiets != 0 {
            let to = pop_lsb(&mut quiets);
            list.push(Move::new(from, to, FLAG_QUIET));
        }
        let mut caps = attacks & enemy;
        while caps != 0 {
            let to = pop_lsb(&mut caps);
            list.push(Move::new(from, to, FLAG_CAPTURE));
        }
    }

    let king = board.pieces[KING] & ours;
    if king == 0 {
        return list;
    }
    let ksq = king.trailing_zeros() as usize;
    let k_attacks = king_attacks(ksq) & !ours;
    let mut k_quiets = k_attacks & quiet_to;
    while k_quiets != 0 {
        let to = pop_lsb(&mut k_quiets);
        list.push(Move::new(ksq, to, FLAG_QUIET));
    }
    let mut k_caps = k_attacks & enemy;
    while k_caps != 0 {
        let to = pop_lsb(&mut k_caps);
        list.push(Move::new(ksq, to, FLAG_CAPTURE));
    }

    let rights = board.castling & if us == WHITE { 0b0011 } else { 0b1100 };
    if QUIETS && rights != 0 && !board.in_check() {
        let base = ksq & 56;
        for (queen_side, flag, king_file, rook_file) in [
            (false, FLAG_KING_CASTLE, 6, 5),
            (true, FLAG_QUEEN_CASTLE, 2, 3),
        ] {
            let idx = castle_index(us, queen_side);
            if rights & (1 << idx) == 0 {
                continue;
            }
            let rsq = board.castle_rooks[idx] as usize;
            let kdst = base + king_file;
            let rdst = base + rook_file;
            let king_path = span(ksq, kdst);
            let blockers = occ & !(1u64 << ksq) & !(1u64 << rsq);
            if (king_path | span(rsq, rdst)) & blockers != 0 {
                continue;
            }
            let mut transit = king_path & !(1u64 << ksq);
            let mut safe = true;
            while transit != 0 {
                if board.is_attacked(pop_lsb(&mut transit), them) {
                    safe = false;
                    break;
                }
            }
            if safe {
                list.push(Move::new(ksq, kdst, flag));
            }
        }
    }

    list
}

fn leaves_king_safe(board: &Board, mv: Move) -> bool {
    let us = board.side;
    let next = board.make(mv);
    let king = next.pieces[KING] & next.colors[us];
    king != 0 && !next.is_attacked(king.trailing_zeros() as usize, us ^ 1)
}

struct KingSafety {
    king_sq: usize,
    them: usize,
    occ_without_king: u64,
    pinned: u64,
    pin_rays: [(u64, u64); 8],
    pin_count: usize,
    checkers: u32,
    check_mask: u64,
}

impl KingSafety {
    fn new(board: &Board) -> Self {
        let us = board.side;
        let them = us ^ 1;
        let king_bb = board.pieces[KING] & board.colors[us];
        let king_sq = king_bb.trailing_zeros() as usize;
        let ours = board.colors[us];
        let enemy = board.colors[them];
        let occ = ours | enemy;
        let mut safety = Self {
            king_sq,
            them,
            occ_without_king: occ ^ king_bb,
            pinned: 0,
            pin_rays: [(0, 0); 8],
            pin_count: 0,
            checkers: 0,
            check_mask: 0,
        };

        let close = (pawn_attacks(us, king_sq) & board.pieces[PAWN]
            | knight_attacks(king_sq) & board.pieces[KNIGHT]
            | king_attacks(king_sq) & board.pieces[KING])
            & enemy;
        safety.checkers += close.count_ones();
        safety.check_mask |= close;

        let queens = board.pieces[QUEEN];
        let mut orth = rook_attacks(king_sq, 0) & (board.pieces[ROOK] | queens) & enemy;
        while orth != 0 {
            let sq = pop_lsb(&mut orth);
            let between = rook_attacks(king_sq, 1 << sq) & rook_attacks(sq, king_bb);
            safety.add_slider(between, sq, occ, ours);
        }
        let mut diag = bishop_attacks(king_sq, 0) & (board.pieces[BISHOP] | queens) & enemy;
        while diag != 0 {
            let sq = pop_lsb(&mut diag);
            let between = bishop_attacks(king_sq, 1 << sq) & bishop_attacks(sq, king_bb);
            safety.add_slider(between, sq, occ, ours);
        }
        safety
    }

    #[inline(always)]
    fn add_slider(&mut self, between: u64, sq: usize, occ: u64, ours: u64) {
        let blockers = between & occ;
        let ray = between | 1 << sq;
        if blockers == 0 {
            self.checkers += 1;
            self.check_mask |= ray;
        } else if blockers & (blockers - 1) == 0 && blockers & ours != 0 {
            self.pinned |= blockers;
            self.pin_rays[self.pin_count] = (blockers, ray);
            self.pin_count += 1;
        }
    }

    #[inline(always)]
    fn allows(&self, board: &Board, mv: Move) -> bool {
        let flag = mv.flag();
        if matches!(flag, FLAG_KING_CASTLE | FLAG_QUEEN_CASTLE | FLAG_EP) {
            return leaves_king_safe(board, mv);
        }
        let to = 1u64 << mv.to();
        if mv.from() == self.king_sq {
            return !board.is_attacked_with(mv.to(), self.them, self.occ_without_king);
        }
        if self.checkers > 0 && (self.checkers > 1 || self.check_mask & to == 0) {
            return false;
        }
        let from = 1u64 << mv.from();
        self.pinned & from == 0
            || self.pin_rays[..self.pin_count]
                .iter()
                .any(|&(blocker, ray)| blocker == from && ray & to != 0)
    }
}

pub fn generate_legal(board: &Board) -> MoveList {
    generate::<true>(board)
}

pub fn generate_legal_noisy(board: &Board) -> MoveList {
    generate::<false>(board)
}

pub fn has_legal_move(board: &Board) -> bool {
    let us = board.side;
    let ours = board.colors[us];
    if ours & board.pieces[KING] == 0 || board.pieces[KING] & board.colors[us ^ 1] == 0 {
        return false;
    }
    let safety = KingSafety::new(board);
    if safety.checkers == 0 {
        let occ = ours | board.colors[us ^ 1];
        let free = ours & !safety.pinned;
        let pawns = board.pieces[PAWN] & free;
        let pushed = if us == WHITE { pawns << 8 } else { pawns >> 8 };
        if pushed & !occ != 0 {
            return true;
        }
        let mut knights = board.pieces[KNIGHT] & free;
        while knights != 0 {
            if knight_attacks(pop_lsb(&mut knights)) & !ours != 0 {
                return true;
            }
        }
    }
    generate_legal(board).len() != 0
}

#[inline(always)]
fn generate<const QUIETS: bool>(board: &Board) -> MoveList {
    let us = board.side;
    if board.pieces[KING] & board.colors[us] == 0 || board.pieces[KING] & board.colors[us ^ 1] == 0
    {
        return MoveList::new();
    }
    let mut list = generate_pseudo_legal::<QUIETS>(board);
    if list.len == 0 {
        return list;
    }
    let safety = KingSafety::new(board);
    let mut kept = 0;
    for i in 0..list.len {
        let mv = list.as_slice()[i];
        if safety.allows(board, mv) {
            list.moves[kept].write(mv);
            kept += 1;
        }
    }
    list.len = kept;
    list
}

#[cfg(test)]
mod tests {
    use super::*;

    fn assert_same_as_making_every_move(board: &Board) {
        let expected: Vec<Move> = generate_pseudo_legal::<true>(board)
            .as_slice()
            .iter()
            .copied()
            .filter(|&mv| leaves_king_safe(board, mv))
            .collect();
        assert_eq!(
            generate_legal(board).as_slice(),
            expected,
            "{}",
            board.to_fen()
        );
        let noisy: Vec<Move> = expected
            .iter()
            .copied()
            .filter(|mv| mv.flag() & 4 != 0 || mv.is_promotion())
            .collect();
        assert_eq!(
            generate_legal_noisy(board).as_slice(),
            noisy,
            "{}",
            board.to_fen()
        );
        assert_eq!(
            has_legal_move(board),
            !expected.is_empty(),
            "{}",
            board.to_fen()
        );
    }

    fn play_random_games(start: &Board, games: usize, seed: &mut u64) -> [usize; 3] {
        let mut seen = [0usize; 3];
        for _ in 0..games {
            let mut board = *start;
            for _ in 0..150 {
                assert_same_as_making_every_move(&board);
                let safety = KingSafety::new(&board);
                seen[0] += usize::from(safety.checkers > 0);
                seen[1] += usize::from(safety.checkers > 1);
                seen[2] += usize::from(safety.pinned != 0);
                let legal = generate_legal(&board);
                if legal.len() == 0 || board.halfmove >= 100 {
                    break;
                }
                *seed ^= *seed << 13;
                *seed ^= *seed >> 7;
                *seed ^= *seed << 17;
                board = board.make(legal.as_slice()[(*seed % legal.len() as u64) as usize]);
            }
        }
        seen
    }

    #[test]
    fn legal_moves_match_making_every_move() {
        crate::bitboard::init();
        let mut seed = 0x5EED_0F1E_6A11_0001;
        let mut seen = [0usize; 3];
        for fen in [
            crate::board::STARTPOS_FEN,
            "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1",
            "8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 0 1",
            "r1bq1b1r/1P1kp1P1/8/8/8/8/1p1KP1p1/R1BQ1B1R w - - 0 1",
            "4k3/8/8/8/1b2r2q/8/3NBR2/q2QK2r w - - 0 1",
            "3rk3/8/8/q2pP3/3K4/8/8/7b w - d6 0 1",
            "4k3/8/5N2/8/4R3/8/8/4K3 b - - 0 1",
        ] {
            let board = Board::from_fen(fen).unwrap();
            for (total, n) in seen
                .iter_mut()
                .zip(play_random_games(&board, 60, &mut seed))
            {
                *total += n;
            }
        }
        for fen in [
            "1rqbkrbn/1ppppp1p/1n6/p1N3p1/8/2P4P/PP1PPPP1/1RQBKRBN w FBfb - 0 9",
            "qbbnrkr1/p1pppppp/1p4n1/8/2P5/6N1/PPNPPPPP/1BRKBRQ1 b FCge - 1 3",
            "r1k1r2q/p1ppp1pp/8/8/8/8/P1PPP1PP/R1K1R2Q w EAea - 0 1",
            "4rrk1/pbbp2p1/1ppnp3/3n1pqp/3N1PQP/1PPNP3/PBBP2P1/4RRK1 w Ff - 0 1",
        ] {
            play_random_games(&Board::from_fen_mode(fen, true).unwrap(), 60, &mut seed);
        }
        assert!(
            seen[0] > 500 && seen[1] > 5 && seen[2] > 1000,
            "checks, double checks, pins: {:?}",
            seen
        );
    }
}
