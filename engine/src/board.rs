// Copyright 2026–2027 Natthaphak Phongsakhot (ArkadianHaus)
// SPDX-License-Identifier: GPL-3.0-or-later

use crate::bitboard::{
    bishop_attacks, king_attacks, knight_attacks, pawn_attacks, rook_attacks, sq_bb, sq_file,
    sq_to_str, str_to_sq, Bitboard, BISHOP, BLACK, KING, KNIGHT, PAWN, QUEEN, RANK_1, RANK_8, ROOK,
    WHITE,
};
use crate::movegen::{
    generate_legal, Move, FLAG_CAPTURE, FLAG_DOUBLE_PUSH, FLAG_EP, FLAG_KING_CASTLE, FLAG_PROMO_B,
    FLAG_PROMO_CAP_B, FLAG_PROMO_CAP_N, FLAG_PROMO_CAP_Q, FLAG_PROMO_CAP_R, FLAG_PROMO_N,
    FLAG_PROMO_Q, FLAG_PROMO_R, FLAG_QUEEN_CASTLE, FLAG_QUIET,
};
use crate::zobrist::ZOBRIST;

pub const EMPTY: u8 = 12;

pub const CASTLE_WK: u8 = 1 << 0;
pub const CASTLE_WQ: u8 = 1 << 1;
pub const CASTLE_BK: u8 = 1 << 2;
pub const CASTLE_BQ: u8 = 1 << 3;

pub const DEFAULT_CASTLE_ROOKS: [u8; 4] = [7, 0, 63, 56];

pub const STARTPOS_FEN: &str = "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1";

const MAX_PIECES_PER_SIDE: u32 = 16;
const MAX_PAWNS_PER_SIDE: u32 = 8;

fn parse_move_counter(field: &str) -> Option<u16> {
    if field.is_empty() || !field.bytes().all(|c| c.is_ascii_digit()) {
        return None;
    }
    let value = field.parse::<u64>().unwrap_or(u64::MAX);
    Some(value.min(u16::MAX as u64) as u16)
}

const CASTLING_MASK: [u8; 64] = {
    let mut m = [0x0Fu8; 64];
    m[0] &= !CASTLE_WQ;
    m[4] &= !(CASTLE_WK | CASTLE_WQ);
    m[7] &= !CASTLE_WK;
    m[56] &= !CASTLE_BQ;
    m[60] &= !(CASTLE_BK | CASTLE_BQ);
    m[63] &= !CASTLE_BK;
    m
};

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct Board {
    pub pieces: [Bitboard; 6],
    pub colors: [Bitboard; 2],
    pub mailbox: [u8; 64],
    pub side: usize,
    pub castling: u8,
    pub ep: Option<u8>,
    pub halfmove: u16,
    pub fullmove: u16,
    pub hash: u64,
    pub castle_rooks: [u8; 4],
    pub chess960: bool,
}

#[inline(always)]
pub const fn castle_index(color: usize, queen_side: bool) -> usize {
    color * 2 + queen_side as usize
}

impl Board {
    fn empty() -> Self {
        Self {
            pieces: [0; 6],
            colors: [0; 2],
            mailbox: [EMPTY; 64],
            side: WHITE,
            castling: 0,
            ep: None,
            halfmove: 0,
            fullmove: 1,
            hash: 0,
            castle_rooks: DEFAULT_CASTLE_ROOKS,
            chess960: false,
        }
    }

    #[inline(always)]
    fn put_piece(&mut self, color: usize, piece: usize, sq: usize) {
        let bb = sq_bb(sq);
        self.pieces[piece] |= bb;
        self.colors[color] |= bb;
        self.mailbox[sq] = (color * 6 + piece) as u8;
        self.hash ^= ZOBRIST.piece[color][piece][sq];
    }

    #[inline(always)]
    fn remove_piece(&mut self, color: usize, piece: usize, sq: usize) {
        let bb = sq_bb(sq);
        self.pieces[piece] &= !bb;
        self.colors[color] &= !bb;
        self.mailbox[sq] = EMPTY;
        self.hash ^= ZOBRIST.piece[color][piece][sq];
    }

    #[inline(always)]
    fn move_piece(&mut self, color: usize, piece: usize, from: usize, to: usize) {
        let from_to = sq_bb(from) | sq_bb(to);
        self.pieces[piece] ^= from_to;
        self.colors[color] ^= from_to;
        self.mailbox[from] = EMPTY;
        self.mailbox[to] = (color * 6 + piece) as u8;
        self.hash ^= ZOBRIST.piece[color][piece][from] ^ ZOBRIST.piece[color][piece][to];
    }

    pub fn compute_hash(&self) -> u64 {
        let mut h = 0u64;
        for sq in 0..64 {
            let code = self.mailbox[sq];
            if code != EMPTY {
                let color = (code / 6) as usize;
                let piece = (code % 6) as usize;
                h ^= ZOBRIST.piece[color][piece][sq];
            }
        }
        if self.side == BLACK {
            h ^= ZOBRIST.side;
        }
        h ^= self.castling_hash_key();
        h ^= self.ep_hash_key();
        h
    }

    #[inline]
    fn castling_hash_key(&self) -> u64 {
        let mut h = ZOBRIST.castling[self.castling as usize];
        if self.chess960 {
            let mut rights = self.castling;
            while rights != 0 {
                let idx = rights.trailing_zeros() as usize;
                h ^= ZOBRIST.castle_rook_file[idx][(self.castle_rooks[idx] & 7) as usize];
                rights &= rights - 1;
            }
        }
        h
    }

    #[inline]
    fn ep_hash_key(&self) -> u64 {
        match self.ep {
            Some(ep_sq) if self.ep_capture_is_legal() => ZOBRIST.ep_file[sq_file(ep_sq as usize)],
            _ => 0,
        }
    }

    fn ep_capture_is_legal(&self) -> bool {
        let Some(ep_sq) = self.ep else {
            return false;
        };
        let ep_sq = ep_sq as usize;
        let us = self.side;
        if ep_sq >= 64 || us > BLACK {
            return false;
        }
        let them = us ^ 1;
        let (ep_rank, cap_sq) = if us == WHITE {
            (5, ep_sq.wrapping_sub(8))
        } else {
            (2, ep_sq + 8)
        };
        if ep_sq >> 3 != ep_rank
            || self.mailbox[ep_sq] != EMPTY
            || !self.has_piece(them, PAWN, cap_sq)
        {
            return false;
        }
        let mut attackers = pawn_attacks(them, ep_sq) & self.pieces[PAWN] & self.colors[us];
        if attackers == 0 {
            return false;
        }
        let king = self.pieces[KING] & self.colors[us];
        if king == 0 {
            return false;
        }
        let king_sq = king.trailing_zeros() as usize;
        while attackers != 0 {
            let from = attackers.trailing_zeros() as usize;
            attackers &= attackers - 1;
            let mut after = *self;
            let mover = sq_bb(from) | sq_bb(ep_sq);
            after.pieces[PAWN] ^= mover | sq_bb(cap_sq);
            after.colors[us] ^= mover;
            after.colors[them] ^= sq_bb(cap_sq);
            if !after.is_attacked(king_sq, them) {
                return true;
            }
        }
        false
    }

    pub fn from_fen(fen: &str) -> Result<Self, String> {
        Self::from_fen_mode(fen, false)
    }

    pub fn from_fen_any(fen: &str) -> Result<Self, String> {
        let mut b = Self::from_fen_mode(fen, true)?;
        let shredder = fen.split_whitespace().nth(2).is_some_and(|c| {
            c.chars()
                .any(|ch| matches!(ch.to_ascii_lowercase(), 'a'..='h'))
        });
        if b.castling_is_standard() && !shredder {
            b.chess960 = false;
        }
        Ok(b)
    }

    pub fn from_fen_mode(fen: &str, chess960: bool) -> Result<Self, String> {
        let parts: Vec<&str> = fen.split_whitespace().collect();
        if parts.len() != 4 && parts.len() != 6 {
            return Err(format!(
                "invalid FEN: expected 4 or 6 fields, got {}",
                parts.len()
            ));
        }

        let mut b = Self::empty();
        b.chess960 = chess960;

        let ranks: Vec<&str> = parts[0].split('/').collect();
        if ranks.len() != 8 {
            return Err(format!(
                "invalid FEN: expected 8 ranks, got {}",
                ranks.len()
            ));
        }
        for (i, rank_str) in ranks.iter().enumerate() {
            let rank = 7 - i;
            let mut file = 0usize;
            for ch in rank_str.chars() {
                if let Some(d) = ch.to_digit(10) {
                    if !(1..=8).contains(&d) {
                        return Err(format!("invalid FEN digit '{ch}'"));
                    }
                    file += d as usize;
                } else {
                    if file >= 8 {
                        return Err("invalid FEN: rank overflow".to_string());
                    }
                    let (color, piece) = match ch {
                        'P' => (WHITE, PAWN),
                        'N' => (WHITE, KNIGHT),
                        'B' => (WHITE, BISHOP),
                        'R' => (WHITE, ROOK),
                        'Q' => (WHITE, QUEEN),
                        'K' => (WHITE, KING),
                        'p' => (BLACK, PAWN),
                        'n' => (BLACK, KNIGHT),
                        'b' => (BLACK, BISHOP),
                        'r' => (BLACK, ROOK),
                        'q' => (BLACK, QUEEN),
                        'k' => (BLACK, KING),
                        _ => return Err(format!("invalid FEN piece char '{ch}'")),
                    };
                    b.put_piece(color, piece, rank * 8 + file);
                    file += 1;
                }
            }
            if file != 8 {
                return Err(format!("invalid FEN: rank {} has {} files", rank + 1, file));
            }
        }

        b.side = match parts[1] {
            "w" => WHITE,
            "b" => BLACK,
            s => return Err(format!("invalid FEN side to move '{s}'")),
        };

        if parts[2] != "-" {
            for ch in parts[2].chars() {
                if chess960 {
                    b.parse_castling_960(ch)?;
                } else {
                    match ch {
                        'K' => b.castling |= CASTLE_WK,
                        'Q' => b.castling |= CASTLE_WQ,
                        'k' => b.castling |= CASTLE_BK,
                        'q' => b.castling |= CASTLE_BQ,
                        _ => return Err(format!("invalid FEN castling char '{ch}'")),
                    }
                }
            }
        }

        if parts[3] != "-" {
            let sq = str_to_sq(parts[3])
                .ok_or_else(|| format!("invalid FEN en passant square '{}'", parts[3]))?;
            b.ep = Some(sq as u8);
        }

        if parts.len() == 6 {
            b.halfmove = parse_move_counter(parts[4])
                .ok_or_else(|| format!("invalid FEN halfmove clock '{}'", parts[4]))?;
            b.fullmove = parse_move_counter(parts[5])
                .ok_or_else(|| format!("invalid FEN fullmove number '{}'", parts[5]))?
                .max(1);
        }

        b.normalize_and_validate()
            .map_err(|e| format!("invalid FEN: {e}"))?;
        Ok(b)
    }

    fn parse_castling_960(&mut self, ch: char) -> Result<(), String> {
        let color = if ch.is_ascii_uppercase() {
            WHITE
        } else {
            BLACK
        };
        let base = if color == WHITE { 0 } else { 56 };
        let king = self.pieces[KING] & self.colors[color] & (0xFFu64 << base);
        if !matches!(ch.to_ascii_lowercase(), 'k' | 'q' | 'a'..='h') {
            return Err(format!("invalid FEN castling char '{ch}'"));
        }
        if king.count_ones() != 1 {
            return Ok(());
        }
        let king_file = king.trailing_zeros() as usize - base;
        let rooks = self.pieces[ROOK] & self.colors[color];
        let rook_file = match ch.to_ascii_lowercase() {
            'k' => (king_file + 1..8)
                .rev()
                .find(|&f| rooks & sq_bb(base + f) != 0),
            'q' => (0..king_file).find(|&f| rooks & sq_bb(base + f) != 0),
            c => {
                let f = (c as u8 - b'a') as usize;
                (rooks & sq_bb(base + f) != 0).then_some(f)
            }
        };
        let Some(rook_file) = rook_file else {
            return Ok(());
        };
        if rook_file == king_file {
            return Ok(());
        }
        let idx = castle_index(color, rook_file < king_file);
        self.castling |= 1 << idx;
        self.castle_rooks[idx] = (base + rook_file) as u8;
        Ok(())
    }

    pub fn castling_is_standard(&self) -> bool {
        for (idx, &default_sq) in DEFAULT_CASTLE_ROOKS.iter().enumerate() {
            if self.castling & (1 << idx) != 0 {
                let king_sq = if idx < 2 { 4 } else { 60 };
                if self.castle_rooks[idx] != default_sq || !self.has_piece(idx / 2, KING, king_sq) {
                    return false;
                }
            }
        }
        true
    }

    pub fn normalize_and_validate(&mut self) -> Result<(), String> {
        for color in [WHITE, BLACK] {
            let name = if color == WHITE { "white" } else { "black" };
            let ours = self.colors[color];
            if (self.pieces[KING] & ours).count_ones() != 1 {
                return Err(format!("{name} must have exactly one king"));
            }
            if ours.count_ones() > MAX_PIECES_PER_SIDE {
                return Err(format!("{name} has more than 16 pieces"));
            }
            let pawns = (self.pieces[PAWN] & ours).count_ones();
            if pawns > MAX_PAWNS_PER_SIDE {
                return Err(format!("{name} has more than 8 pawns"));
            }
            let extra = |kind: usize, initial: u32| {
                (self.pieces[kind] & ours)
                    .count_ones()
                    .saturating_sub(initial)
            };
            let promoted = extra(QUEEN, 1) + extra(ROOK, 2) + extra(BISHOP, 2) + extra(KNIGHT, 2);
            if promoted > MAX_PAWNS_PER_SIDE - pawns {
                return Err(format!(
                    "{name} has more promoted pieces than missing pawns"
                ));
            }
        }

        if self.pieces[PAWN] & (RANK_1 | RANK_8) != 0 {
            return Err("pawns on the first or last rank".to_string());
        }

        if self.side > BLACK {
            return Err(format!("invalid side to move {}", self.side));
        }

        let them = self.side ^ 1;
        let their_king = (self.pieces[KING] & self.colors[them]).trailing_zeros() as usize;
        if self.is_attacked(their_king, self.side) {
            return Err("the side not to move is in check".to_string());
        }

        self.castling &= self.possible_castling_rights();
        self.reset_lost_castle_rooks();

        if let Some(ep_sq) = self.ep {
            if !self.is_plausible_ep_square(ep_sq as usize) {
                self.ep = None;
            }
        }

        self.hash = self.compute_hash();
        Ok(())
    }

    fn has_piece(&self, color: usize, piece: usize, sq: usize) -> bool {
        self.mailbox[sq] == (color * 6 + piece) as u8
    }

    fn possible_castling_rights(&self) -> u8 {
        if self.chess960 {
            return self.possible_castling_rights_960();
        }
        let mut rights = 0u8;
        if self.has_piece(WHITE, KING, 4) {
            if self.has_piece(WHITE, ROOK, 7) {
                rights |= CASTLE_WK;
            }
            if self.has_piece(WHITE, ROOK, 0) {
                rights |= CASTLE_WQ;
            }
        }
        if self.has_piece(BLACK, KING, 60) {
            if self.has_piece(BLACK, ROOK, 63) {
                rights |= CASTLE_BK;
            }
            if self.has_piece(BLACK, ROOK, 56) {
                rights |= CASTLE_BQ;
            }
        }
        rights
    }

    fn possible_castling_rights_960(&self) -> u8 {
        let mut rights = 0u8;
        for idx in 0..4 {
            let color = idx / 2;
            let base = if color == WHITE { 0 } else { 56 };
            let king = self.pieces[KING] & self.colors[color] & (0xFFu64 << base);
            if king.count_ones() != 1 {
                continue;
            }
            let king_sq = king.trailing_zeros() as usize;
            let rook_sq = self.castle_rooks[idx] as usize;
            let on_rank = rook_sq >= base && rook_sq < base + 8;
            let correct_side = if idx & 1 == 0 {
                rook_sq > king_sq
            } else {
                rook_sq < king_sq
            };
            if on_rank && correct_side && self.has_piece(color, ROOK, rook_sq) {
                rights |= 1 << idx;
            }
        }
        rights
    }

    fn castling_char(&self, idx: usize) -> char {
        let letter = if idx & 1 == 0 { 'K' } else { 'Q' };
        if !self.chess960 {
            return if idx < 2 {
                letter
            } else {
                letter.to_ascii_lowercase()
            };
        }
        let color = idx / 2;
        let base = if color == WHITE { 0 } else { 56 };
        let rook_sq = self.castle_rooks[idx] as usize;
        let rooks = self.pieces[ROOK] & self.colors[color];
        let beyond = if idx & 1 == 0 {
            (rook_sq + 1..base + 8).any(|sq| rooks & sq_bb(sq) != 0)
        } else {
            (base..rook_sq).any(|sq| rooks & sq_bb(sq) != 0)
        };
        let ch = if beyond {
            (b'A' + (rook_sq - base) as u8) as char
        } else {
            letter
        };
        if color == WHITE {
            ch
        } else {
            ch.to_ascii_lowercase()
        }
    }

    pub fn move_to_uci(&self, mv: Move) -> String {
        let flag = mv.flag();
        if self.chess960 && (flag == FLAG_KING_CASTLE || flag == FLAG_QUEEN_CASTLE) {
            let color = if mv.from() < 8 { WHITE } else { BLACK };
            let rook_sq = self.castle_rooks[castle_index(color, flag == FLAG_QUEEN_CASTLE)];
            let f = sq_to_str(mv.from());
            let t = sq_to_str(rook_sq as usize);
            return [f[0] as char, f[1] as char, t[0] as char, t[1] as char]
                .iter()
                .collect();
        }
        mv.to_uci()
    }

    fn is_plausible_ep_square(&self, ep_sq: usize) -> bool {
        let (ep_rank, pushed_sq, origin_sq) = if self.side == WHITE {
            (5, ep_sq.wrapping_sub(8), ep_sq + 8)
        } else {
            (2, ep_sq + 8, ep_sq.wrapping_sub(8))
        };
        ep_sq >> 3 == ep_rank
            && self.mailbox[ep_sq] == EMPTY
            && self.mailbox[origin_sq] == EMPTY
            && self.has_piece(self.side ^ 1, PAWN, pushed_sq)
    }

    pub fn to_fen(self) -> String {
        let mut s = String::with_capacity(90);

        for r in (0..8).rev() {
            let mut empty_run = 0u8;
            for f in 0..8 {
                let code = self.mailbox[r * 8 + f];
                if code == EMPTY {
                    empty_run += 1;
                } else {
                    if empty_run > 0 {
                        s.push((b'0' + empty_run) as char);
                        empty_run = 0;
                    }
                    let ch = match code {
                        0 => 'P',
                        1 => 'N',
                        2 => 'B',
                        3 => 'R',
                        4 => 'Q',
                        5 => 'K',
                        6 => 'p',
                        7 => 'n',
                        8 => 'b',
                        9 => 'r',
                        10 => 'q',
                        11 => 'k',
                        _ => unreachable!(),
                    };
                    s.push(ch);
                }
            }
            if empty_run > 0 {
                s.push((b'0' + empty_run) as char);
            }
            if r > 0 {
                s.push('/');
            }
        }

        s.push(' ');
        s.push(if self.side == WHITE { 'w' } else { 'b' });

        s.push(' ');
        if self.castling == 0 {
            s.push('-');
        } else {
            for idx in 0..4 {
                if self.castling & (1 << idx) != 0 {
                    s.push(self.castling_char(idx));
                }
            }
        }

        s.push(' ');
        if let Some(ep_sq) = self.ep {
            let bytes = sq_to_str(ep_sq as usize);
            s.push(bytes[0] as char);
            s.push(bytes[1] as char);
        } else {
            s.push('-');
        }

        s.push(' ');
        s.push_str(&self.halfmove.to_string());
        s.push(' ');
        s.push_str(&self.fullmove.to_string());

        s
    }

    #[inline]
    pub fn is_attacked(&self, sq: usize, by_color: usize) -> bool {
        self.is_attacked_with(sq, by_color, self.colors[WHITE] | self.colors[BLACK])
    }

    pub fn is_attacked_with(&self, sq: usize, by_color: usize, occ: u64) -> bool {
        let them = self.colors[by_color];
        if (pawn_attacks(by_color ^ 1, sq) & self.pieces[PAWN] & them) != 0 {
            return true;
        }
        if (knight_attacks(sq) & self.pieces[KNIGHT] & them) != 0 {
            return true;
        }
        if (king_attacks(sq) & self.pieces[KING] & them) != 0 {
            return true;
        }
        let diag = (self.pieces[BISHOP] | self.pieces[QUEEN]) & them;
        if (bishop_attacks(sq, occ) & diag) != 0 {
            return true;
        }
        let ortho = (self.pieces[ROOK] | self.pieces[QUEEN]) & them;
        (rook_attacks(sq, occ) & ortho) != 0
    }

    #[inline]
    pub fn in_check(&self) -> bool {
        let king = self.pieces[KING] & self.colors[self.side];
        if king == 0 {
            return false;
        }
        self.is_attacked(king.trailing_zeros() as usize, self.side ^ 1)
    }

    #[inline]
    pub fn make(&self, mv: Move) -> Board {
        let mut b = *self;
        let us = b.side;
        let them = us ^ 1;
        let from = mv.from();
        let to = mv.to();
        let flag = mv.flag();

        if b.ep.is_some() {
            b.hash ^= self.ep_hash_key();
            b.ep = None;
        }

        b.hash ^= b.castling_hash_key();

        let moving_piece = (b.mailbox[from] % 6) as usize;

        match flag {
            FLAG_QUIET => {
                b.move_piece(us, moving_piece, from, to);
                if moving_piece == PAWN {
                    b.halfmove = 0;
                } else {
                    b.halfmove = b.halfmove.saturating_add(1);
                }
            }
            FLAG_DOUBLE_PUSH => {
                b.move_piece(us, PAWN, from, to);
                b.ep = Some(((from + to) / 2) as u8);
                b.halfmove = 0;
            }
            FLAG_KING_CASTLE | FLAG_QUEEN_CASTLE => {
                let queen_side = flag == FLAG_QUEEN_CASTLE;
                let rook_from = b.castle_rooks[castle_index(us, queen_side)] as usize;
                let rook_to = (from & 56) + if queen_side { 3 } else { 5 };
                b.remove_piece(us, KING, from);
                b.remove_piece(us, ROOK, rook_from);
                b.put_piece(us, KING, to);
                b.put_piece(us, ROOK, rook_to);
                b.halfmove = b.halfmove.saturating_add(1);
            }
            FLAG_CAPTURE => {
                let cap_piece = (b.mailbox[to] % 6) as usize;
                b.remove_piece(them, cap_piece, to);
                b.move_piece(us, moving_piece, from, to);
                b.halfmove = 0;
            }
            FLAG_EP => {
                let cap_sq = if us == WHITE { to - 8 } else { to + 8 };
                b.remove_piece(them, PAWN, cap_sq);
                b.move_piece(us, PAWN, from, to);
                b.halfmove = 0;
            }
            FLAG_PROMO_N | FLAG_PROMO_B | FLAG_PROMO_R | FLAG_PROMO_Q => {
                let promo = mv.promo_piece();
                b.remove_piece(us, PAWN, from);
                b.put_piece(us, promo, to);
                b.halfmove = 0;
            }
            FLAG_PROMO_CAP_N | FLAG_PROMO_CAP_B | FLAG_PROMO_CAP_R | FLAG_PROMO_CAP_Q => {
                let cap_piece = (b.mailbox[to] % 6) as usize;
                let promo = mv.promo_piece();
                b.remove_piece(them, cap_piece, to);
                b.remove_piece(us, PAWN, from);
                b.put_piece(us, promo, to);
                b.halfmove = 0;
            }
            _ => unreachable!("invalid move flag"),
        }

        if !b.chess960 {
            b.castling &= CASTLING_MASK[from] & CASTLING_MASK[to];
        } else if b.castling != 0 {
            b.update_castling_960(from, to, moving_piece == KING);
        }
        b.hash ^= b.castling_hash_key();

        if us == BLACK {
            b.fullmove = b.fullmove.saturating_add(1);
        }
        b.side = them;
        b.hash ^= ZOBRIST.side;
        if b.ep.is_some() {
            b.hash ^= b.ep_hash_key();
        }

        b
    }

    fn update_castling_960(&mut self, from: usize, to: usize, king_moved: bool) {
        let mut keep = self.castling;
        if king_moved {
            keep &= !(3 << (self.side * 2));
        }
        for (idx, &rook) in self.castle_rooks.iter().enumerate() {
            let rook_sq = rook as usize;
            if keep & (1 << idx) != 0 && (rook_sq == from || rook_sq == to) {
                keep &= !(1 << idx);
            }
        }
        if keep != self.castling {
            self.castling = keep;
            self.reset_lost_castle_rooks();
        }
    }

    fn reset_lost_castle_rooks(&mut self) {
        let rights = self.castling;
        for (idx, (rook, default)) in self
            .castle_rooks
            .iter_mut()
            .zip(DEFAULT_CASTLE_ROOKS)
            .enumerate()
        {
            if rights & (1 << idx) == 0 {
                *rook = default;
            }
        }
    }

    pub fn parse_uci_move(&self, s: &str) -> Option<Move> {
        let trimmed = s.trim();
        generate_legal(self)
            .as_slice()
            .iter()
            .copied()
            .find(|&mv| self.move_to_uci(mv).eq_ignore_ascii_case(trimmed))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn rejects(fen: &str) {
        assert!(Board::from_fen(fen).is_err(), "expected rejection: {fen}");
    }

    fn accepts(fen: &str) -> Board {
        Board::from_fen(fen).unwrap_or_else(|e| panic!("expected {fen} to parse: {e}"))
    }

    #[test]
    fn rejects_impossible_positions() {
        rejects("8/8/8/8/8/8/8/8 w - - 0 1");
        rejects("4k3/8/8/8/8/8/8/8 w - - 0 1");
        rejects("4k3/8/8/8/8/8/8/K3K3 w - - 0 1");
        rejects("k3k3/8/8/8/8/8/8/K7 w - - 0 1");
        rejects("4k2P/8/8/8/8/8/8/4K3 w - - 0 1");
        rejects("4k3/8/8/8/8/8/8/p3K3 w - - 0 1");
        rejects("4k3/4R3/8/8/8/8/8/4K3 w - - 0 1");
        rejects("QQQQkQQQ/QQQQQQQQ/QQQQQQQQ/8/8/8/8/4K3 w - - 0 1");
        rejects("4k3/8/8/8/8/PPP5/PPPPPPPP/4K3 w - - 0 1");
        rejects("4k3/8/8/8/8/8/PPPPPPPP/QQ2K3 w - - 0 1");
        rejects("4k3/8/8/8/8/8/8/4K3 x - - 0 1");
        rejects("4k3/8/8/8/8/8/8/4K3 w X - 0 1");
        rejects("4k3/8/8/8/8/8/8/4K3 w - z9 0 1");
        rejects("4k3/8/8/8/8/8/8/4K3 w - - -1 1");
        rejects("4k3/8/8/8/8/8/8/4K3 w - - 0 abc");
        rejects("4k3/8/8/8/8/8/8/4K3 w - - 0");
        rejects("garbage");
        rejects("");
    }

    #[test]
    fn masks_castling_rights_without_king_and_rook() {
        let b = accepts("r3k3/8/8/8/8/8/8/4K2R w KQkq - 0 1");
        assert_eq!(b.castling, CASTLE_WK | CASTLE_BQ);
        let b = accepts("4k3/8/8/8/8/8/8/R3K2R w KQkq - 0 1");
        assert_eq!(b.castling, CASTLE_WK | CASTLE_WQ);
        assert_eq!(b.hash, b.compute_hash());
    }

    #[test]
    fn clears_implausible_en_passant() {
        assert_eq!(accepts("4k3/8/8/8/8/8/8/4K3 w - e6 0 1").ep, None);
        assert_eq!(accepts("4k3/8/8/4p3/8/8/8/4K3 w - e3 0 1").ep, None);
        assert_eq!(accepts("4k3/8/8/4p3/8/8/8/4K3 b - e6 0 1").ep, None);
        assert_eq!(accepts("4k3/4n3/8/4p3/8/8/8/4K3 w - e6 0 1").ep, None);
        let b = accepts("4k3/8/8/3Pp3/8/8/8/4K3 w - e6 0 1");
        assert_eq!(b.ep, Some(44));
        assert_eq!(b.hash, b.compute_hash());
    }

    #[test]
    fn clamps_move_counters_and_saturates_in_make() {
        let b = accepts("4k3/8/8/8/8/8/8/4K2R b - - 99999999999999999999999 0");
        assert_eq!(b.halfmove, u16::MAX);
        assert_eq!(b.fullmove, 1);
        let b = accepts("4k3/8/8/8/8/8/8/4K2R b - - 65535 65535");
        let mv = b.parse_uci_move("e8d8").expect("legal king move");
        let next = b.make(mv);
        assert_eq!(next.halfmove, u16::MAX);
        assert_eq!(next.fullmove, u16::MAX);
    }

    #[test]
    fn accepts_four_field_fen_and_standard_positions() {
        accepts("4k3/8/8/8/8/8/8/4K3 w - -");
        let b = accepts(STARTPOS_FEN);
        assert_eq!(b.to_fen(), STARTPOS_FEN);
    }

    fn play(start: &str, moves: &[&str]) -> Vec<Board> {
        let mut b = accepts(start);
        let mut out = vec![b];
        for m in moves {
            let mv = b
                .parse_uci_move(m)
                .unwrap_or_else(|| panic!("illegal move {m}"));
            b = b.make(mv);
            assert_eq!(b.hash, b.compute_hash());
            out.push(b);
        }
        out
    }

    #[test]
    fn en_passant_without_capture_does_not_change_hash() {
        let line = [
            "e2e4", "g8f6", "g1f3", "f6g8", "f3g1", "g8f6", "g1f3", "f6g8", "f3g1",
        ];
        let boards = play(STARTPOS_FEN, &line);
        let after_e4 = boards[1];
        assert_eq!(after_e4.ep, Some(20));
        assert_eq!(after_e4.to_fen().split(' ').nth(3), Some("e3"));
        let reps = boards.iter().filter(|b| b.hash == after_e4.hash).count();
        assert_eq!(reps, 3);
        assert_eq!(boards[5].hash, after_e4.hash);
        assert_eq!(boards[9].hash, after_e4.hash);
        let plain = accepts("rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR b KQkq - 0 1");
        assert_eq!(plain.hash, after_e4.hash);
    }

    #[test]
    fn en_passant_hash_requires_a_legal_capture() {
        let capturable = play("7k/2p5/8/1P6/8/8/8/K7 b - - 0 1", &["c7c5"])[1];
        let without = accepts("7k/8/8/1Pp5/8/8/8/K7 w - - 0 2");
        assert_eq!(capturable.ep, Some(42));
        assert_ne!(capturable.hash, without.hash);
        let with_fen = accepts("7k/8/8/1Pp5/8/8/8/K7 w - c6 0 2");
        assert_eq!(with_fen.hash, capturable.hash);

        let pinned = play("7k/2p5/8/KP5r/8/8/8/8 b - - 0 1", &["c7c5"])[1];
        let pinned_plain = accepts("7k/8/8/KPp4r/8/8/8/8 w - - 0 2");
        assert_eq!(pinned.ep, Some(42));
        assert_eq!(pinned.hash, pinned_plain.hash);
        assert!(!generate_legal(&pinned)
            .as_slice()
            .iter()
            .any(|m| m.flag() == FLAG_EP));
        let pinned_fen = accepts("7k/8/8/KPp4r/8/8/8/8 w - c6 0 2");
        assert_eq!(pinned_fen.ep, Some(42));
        assert_eq!(pinned_fen.hash, pinned_plain.hash);
    }

    #[test]
    fn incremental_hash_matches_full_hash_in_random_games() {
        let mut seed = 0x9E37_79B9_7F4A_7C15u64;
        let mut next = || {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            seed
        };
        let starts = [
            STARTPOS_FEN,
            "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1",
            "8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 0 1",
            "rnbqkbnr/pp1p1ppp/8/2pPp3/8/8/PPP1PPPP/RNBQKBNR w KQkq e6 0 3",
        ];
        let mut ep_seen = 0usize;
        for game in 0..400 {
            let mut b = accepts(starts[game % starts.len()]);
            assert_eq!(b.hash, b.compute_hash());
            for _ in 0..200 {
                let legal = generate_legal(&b);
                if legal.len() == 0 {
                    break;
                }
                let mv = legal.as_slice()[(next() % legal.len() as u64) as usize];
                b = b.make(mv);
                assert_eq!(b.hash, b.compute_hash(), "after {}", mv.to_uci());
                if b.ep.is_some() {
                    ep_seen += 1;
                    let reparsed = accepts(&b.to_fen());
                    assert_eq!(reparsed.hash, b.hash, "fen {}", b.to_fen());
                }
            }
        }
        assert!(ep_seen > 100);
    }

    fn accepts_960(fen: &str) -> Board {
        Board::from_fen_mode(fen, true).unwrap_or_else(|e| panic!("expected {fen} to parse: {e}"))
    }

    #[test]
    fn chess960_fen_reads_shredder_and_x_fen() {
        let b = accepts_960("bqnb1rkr/pp3ppp/3ppn2/2p5/5P2/P2P4/NPP1P1PP/BQ1BNRKR w HFhf - 2 9");
        assert_eq!(b.castling, 0x0F);
        assert_eq!(b.castle_rooks, [7, 5, 63, 61]);
        assert_eq!(
            b.to_fen(),
            "bqnb1rkr/pp3ppp/3ppn2/2p5/5P2/P2P4/NPP1P1PP/BQ1BNRKR w KQkq - 2 9"
        );
        let x = accepts_960(&b.to_fen());
        assert_eq!(x, b);

        let inner = accepts_960("rr6/2kpp3/1ppn2p1/p2b1q1p/P4P1P/1PNN2P1/2PP4/1K2R2R b E - 1 20");
        assert_eq!(inner.castling, CASTLE_WK);
        assert_eq!(inner.castle_rooks[0], 4);
        assert_eq!(
            inner.to_fen(),
            "rr6/2kpp3/1ppn2p1/p2b1q1p/P4P1P/1PNN2P1/2PP4/1K2R2R b E - 1 20"
        );
        assert_eq!(accepts_960(&inner.to_fen()), inner);

        let outer = accepts_960("rr6/2kpp3/1ppn2p1/p2b1q1p/P4P1P/1PNN2P1/2PP4/1K2R2R b K - 1 20");
        assert_eq!(outer.castle_rooks[0], 7);
        assert_eq!(
            outer.to_fen(),
            "rr6/2kpp3/1ppn2p1/p2b1q1p/P4P1P/1PNN2P1/2PP4/1K2R2R b K - 1 20"
        );

        let start = accepts_960("nrbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/NRBQKBNR w KQkq - 0 1");
        assert_eq!(start.castle_rooks, [7, 1, 63, 57]);
        assert_eq!(
            start.to_fen(),
            "nrbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/NRBQKBNR w KQkq - 0 1"
        );
        assert_eq!(
            accepts_960("nrbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/NRBQKBNR w HBhb - 0 1"),
            start
        );
        assert_eq!(start.hash, start.compute_hash());
    }

    #[test]
    fn chess960_fen_drops_impossible_rights() {
        let b = accepts_960("4k3/8/8/8/8/8/8/R3K1N1 w GA - 0 1");
        assert_eq!(b.castling, CASTLE_WQ);
        assert_eq!(b.castle_rooks, [7, 0, 63, 56]);
        let b = accepts_960("4k3/8/8/8/8/8/4K3/R6R w HA - 0 1");
        assert_eq!(b.castling, 0);
        assert!(Board::from_fen_mode("4k3/8/8/8/8/8/8/R3K2R w XA - 0 1", true).is_err());
    }

    #[test]
    fn standard_mode_keeps_standard_castling_semantics() {
        assert!(
            Board::from_fen("rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w HAha - 0 1").is_err()
        );
        let b = accepts("nrbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/NRBQKBNR w KQkq - 0 1");
        assert_eq!(b.castling, CASTLE_WK | CASTLE_BK);
        let castle = b.parse_uci_move("e1g1");
        assert!(castle.is_none());
        let standard = accepts(STARTPOS_FEN);
        let after = play(
            STARTPOS_FEN,
            &["e2e4", "e7e5", "g1f3", "b8c6", "f1c4", "g8f6"],
        );
        assert!(after[6].parse_uci_move("e1g1").is_some());
        assert!(after[6].parse_uci_move("e1h1").is_none());
        assert_eq!(standard.castle_rooks, DEFAULT_CASTLE_ROOKS);
        assert!(!standard.chess960);
    }

    #[test]
    fn chess960_castling_moves_use_king_takes_rook_notation() {
        let b = accepts_960("k4r2/8/8/8/8/7p/7P/6KR w H - 0 1");
        let legal = generate_legal(&b);
        assert_eq!(legal.len(), 1);
        let mv = legal.as_slice()[0];
        assert_eq!(mv.flag(), FLAG_KING_CASTLE);
        assert_eq!(b.move_to_uci(mv), "g1h1");
        assert_eq!(b.parse_uci_move("g1h1"), Some(mv));
        let after = b.make(mv);
        assert_eq!(after.to_fen(), "k4r2/8/8/8/8/7p/7P/5RK1 b - - 1 1");
        assert_eq!(after.hash, after.compute_hash());

        let q = accepts_960("4k3/8/8/8/8/8/8/1R1K4 w B - 0 1");
        let mv = q.parse_uci_move("d1b1").expect("queen-side castle");
        assert_eq!(mv.flag(), FLAG_QUEEN_CASTLE);
        assert_eq!(q.make(mv).to_fen(), "4k3/8/8/8/8/8/8/2KR4 b - - 1 1");
        assert!(q
            .parse_uci_move("d1c1")
            .is_some_and(|m| m.flag() == FLAG_QUIET));

        let pinned = accepts_960("4k3/8/8/8/8/8/8/rR1K4 w B - 0 1");
        assert!(pinned.parse_uci_move("d1b1").is_none());

        let swap = accepts_960("4k3/8/8/8/8/8/8/5KR1 w G - 0 1");
        let mv = swap.parse_uci_move("f1g1").expect("king and rook swap");
        assert_eq!(swap.make(mv).to_fen(), "4k3/8/8/8/8/8/8/5RK1 b - - 1 1");
    }

    #[test]
    fn chess960_hash_and_fen_stay_consistent_in_random_games() {
        let mut seed = 0x0960_0960_DEAD_BEEFu64;
        let mut next = || {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            seed
        };
        let mut castles = 0usize;
        let tricky = include_str!("../tests/perft/chess960_tricky.epd");
        let all = include_str!("../tests/perft/chess960.epd");
        for line in tricky.lines().chain(all.lines().step_by(37)) {
            let fen = line.split(';').next().unwrap().trim();
            for _game in 0..8 {
                let mut b = accepts_960(fen);
                assert_eq!(accepts_960(&b.to_fen()), b, "{fen}");
                for _ in 0..120 {
                    let legal = generate_legal(&b);
                    if legal.len() == 0 {
                        break;
                    }
                    let mv = legal.as_slice()[(next() % legal.len() as u64) as usize];
                    assert_eq!(b.parse_uci_move(&b.move_to_uci(mv)), Some(mv));
                    if mv.flag() == FLAG_KING_CASTLE || mv.flag() == FLAG_QUEEN_CASTLE {
                        castles += 1;
                    }
                    b = b.make(mv);
                    assert_eq!(b.hash, b.compute_hash(), "after {}", mv.to_uci());
                    let reparsed = accepts_960(&b.to_fen());
                    assert_eq!(reparsed, b, "fen {}", b.to_fen());
                }
            }
        }
        assert!(castles > 50, "only {castles} castles");
    }

    #[test]
    fn chess960_hash_depends_on_castling_rook_file() {
        let inner = accepts_960("rr6/2kpp3/1ppn2p1/p2b1q1p/P4P1P/1PNN2P1/2PP4/1K2R2R b E - 1 20");
        let outer = accepts_960("rr6/2kpp3/1ppn2p1/p2b1q1p/P4P1P/1PNN2P1/2PP4/1K2R2R b K - 1 20");
        assert_eq!(inner.castling, outer.castling);
        assert_ne!(inner.castle_rooks, outer.castle_rooks);
        assert_ne!(inner.hash, outer.hash);
        assert_eq!(inner.hash, inner.compute_hash());
        assert_eq!(outer.hash, outer.compute_hash());
        let mv = generate_legal(&inner)
            .as_slice()
            .iter()
            .copied()
            .find(|&m| m.flag() == FLAG_QUIET && inner.mailbox[m.from()] % 6 == PAWN as u8)
            .expect("a quiet pawn move");
        let (a, b) = (inner.make(mv), outer.make(mv));
        assert_ne!(a.hash, b.hash);
        assert_eq!(a.hash, a.compute_hash());
        assert_eq!(b.hash, b.compute_hash());
    }

    #[test]
    fn chess960_hash_of_standard_rook_files_matches_standard_mode() {
        for fen in [
            STARTPOS_FEN,
            "r3k2r/8/8/8/8/8/8/R3K2R w KQkq - 0 1",
            "r3k2r/8/8/8/8/8/8/R3K2R w Kq - 0 1",
        ] {
            assert_eq!(accepts_960(fen).hash, accepts(fen).hash, "{fen}");
        }
    }

    #[test]
    fn chess960_file_letter_without_rook_keeps_other_rights() {
        for fen in [
            "4k3/8/8/8/8/8/8/R3K1NR w HG - 0 1",
            "4k3/8/8/8/8/8/8/R3K1NR w KG - 0 1",
        ] {
            let b = accepts_960(fen);
            assert_eq!(b.castling, CASTLE_WK, "{fen}");
            assert_eq!(b.castle_rooks[0], 7, "{fen}");
            assert_eq!(b.to_fen(), "4k3/8/8/8/8/8/8/R3K1NR w K - 0 1", "{fen}");
        }
    }

    #[test]
    fn from_fen_any_keeps_chess960_for_shredder_letters() {
        let shredder = Board::from_fen_any("r3k2r/8/8/8/8/8/8/R3K2R w HAha - 0 1").unwrap();
        assert!(shredder.chess960);
        let castles: Vec<String> = generate_legal(&shredder)
            .as_slice()
            .iter()
            .filter(|m| m.flag() == FLAG_KING_CASTLE || m.flag() == FLAG_QUEEN_CASTLE)
            .map(|&m| shredder.move_to_uci(m))
            .collect();
        assert_eq!(castles.len(), 2);
        assert!(castles.contains(&"e1h1".to_string()), "{castles:?}");
        assert!(castles.contains(&"e1a1".to_string()), "{castles:?}");
        assert!(
            !Board::from_fen_any("r3k2r/8/8/8/8/8/8/R3K2R w KQkq - 0 1")
                .unwrap()
                .chess960
        );
    }

    #[test]
    fn chess960_castling_edge_cases() {
        let b = accepts_960("4k3/8/8/8/8/8/8/3RK3 w D - 0 1");
        let mv = b
            .parse_uci_move("e1d1")
            .expect("castle with the rook on its target square");
        assert_eq!(b.make(mv).to_fen(), "4k3/8/8/8/8/8/8/2KR4 b - - 1 1");

        let b = accepts_960("4k3/8/8/8/8/8/8/R2RK3 w A - 0 1");
        assert_eq!(b.parse_uci_move("e1a1"), None);

        let b = accepts_960("1r2k1r1/8/8/8/8/8/8/1R2K1R1 b GBgb - 0 1");
        let mv = b
            .parse_uci_move("g8g1")
            .expect("rook takes the castling rook");
        let after = b.make(mv);
        assert_eq!(after.to_fen(), "1r2k3/8/8/8/8/8/8/1R2K1r1 w Qq - 0 2");
        assert_eq!(after.hash, after.compute_hash());
    }

    #[test]
    fn movegen_without_king_returns_no_moves() {
        let mut b = accepts("4k3/8/8/8/8/8/8/4K2R w K - 0 1");
        b.pieces[KING] &= !b.colors[WHITE];
        b.colors[WHITE] &= b.pieces[ROOK];
        assert_eq!(generate_legal(&b).len(), 0);
        assert!(!b.in_check());
    }
}
