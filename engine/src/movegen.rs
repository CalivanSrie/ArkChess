use crate::bitboard::{
    bishop_attacks, king_attacks, knight_attacks, pawn_attacks, pop_lsb, queen_attacks,
    rook_attacks, sq_to_str, BISHOP, BLACK, FILE_A, FILE_H, KING, KNIGHT, PAWN, QUEEN, RANK_1,
    RANK_3, RANK_6, RANK_8, ROOK, WHITE,
};
use crate::board::{Board, CASTLE_BK, CASTLE_BQ, CASTLE_WK, CASTLE_WQ};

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
    moves: [Move; MAX_MOVES],
    len: usize,
}

impl MoveList {
    #[inline(always)]
    pub const fn new() -> Self {
        Self {
            moves: [Move(0); MAX_MOVES],
            len: 0,
        }
    }

    #[inline(always)]
    pub fn push(&mut self, mv: Move) {
        if self.len < MAX_MOVES {
            self.moves[self.len] = mv;
            self.len += 1;
        }
    }

    #[inline(always)]
    pub fn len(&self) -> usize {
        self.len
    }

    #[inline(always)]
    pub fn as_slice(&self) -> &[Move] {
        &self.moves[..self.len]
    }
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

fn generate_pseudo_legal(board: &Board) -> MoveList {
    let mut list = MoveList::new();
    let us = board.side;
    let them = us ^ 1;
    let ours = board.colors[us];
    let enemy = board.colors[them];
    let occ = ours | enemy;
    let empty = !occ;

    let pawns = board.pieces[PAWN] & ours;
    if us == WHITE {
        let single = (pawns << 8) & empty;
        let mut quiets = single & !RANK_8;
        while quiets != 0 {
            let to = pop_lsb(&mut quiets);
            list.push(Move::new(to - 8, to, FLAG_QUIET));
        }
        let mut promos = single & RANK_8;
        while promos != 0 {
            let to = pop_lsb(&mut promos);
            push_promos(&mut list, to - 8, to, false);
        }
        let mut doubles = ((single & RANK_3) << 8) & empty;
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
        let mut quiets = single & !RANK_1;
        while quiets != 0 {
            let to = pop_lsb(&mut quiets);
            list.push(Move::new(to + 8, to, FLAG_QUIET));
        }
        let mut promos = single & RANK_1;
        while promos != 0 {
            let to = pop_lsb(&mut promos);
            push_promos(&mut list, to + 8, to, false);
        }
        let mut doubles = ((single & RANK_6) >> 8) & empty;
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
        let mut quiets = attacks & empty;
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
        let mut quiets = attacks & empty;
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
        let mut quiets = attacks & empty;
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
        let mut quiets = attacks & empty;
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
    let mut k_quiets = k_attacks & empty;
    while k_quiets != 0 {
        let to = pop_lsb(&mut k_quiets);
        list.push(Move::new(ksq, to, FLAG_QUIET));
    }
    let mut k_caps = k_attacks & enemy;
    while k_caps != 0 {
        let to = pop_lsb(&mut k_caps);
        list.push(Move::new(ksq, to, FLAG_CAPTURE));
    }

    if us == WHITE {
        if (board.castling & (CASTLE_WK | CASTLE_WQ)) != 0 && !board.in_check() {
            if (board.castling & CASTLE_WK) != 0
                && (occ & ((1u64 << 5) | (1u64 << 6))) == 0
                && !board.is_attacked(5, BLACK)
                && !board.is_attacked(6, BLACK)
            {
                list.push(Move::new(4, 6, FLAG_KING_CASTLE));
            }
            if (board.castling & CASTLE_WQ) != 0
                && (occ & ((1u64 << 1) | (1u64 << 2) | (1u64 << 3))) == 0
                && !board.is_attacked(3, BLACK)
                && !board.is_attacked(2, BLACK)
            {
                list.push(Move::new(4, 2, FLAG_QUEEN_CASTLE));
            }
        }
    } else if (board.castling & (CASTLE_BK | CASTLE_BQ)) != 0 && !board.in_check() {
        if (board.castling & CASTLE_BK) != 0
            && (occ & ((1u64 << 61) | (1u64 << 62))) == 0
            && !board.is_attacked(61, WHITE)
            && !board.is_attacked(62, WHITE)
        {
            list.push(Move::new(60, 62, FLAG_KING_CASTLE));
        }
        if (board.castling & CASTLE_BQ) != 0
            && (occ & ((1u64 << 57) | (1u64 << 58) | (1u64 << 59))) == 0
            && !board.is_attacked(59, WHITE)
            && !board.is_attacked(58, WHITE)
        {
            list.push(Move::new(60, 58, FLAG_QUEEN_CASTLE));
        }
    }

    list
}

pub fn generate_legal(board: &Board) -> MoveList {
    let mut legal = MoveList::new();
    let us = board.side;
    let them = us ^ 1;
    if board.pieces[KING] & board.colors[us] == 0 || board.pieces[KING] & board.colors[them] == 0 {
        return legal;
    }
    let pseudo = generate_pseudo_legal(board);

    for &mv in pseudo.as_slice() {
        let next = board.make(mv);
        let king = next.pieces[KING] & next.colors[us];
        if king != 0 && !next.is_attacked(king.trailing_zeros() as usize, them) {
            legal.push(mv);
        }
    }

    legal
}
