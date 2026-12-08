pub type Bitboard = u64;

pub const WHITE: usize = 0;
pub const BLACK: usize = 1;

pub const PAWN: usize = 0;
pub const KNIGHT: usize = 1;
pub const BISHOP: usize = 2;
pub const ROOK: usize = 3;
pub const QUEEN: usize = 4;
pub const KING: usize = 5;

pub const FILE_A: Bitboard = 0x0101_0101_0101_0101;
pub const FILE_B: Bitboard = FILE_A << 1;
pub const FILE_G: Bitboard = FILE_A << 6;
pub const FILE_H: Bitboard = FILE_A << 7;

pub const RANK_1: Bitboard = 0x0000_0000_0000_00FF;
pub const RANK_3: Bitboard = RANK_1 << 16;
pub const RANK_6: Bitboard = RANK_1 << 40;
pub const RANK_8: Bitboard = RANK_1 << 56;

#[inline(always)]
pub const fn sq_bb(sq: usize) -> Bitboard {
    1u64 << sq
}

#[inline(always)]
pub const fn sq_file(sq: usize) -> usize {
    sq & 7
}

#[inline(always)]
pub const fn sq_rank(sq: usize) -> usize {
    sq >> 3
}

#[inline(always)]
pub fn pop_lsb(bb: &mut Bitboard) -> usize {
    let sq = bb.trailing_zeros() as usize;
    *bb &= *bb - 1;
    sq
}

pub fn sq_to_str(sq: usize) -> [u8; 2] {
    [b'a' + (sq & 7) as u8, b'1' + (sq >> 3) as u8]
}

pub fn str_to_sq(s: &str) -> Option<usize> {
    let b = s.as_bytes();
    if b.len() != 2 {
        return None;
    }
    let f = b[0].checked_sub(b'a')?;
    let r = b[1].checked_sub(b'1')?;
    if f < 8 && r < 8 {
        Some((r as usize) * 8 + (f as usize))
    } else {
        None
    }
}

#[derive(Copy, Clone)]
struct MagicEntry {
    mask: Bitboard,
    magic: u64,
    offset: u32,
    shift: u8,
}

const ROOK_MAGICS: [u64; 64] = [
    0x208000108C204000,
    0x4140200210004000,
    0x0080200080100008,
    0x3880048148005001,
    0x0300021D00100800,
    0x0300140002080900,
    0x8400012422009008,
    0x4080002050800100,
    0x0108800090400028,
    0x0000401000200040,
    0x4008802000821001,
    0x4200800800100080,
    0x0C81000500080010,
    0x8006000410120008,
    0x0232001104180200,
    0x0041000081000042,
    0x48A6060020410180,
    0x8A40002008100020,
    0x6400420020801200,
    0x6281010020100008,
    0x4000808004000800,
    0x0003010002040008,
    0x0080040010020801,
    0x400002000089104C,
    0x0080084540022000,
    0x5001400140201004,
    0x0C00200080100088,
    0x4000102200400A00,
    0x1930080080040080,
    0x0000020080040080,
    0x4003000100840200,
    0x00D1004200008104,
    0x0280002000400040,
    0x0020802000804000,
    0x0800220082004010,
    0x200C100080800800,
    0x0490080080800400,
    0x0050800200800400,
    0x0000780144001002,
    0x2304210882000444,
    0x1420400090208000,
    0x4028804102020020,
    0x0001001020010044,
    0x4001001000090020,
    0x0003001008030004,
    0x1025040002008080,
    0x0006002408220001,
    0x00000048810A0004,
    0x0780004000200040,
    0x0200804000200180,
    0x0008881001200180,
    0x0000100008018480,
    0x0004040080080080,
    0x2006800E00040180,
    0x0008021008010400,
    0x0011012080440200,
    0x0140108000210041,
    0x3440002040801101,
    0x0108090241102003,
    0x0080A81001201501,
    0x0902001008200402,
    0x2049000400020803,
    0x800008020100D004,
    0x4000010421458406,
];

const BISHOP_MAGICS: [u64; 64] = [
    0x2008011002044900,
    0x0020440082810020,
    0x40090A04010A4000,
    0x041C10C608180100,
    0x1084042024810268,
    0x00008220A1000000,
    0x2006109024500010,
    0x002C20804420A000,
    0x88404028251C0290,
    0x8000041002022020,
    0x0A00104082044111,
    0x0054A84481004004,
    0x8404040504205400,
    0x408010C420200001,
    0x200824042A080620,
    0x8409250048260820,
    0x404000208C012250,
    0x1004202208980900,
    0x4812000404140008,
    0x8014002801405000,
    0x02420004060A0840,
    0x1004080602090C02,
    0x0082000280A4A014,
    0x8000200904020220,
    0x000820081C441082,
    0xA188022008300104,
    0x0204104082008400,
    0x4008080020202020,
    0x0002840082802000,
    0x1084081023010080,
    0x0408004002023208,
    0x0012C04001010804,
    0x0050023080601400,
    0x01020A2000031801,
    0x0008220102080809,
    0x4540100821040400,
    0x08C0004012010100,
    0x0001080688020203,
    0x23A9680905020100,
    0xD1080101000240C6,
    0x00090318A0014040,
    0x0044C21044201002,
    0x0085008040500400,
    0x4020204200808800,
    0x204C302011100201,
    0x0140209C08900100,
    0x20501002CC850308,
    0x000810A082000980,
    0x1800410420608004,
    0x4800824908A08240,
    0x00080842009000A0,
    0x00030E858C040010,
    0x0028001022020242,
    0x4280102031410220,
    0x0008484128020018,
    0x0002300102028414,
    0x0044210100904014,
    0x8A00162C01045000,
    0x01005282024A0842,
    0x020100A209C20200,
    0x8808000008210100,
    0x0008082004A10208,
    0x120410141000A200,
    0x0018014108010308,
];

const ROOK_DIRS: [(i32, i32); 4] = [(1, 0), (-1, 0), (0, 1), (0, -1)];
const BISHOP_DIRS: [(i32, i32); 4] = [(1, 1), (1, -1), (-1, 1), (-1, -1)];

const ROOK_ENTRIES: [MagicEntry; 64] = build_entries(true);
const BISHOP_ENTRIES: [MagicEntry; 64] = build_entries(false);
const ROOK_TABLE_SIZE: usize = table_size(&ROOK_ENTRIES);
const BISHOP_TABLE_SIZE: usize = table_size(&BISHOP_ENTRIES);

static KNIGHT_ATTACKS: [Bitboard; 64] = build_knight();
static KING_ATTACKS: [Bitboard; 64] = build_king();
static PAWN_ATTACKS: [[Bitboard; 64]; 2] = build_pawn();
static ROOK_MAGIC_ENTRIES: [MagicEntry; 64] = ROOK_ENTRIES;
static BISHOP_MAGIC_ENTRIES: [MagicEntry; 64] = BISHOP_ENTRIES;
static ROOK_TABLE: [Bitboard; ROOK_TABLE_SIZE] = build_table(true, &ROOK_ENTRIES);
static BISHOP_TABLE: [Bitboard; BISHOP_TABLE_SIZE] = build_table(false, &BISHOP_ENTRIES);

pub fn init() {}

#[inline(always)]
pub fn knight_attacks(sq: usize) -> Bitboard {
    KNIGHT_ATTACKS[sq]
}

#[inline(always)]
pub fn king_attacks(sq: usize) -> Bitboard {
    KING_ATTACKS[sq]
}

#[inline(always)]
pub fn pawn_attacks(color: usize, sq: usize) -> Bitboard {
    PAWN_ATTACKS[color][sq]
}

#[inline(always)]
pub fn rook_attacks(sq: usize, occ: Bitboard) -> Bitboard {
    let e = &ROOK_MAGIC_ENTRIES[sq];
    let idx = (((occ & e.mask).wrapping_mul(e.magic)) >> e.shift) as usize;
    ROOK_TABLE[e.offset as usize + idx]
}

#[inline(always)]
pub fn bishop_attacks(sq: usize, occ: Bitboard) -> Bitboard {
    let e = &BISHOP_MAGIC_ENTRIES[sq];
    let idx = (((occ & e.mask).wrapping_mul(e.magic)) >> e.shift) as usize;
    BISHOP_TABLE[e.offset as usize + idx]
}

#[inline(always)]
pub fn queen_attacks(sq: usize, occ: Bitboard) -> Bitboard {
    rook_attacks(sq, occ) | bishop_attacks(sq, occ)
}

const fn slider_mask(sq: usize, dirs: &[(i32, i32); 4]) -> Bitboard {
    let r = sq_rank(sq) as i32;
    let f = sq_file(sq) as i32;
    let mut mask = 0u64;
    let mut d = 0;
    while d < 4 {
        let (dr, df) = dirs[d];
        let mut nr = r + dr;
        let mut nf = f + df;
        while nr + dr >= 0 && nr + dr < 8 && nf + df >= 0 && nf + df < 8 {
            mask |= sq_bb((nr as usize) * 8 + (nf as usize));
            nr += dr;
            nf += df;
        }
        d += 1;
    }
    mask
}

const fn slider_attacks_slow(sq: usize, occ: Bitboard, dirs: &[(i32, i32); 4]) -> Bitboard {
    let r = sq_rank(sq) as i32;
    let f = sq_file(sq) as i32;
    let mut attacks = 0u64;
    let mut d = 0;
    while d < 4 {
        let (dr, df) = dirs[d];
        let mut nr = r + dr;
        let mut nf = f + df;
        while nr >= 0 && nr < 8 && nf >= 0 && nf < 8 {
            let bit = sq_bb((nr as usize) * 8 + (nf as usize));
            attacks |= bit;
            if (occ & bit) != 0 {
                break;
            }
            nr += dr;
            nf += df;
        }
        d += 1;
    }
    attacks
}

const fn build_entries(is_rook: bool) -> [MagicEntry; 64] {
    let dirs = if is_rook { &ROOK_DIRS } else { &BISHOP_DIRS };
    let magics = if is_rook {
        &ROOK_MAGICS
    } else {
        &BISHOP_MAGICS
    };
    let mut entries = [MagicEntry {
        mask: 0,
        magic: 0,
        offset: 0,
        shift: 64,
    }; 64];
    let mut total = 0u32;
    let mut sq = 0;
    while sq < 64 {
        let mask = slider_mask(sq, dirs);
        let bits = mask.count_ones();
        entries[sq] = MagicEntry {
            mask,
            magic: magics[sq],
            offset: total,
            shift: (64 - bits) as u8,
        };
        total += 1u32 << bits;
        sq += 1;
    }
    entries
}

const fn table_size(entries: &[MagicEntry; 64]) -> usize {
    let last = &entries[63];
    last.offset as usize + (1usize << (64 - last.shift as u32))
}

const fn build_table<const N: usize>(is_rook: bool, entries: &[MagicEntry; 64]) -> [Bitboard; N] {
    let dirs = if is_rook { &ROOK_DIRS } else { &BISHOP_DIRS };
    let mut table = [0u64; N];
    let mut sq = 0;
    while sq < 64 {
        let e = entries[sq];
        let mut sub = 0u64;
        loop {
            let atk = slider_attacks_slow(sq, sub, dirs);
            let idx = e.offset as usize + (sub.wrapping_mul(e.magic) >> e.shift) as usize;
            if table[idx] != 0 && table[idx] != atk {
                panic!("magic collision");
            }
            table[idx] = atk;
            sub = sub.wrapping_sub(e.mask) & e.mask;
            if sub == 0 {
                break;
            }
        }
        sq += 1;
    }
    table
}

const fn build_knight() -> [Bitboard; 64] {
    let not_a = !FILE_A;
    let not_ab = !(FILE_A | FILE_B);
    let not_h = !FILE_H;
    let not_gh = !(FILE_G | FILE_H);
    let mut knight = [0u64; 64];
    let mut sq = 0;
    while sq < 64 {
        let b = sq_bb(sq);
        knight[sq] = ((b & not_h) << 17)
            | ((b & not_gh) << 10)
            | ((b & not_gh) >> 6)
            | ((b & not_h) >> 15)
            | ((b & not_a) << 15)
            | ((b & not_ab) << 6)
            | ((b & not_ab) >> 10)
            | ((b & not_a) >> 17);
        sq += 1;
    }
    knight
}

const fn build_king() -> [Bitboard; 64] {
    let not_a = !FILE_A;
    let not_h = !FILE_H;
    let mut king = [0u64; 64];
    let mut sq = 0;
    while sq < 64 {
        let b = sq_bb(sq);
        let mut k = ((b & not_a) >> 1) | ((b & not_h) << 1);
        let kb = b | k;
        k |= (kb << 8) | (kb >> 8);
        king[sq] = k;
        sq += 1;
    }
    king
}

const fn build_pawn() -> [[Bitboard; 64]; 2] {
    let not_a = !FILE_A;
    let not_h = !FILE_H;
    let mut pawn = [[0u64; 64]; 2];
    let mut sq = 0;
    while sq < 64 {
        let b = sq_bb(sq);
        pawn[WHITE][sq] = ((b & not_a) << 7) | ((b & not_h) << 9);
        pawn[BLACK][sq] = ((b & not_a) >> 9) | ((b & not_h) >> 7);
        sq += 1;
    }
    pawn
}

#[cfg(test)]
mod tests {
    use super::*;

    fn next_rand(state: &mut u64) -> u64 {
        let mut x = *state;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        *state = x;
        x
    }

    #[test]
    fn const_magic_tables_match_slow_attacks() {
        assert_eq!(ROOK_TABLE_SIZE, 102_400);
        assert_eq!(BISHOP_TABLE_SIZE, 5_248);
        let mut seed = 0x1234_5678_9ABC_DEF1u64;
        for sq in 0..64 {
            for (entries, dirs, lookup) in [
                (
                    &ROOK_ENTRIES,
                    &ROOK_DIRS,
                    rook_attacks as fn(usize, Bitboard) -> Bitboard,
                ),
                (&BISHOP_ENTRIES, &BISHOP_DIRS, bishop_attacks),
            ] {
                let mask = entries[sq].mask;
                let mut sub = 0u64;
                loop {
                    assert_eq!(lookup(sq, sub), slider_attacks_slow(sq, sub, dirs));
                    sub = sub.wrapping_sub(mask) & mask;
                    if sub == 0 {
                        break;
                    }
                }
                for _ in 0..64 {
                    let occ = next_rand(&mut seed) & next_rand(&mut seed);
                    assert_eq!(lookup(sq, occ), slider_attacks_slow(sq, occ, dirs));
                }
            }
            assert_eq!(
                queen_attacks(sq, 0),
                slider_attacks_slow(sq, 0, &ROOK_DIRS) | slider_attacks_slow(sq, 0, &BISHOP_DIRS)
            );
            assert_eq!(knight_attacks(sq).count_ones(), {
                let (r, f) = (sq_rank(sq) as i32, sq_file(sq) as i32);
                [
                    (1, 2),
                    (2, 1),
                    (2, -1),
                    (1, -2),
                    (-1, -2),
                    (-2, -1),
                    (-2, 1),
                    (-1, 2),
                ]
                .iter()
                .filter(|(dr, df)| (0..8).contains(&(r + dr)) && (0..8).contains(&(f + df)))
                .count() as u32
            });
        }
    }
}
