use std::fs::{self, File};
use std::io::Read;
use std::path::{Path, PathBuf};

use crate::bitboard::{pop_lsb, BLACK, KING, PAWN, ROOK, WHITE};
use crate::board::{castle_index, Board};
use crate::movegen::{
    Move, FLAG_CAPTURE, FLAG_DOUBLE_PUSH, FLAG_EP, FLAG_KING_CASTLE, FLAG_PROMO_B,
    FLAG_PROMO_CAP_B, FLAG_PROMO_CAP_N, FLAG_PROMO_CAP_Q, FLAG_PROMO_CAP_R, FLAG_PROMO_N,
    FLAG_PROMO_Q, FLAG_PROMO_R, FLAG_QUEEN_CASTLE, FLAG_QUIET,
};

pub const INPUT_SIZE: usize = 768;
pub const HIDDEN: usize = 512;
pub const QA: i32 = 255;
pub const QB: i32 = 64;
pub const SCALE: i32 = 400;
pub const MAX_NNUE_EVAL: i32 = 30_000;
const _: () = assert!(MAX_NNUE_EVAL < crate::tt::MATE_THRESHOLD);

const RAW_I16_COUNT: usize = INPUT_SIZE * HIDDEN + HIDDEN + 2 * HIDDEN + 1;
pub(crate) const RAW_BYTES: usize = RAW_I16_COUNT * 2;
const PADDED_BYTES: usize = (RAW_BYTES + 63) & !63;
const BULLET_PADDING: &[u8] = b"bullet";
const FAST_WEIGHT_MAX: i16 = (i16::MAX as i32 / QA) as i16;

pub const EMPTY_NET_NAME: &str = "<empty>";
pub const EMBEDDED_NET_NAME: &str = "<embedded>";
pub const HAS_EMBEDDED_NET: bool = cfg!(feature = "embed-net");

#[cfg(feature = "embed-net")]
const EMBEDDED_NET: &[u8] =
    include_bytes!(concat!(env!("CARGO_MANIFEST_DIR"), "/../nets/net-001.bin"));

#[cfg(feature = "embed-net")]
const _: () = assert!(
    EMBEDDED_NET.len() == RAW_BYTES || EMBEDDED_NET.len() == PADDED_BYTES,
    "embedded NNUE nets/net-001.bin has the wrong size for this architecture"
);

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum NetSource {
    Pesto,
    Embedded,
    File(PathBuf),
}

impl NetSource {
    pub fn parse(value: &str) -> Self {
        match value {
            "" | EMPTY_NET_NAME => Self::Pesto,
            EMBEDDED_NET_NAME => Self::Embedded,
            path => Self::File(PathBuf::from(path)),
        }
    }

    pub fn default_source() -> Self {
        if HAS_EMBEDDED_NET {
            Self::Embedded
        } else {
            Self::Pesto
        }
    }

    pub fn name(&self) -> String {
        match self {
            Self::Pesto => EMPTY_NET_NAME.to_string(),
            Self::Embedded => EMBEDDED_NET_NAME.to_string(),
            Self::File(path) => path.display().to_string(),
        }
    }

    pub fn load(&self) -> Result<Option<NnueNetwork>, String> {
        match self {
            Self::Pesto => Ok(None),
            Self::Embedded => NnueNetwork::load_embedded().map(Some),
            Self::File(path) => NnueNetwork::load(path).map(Some),
        }
    }
}

const _: () = assert!(HIDDEN.is_multiple_of(32));
const _: () = assert!(FAST_WEIGHT_MAX == 128);
const _: () = assert!(
    (2 * HIDDEN / 8) as i64 * QA as i64 * QA as i64 * FAST_WEIGHT_MAX as i64 <= i32::MAX as i64
);
const _: () = assert!(QA as i64 * QA as i64 * i16::MAX as i64 <= i32::MAX as i64);
const _: () = assert!(QA as i64 * QA as i64 * i16::MIN as i64 >= i32::MIN as i64);

#[repr(C, align(64))]
#[derive(Clone, Copy)]
pub struct Accumulator {
    pub side: [[i16; HIDDEN]; 2],
}

impl Accumulator {
    pub const fn zeroed() -> Self {
        Self {
            side: [[0; HIDDEN]; 2],
        }
    }
}

#[repr(C, align(64))]
#[derive(Clone, Copy)]
struct FeatureRow([i16; HIDDEN]);

const _: () = assert!(std::mem::align_of::<FeatureRow>() == 64);
const _: () = assert!(std::mem::size_of::<FeatureRow>() == HIDDEN * 2);

#[repr(C, align(64))]
pub struct NnueNetwork {
    l0b: [i16; HIDDEN],
    l1w: [[i16; HIDDEN]; 2],
    l0w: Vec<FeatureRow>,
    l1b: i16,
    fast_ok: bool,
}

#[inline(always)]
pub const fn feature_index(perspective: usize, color: usize, kind: usize, sq: usize) -> usize {
    let color_offset = if color == perspective { 0 } else { 384 };
    let mapped_sq = if perspective == WHITE { sq } else { sq ^ 56 };
    color_offset + kind * 64 + mapped_sq
}

#[inline(always)]
fn sub_add(dst: &mut [i16; HIDDEN], src: &[i16; HIDDEN], sub: &[i16; HIDDEN], add: &[i16; HIDDEN]) {
    for i in 0..HIDDEN {
        dst[i] = src[i].wrapping_sub(sub[i]).wrapping_add(add[i]);
    }
}

#[inline(always)]
fn sub_sub_add(
    dst: &mut [i16; HIDDEN],
    src: &[i16; HIDDEN],
    sub1: &[i16; HIDDEN],
    sub2: &[i16; HIDDEN],
    add: &[i16; HIDDEN],
) {
    for i in 0..HIDDEN {
        dst[i] = src[i]
            .wrapping_sub(sub1[i])
            .wrapping_sub(sub2[i])
            .wrapping_add(add[i]);
    }
}

#[inline(always)]
fn sub_sub_add_add(
    dst: &mut [i16; HIDDEN],
    src: &[i16; HIDDEN],
    sub1: &[i16; HIDDEN],
    sub2: &[i16; HIDDEN],
    add1: &[i16; HIDDEN],
    add2: &[i16; HIDDEN],
) {
    for i in 0..HIDDEN {
        dst[i] = src[i]
            .wrapping_sub(sub1[i])
            .wrapping_sub(sub2[i])
            .wrapping_add(add1[i])
            .wrapping_add(add2[i]);
    }
}

fn invalid_size_error(len: u64) -> String {
    format!(
        "Invalid NNUE file size: {} bytes (expected {} or {} padded)",
        len, RAW_BYTES, PADDED_BYTES
    )
}

fn read_network_bytes(path: &Path) -> Result<Vec<u8>, String> {
    let path_meta = fs::metadata(path).map_err(|e| format!("Failed to open NNUE file: {}", e))?;
    if !path_meta.is_file() {
        return Err("Invalid NNUE file: not a regular file".to_string());
    }
    let file = File::open(path).map_err(|e| format!("Failed to open NNUE file: {}", e))?;
    let meta = file
        .metadata()
        .map_err(|e| format!("Failed to read NNUE file metadata: {}", e))?;
    if !meta.is_file() {
        return Err("Invalid NNUE file: not a regular file".to_string());
    }
    let expected_len = meta.len();
    if expected_len != RAW_BYTES as u64 && expected_len != PADDED_BYTES as u64 {
        return Err(invalid_size_error(expected_len));
    }

    let mut bytes = Vec::with_capacity(PADDED_BYTES);
    file.take(PADDED_BYTES as u64 + 1)
        .read_to_end(&mut bytes)
        .map_err(|e| format!("Failed to read NNUE file: {}", e))?;

    if bytes.len() as u64 != expected_len {
        return Err(invalid_size_error(bytes.len() as u64));
    }
    validate_network_bytes(&bytes)?;
    Ok(bytes)
}

fn validate_network_bytes(bytes: &[u8]) -> Result<(), String> {
    if bytes.len() != RAW_BYTES && bytes.len() != PADDED_BYTES {
        return Err(invalid_size_error(bytes.len() as u64));
    }
    if !is_valid_padding(&bytes[RAW_BYTES..]) {
        return Err("Invalid NNUE file: unexpected padding bytes".to_string());
    }
    Ok(())
}

fn is_valid_padding(padding: &[u8]) -> bool {
    let all_zero = padding.iter().all(|&b| b == 0);
    let bullet_fill = padding
        .iter()
        .zip(BULLET_PADDING.iter().cycle())
        .all(|(a, b)| a == b);
    all_zero || bullet_fill
}

fn weights_fit_i16(l1w: &[[i16; HIDDEN]; 2]) -> bool {
    l1w.iter()
        .flatten()
        .all(|&w| (-FAST_WEIGHT_MAX..=FAST_WEIGHT_MAX).contains(&w))
}

#[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
#[target_feature(enable = "avx2")]
#[inline]
unsafe fn screlu_dot_avx2(
    stm: &[i16; HIDDEN],
    nstm: &[i16; HIDDEN],
    w_stm: &[i16; HIDDEN],
    w_nstm: &[i16; HIDDEN],
) -> i64 {
    use std::arch::x86_64::*;

    let zero = _mm256_setzero_si256();
    let qa = _mm256_set1_epi16(QA as i16);
    let mut sum0 = _mm256_setzero_si256();
    let mut sum1 = _mm256_setzero_si256();

    for (acc, weights) in [(stm, w_stm), (nstm, w_nstm)] {
        let acc_ptr = acc.as_ptr();
        let w_ptr = weights.as_ptr();
        let mut i = 0usize;
        while i < HIDDEN {
            let v0 = _mm256_loadu_si256(acc_ptr.add(i).cast::<__m256i>());
            let v0 = _mm256_min_epi16(_mm256_max_epi16(v0, zero), qa);
            let w0 = _mm256_loadu_si256(w_ptr.add(i).cast::<__m256i>());
            let t0 = _mm256_mullo_epi16(v0, w0);
            sum0 = _mm256_add_epi32(sum0, _mm256_madd_epi16(t0, v0));

            let v1 = _mm256_loadu_si256(acc_ptr.add(i + 16).cast::<__m256i>());
            let v1 = _mm256_min_epi16(_mm256_max_epi16(v1, zero), qa);
            let w1 = _mm256_loadu_si256(w_ptr.add(i + 16).cast::<__m256i>());
            let t1 = _mm256_mullo_epi16(v1, w1);
            sum1 = _mm256_add_epi32(sum1, _mm256_madd_epi16(t1, v1));

            i += 32;
        }
    }

    let sum = _mm256_add_epi32(sum0, sum1);
    let lo64 = _mm256_cvtepi32_epi64(_mm256_castsi256_si128(sum));
    let hi64 = _mm256_cvtepi32_epi64(_mm256_extracti128_si256(sum, 1));
    let sum64 = _mm256_add_epi64(lo64, hi64);
    let s128 = _mm_add_epi64(
        _mm256_castsi256_si128(sum64),
        _mm256_extracti128_si256(sum64, 1),
    );
    let hi_lane = _mm_unpackhi_epi64(s128, s128);
    _mm_cvtsi128_si64(_mm_add_epi64(s128, hi_lane))
}

#[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
#[inline]
fn screlu_dot_fast(
    stm: &[i16; HIDDEN],
    nstm: &[i16; HIDDEN],
    w_stm: &[i16; HIDDEN],
    w_nstm: &[i16; HIDDEN],
) -> i64 {
    unsafe { screlu_dot_avx2(stm, nstm, w_stm, w_nstm) }
}

#[cfg(any(test, not(all(target_arch = "x86_64", target_feature = "avx2"))))]
#[inline]
fn screlu_dot_portable(
    stm: &[i16; HIDDEN],
    nstm: &[i16; HIDDEN],
    w_stm: &[i16; HIDDEN],
    w_nstm: &[i16; HIDDEN],
) -> i64 {
    let qa = QA as i16;
    let mut lanes = [0i32; 16];

    for (acc, weights) in [(stm, w_stm), (nstm, w_nstm)] {
        let (acc_chunks, _) = acc.as_chunks::<16>();
        let (w_chunks, _) = weights.as_chunks::<16>();
        for (acc_chunk, w_chunk) in acc_chunks.iter().zip(w_chunks.iter()) {
            for j in 0..16 {
                let v = acc_chunk[j].clamp(0, qa);
                let t = v * w_chunk[j];
                lanes[j] += t as i32 * v as i32;
            }
        }
    }

    let mut sum: i64 = 0;
    for lane in lanes {
        sum += lane as i64;
    }
    sum
}

#[cfg(not(all(target_arch = "x86_64", target_feature = "avx2")))]
#[inline]
fn screlu_dot_fast(
    stm: &[i16; HIDDEN],
    nstm: &[i16; HIDDEN],
    w_stm: &[i16; HIDDEN],
    w_nstm: &[i16; HIDDEN],
) -> i64 {
    screlu_dot_portable(stm, nstm, w_stm, w_nstm)
}

impl NnueNetwork {
    pub fn load<P: AsRef<Path>>(path: P) -> Result<Self, String> {
        let bytes = read_network_bytes(path.as_ref())?;
        Self::from_bytes(&bytes)
    }

    pub fn load_embedded() -> Result<Self, String> {
        #[cfg(feature = "embed-net")]
        {
            Self::from_bytes(EMBEDDED_NET)
        }
        #[cfg(not(feature = "embed-net"))]
        {
            Err("This build has no embedded NNUE (built without the embed-net feature)".to_string())
        }
    }

    pub fn from_bytes(bytes: &[u8]) -> Result<Self, String> {
        validate_network_bytes(bytes)?;

        let mut cursor = 0usize;
        let mut next_i16 = || -> i16 {
            let v = i16::from_le_bytes([bytes[cursor], bytes[cursor + 1]]);
            cursor += 2;
            v
        };

        let mut l0w = vec![FeatureRow([0i16; HIDDEN]); INPUT_SIZE];
        for feat in l0w.iter_mut() {
            for w in feat.0.iter_mut() {
                *w = next_i16();
            }
        }

        let mut l0b = [0i16; HIDDEN];
        for b in l0b.iter_mut() {
            *b = next_i16();
        }

        let mut l1w = [[0i16; HIDDEN]; 2];
        for half in l1w.iter_mut() {
            for w in half.iter_mut() {
                *w = next_i16();
            }
        }

        let l1b = next_i16();
        let fast_ok = weights_fit_i16(&l1w);

        Ok(Self {
            l0b,
            l1w,
            l0w,
            l1b,
            fast_ok,
        })
    }

    #[cfg(test)]
    fn from_output_layer(l1w: [[i16; HIDDEN]; 2], l1b: i16) -> Self {
        let fast_ok = weights_fit_i16(&l1w);
        Self {
            l0b: [0; HIDDEN],
            l1w,
            l0w: Vec::new(),
            l1b,
            fast_ok,
        }
    }

    #[inline(always)]
    fn row(&self, feature: usize) -> &[i16; HIDDEN] {
        &self.l0w[feature].0
    }

    pub fn refresh_accumulator(&self, board: &Board, acc: &mut Accumulator) {
        acc.side[WHITE] = self.l0b;
        acc.side[BLACK] = self.l0b;

        for color in 0..2 {
            for kind in 0..6 {
                let mut bb = board.pieces[kind] & board.colors[color];
                while bb != 0 {
                    let sq = pop_lsb(&mut bb);
                    let w_w = self.row(feature_index(WHITE, color, kind, sq));
                    let b_w = self.row(feature_index(BLACK, color, kind, sq));
                    for (a, &w) in acc.side[WHITE].iter_mut().zip(w_w.iter()) {
                        *a = a.wrapping_add(w);
                    }
                    for (a, &w) in acc.side[BLACK].iter_mut().zip(b_w.iter()) {
                        *a = a.wrapping_add(w);
                    }
                }
            }
        }
    }

    pub fn update_accumulator(
        &self,
        src: &Accumulator,
        dst: &mut Accumulator,
        prev_board: &Board,
        mv: Move,
    ) {
        let us = prev_board.side;
        let them = us ^ 1;
        let from = mv.from();
        let to = mv.to();
        let flag = mv.flag();
        let moving_kind = (prev_board.mailbox[from] as usize) % 6;

        match flag {
            FLAG_QUIET | FLAG_DOUBLE_PUSH => {
                for p in 0..2 {
                    let s = feature_index(p, us, moving_kind, from);
                    let a = feature_index(p, us, moving_kind, to);
                    sub_add(&mut dst.side[p], &src.side[p], self.row(s), self.row(a));
                }
            }
            FLAG_CAPTURE => {
                let cap_kind = (prev_board.mailbox[to] as usize) % 6;
                for p in 0..2 {
                    let s1 = feature_index(p, us, moving_kind, from);
                    let s2 = feature_index(p, them, cap_kind, to);
                    let a = feature_index(p, us, moving_kind, to);
                    sub_sub_add(
                        &mut dst.side[p],
                        &src.side[p],
                        self.row(s1),
                        self.row(s2),
                        self.row(a),
                    );
                }
            }
            FLAG_EP => {
                let cap_sq = if us == WHITE { to - 8 } else { to + 8 };
                for p in 0..2 {
                    let s1 = feature_index(p, us, PAWN, from);
                    let s2 = feature_index(p, them, PAWN, cap_sq);
                    let a = feature_index(p, us, PAWN, to);
                    sub_sub_add(
                        &mut dst.side[p],
                        &src.side[p],
                        self.row(s1),
                        self.row(s2),
                        self.row(a),
                    );
                }
            }
            FLAG_KING_CASTLE | FLAG_QUEEN_CASTLE => {
                let queen_side = flag == FLAG_QUEEN_CASTLE;
                let r_from = prev_board.castle_rooks[castle_index(us, queen_side)] as usize;
                let r_to = (from & 56) + if queen_side { 3 } else { 5 };
                for p in 0..2 {
                    let s1 = feature_index(p, us, KING, from);
                    let s2 = feature_index(p, us, ROOK, r_from);
                    let a1 = feature_index(p, us, KING, to);
                    let a2 = feature_index(p, us, ROOK, r_to);
                    sub_sub_add_add(
                        &mut dst.side[p],
                        &src.side[p],
                        self.row(s1),
                        self.row(s2),
                        self.row(a1),
                        self.row(a2),
                    );
                }
            }
            FLAG_PROMO_N | FLAG_PROMO_B | FLAG_PROMO_R | FLAG_PROMO_Q => {
                let promo_kind = mv.promo_piece();
                for p in 0..2 {
                    let s = feature_index(p, us, PAWN, from);
                    let a = feature_index(p, us, promo_kind, to);
                    sub_add(&mut dst.side[p], &src.side[p], self.row(s), self.row(a));
                }
            }
            FLAG_PROMO_CAP_N | FLAG_PROMO_CAP_B | FLAG_PROMO_CAP_R | FLAG_PROMO_CAP_Q => {
                let promo_kind = mv.promo_piece();
                let cap_kind = (prev_board.mailbox[to] as usize) % 6;
                for p in 0..2 {
                    let s1 = feature_index(p, us, PAWN, from);
                    let s2 = feature_index(p, them, cap_kind, to);
                    let a = feature_index(p, us, promo_kind, to);
                    sub_sub_add(
                        &mut dst.side[p],
                        &src.side[p],
                        self.row(s1),
                        self.row(s2),
                        self.row(a),
                    );
                }
            }
            _ => {
                let next_board = prev_board.make(mv);
                self.refresh_accumulator(&next_board, dst);
            }
        }
    }

    #[cold]
    #[inline(never)]
    fn evaluate_scalar(&self, acc: &Accumulator, side_to_move: usize) -> i32 {
        let stm = &acc.side[side_to_move];
        let nstm = &acc.side[side_to_move ^ 1];
        let w_stm = &self.l1w[0];
        let w_nstm = &self.l1w[1];
        let qa_i16 = QA as i16;

        let mut sum: i64 = 0;
        for i in 0..HIDDEN {
            let v = stm[i].clamp(0, qa_i16) as i32;
            sum += (v * v * w_stm[i] as i32) as i64;
        }
        for i in 0..HIDDEN {
            let v = nstm[i].clamp(0, qa_i16) as i32;
            sum += (v * v * w_nstm[i] as i32) as i64;
        }

        let cp = ((sum / QA as i64) + self.l1b as i64) * SCALE as i64 / (QA as i64 * QB as i64);
        cp.clamp(-MAX_NNUE_EVAL as i64, MAX_NNUE_EVAL as i64) as i32
    }

    #[inline]
    pub fn evaluate(&self, acc: &Accumulator, side_to_move: usize) -> i32 {
        if !self.fast_ok {
            return self.evaluate_scalar(acc, side_to_move);
        }

        let stm = &acc.side[side_to_move];
        let nstm = &acc.side[side_to_move ^ 1];
        let sum = screlu_dot_fast(stm, nstm, &self.l1w[0], &self.l1w[1]);
        let cp = ((sum / QA as i64) + self.l1b as i64) * SCALE as i64 / (QA as i64 * QB as i64);
        cp.clamp(-MAX_NNUE_EVAL as i64, MAX_NNUE_EVAL as i64) as i32
    }

    pub fn evaluate_board(&self, board: &Board) -> i32 {
        let mut acc = Accumulator::zeroed();
        self.refresh_accumulator(board, &mut acc);
        self.evaluate(&acc, board.side)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::PathBuf;

    fn temp_path(tag: &str) -> PathBuf {
        std::env::temp_dir().join(format!("arkchess_nnue_{}_{}", std::process::id(), tag))
    }

    fn write_and_load(tag: &str, bytes: &[u8]) -> Result<NnueNetwork, String> {
        let path = temp_path(tag);
        fs::write(&path, bytes).expect("write temp network");
        let res = NnueNetwork::load(&path);
        let _ = fs::remove_file(&path);
        res
    }

    #[test]
    fn from_bytes_shares_file_validation() {
        assert!(NnueNetwork::from_bytes(&[]).is_err());
        assert!(NnueNetwork::from_bytes(&vec![0u8; RAW_BYTES - 1]).is_err());
        assert!(NnueNetwork::from_bytes(&vec![0u8; PADDED_BYTES + 1]).is_err());
        let mut dirty = vec![0u8; PADDED_BYTES];
        dirty[PADDED_BYTES - 1] = 1;
        assert!(NnueNetwork::from_bytes(&dirty).is_err());
        let net = NnueNetwork::from_bytes(&vec![0u8; RAW_BYTES]).expect("zero network");
        assert_eq!(net.l0w.len(), INPUT_SIZE);
        assert_eq!(net.l0w.as_ptr() as usize % 64, 0);
    }

    #[test]
    fn net_source_names_round_trip() {
        assert_eq!(NetSource::parse(""), NetSource::Pesto);
        assert_eq!(NetSource::parse(EMPTY_NET_NAME), NetSource::Pesto);
        assert_eq!(NetSource::parse(EMBEDDED_NET_NAME), NetSource::Embedded);
        assert_eq!(
            NetSource::parse("C:/My Nets/net 1.bin"),
            NetSource::File(PathBuf::from("C:/My Nets/net 1.bin"))
        );
        for source in [
            NetSource::Pesto,
            NetSource::Embedded,
            NetSource::File(PathBuf::from("nets/a.bin")),
        ] {
            assert_eq!(NetSource::parse(&source.name()), source);
        }
        assert!(NetSource::Pesto.load().unwrap().is_none());
        assert!(NetSource::File(temp_path("missing_source")).load().is_err());
    }

    #[test]
    fn embedded_network_matches_feature() {
        assert_eq!(HAS_EMBEDDED_NET, cfg!(feature = "embed-net"));
        assert_eq!(NnueNetwork::load_embedded().is_ok(), HAS_EMBEDDED_NET);
        assert_eq!(NetSource::Embedded.load().is_ok(), HAS_EMBEDDED_NET);
    }

    #[cfg(feature = "embed-net")]
    #[test]
    fn embedded_network_is_identical_to_net_file() {
        let file = concat!(env!("CARGO_MANIFEST_DIR"), "/../nets/net-001.bin");
        assert_eq!(fs::read(file).expect("read nets/net-001.bin"), EMBEDDED_NET);
        let a = NnueNetwork::load(file).expect("load file");
        let b = NnueNetwork::load_embedded().expect("load embedded");
        assert_eq!(b.l0w.as_ptr() as usize % 64, 0);
        for feature in 0..INPUT_SIZE {
            assert_eq!(a.row(feature), b.row(feature), "row {}", feature);
        }
        assert_eq!(a.l0b, b.l0b);
        assert_eq!(a.l1w, b.l1w);
        assert_eq!(a.l1b, b.l1b);
        assert_eq!(a.fast_ok, b.fast_ok);
        crate::bitboard::init();
        let board = Board::from_fen(crate::board::STARTPOS_FEN).unwrap();
        assert_eq!(a.evaluate_board(&board), b.evaluate_board(&board));
    }

    #[test]
    fn rejects_directory_and_missing_file() {
        assert!(NnueNetwork::load(std::env::temp_dir()).is_err());
        assert!(NnueNetwork::load(temp_path("missing")).is_err());
    }

    #[test]
    fn rejects_wrong_sizes() {
        assert!(write_and_load("empty", &[]).is_err());
        assert!(write_and_load("short", &vec![0u8; RAW_BYTES - 1]).is_err());
        assert!(write_and_load("between", &vec![0u8; RAW_BYTES + 1]).is_err());
        assert!(write_and_load("long", &vec![0u8; PADDED_BYTES + 1]).is_err());
    }

    #[test]
    fn accepts_raw_and_zero_padded_but_rejects_dirty_padding() {
        assert!(write_and_load("raw", &vec![0u8; RAW_BYTES]).is_ok());
        assert!(write_and_load("padded", &vec![0u8; PADDED_BYTES]).is_ok());
        let mut dirty = vec![0u8; PADDED_BYTES];
        dirty[PADDED_BYTES - 1] = 1;
        assert!(write_and_load("dirty", &dirty).is_err());
        let mut bullet = vec![0u8; PADDED_BYTES];
        for (dst, &src) in bullet[RAW_BYTES..]
            .iter_mut()
            .zip(BULLET_PADDING.iter().cycle())
        {
            *dst = src;
        }
        assert!(write_and_load("bullet", &bullet).is_ok());
        bullet[PADDED_BYTES - 1] ^= 0xFF;
        assert!(write_and_load("bullet_dirty", &bullet).is_err());
    }

    fn layout_value(index: usize) -> i16 {
        (index.wrapping_mul(0x9E37) ^ (index >> 11)) as u16 as i16
    }

    #[test]
    fn load_reads_every_section_in_file_order() {
        let mut bytes = vec![0u8; PADDED_BYTES];
        for k in 0..RAW_I16_COUNT {
            bytes[2 * k..2 * k + 2].copy_from_slice(&layout_value(k).to_le_bytes());
        }
        let net = write_and_load("layout", &bytes).expect("load layout network");

        assert_eq!(net.l0w.len(), INPUT_SIZE);
        for feature in 0..INPUT_SIZE {
            for j in 0..HIDDEN {
                assert_eq!(
                    net.row(feature)[j],
                    layout_value(feature * HIDDEN + j),
                    "l0w[{}][{}]",
                    feature,
                    j
                );
            }
        }
        let l0b_base = INPUT_SIZE * HIDDEN;
        for j in 0..HIDDEN {
            assert_eq!(net.l0b[j], layout_value(l0b_base + j), "l0b[{}]", j);
        }
        let l1w_base = l0b_base + HIDDEN;
        for half in 0..2 {
            for j in 0..HIDDEN {
                assert_eq!(
                    net.l1w[half][j],
                    layout_value(l1w_base + half * HIDDEN + j),
                    "l1w[{}][{}]",
                    half,
                    j
                );
            }
        }
        assert_eq!(l1w_base + 2 * HIDDEN + 1, RAW_I16_COUNT);
        assert_eq!(net.l1b, layout_value(RAW_I16_COUNT - 1));
        assert_eq!(net.fast_ok, weights_fit_i16(&net.l1w));
    }

    #[test]
    fn feature_rows_are_cache_line_aligned() {
        let net = write_and_load("aligned", &vec![0u8; RAW_BYTES]).expect("load zero network");
        assert_eq!(net.l0w.len(), INPUT_SIZE);
        for feature in 0..INPUT_SIZE {
            let addr = net.row(feature).as_ptr() as usize;
            assert_eq!(addr % 64, 0, "row {} at {:#x}", feature, addr);
        }
        for seed in 1..=20u64 {
            let rows = random_network(seed).l0w;
            assert_eq!(rows.as_ptr() as usize % 64, 0, "seed {}", seed);
        }
    }

    fn uniform_network(l0b: i16, l1w: i16, l1b: i16) -> NnueNetwork {
        NnueNetwork {
            l0w: vec![FeatureRow([0i16; HIDDEN]); INPUT_SIZE],
            l0b: [l0b; HIDDEN],
            l1w: [[l1w; HIDDEN]; 2],
            l1b,
            fast_ok: weights_fit_i16(&[[l1w; HIDDEN]; 2]),
        }
    }

    struct Xorshift64(u64);

    impl Xorshift64 {
        fn next(&mut self) -> u64 {
            let mut x = self.0;
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            self.0 = x;
            x
        }

        fn next_range(&mut self, lo: i16, hi_inclusive: i16) -> i16 {
            let span = (hi_inclusive as i32 - lo as i32 + 1) as u64;
            (lo as i32 + (self.next() % span) as i32) as i16
        }
    }

    fn eval_from_sum(sum: i64, l1b: i16) -> i32 {
        let cp = ((sum / QA as i64) + l1b as i64) * SCALE as i64 / (QA as i64 * QB as i64);
        cp.clamp(-MAX_NNUE_EVAL as i64, MAX_NNUE_EVAL as i64) as i32
    }

    #[test]
    fn fast_evaluate_matches_scalar_random() {
        let mut rng = Xorshift64(0x9E37_79B9_7F4A_7C15);

        for case in 0..10_000 {
            let mut acc = Accumulator::zeroed();
            for side in 0..2 {
                for v in acc.side[side].iter_mut() {
                    *v = rng.next_range(-300, 599);
                }
            }

            let mut l1w = [[0i16; HIDDEN]; 2];
            for half in l1w.iter_mut() {
                for w in half.iter_mut() {
                    *w = rng.next_range(-128, 128);
                }
            }

            let l1b = rng.next() as i16;
            let net = NnueNetwork::from_output_layer(l1w, l1b);
            assert!(net.fast_ok, "case {}: expected fast_ok to be true", case);

            for side_to_move in [WHITE, BLACK] {
                let fast = net.evaluate(&acc, side_to_move);
                let scalar = net.evaluate_scalar(&acc, side_to_move);
                assert_eq!(
                    fast, scalar,
                    "mismatch on case {}, side_to_move={}",
                    case, side_to_move
                );

                let portable_sum = screlu_dot_portable(
                    &acc.side[side_to_move],
                    &acc.side[side_to_move ^ 1],
                    &net.l1w[0],
                    &net.l1w[1],
                );
                assert_eq!(
                    eval_from_sum(portable_sum, l1b),
                    scalar,
                    "portable mismatch on case {}, side_to_move={}",
                    case,
                    side_to_move
                );
            }
        }
    }

    #[test]
    fn extreme_weights_are_clamped_below_mate_scores() {
        crate::bitboard::init();
        let board = Board::from_fen(crate::board::STARTPOS_FEN).unwrap();
        for (l0b, l1w, l1b, expected) in [
            (QA as i16, i16::MAX, i16::MAX, MAX_NNUE_EVAL),
            (i16::MAX, i16::MAX, i16::MAX, MAX_NNUE_EVAL),
            (QA as i16, i16::MIN, i16::MIN, -MAX_NNUE_EVAL),
            (i16::MAX, i16::MIN, i16::MIN, -MAX_NNUE_EVAL),
            (i16::MIN, i16::MAX, i16::MIN, -803),
        ] {
            let net = uniform_network(l0b, l1w, l1b);
            assert_eq!(net.evaluate_board(&board), expected);
        }
    }

    #[test]
    fn ordinary_weights_are_not_clamped() {
        crate::bitboard::init();
        let board = Board::from_fen(crate::board::STARTPOS_FEN).unwrap();
        let net = uniform_network(100, 3, 640);
        let expected = ((2 * HIDDEN as i64 * 100 * 100 * 3 / QA as i64 + 640) * SCALE as i64
            / (QA as i64 * QB as i64)) as i32;
        assert_eq!(net.evaluate_board(&board), expected);
        assert!(expected.abs() < MAX_NNUE_EVAL);
    }

    fn random_network(seed: u64) -> NnueNetwork {
        let mut rng = Xorshift64(seed);
        let mut l0w = vec![FeatureRow([0i16; HIDDEN]); INPUT_SIZE];
        for feat in l0w.iter_mut() {
            for w in feat.0.iter_mut() {
                *w = rng.next() as i16;
            }
        }
        let mut l0b = [0i16; HIDDEN];
        for b in l0b.iter_mut() {
            *b = rng.next() as i16;
        }
        let mut l1w = [[0i16; HIDDEN]; 2];
        for half in l1w.iter_mut() {
            for w in half.iter_mut() {
                *w = rng.next_range(-128, 128);
            }
        }
        NnueNetwork {
            l0w,
            l0b,
            l1w,
            l1b: rng.next() as i16,
            fast_ok: weights_fit_i16(&l1w),
        }
    }

    fn refreshed(net: &NnueNetwork, board: &Board) -> Accumulator {
        let mut acc = Accumulator::zeroed();
        net.refresh_accumulator(board, &mut acc);
        acc
    }

    fn assert_same_acc(a: &Accumulator, b: &Accumulator, ctx: &str) {
        for p in [WHITE, BLACK] {
            if let Some(i) = (0..HIDDEN).find(|&i| a.side[p][i] != b.side[p][i]) {
                panic!(
                    "{}: perspective {} index {}: {} != {}",
                    ctx, p, i, a.side[p][i], b.side[p][i]
                );
            }
        }
    }

    const ACC_TEST_FENS: [&str; 8] = [
        crate::board::STARTPOS_FEN,
        "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1",
        "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R b KQkq - 0 1",
        "rnbqkbnr/ppp1p1pp/8/3pPp2/8/8/PPPP1PPP/RNBQKBNR w KQkq f6 0 3",
        "rnbqkbnr/pppp1ppp/8/8/3Pp3/8/PPP1PPPP/RNBQKBNR b KQkq d3 0 2",
        "r1bq1b1r/1P1kp1P1/8/8/8/8/1p1KP1p1/R1BQ1B1R w - - 0 1",
        "r1bq1b1r/1P1kp1P1/8/8/8/8/1p1KP1p1/R1BQ1B1R b - - 0 1",
        "8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 0 1",
    ];

    #[test]
    fn incremental_update_matches_refresh_for_every_move() {
        crate::bitboard::init();
        let net = random_network(0xA5A5_5A5A_1234_5678);
        let mut flags_seen = [false; 16];
        for fen in ACC_TEST_FENS {
            let board = Board::from_fen(fen).unwrap();
            let src = refreshed(&net, &board);
            let legal = crate::movegen::generate_legal(&board);
            assert!(legal.len() > 0, "{}", fen);
            for &mv in legal.as_slice() {
                flags_seen[mv.flag() as usize] = true;
                let mut dst = Accumulator::zeroed();
                net.update_accumulator(&src, &mut dst, &board, mv);
                let expected = refreshed(&net, &board.make(mv));
                assert_same_acc(&dst, &expected, &format!("{} move {:?}", fen, mv.0));
            }
            assert_same_acc(&src, &refreshed(&net, &board), fen);
        }
        for flag in [
            FLAG_QUIET,
            FLAG_DOUBLE_PUSH,
            FLAG_KING_CASTLE,
            FLAG_QUEEN_CASTLE,
            FLAG_CAPTURE,
            FLAG_EP,
            FLAG_PROMO_N,
            FLAG_PROMO_B,
            FLAG_PROMO_R,
            FLAG_PROMO_Q,
            FLAG_PROMO_CAP_N,
            FLAG_PROMO_CAP_B,
            FLAG_PROMO_CAP_R,
            FLAG_PROMO_CAP_Q,
        ] {
            assert!(flags_seen[flag as usize], "flag {} not exercised", flag);
        }
    }

    #[test]
    fn incremental_update_matches_refresh_in_chess960() {
        crate::bitboard::init();
        let net = random_network(0x960_0960_0960_0960);
        let mut rng = Xorshift64(0x960_5EED_0000_0001);
        let mut castles = 0usize;
        for line in crate::perft::CHESS960_TRICKY_EPD.lines() {
            let (fen, _) = crate::perft::parse_epd_line(line).unwrap();
            for _game in 0..10 {
                let mut board = Board::from_fen_mode(fen, true).unwrap();
                let mut acc = refreshed(&net, &board);
                for ply in 0..80 {
                    let legal = crate::movegen::generate_legal(&board);
                    if legal.len() == 0 {
                        break;
                    }
                    for &mv in legal.as_slice() {
                        if mv.flag() == FLAG_KING_CASTLE || mv.flag() == FLAG_QUEEN_CASTLE {
                            castles += 1;
                            let mut dst = Accumulator::zeroed();
                            net.update_accumulator(&acc, &mut dst, &board, mv);
                            assert_same_acc(
                                &dst,
                                &refreshed(&net, &board.make(mv)),
                                &format!("{} ply {} castle {}", fen, ply, board.move_to_uci(mv)),
                            );
                        }
                    }
                    let mv = legal.as_slice()[(rng.next() % legal.len() as u64) as usize];
                    let mut next = Accumulator::zeroed();
                    net.update_accumulator(&acc, &mut next, &board, mv);
                    board = board.make(mv);
                    acc = next;
                    assert_same_acc(
                        &acc,
                        &refreshed(&net, &board),
                        &format!("{} ply {}", fen, ply),
                    );
                }
            }
        }
        assert!(castles > 100, "only {} castling moves exercised", castles);
    }

    #[test]
    fn incremental_chain_matches_refresh_over_random_games() {
        crate::bitboard::init();
        let net = random_network(0x0DDB_A11C_0FFE_E123);
        let mut rng = Xorshift64(0x5EED_1234_ABCD_9876);
        for fen in ACC_TEST_FENS {
            for _game in 0..20 {
                let mut boards = vec![Board::from_fen(fen).unwrap()];
                let mut accs = vec![refreshed(&net, &boards[0])];
                for ply in 0..120 {
                    let board = *boards.last().unwrap();
                    let legal = crate::movegen::generate_legal(&board);
                    if legal.len() == 0 {
                        break;
                    }
                    let mv = legal.as_slice()[(rng.next() % legal.len() as u64) as usize];
                    let mut next = Accumulator::zeroed();
                    net.update_accumulator(accs.last().unwrap(), &mut next, &board, mv);
                    let next_board = board.make(mv);
                    assert_same_acc(
                        &next,
                        &refreshed(&net, &next_board),
                        &format!("{} ply {} move {:?}", fen, ply, mv.0),
                    );
                    boards.push(next_board);
                    accs.push(next);
                }
                while let (Some(board), Some(acc)) = (boards.pop(), accs.pop()) {
                    assert_same_acc(&acc, &refreshed(&net, &board), "after unwinding");
                    assert_eq!(net.evaluate(&acc, board.side), net.evaluate_board(&board));
                }
            }
        }
    }

    fn mirror_fen(fen: &str) -> String {
        let parts: Vec<&str> = fen.split_whitespace().collect();
        let swap_case = |c: char| {
            if c.is_ascii_uppercase() {
                c.to_ascii_lowercase()
            } else {
                c.to_ascii_uppercase()
            }
        };
        let placement: Vec<String> = parts[0]
            .split('/')
            .rev()
            .map(|rank| rank.chars().map(swap_case).collect())
            .collect();
        let side = if parts[1] == "w" { "b" } else { "w" };
        let castling: String = if parts[2] == "-" {
            "-".to_string()
        } else {
            let swapped: String = parts[2].chars().map(swap_case).collect();
            let mut ordered: Vec<char> = swapped.chars().collect();
            ordered.sort_by_key(|c| "KQkq".find(*c).unwrap());
            ordered.into_iter().collect()
        };
        let ep = if parts[3] == "-" {
            "-".to_string()
        } else {
            let b = parts[3].as_bytes();
            format!("{}{}", b[0] as char, (b'1' + b'8' - b[1]) as char)
        };
        format!(
            "{} {} {} {} {} {}",
            placement.join("/"),
            side,
            castling,
            ep,
            parts[4],
            parts[5]
        )
    }

    #[test]
    fn perspectives_are_color_symmetric() {
        crate::bitboard::init();
        let net = random_network(0x1357_9BDF_2468_ACE0);
        for fen in ACC_TEST_FENS {
            let board = Board::from_fen(fen).unwrap();
            let mirrored = Board::from_fen(&mirror_fen(fen)).unwrap();
            let a = refreshed(&net, &board);
            let b = refreshed(&net, &mirrored);
            assert_eq!(a.side[WHITE], b.side[BLACK], "{}", fen);
            assert_eq!(a.side[BLACK], b.side[WHITE], "{}", fen);
            assert_eq!(
                net.evaluate_board(&board),
                net.evaluate_board(&mirrored),
                "{}",
                fen
            );
        }
    }

    #[test]
    fn fast_evaluate_extremes_and_fallback() {
        for acc_val in [i16::MIN, -300, 0, 1, 255, 600, i16::MAX] {
            for w_val in [-128i16, 0, 128] {
                let acc = Accumulator {
                    side: [[acc_val; HIDDEN]; 2],
                };
                let net = NnueNetwork::from_output_layer([[w_val; HIDDEN]; 2], 1000);
                assert!(net.fast_ok);

                for side_to_move in [WHITE, BLACK] {
                    let scalar = net.evaluate_scalar(&acc, side_to_move);
                    assert_eq!(net.evaluate(&acc, side_to_move), scalar);

                    let portable_sum = screlu_dot_portable(
                        &acc.side[side_to_move],
                        &acc.side[side_to_move ^ 1],
                        &net.l1w[0],
                        &net.l1w[1],
                    );
                    assert_eq!(eval_from_sum(portable_sum, net.l1b), scalar);
                }
            }
        }

        for bad_w in [i16::MIN, -129, 129, i16::MAX] {
            for (half, idx) in [(0, 0), (1, HIDDEN - 1)] {
                let mut l1w = [[0i16; HIDDEN]; 2];
                l1w[half][idx] = bad_w;
                let net = NnueNetwork::from_output_layer(l1w, -42);
                assert!(!net.fast_ok);

                let acc = Accumulator {
                    side: [[300; HIDDEN]; 2],
                };
                for side_to_move in [WHITE, BLACK] {
                    assert_eq!(
                        net.evaluate(&acc, side_to_move),
                        net.evaluate_scalar(&acc, side_to_move)
                    );
                }
            }
        }
    }
}
