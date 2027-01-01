// Copyright 2026–2027 Natthaphak Phongsakhot (ArkadianHaus)
// SPDX-License-Identifier: GPL-3.0-or-later

use std::fs::{self, File};
use std::io::Read;
use std::path::{Path, PathBuf};

use crate::bitboard::{pop_lsb, BLACK, KING, PAWN, ROOK, WHITE};
use crate::board::{castle_index, Board};
use crate::kernels::{Kernel, Native};
use crate::layers::{Layers, TAIL_BYTES};
use crate::movegen::{
    Move, FLAG_CAPTURE, FLAG_DOUBLE_PUSH, FLAG_EP, FLAG_KING_CASTLE, FLAG_PROMO_B,
    FLAG_PROMO_CAP_B, FLAG_PROMO_CAP_N, FLAG_PROMO_CAP_Q, FLAG_PROMO_CAP_R, FLAG_PROMO_N,
    FLAG_PROMO_Q, FLAG_PROMO_R, FLAG_QUEEN_CASTLE, FLAG_QUIET,
};

const PIECE_INPUTS: usize = 768;
#[rustfmt::skip]
const KING_BUCKET_LAYOUT: [usize; 32] = [
    0, 0, 1, 1,
    2, 2, 2, 2,
    3, 3, 3, 3,
    3, 3, 3, 3,
    3, 3, 3, 3,
    3, 3, 3, 3,
    3, 3, 3, 3,
    3, 3, 3, 3,
];
pub const KING_BUCKETS: usize = 4;
pub const OUTPUT_BUCKETS: usize = 8;
pub const INPUT_SIZE: usize = PIECE_INPUTS * KING_BUCKETS;
pub const HIDDEN: usize = 1024;
pub const QA: i32 = 255;
pub const QB: i32 = 64;
pub const SCALE: i32 = 400;
pub const MAX_NNUE_EVAL: i32 = 30_000;
const _: () = assert!(MAX_NNUE_EVAL < crate::tt::MATE_THRESHOLD);

const RAW_I16_COUNT: usize =
    INPUT_SIZE * HIDDEN + HIDDEN + OUTPUT_BUCKETS * 2 * HIDDEN + OUTPUT_BUCKETS;
pub(crate) const RAW_BYTES: usize = RAW_I16_COUNT * 2;
const PADDED_BYTES: usize = (RAW_BYTES + 63) & !63;
const FEATURE_BYTES: usize = (INPUT_SIZE * HIDDEN + HIDDEN) * 2;
const LAYERED_RAW_BYTES: usize = FEATURE_BYTES + TAIL_BYTES;
const LAYERED_PADDED_BYTES: usize = (LAYERED_RAW_BYTES + 63) & !63;
const BULLET_PADDING: &[u8] = b"bullet";
const FAST_WEIGHT_MAX: i16 = (i16::MAX as i32 / QA) as i16;

pub const EMPTY_NET_NAME: &str = "<empty>";
pub const EMBEDDED_NET_NAME: &str = "<embedded>";
pub const HAS_EMBEDDED_NET: bool = cfg!(feature = "embed-net");

#[cfg(feature = "embed-net")]
const EMBEDDED_NET: &[u8] =
    include_bytes!(concat!(env!("CARGO_MANIFEST_DIR"), "/../nets/net-002.bin"));

#[cfg(feature = "embed-net")]
const _: () = assert!(
    EMBEDDED_NET.len() == RAW_BYTES || EMBEDDED_NET.len() == PADDED_BYTES,
    "embedded NNUE nets/net-002.bin has the wrong size for this architecture"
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
    l1w: OutputWeights,
    l0w: Vec<FeatureRow>,
    l1b: [i16; OUTPUT_BUCKETS],
    fast_ok: bool,
    layers: Option<Layers>,
}

type OutputWeights = [[[i16; HIDDEN]; 2]; OUTPUT_BUCKETS];

#[derive(Clone, Copy, PartialEq, Eq)]
struct KingView {
    base: usize,
    flip: usize,
}

impl KingView {
    #[inline(always)]
    const fn new(perspective: usize, king_sq: usize) -> Self {
        let sq = if perspective == WHITE {
            king_sq
        } else {
            king_sq ^ 56
        };
        let file = sq & 7;
        let flip = if file > 3 { 7 } else { 0 };
        Self {
            base: PIECE_INPUTS * KING_BUCKET_LAYOUT[(sq >> 3) * 4 + ((file ^ flip) & 3)],
            flip,
        }
    }

    #[inline(always)]
    fn of(board: &Board, perspective: usize) -> Self {
        Self::new(perspective, king_square(board, perspective))
    }

    #[inline(always)]
    const fn feature(self, perspective: usize, (color, kind, sq): Piece) -> usize {
        self.base + (feature_index(perspective, color, kind, sq) ^ self.flip)
    }
}

type Piece = (usize, usize, usize);

#[inline(always)]
fn king_square(board: &Board, color: usize) -> usize {
    (board.pieces[KING] & board.colors[color]).trailing_zeros() as usize & 63
}

#[inline(always)]
pub fn output_bucket(board: &Board) -> usize {
    let count = (board.colors[WHITE] | board.colors[BLACK]).count_ones() as usize;
    (count.saturating_sub(2) / 32usize.div_ceil(OUTPUT_BUCKETS)).min(OUTPUT_BUCKETS - 1)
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

#[inline(always)]
fn sub_add_in_place(dst: &mut [i16; HIDDEN], sub: &[i16; HIDDEN], add: &[i16; HIDDEN]) {
    for i in 0..HIDDEN {
        dst[i] = dst[i].wrapping_sub(sub[i]).wrapping_add(add[i]);
    }
}

#[derive(Clone, Copy)]
struct Delta {
    subs: [Piece; 2],
    adds: [Piece; 2],
    sub_len: u8,
    add_len: u8,
    refresh: [bool; 2],
}

impl Delta {
    const NONE: Self = Self {
        subs: [(0, 0, 0); 2],
        adds: [(0, 0, 0); 2],
        sub_len: 0,
        add_len: 0,
        refresh: [false; 2],
    };

    #[inline]
    fn for_move(prev_board: &Board, mv: Move) -> Self {
        let us = prev_board.side;
        let them = us ^ 1;
        let from = mv.from();
        let to = mv.to();
        let flag = mv.flag();
        let moving_kind = (prev_board.mailbox[from] as usize) % 6;

        let mut delta = Self::NONE;
        delta.subs[0] = (us, moving_kind, from);
        delta.adds[0] = (us, moving_kind, to);
        delta.sub_len = 1;
        delta.add_len = 1;
        match flag {
            FLAG_QUIET | FLAG_DOUBLE_PUSH | FLAG_CAPTURE => {}
            FLAG_EP => {
                let cap_sq = if us == WHITE { to - 8 } else { to + 8 };
                delta.subs[1] = (them, PAWN, cap_sq);
                delta.sub_len = 2;
            }
            FLAG_KING_CASTLE | FLAG_QUEEN_CASTLE => {
                let queen_side = flag == FLAG_QUEEN_CASTLE;
                let r_from = prev_board.castle_rooks[castle_index(us, queen_side)] as usize;
                let r_to = (from & 56) + if queen_side { 3 } else { 5 };
                delta.subs[1] = (us, ROOK, r_from);
                delta.adds[1] = (us, ROOK, r_to);
                delta.sub_len = 2;
                delta.add_len = 2;
            }
            FLAG_PROMO_N | FLAG_PROMO_B | FLAG_PROMO_R | FLAG_PROMO_Q | FLAG_PROMO_CAP_N
            | FLAG_PROMO_CAP_B | FLAG_PROMO_CAP_R | FLAG_PROMO_CAP_Q => {
                delta.adds[0].1 = mv.promo_piece();
            }
            _ => {
                delta.refresh = [true; 2];
                return delta;
            }
        }
        if matches!(
            flag,
            FLAG_CAPTURE
                | FLAG_PROMO_CAP_N
                | FLAG_PROMO_CAP_B
                | FLAG_PROMO_CAP_R
                | FLAG_PROMO_CAP_Q
        ) {
            delta.subs[1] = (them, (prev_board.mailbox[to] as usize) % 6, to);
            delta.sub_len = 2;
        }
        if moving_kind == KING {
            delta.refresh[us] = KingView::new(us, from) != KingView::new(us, to);
        }
        delta
    }
}

struct StackEntry {
    acc: Accumulator,
    delta: Delta,
    ready: [bool; 2],
}

struct RefreshSlot {
    side: FeatureRow,
    pieces: [[u64; 6]; 2],
}

pub struct AccumulatorStack {
    entries: Vec<StackEntry>,
    slots: Vec<RefreshSlot>,
}

impl AccumulatorStack {
    pub fn new(len: usize) -> Self {
        Self {
            entries: (0..len)
                .map(|_| StackEntry {
                    acc: Accumulator::zeroed(),
                    delta: Delta::NONE,
                    ready: [false; 2],
                })
                .collect(),
            slots: (0..4 * KING_BUCKETS)
                .map(|_| RefreshSlot {
                    side: FeatureRow([0; HIDDEN]),
                    pieces: [[0; 6]; 2],
                })
                .collect(),
        }
    }

    pub fn reset(&mut self, net: &NnueNetwork, board: &Board) {
        for slot in &mut self.slots {
            slot.side.0 = net.l0b;
            slot.pieces = [[0; 6]; 2];
        }
        net.refresh_accumulator(board, &mut self.entries[0].acc);
        self.entries[0].ready = [true; 2];
    }

    #[inline]
    pub fn push_move(&mut self, board: &Board, mv: Move, ply: usize) {
        self.push(Delta::for_move(board, mv), ply);
    }

    #[inline]
    pub fn push_null(&mut self, ply: usize) {
        self.push(Delta::NONE, ply);
    }

    #[inline]
    fn push(&mut self, delta: Delta, ply: usize) {
        let entry = &mut self.entries[ply + 1];
        entry.delta = delta;
        entry.ready = [false; 2];
    }

    #[inline]
    pub fn evaluate(&mut self, net: &NnueNetwork, board: &Board, ply: usize) -> i32 {
        for perspective in [WHITE, BLACK] {
            if !self.entries[ply].ready[perspective] {
                self.bring_up_to_date(net, board, ply, perspective);
            }
        }
        net.evaluate(&self.entries[ply].acc, board.side, output_bucket(board))
    }

    fn bring_up_to_date(&mut self, net: &NnueNetwork, board: &Board, ply: usize, p: usize) {
        let view = KingView::of(board, p);
        let mut base = ply;
        while !self.entries[base].ready[p] {
            if base == 0 || self.entries[base].delta.refresh[p] {
                self.refresh_from_slot(net, board, ply, p, view);
                return;
            }
            base -= 1;
        }
        for i in base + 1..=ply {
            let (left, right) = self.entries.split_at_mut(i);
            let entry = &mut right[0];
            let src = &left[i - 1].acc.side[p];
            net.apply_delta(&entry.delta, p, view, src, &mut entry.acc.side[p]);
            entry.ready[p] = true;
        }
    }

    fn refresh_from_slot(
        &mut self,
        net: &NnueNetwork,
        board: &Board,
        ply: usize,
        p: usize,
        view: KingView,
    ) {
        let index = (p * 2 + usize::from(view.flip != 0)) * KING_BUCKETS + view.base / PIECE_INPUTS;
        let slot = &mut self.slots[index];
        let mut subs = [0usize; 64];
        let mut adds = [0usize; 64];
        let (mut sub_len, mut add_len) = (0, 0);
        for color in 0..2 {
            for kind in 0..6 {
                let now = board.pieces[kind] & board.colors[color];
                let before = std::mem::replace(&mut slot.pieces[color][kind], now);
                let mut gone = before & !now;
                while gone != 0 {
                    subs[sub_len] = view.feature(p, (color, kind, pop_lsb(&mut gone)));
                    sub_len += 1;
                }
                let mut come = now & !before;
                while come != 0 {
                    adds[add_len] = view.feature(p, (color, kind, pop_lsb(&mut come)));
                    add_len += 1;
                }
            }
        }
        let side = &mut slot.side.0;
        let paired = sub_len.min(add_len);
        for i in 0..paired {
            sub_add_in_place(side, net.row(subs[i]), net.row(adds[i]));
        }
        for &feature in &subs[paired..sub_len] {
            for (a, &w) in side.iter_mut().zip(net.row(feature)) {
                *a = a.wrapping_sub(w);
            }
        }
        for &feature in &adds[paired..add_len] {
            for (a, &w) in side.iter_mut().zip(net.row(feature)) {
                *a = a.wrapping_add(w);
            }
        }
        let entry = &mut self.entries[ply];
        entry.acc.side[p] = *side;
        entry.ready[p] = true;
    }
}

fn invalid_size_error(len: u64) -> String {
    format!(
        "Invalid NNUE file size: {} bytes (expected {} or {} padded, or {} or {} padded with output layers)",
        len, RAW_BYTES, PADDED_BYTES, LAYERED_RAW_BYTES, LAYERED_PADDED_BYTES
    )
}

fn raw_size(len: u64) -> Option<usize> {
    [
        (RAW_BYTES, PADDED_BYTES),
        (LAYERED_RAW_BYTES, LAYERED_PADDED_BYTES),
    ]
    .into_iter()
    .find(|&(raw, padded)| len == raw as u64 || len == padded as u64)
    .map(|(raw, _)| raw)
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
    if raw_size(expected_len).is_none() {
        return Err(invalid_size_error(expected_len));
    }

    let mut bytes = Vec::with_capacity(expected_len as usize + 1);
    file.take(expected_len + 1)
        .read_to_end(&mut bytes)
        .map_err(|e| format!("Failed to read NNUE file: {}", e))?;

    if bytes.len() as u64 != expected_len {
        return Err(invalid_size_error(bytes.len() as u64));
    }
    validate_network_bytes(&bytes)?;
    Ok(bytes)
}

fn validate_network_bytes(bytes: &[u8]) -> Result<usize, String> {
    let raw = raw_size(bytes.len() as u64).ok_or_else(|| invalid_size_error(bytes.len() as u64))?;
    if !is_valid_padding(&bytes[raw..]) {
        return Err("Invalid NNUE file: unexpected padding bytes".to_string());
    }
    Ok(raw)
}

fn is_valid_padding(padding: &[u8]) -> bool {
    let all_zero = padding.iter().all(|&b| b == 0);
    let bullet_fill = padding
        .iter()
        .zip(BULLET_PADDING.iter().cycle())
        .all(|(a, b)| a == b);
    all_zero || bullet_fill
}

fn weights_fit_i16(l1w: &OutputWeights) -> bool {
    l1w.iter()
        .flatten()
        .flatten()
        .all(|&w| (-FAST_WEIGHT_MAX..=FAST_WEIGHT_MAX).contains(&w))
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
        let raw = validate_network_bytes(bytes)?;
        let layers = if raw == LAYERED_RAW_BYTES {
            Some(Layers::from_bytes(&bytes[FEATURE_BYTES..raw])?)
        } else {
            None
        };

        let mut cursor = 0usize;
        let mut next_i16 = || -> i16 {
            let v = i16::from_le_bytes([bytes[cursor], bytes[cursor + 1]]);
            cursor += 2;
            v
        };

        let mut l0w = crate::hugepage::reserve(INPUT_SIZE)
            .map_err(|e| format!("Failed to allocate memory for the NNUE file: {}", e))?;
        l0w.extend((0..INPUT_SIZE).map(|_| FeatureRow(std::array::from_fn(|_| next_i16()))));

        let mut l0b = [0i16; HIDDEN];
        for b in l0b.iter_mut() {
            *b = next_i16();
        }

        let mut l1w: OutputWeights = [[[0i16; HIDDEN]; 2]; OUTPUT_BUCKETS];
        let mut l1b = [0i16; OUTPUT_BUCKETS];
        if layers.is_none() {
            for w in l1w.iter_mut().flatten().flatten() {
                *w = next_i16();
            }
            for b in l1b.iter_mut() {
                *b = next_i16();
            }
        }
        let fast_ok = weights_fit_i16(&l1w);

        Ok(Self {
            l0b,
            l1w,
            l0w,
            l1b,
            fast_ok,
            layers,
        })
    }

    #[cfg(test)]
    fn from_output_layer(l1w: OutputWeights, l1b: [i16; OUTPUT_BUCKETS]) -> Self {
        let fast_ok = weights_fit_i16(&l1w);
        Self {
            l0b: [0; HIDDEN],
            l1w,
            l0w: Vec::new(),
            l1b,
            fast_ok,
            layers: None,
        }
    }

    #[inline(always)]
    fn row(&self, feature: usize) -> &[i16; HIDDEN] {
        &self.l0w[feature].0
    }

    pub fn refresh_accumulator(&self, board: &Board, acc: &mut Accumulator) {
        self.refresh_side(board, WHITE, &mut acc.side[WHITE]);
        self.refresh_side(board, BLACK, &mut acc.side[BLACK]);
    }

    fn refresh_side(&self, board: &Board, perspective: usize, side: &mut [i16; HIDDEN]) {
        let view = KingView::of(board, perspective);
        *side = self.l0b;
        for color in 0..2 {
            for kind in 0..6 {
                let mut bb = board.pieces[kind] & board.colors[color];
                while bb != 0 {
                    let sq = pop_lsb(&mut bb);
                    let row = self.row(view.feature(perspective, (color, kind, sq)));
                    for (a, &w) in side.iter_mut().zip(row.iter()) {
                        *a = a.wrapping_add(w);
                    }
                }
            }
        }
    }

    #[inline]
    fn apply_delta(
        &self,
        delta: &Delta,
        p: usize,
        view: KingView,
        src: &[i16; HIDDEN],
        dst: &mut [i16; HIDDEN],
    ) {
        let sub = |i: usize| self.row(view.feature(p, delta.subs[i]));
        let add = |i: usize| self.row(view.feature(p, delta.adds[i]));
        match (delta.sub_len, delta.add_len) {
            (0, _) => *dst = *src,
            (1, _) => sub_add(dst, src, sub(0), add(0)),
            (_, 1) => sub_sub_add(dst, src, sub(0), sub(1), add(0)),
            _ => sub_sub_add_add(dst, src, sub(0), sub(1), add(0), add(1)),
        }
    }

    #[cfg(test)]
    fn update_accumulator(
        &self,
        src: &Accumulator,
        dst: &mut Accumulator,
        prev_board: &Board,
        mv: Move,
    ) {
        let delta = Delta::for_move(prev_board, mv);
        for p in 0..2 {
            if delta.refresh[p] {
                self.refresh_side(&prev_board.make(mv), p, &mut dst.side[p]);
            } else {
                let view = KingView::of(prev_board, p);
                self.apply_delta(&delta, p, view, &src.side[p], &mut dst.side[p]);
            }
        }
    }

    #[cold]
    #[inline(never)]
    fn evaluate_scalar(&self, acc: &Accumulator, side_to_move: usize, bucket: usize) -> i32 {
        let stm = &acc.side[side_to_move];
        let nstm = &acc.side[side_to_move ^ 1];
        let [w_stm, w_nstm] = &self.l1w[bucket];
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

        let cp =
            ((sum / QA as i64) + self.l1b[bucket] as i64) * SCALE as i64 / (QA as i64 * QB as i64);
        cp.clamp(-MAX_NNUE_EVAL as i64, MAX_NNUE_EVAL as i64) as i32
    }

    #[inline]
    pub fn evaluate(&self, acc: &Accumulator, side_to_move: usize, bucket: usize) -> i32 {
        let stm = &acc.side[side_to_move];
        let nstm = &acc.side[side_to_move ^ 1];
        if let Some(layers) = &self.layers {
            return layers
                .evaluate(stm, nstm, bucket)
                .clamp(-MAX_NNUE_EVAL, MAX_NNUE_EVAL);
        }
        if !self.fast_ok {
            return self.evaluate_scalar(acc, side_to_move, bucket);
        }

        let [w_stm, w_nstm] = &self.l1w[bucket];
        let sum = Native::screlu_dot(stm, nstm, w_stm, w_nstm);
        let cp =
            ((sum / QA as i64) + self.l1b[bucket] as i64) * SCALE as i64 / (QA as i64 * QB as i64);
        cp.clamp(-MAX_NNUE_EVAL as i64, MAX_NNUE_EVAL as i64) as i32
    }

    pub fn evaluate_board(&self, board: &Board) -> i32 {
        let mut acc = Accumulator::zeroed();
        self.refresh_accumulator(board, &mut acc);
        self.evaluate(&acc, board.side, output_bucket(board))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::kernels::portable::Portable;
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
        let file = concat!(env!("CARGO_MANIFEST_DIR"), "/../nets/net-002.bin");
        assert_eq!(fs::read(file).expect("read nets/net-002.bin"), EMBEDDED_NET);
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

    #[test]
    fn network_with_output_layers_is_recognised_by_size() {
        let mut bytes = Vec::with_capacity(LAYERED_PADDED_BYTES);
        for k in 0..FEATURE_BYTES / 2 {
            bytes.extend((layout_value(k) >> 9).to_le_bytes());
        }
        let tail = crate::layers::tests::random_tail(0x7E57_AB1E);
        bytes.extend(&tail);
        assert_eq!(bytes.len(), LAYERED_RAW_BYTES);
        let raw = write_and_load("layered_raw", &bytes).expect("raw layered network");
        while bytes.len() < LAYERED_PADDED_BYTES {
            bytes.push(BULLET_PADDING[(bytes.len() - LAYERED_RAW_BYTES) % BULLET_PADDING.len()]);
        }
        let padded = write_and_load("layered_padded", &bytes).expect("padded layered network");
        assert!(raw.layers.is_some() && padded.layers.is_some());
        assert_eq!(
            padded.l0b[HIDDEN - 1],
            layout_value(FEATURE_BYTES / 2 - 1) >> 9
        );

        let layers: Layers = Layers::from_bytes(&tail).expect("output layers");
        let mut distinct = std::collections::HashSet::new();
        for fen in ACC_TEST_FENS {
            let board = Board::from_fen(fen).expect("valid test position");
            let mut acc = Accumulator::zeroed();
            padded.refresh_accumulator(&board, &mut acc);
            let want = layers.evaluate(
                &acc.side[board.side],
                &acc.side[board.side ^ 1],
                output_bucket(&board),
            );
            assert_eq!(padded.evaluate_board(&board), want, "{fen}");
            assert_eq!(raw.evaluate_board(&board), want, "{fen}");
            distinct.insert(want);
        }
        assert!(distinct.len() > 1);

        bytes[LAYERED_PADDED_BYTES - 1] ^= 0xFF;
        assert!(write_and_load("layered_dirty", &bytes).is_err());
        bytes.truncate(LAYERED_RAW_BYTES - 1);
        assert!(write_and_load("layered_short", &bytes).is_err());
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
        for (j, &value) in net.l0b.iter().enumerate() {
            assert_eq!(value, layout_value(l0b_base + j), "l0b[{}]", j);
        }
        let l1w_base = l0b_base + HIDDEN;
        for (bucket, halves) in net.l1w.iter().enumerate() {
            for (half, weights) in halves.iter().enumerate() {
                for (j, &value) in weights.iter().enumerate() {
                    assert_eq!(
                        value,
                        layout_value(l1w_base + (bucket * 2 + half) * HIDDEN + j),
                        "l1w[{}][{}][{}]",
                        bucket,
                        half,
                        j
                    );
                }
            }
        }
        let l1b_base = l1w_base + OUTPUT_BUCKETS * 2 * HIDDEN;
        assert_eq!(l1b_base + OUTPUT_BUCKETS, RAW_I16_COUNT);
        for (bucket, &value) in net.l1b.iter().enumerate() {
            assert_eq!(value, layout_value(l1b_base + bucket));
        }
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
            l1w: [[[l1w; HIDDEN]; 2]; OUTPUT_BUCKETS],
            l1b: [l1b; OUTPUT_BUCKETS],
            fast_ok: weights_fit_i16(&[[[l1w; HIDDEN]; 2]; OUTPUT_BUCKETS]),
            layers: None,
        }
    }

    fn bullet_features(board: &Board, perspective: usize) -> Vec<usize> {
        let relative = |sq: usize| if perspective == WHITE { sq } else { sq ^ 56 };
        let ksq = relative(king_square(board, perspective));
        let mut expanded = [0usize; 64];
        for (idx, elem) in expanded.iter_mut().enumerate() {
            *elem = KING_BUCKET_LAYOUT[(idx / 8) * 4 + [0, 1, 2, 3, 3, 2, 1, 0][idx % 8]];
        }
        let flip = if ksq % 8 > 3 { 7 } else { 0 };
        let mut out = Vec::new();
        for sq in 0..64 {
            for color in 0..2 {
                for kind in 0..6 {
                    if board.pieces[kind] & board.colors[color] & (1u64 << sq) != 0 {
                        let theirs = usize::from(color != perspective);
                        let chess768 = [0, 384][theirs] + 64 * kind + relative(sq);
                        out.push(768 * expanded[ksq] + (chess768 ^ flip));
                    }
                }
            }
        }
        out.sort_unstable();
        out
    }

    #[test]
    fn features_match_the_trainer_for_every_king_square() {
        crate::bitboard::init();
        let mut buckets = std::collections::HashSet::new();
        for ksq in 0..64usize {
            for perspective in [WHITE, BLACK] {
                let view = KingView::new(perspective, ksq);
                buckets.insert(view.base / PIECE_INPUTS);
            }
            let mut rows = vec![String::new(); 8];
            let enemy = if ksq == 0 || ksq == 1 || ksq == 8 || ksq == 9 {
                63
            } else {
                0
            };
            for (r, row) in rows.iter_mut().enumerate() {
                for f in 0..8 {
                    let sq = r * 8 + f;
                    row.push(if sq == ksq {
                        'K'
                    } else if sq == enemy {
                        'k'
                    } else {
                        '1'
                    });
                }
            }
            rows.reverse();
            for side in ["w", "b"] {
                let fen = format!("{} {} - - 0 1", rows.join("/"), side);
                let Ok(board) = Board::from_fen(&fen) else {
                    continue;
                };
                assert_views_match(&board);
            }
        }
        assert_eq!(buckets.len(), KING_BUCKETS);
        assert!(KING_BUCKET_LAYOUT.iter().all(|&b| b < KING_BUCKETS));
        for fen in ACC_TEST_FENS {
            assert_views_match(&Board::from_fen(fen).unwrap());
        }
    }

    fn assert_views_match(board: &Board) {
        for perspective in [WHITE, BLACK] {
            let view = KingView::of(board, perspective);
            let mut ours = Vec::new();
            for color in 0..2 {
                for kind in 0..6 {
                    let mut bb = board.pieces[kind] & board.colors[color];
                    while bb != 0 {
                        let sq = pop_lsb(&mut bb);
                        ours.push(view.feature(perspective, (color, kind, sq)));
                    }
                }
            }
            ours.sort_unstable();
            assert_eq!(ours, bullet_features(board, perspective));
        }
    }

    #[test]
    fn output_buckets_follow_material_count() {
        crate::bitboard::init();
        for (fen, bucket) in [
            (crate::board::STARTPOS_FEN, 7),
            ("4k3/8/8/8/8/8/8/4K3 w - - 0 1", 0),
            ("4k3/8/8/8/8/8/PPP5/4K3 w - - 0 1", 0),
            ("4k3/8/8/8/8/8/PPPP4/4K3 w - - 0 1", 1),
            ("4k3/pppppppp/8/8/8/8/PPPPPPPP/4K3 w - - 0 1", 4),
        ] {
            let board = Board::from_fen(fen).unwrap();
            assert_eq!(output_bucket(&board), bucket, "{}", fen);
        }
        let mut net = uniform_network(100, 3, 0);
        for (bucket, bias) in net.l1b.iter_mut().enumerate() {
            *bias = 1000 * bucket as i16;
        }
        let few = Board::from_fen("4k3/8/8/8/8/8/8/4K3 w - - 0 1").unwrap();
        let many = Board::from_fen(crate::board::STARTPOS_FEN).unwrap();
        assert!(net.evaluate_board(&many) > net.evaluate_board(&few));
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
            for v in acc.side.iter_mut().flatten() {
                *v = rng.next_range(-300, 599);
            }

            let bucket = case % OUTPUT_BUCKETS;
            let mut l1w = [[[0i16; HIDDEN]; 2]; OUTPUT_BUCKETS];
            for w in l1w[bucket].iter_mut().flatten() {
                *w = rng.next_range(-128, 128);
            }

            let mut l1b = [0i16; OUTPUT_BUCKETS];
            l1b[bucket] = rng.next() as i16;
            let net = NnueNetwork::from_output_layer(l1w, l1b);
            assert!(net.fast_ok, "case {}: expected fast_ok to be true", case);

            for side_to_move in [WHITE, BLACK] {
                let fast = net.evaluate(&acc, side_to_move, bucket);
                let scalar = net.evaluate_scalar(&acc, side_to_move, bucket);
                assert_eq!(
                    fast, scalar,
                    "mismatch on case {}, side_to_move={}",
                    case, side_to_move
                );

                let portable_sum = Portable::screlu_dot(
                    &acc.side[side_to_move],
                    &acc.side[side_to_move ^ 1],
                    &net.l1w[bucket][0],
                    &net.l1w[bucket][1],
                );
                assert_eq!(
                    eval_from_sum(portable_sum, l1b[bucket]),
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
        let mut l1w = [[[0i16; HIDDEN]; 2]; OUTPUT_BUCKETS];
        for w in l1w.iter_mut().flatten().flatten() {
            *w = rng.next_range(-128, 128);
        }
        NnueNetwork {
            l0w,
            l0b,
            l1w,
            l1b: std::array::from_fn(|_| rng.next() as i16),
            fast_ok: weights_fit_i16(&l1w),
            layers: None,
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
                    assert_eq!(
                        net.evaluate(&acc, board.side, output_bucket(&board)),
                        net.evaluate_board(&board)
                    );
                }
            }
        }
    }

    fn walk_stack(
        net: &NnueNetwork,
        stack: &mut AccumulatorStack,
        board: &Board,
        ply: usize,
        rng: &mut Xorshift64,
        checked: &mut [usize; 3],
    ) {
        if rng.next().is_multiple_of(3) {
            assert_eq!(stack.evaluate(net, board, ply), net.evaluate_board(board));
            assert_same_acc(&stack.entries[ply].acc, &refreshed(net, board), "stack");
            checked[0] += 1;
        }
        if ply >= 14 {
            return;
        }
        if !board.in_check() && rng.next().is_multiple_of(4) {
            let mut null_board = *board;
            null_board.side ^= 1;
            null_board.ep = None;
            stack.push_null(ply);
            assert_eq!(
                stack.evaluate(net, &null_board, ply + 1),
                net.evaluate_board(&null_board)
            );
            checked[1] += 1;
        }
        let legal = crate::movegen::generate_legal(board);
        let moves = legal.as_slice();
        for _ in 0..2.min(moves.len()) {
            let kings: Vec<Move> = moves
                .iter()
                .copied()
                .filter(|m| (board.mailbox[m.from()] as usize) % 6 == KING)
                .collect();
            let mv = if !kings.is_empty() && rng.next().is_multiple_of(3) {
                checked[2] += 1;
                kings[(rng.next() % kings.len() as u64) as usize]
            } else {
                moves[(rng.next() % moves.len() as u64) as usize]
            };
            stack.push_move(board, mv, ply);
            walk_stack(net, stack, &board.make(mv), ply + 1, rng, checked);
        }
    }

    #[test]
    fn lazy_stack_matches_refresh_in_a_search_like_tree() {
        crate::bitboard::init();
        let mut rng = Xorshift64(0x1A2B_5AC4_0000_0077);
        let mut checked = [0usize; 3];
        let mut stack = AccumulatorStack::new(20);
        for (i, fen) in ACC_TEST_FENS.iter().enumerate() {
            let net = random_network(0x4444_1111 + i as u64);
            let board = Board::from_fen(fen).unwrap();
            stack.reset(&net, &board);
            assert_eq!(
                stack.evaluate(&net, &board, 0),
                net.evaluate_board(&board),
                "{}",
                fen
            );
            walk_stack(&net, &mut stack, &board, 0, &mut rng, &mut checked);
        }
        assert!(checked.iter().all(|&n| n > 200), "{:?}", checked);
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
                let net = NnueNetwork::from_output_layer(
                    [[[w_val; HIDDEN]; 2]; OUTPUT_BUCKETS],
                    [1000; OUTPUT_BUCKETS],
                );
                assert!(net.fast_ok);

                for side_to_move in [WHITE, BLACK] {
                    let scalar = net.evaluate_scalar(&acc, side_to_move, 5);
                    assert_eq!(net.evaluate(&acc, side_to_move, 5), scalar);

                    let portable_sum = Portable::screlu_dot(
                        &acc.side[side_to_move],
                        &acc.side[side_to_move ^ 1],
                        &net.l1w[5][0],
                        &net.l1w[5][1],
                    );
                    assert_eq!(eval_from_sum(portable_sum, net.l1b[5]), scalar);
                }
            }
        }

        for bad_w in [i16::MIN, -129, 129, i16::MAX] {
            for (half, idx) in [(0, 0), (1, HIDDEN - 1)] {
                let mut l1w = [[[0i16; HIDDEN]; 2]; OUTPUT_BUCKETS];
                l1w[OUTPUT_BUCKETS - 1][half][idx] = bad_w;
                let net = NnueNetwork::from_output_layer(l1w, [-42; OUTPUT_BUCKETS]);
                assert!(!net.fast_ok);

                let acc = Accumulator {
                    side: [[300; HIDDEN]; 2],
                };
                for side_to_move in [WHITE, BLACK] {
                    assert_eq!(
                        net.evaluate(&acc, side_to_move, OUTPUT_BUCKETS - 1),
                        net.evaluate_scalar(&acc, side_to_move, OUTPUT_BUCKETS - 1)
                    );
                }
            }
        }
    }
}
