pub struct ZobristKeys {
    pub piece: [[[u64; 64]; 6]; 2],
    pub side: u64,
    pub castling: [u64; 16],
    pub ep_file: [u64; 8],
    pub castle_rook_file: [[u64; 8]; 4],
}

pub static ZOBRIST: ZobristKeys = ZobristKeys::init();

const fn next_u64(mut x: u64) -> u64 {
    x ^= x << 13;
    x ^= x >> 7;
    x ^= x << 17;
    x
}

const fn mix(x: u64) -> u64 {
    x.wrapping_mul(0x2545_F491_4F6C_DD1D)
}

impl ZobristKeys {
    const fn init() -> Self {
        let mut seed = 0x9E37_79B9_7F4A_7C15u64;
        let mut piece = [[[0u64; 64]; 6]; 2];
        let mut castling = [0u64; 16];
        let mut ep_file = [0u64; 8];

        let mut c = 0;
        while c < 2 {
            let mut p = 0;
            while p < 6 {
                let mut sq = 0;
                while sq < 64 {
                    seed = next_u64(seed);
                    piece[c][p][sq] = mix(seed);
                    sq += 1;
                }
                p += 1;
            }
            c += 1;
        }

        seed = next_u64(seed);
        let side = mix(seed);

        let mut i = 0;
        while i < 16 {
            seed = next_u64(seed);
            castling[i] = mix(seed);
            i += 1;
        }

        let mut f = 0;
        while f < 8 {
            seed = next_u64(seed);
            ep_file[f] = mix(seed);
            f += 1;
        }

        let mut castle_rook_file = [[0u64; 8]; 4];
        let mut r = 0;
        while r < 4 {
            let default_file = if r % 2 == 0 { 7 } else { 0 };
            let mut f = 0;
            while f < 8 {
                if f != default_file {
                    seed = next_u64(seed);
                    castle_rook_file[r][f] = mix(seed);
                }
                f += 1;
            }
            r += 1;
        }

        Self {
            piece,
            side,
            castling,
            ep_file,
            castle_rook_file,
        }
    }
}
