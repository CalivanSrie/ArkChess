<div align="center">

# ♔ ArkChess ♚

**A UCI chess engine written in Rust with an NNUE evaluation.**

[![CI](https://github.com/CalivanSrie/ArkChess/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/CalivanSrie/ArkChess/actions/workflows/ci.yml)
[![Release](https://img.shields.io/github/v/release/CalivanSrie/ArkChess?label=release&color=blue)](https://github.com/CalivanSrie/ArkChess/releases/latest)
[![Downloads](https://img.shields.io/github/downloads/CalivanSrie/ArkChess/total?color=brightgreen)](https://github.com/CalivanSrie/ArkChess/releases)
[![License: GPL-3.0-or-later](https://img.shields.io/badge/license-GPL--3.0--or--later-blue)](LICENSE)
[![Rust 1.101](https://img.shields.io/badge/rust-1.101-orange?logo=rust)](engine/rust-toolchain.toml)
[![Lichess: ArkChessBot](https://img.shields.io/badge/lichess-ArkChessBot-black?logo=lichess)](https://lichess.org/@/ArkChessBot)

♙ ♘ ♗ ♖ ♕ ♔ ♚ ♛ ♜ ♝ ♞ ♟&#xFE0E;

**[♞ Challenge ArkChessBot on Lichess](https://lichess.org/@/ArkChessBot)**

[Features](#-features) · [Download](#-download) · [Build](#-build) · [UCI options](#-uci) · [Syzygy](#-syzygy-tablebases) · [Credits](#-credits) · [License](#-license)

</div>

## ✨ Features

### ♟️ Move Generation

- **[Bitboards](https://www.chessprogramming.org/Bitboards)** with **[magic bitboards](https://www.chessprogramming.org/Magic_Bitboards)** for sliding pieces
- **[Zobrist hashing](https://www.chessprogramming.org/Zobrist_Hashing)**, updated incrementally
- **[Legal move generation](https://www.chessprogramming.org/Move_Generation)** including castling, en passant and promotions
- **[Chess960](https://www.chessprogramming.org/Chess960)** with the `UCI_Chess960` option, X-FEN and Shredder-FEN castling rights, and king-takes-rook castling moves
- Verified with a built-in **[perft](https://www.chessprogramming.org/Perft)** suite for standard chess and Chess960

### 🧠 Search

- **[Iterative deepening](https://www.chessprogramming.org/Iterative_Deepening)** **[alpha-beta](https://www.chessprogramming.org/Alpha-Beta)** with **[principal variation search](https://www.chessprogramming.org/Principal_Variation_Search)** and **[aspiration windows](https://www.chessprogramming.org/Aspiration_Windows)**
- **[Quiescence search](https://www.chessprogramming.org/Quiescence_Search)** with **[delta pruning](https://www.chessprogramming.org/Delta_Pruning)** and SEE pruning
- **[Transposition table](https://www.chessprogramming.org/Transposition_Table)** with buckets and age-based replacement
- **[Lazy SMP](https://www.chessprogramming.org/Lazy_SMP)** for up to 256 threads
- Move ordering: **[MVV-LVA](https://www.chessprogramming.org/MVV-LVA)**, **[static exchange evaluation](https://www.chessprogramming.org/Static_Exchange_Evaluation)**, **[killer moves](https://www.chessprogramming.org/Killer_Heuristic)**, **[countermoves](https://www.chessprogramming.org/Countermove_Heuristic)**, butterfly, continuation and capture **[histories](https://www.chessprogramming.org/History_Heuristic)**
- Pruning and reductions: **[null move pruning](https://www.chessprogramming.org/Null_Move_Pruning)**, **[reverse futility pruning](https://www.chessprogramming.org/Reverse_Futility_Pruning)**, **[razoring](https://www.chessprogramming.org/Razoring)**, **[futility pruning](https://www.chessprogramming.org/Futility_Pruning)**, **[late move pruning](https://www.chessprogramming.org/Futility_Pruning#MoveCountBasedPruning)**, **[late move reductions](https://www.chessprogramming.org/Late_Move_Reductions)**, **[internal iterative reductions](https://www.chessprogramming.org/Internal_Iterative_Reductions)**, **[ProbCut](https://www.chessprogramming.org/ProbCut)**, history pruning, **[mate distance pruning](https://www.chessprogramming.org/Mate_Distance_Pruning)**
- Extensions: **[check extensions](https://www.chessprogramming.org/Check_Extensions)** and **[singular extensions](https://www.chessprogramming.org/Singular_Extensions)** with **[multi-cut](https://www.chessprogramming.org/Multi-Cut)** and negative extensions
- **[Correction history](https://www.chessprogramming.org/Static_Evaluation_Correction_History)** for the static evaluation, based on the pawn structure and on each side's other pieces
- **[Time management](https://www.chessprogramming.org/Time_Management)** for sudden death, increment and moves-to-go controls
- MultiPV and pondering

### ⚡ Evaluation

- **[NNUE](https://www.chessprogramming.org/NNUE)** `(768x4 -> 1024) x 2 -> 1x8` with SCReLU activation: 4 king buckets with horizontal mirroring and 8 output buckets chosen by the number of pieces
- Incremental accumulator updates with a refresh cache, and code for AVX2, SSE2 and NEON that gives the same evaluation on every CPU
- The network is embedded in the binary; another network can be loaded with the `EvalFile` option
- **[PeSTO](https://www.chessprogramming.org/PeSTO%27s_Evaluation_Function)** **[tapered evaluation](https://www.chessprogramming.org/Tapered_Eval)** when no network is loaded
- The network was trained with [bullet](https://github.com/jw1912/bullet) on self-play positions scored by a [Leela Chess Zero](https://lczero.org/) network and on positions with Stockfish evaluations from the [Lichess evaluation database](https://database.lichess.org/#evals)

### 📚 Tablebases

- **[Syzygy](https://www.chessprogramming.org/Syzygy_Bases)** WDL probing during search and DTZ ranking of root moves

## 🚀 Usage

### 📦 Download

[Releases](https://github.com/CalivanSrie/ArkChess/releases) contain archives for Windows (`.zip`), Linux and macOS (`.tar.gz`) with the network already embedded. Each archive holds the `arkchess` binary (`arkchess.exe` on Windows), `LICENSE`, `THIRD_PARTY_LICENSES.md` and `README.md`. Archive names include the release tag, for example `arkchess-v1.3.2-linux-x86-64-v3.tar.gz` for version 1.3.2. `SHA256SUMS.txt` lists the SHA-256 of each archive.

The binaries are self-contained: the Linux builds are static executables that run on any Linux distribution, including Alpine and older releases, the Windows builds include the C runtime, so no Visual C++ Redistributable is needed, and the macOS builds only use libraries that come with macOS.

Pick the build for your system:

| System | Build | CPU |
|---|---|---|
| 🪟 Windows, 🐧 Linux | 🚀 `x86-64-v3` | Faster. Needs AVX2, BMI2 and FMA (most x86-64 CPUs from 2015 onwards) |
| 🪟 Windows, 🐧 Linux | 🐢 `x86-64` | Any 64-bit x86 CPU |
| 🐧 Linux | 🍓 `arm64` | 64-bit ARM, for example Raspberry Pi 4 and 5 |
| 🍎 macOS | `arm64` | Apple silicon (M1 and later) |
| 🍎 macOS | `x86-64` | Intel Macs |

> [!TIP]
> On an x86-64 PC, not sure which one to pick? Try `x86-64-v3` first. It checks the CPU at startup and exits with a message if an instruction set is missing; use the `x86-64` build in that case.

Linux and macOS:

```bash
grep ' arkchess-v1.3.2-linux-x86-64-v3.tar.gz$' SHA256SUMS.txt | sha256sum -c -
tar -xzf arkchess-v1.3.2-linux-x86-64-v3.tar.gz
./arkchess-v1.3.2-linux-x86-64-v3/arkchess --version
```

On macOS use `shasum -a 256 -c -` instead of `sha256sum -c -`.

Windows (PowerShell):

```powershell
(Get-FileHash .\arkchess-v1.3.2-windows-x86-64-v3.zip -Algorithm SHA256).Hash.ToLower()
Expand-Archive .\arkchess-v1.3.2-windows-x86-64-v3.zip -DestinationPath .
.\arkchess-v1.3.2-windows-x86-64-v3\arkchess.exe --version
```

> [!IMPORTANT]
> On Windows, compare the printed hash with the line for the same file in `SHA256SUMS.txt` before extracting.

> [!WARNING]
> The macOS binaries are not notarized by Apple, so macOS blocks them the first time. After checking the SHA-256, remove the quarantine flag before running: `xattr -d com.apple.quarantine arkchess-v1.3.2-macos-arm64/arkchess`. Alternatively, try to open it once, then choose **Open Anyway** in **System Settings → Privacy & Security**.

> [!NOTE]
> Archives from version 1.0.1 onwards also carry a build provenance attestation from GitHub Actions. With the [GitHub CLI](https://cli.github.com/) you can check that an archive was built by this repository: `gh attestation verify arkchess-v1.3.2-linux-x86-64-v3.tar.gz --repo CalivanSrie/ArkChess --signer-workflow CalivanSrie/ArkChess/.github/workflows/build.yml --source-ref refs/tags/v1.3.2`. For versions before 1.3.2, leave out `--signer-workflow` and its value.

### 🔨 Build

Requires Rust; the version is pinned in `engine/rust-toolchain.toml` and installed automatically by `rustup`.

```bash
cd engine
cargo build --release
```

The binary is `engine/target/release/arkchess` (`arkchess.exe` on Windows) and runs on any CPU of the target architecture (x86-64 or 64-bit ARM).

> [!TIP]
> For the best speed on your own machine, build for your CPU.
>
> Linux and other Unix-like systems:
>
> ```bash
> RUSTFLAGS="-C target-cpu=native" cargo build --release
> ```
>
> Windows (PowerShell):
>
> ```powershell
> $env:RUSTFLAGS = "-C target-cpu=native"
> try { cargo build --release }
> finally { Remove-Item Env:RUSTFLAGS }
> ```

The network `nets/net-002.bin` is embedded by default. To build without it, use `cargo build --release --no-default-features`; the engine then uses PeSTO unless `EvalFile` points to a network file.

> [!NOTE]
> Version 1.3.0 introduced a new network architecture. Networks made for earlier versions, including `net-001.bin`, cannot be loaded.

### 🔧 UCI

Run `arkchess` with no arguments to start the UCI protocol.

> [!NOTE]
> For Chess960, set `UCI_Chess960` to `true`. Castling moves are then read and written as the king taking its own rook (for example `e1h1`), and FEN castling rights may be given in X-FEN (`KQkq`) or Shredder-FEN (`HAha`) notation.

| Option | Type | Default | Range | Description |
|---|---|---|---|---|
| `Hash` | spin | `64` | 1–65536 | Transposition table size in MB |
| `Threads` | spin | `1` | 1–256 | Search threads |
| `EvalFile` | string | `<embedded>` | | NNUE network file; `<embedded>` for the built-in network, `<empty>` for PeSTO |
| `MoveOverhead` | spin | `30` | 0–5000 | Time in ms reserved per move for communication delay |
| `MultiPV` | spin | `1` | 1–256 | Number of principal variations to report |
| `Ponder` | check | `false` | | Allow pondering (`go ponder` / `ponderhit`) |
| `UCI_Chess960` | check | `false` | | Play Chess960: Chess960 castling rules and king-takes-rook castling moves |
| `SyzygyPath` | string | `<empty>` | | Syzygy tablebase folders, separated by `;` on Windows and `:` elsewhere |
| `SyzygyProbeLimit` | spin | `7` | 0–7 | Maximum number of pieces to probe; `0` disables probing |

Commands: `uci`, `isready`, `ucinewgame`, `setoption`, `position (startpos | fen <fen>) [moves ...]`, `go` (`depth`, `nodes`, `mate`, `movetime`, `wtime`, `btime`, `winc`, `binc`, `movestogo`, `infinite`, `ponder`), `ponderhit`, `stop`, `quit`. Extras: `d` prints the board, `eval` prints the static evaluation.

### 💻 Command line

```
arkchess [uci]                     Start the UCI protocol
arkchess bench [depth] [--net PATH] Search the bench positions to a fixed depth (default 12)
arkchess perft <depth> [fen]       Count leaf nodes
arkchess divide <depth> [fen]      Perft split by root move
arkchess suite [max_depth]         Run the perft test suite (standard, then Chess960; Chess960 to depth 5 unless max_depth is given)
arkchess help                      Print the list of commands
arkchess --version                 Print the engine name and version
```

### 🧩 Chess GUIs

ArkChess works with any UCI GUI, for example [Cute Chess](https://cutechess.com/), [Arena](http://www.playwitharena.de/) and [En Croissant](https://encroissant.org/). Add the `arkchess` binary as a new UCI engine; no extra files are needed.

### 🌐 Lichess bots

To run ArkChess as a Lichess bot, use the official [lichess-bot](https://github.com/lichess-bot-devs/lichess-bot) bridge and set the engine path to the `arkchess` binary with protocol `uci`.

### 📂 Syzygy tablebases

Set `SyzygyPath` to the folder (or folders) holding the `.rtbw` and `.rtbz` files. Table files are opened on first use and kept open, one file descriptor per file. The complete tables have 290 files for up to 5 pieces, 1,020 files for up to 6 pieces and 3,022 files for up to 7 pieces.

> [!WARNING]
> On Linux and other Unix-like systems, the limit of open files can be lower than the number of table files, and tables that cannot be opened are skipped. Raise the limit before starting the engine or GUI:
>
> ```bash
> ulimit -n 4096
> ```

## 🙏 Credits

ArkChess builds on the work of many people. Thank you to all of them.

### 🧩 Engine

- [Stockfish](https://github.com/official-stockfish/Stockfish) (GPL-3.0-or-later): the ranking and scoring of root moves with Syzygy tablebases is adapted from its `root_probe` functions, and several search details follow its behaviour
- [Ethereal](https://github.com/AndyGrant/Ethereal) (GPL-3.0-or-later): the static exchange evaluation and the late move reduction formula are adapted from its search
- [shakmaty](https://github.com/niklasf/shakmaty) and [shakmaty-syzygy](https://github.com/niklasf/shakmaty/tree/master/shakmaty-syzygy) (GPL-3.0-or-later), used for tablebase probing
- [Syzygy tablebases](https://github.com/syzygy1/tb), the endgame tables that ArkChess can read
- [PeSTO's evaluation function](https://www.chessprogramming.org/PeSTO%27s_Evaluation_Function), used when no network is loaded
- [Chess Programming Wiki](https://www.chessprogramming.org/), the reference for most of the techniques listed under [Features](#-features)

### 🧠 Network training

- [bullet](https://github.com/jw1912/bullet) (MIT), used to train the network
- [Lichess evaluation database](https://database.lichess.org/#evals) (`lichess_db_eval`, CC0): positions with Stockfish evaluations, about 52% of the training positions. The rest come from ArkChess self-play games
- [Leela Chess Zero](https://github.com/LeelaChessZero/lc0) (GPL-3.0-or-later): the self-play positions were scored with the network `T1-512x15x8h-distilled-swa-3395000`. ArkChess does not include that network or any Leela Chess Zero games. See the [license discussion](https://github.com/LeelaChessZero/lc0/discussions/2430)
- [lczerolens](https://github.com/Xmaster6y/lczerolens) (MIT), for the [ONNX version](https://huggingface.co/lczerolens/t1-smolgen-512x15x8h-distilled-swa-3395000) of that network, and [ONNX Runtime](https://github.com/microsoft/onnxruntime) (MIT), which ran it

### 🧪 Testing

- [Perft Results](https://www.chessprogramming.org/Perft_Results) on the Chess Programming Wiki ([CC BY-SA 3.0](https://creativecommons.org/licenses/by-sa/3.0/)), the source of the standard positions in the built-in perft suite
- [Ethereal](https://github.com/AndyGrant/Ethereal) (GPL-3.0-or-later), the source of the 960 Chess960 positions in the built-in perft suite, also listed on the wiki as [Chess960 Perft Results](https://www.chessprogramming.org/Chess960_Perft_Results)
- The perft tests of [Stockfish](https://github.com/official-stockfish/Stockfish), [python-chess](https://github.com/niklasf/python-chess) and [shakmaty](https://github.com/niklasf/shakmaty), the source of the extra hard castling positions. Every Chess960 node count was checked against shakmaty
- [fastchess](https://github.com/Disservin/fastchess) (MIT), used to play test matches between versions, with the [UHO openings](https://www.sp-cc.de/) from the [Stockfish books](https://github.com/official-stockfish/books) collection
- [Lichess](https://lichess.org/), for the bot platform

> [!NOTE]
> Some parts of ArkChess may resemble or be adapted from other open source projects. The known sources are credited here and in [THIRD_PARTY_LICENSES.md](THIRD_PARTY_LICENSES.md). If you find your work here without complete credit, please [open an issue](https://github.com/CalivanSrie/ArkChess/issues/new/choose). It will be checked and the credit added.

## 📜 License

Copyright (C) 2026–2027 Natthaphak Phongsakhot (ArkadianHaus)

[GPL-3.0-or-later](LICENSE). The embedded network `nets/net-002.bin` is distributed under the same license.

The binaries include [shakmaty](https://github.com/niklasf/shakmaty) and [shakmaty-syzygy](https://github.com/niklasf/shakmaty/tree/master/shakmaty-syzygy) (GPL-3.0-or-later), code adapted from [Stockfish](https://github.com/official-stockfish/Stockfish) and [Ethereal](https://github.com/AndyGrant/Ethereal) (GPL-3.0-or-later), other Rust crates used under the MIT license, the Rust standard library with the libraries built into it, and, in the static Linux builds, musl and LLVM libunwind. Their notices and license texts are in [THIRD_PARTY_LICENSES.md](THIRD_PARTY_LICENSES.md).

> [!NOTE]
> ArkChess is developed and tested in a private repository and published here when a version is ready, so the history here shows the published changes, not every step. [CHANGELOG.md](CHANGELOG.md) lists what changed in each version.
>
> ArkChess is an independent project and is not affiliated with Lichess or with the projects credited above. External pull requests are not accepted at the moment; bug reports are welcome, see [CONTRIBUTING.md](CONTRIBUTING.md). Security issues: see [SECURITY.md](SECURITY.md).

---

<div align="center">

**ArkChess · Powered by ArkadianHaus**

</div>
