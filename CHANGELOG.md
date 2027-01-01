# Changelog

All notable changes to this project are documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).
The format of network files is not covered: a minor version may need a new network.

## [1.3.2] - 2027-01-02

The engine plays exactly like 1.3.1. This version updates the compiler and the tablebase library, and changes how release archives are built and signed.

### Changed

- Release archives are built and signed in a separate reusable workflow, `build.yml`. Verify them with `gh attestation verify <archive> --repo CalivanSrie/ArkChess --signer-workflow CalivanSrie/ArkChess/.github/workflows/build.yml --source-ref refs/tags/v1.3.2`.
- Built with Rust 1.101.0 (was 1.98.0), shakmaty 0.31.0 (was 0.30.3) and shakmaty-syzygy 0.29.0 (was 0.28.1).
- `THIRD_PARTY_LICENSES.md` lists the versions of the libraries in these binaries.
- More source files start with a copyright line and an SPDX license identifier.

## [1.3.1] - 2026-12-27

The engine plays exactly like 1.3.0. This version corrects the documents that come with it.

### Added

- An issue form for work that is used here without complete credit, and README notes about credit and about how ArkChess is developed.

### Fixed

- `THIRD_PARTY_LICENSES.md` now has the notice of Ethereal, the source of the static exchange evaluation, the late move reduction formula and the 960 Chess960 perft positions, and the notices of the libraries built into the Rust standard library.
- README: the credits link to the projects, and the complete Syzygy tables for up to 7 pieces are 3,022 files, not more than 37,000.

## [1.3.0] - 2026-12-27

### Added

- New network `net-002` with a larger architecture: `(768x4 -> 1024) x 2 -> 1x8`, with 4 king buckets, horizontal mirroring and 8 output buckets chosen by the number of pieces. It was trained on self-play positions scored by a Leela Chess Zero network and on positions with Stockfish evaluations from the Lichess evaluation database.
- ProbCut and history pruning.
- Correction history for the non-pawn pieces of each side, next to the one for the pawn structure, and continuation history for the move four plies back.
- SSE2 and NEON code for the network, used by the `x86-64` and `arm64` builds. All CPU types give the same evaluation and node counts.

### Changed

- `EvalFile` needs a network of the new architecture; networks made for earlier versions, including `net-001`, are rejected with a message.
- History tables are kept between the moves of a game and cleared by `ucinewgame` and by the other actions that clear the transposition table.
- Null move reduction grows with the margin over beta, reductions are larger at expected cut nodes and for losing captures, and reverse futility pruning returns a softer score.
- Faster legal move generation, quiescence move generation and accumulator updates.
- On Linux, the hash table and the network weights ask for transparent huge pages.
- Fuller credits in the README, and the Stockfish copyright notice for the adapted Syzygy root move ranking in `THIRD_PARTY_LICENSES.md`.

### Fixed

- With a time limit, the clock is checked every 256 nodes instead of every 1024, so slow computers no longer overshoot it as easily.

## [1.2.1] - 2026-12-13

### Changed

- Copyright holder and author changed to Natthaphak Phongsakhot (ArkadianHaus): UCI `id author`, `authors` in `Cargo.toml` and the License section of the README.
- `main.rs` starts with a copyright line and an SPDX license identifier (`GPL-3.0-or-later`).

## [1.2.0] - 2026-12-12

### Added

- Chess960 support with the `UCI_Chess960` option (default `false`). When it is `true`, `position startpos`, `position fen` and `ucinewgame` use Chess960 castling rules: the king and the castling rook may start on any files and end on the same squares as in standard chess (king on the c- or g-file, rook on the d- or f-file).
- Chess960 FEN castling rights in X-FEN (`KQkq`, with the rook's file letter when another rook stands further out on that side) and Shredder-FEN (`HAha`) notation. In Chess960 mode, the `d` command prints the FEN in X-FEN.
- In Chess960 mode, castling moves are read and written as the king taking its own rook (for example `e1h1`) in `position ... moves`, `bestmove`, `ponder` and `info ... pv`. Standard chess still uses `e1g1`.
- Chess960 perft suite: 16 positions with difficult castling cases and 960 Chess960 positions with node counts up to depth 6, built into the binary.

### Changed

- `suite [max_depth]` runs the Chess960 perft suite after the standard suite and fails if either fails; without `max_depth`, the Chess960 part goes to depth 5.
- `perft` and `divide` also accept Chess960 FENs in X-FEN or Shredder-FEN notation; `divide` prints Chess960 castling moves as king takes rook.
- Changing `UCI_Chess960` clears the transposition table.
- CI runs the Windows builds under Intel SDE as Pentium 4, Merom, Nehalem and Sandy Bridge: the `x86-64` build must give the same bench as on the runner, and the `x86-64-v3` build must refuse to run with the full message naming the missing instruction set.
- CI checks the compiler's assembly output for the early CPU check in the Linux and Windows `x86-64-v3` builds: all code that runs before `main` must use only baseline x86-64 instructions.

### Fixed

- On Windows, the `x86-64-v3` build could crash on CPUs that lack the instructions it needs (for example CPUs without AVX) instead of printing the "cannot run on this CPU" message, because the CPU check ran too late. It now runs before `main`, as on Linux.
- On Linux, the early CPU check now runs before any other static constructor. On Intel macOS, a build for a newer CPU than the one it runs on (for example `-C target-cpu=native` copied to an older Mac) now also prints the "cannot run on this CPU" message before `main` instead of crashing; the macOS release binaries already target baseline x86-64.

## [1.1.0] - 2026-12-09

### Added

- Release builds for Linux on 64-bit ARM (static), macOS on Apple silicon and macOS on Intel.
- CI runs the full test suite on Linux ARM64 and macOS, including the Intel macOS build under Rosetta.

### Changed

- The startup CPU check is only built for x86-64; ARM builds have no CPU check.

## [1.0.1] - 2026-12-09

### Changed

- On Linux, the startup CPU check that runs before `main` now writes its message and exits with raw system calls, without using the Rust standard library, so it no longer depends on runtime code that has not been initialised yet.
- Release archives carry a build provenance attestation from GitHub Actions; the release notes and README show how to check it with `gh attestation verify`.
- The SHA-256 check command in the README and release notes also works with the BusyBox `sha256sum` used on Alpine Linux.

### Added

- Bug report form for GitHub issues, with a link for private security reports.

## [1.0.0] - 2026-12-08

First stable release of the ArkChess UCI engine.

### Added

- **Board and move generation**: bitboard representation with magic bitboards for sliding pieces, Zobrist hashing, and fully legal move generation including castling, en passant and promotions. Draws by repetition, the fifty-move rule and insufficient material are detected during search. Verified with a built-in perft suite.
- **Search**: iterative deepening negamax with alpha-beta, principal variation search and aspiration windows; quiescence search with delta and SEE pruning; transposition table with bucketed entries and age-based replacement; mate distance pruning.
- **Pruning, reductions and extensions**: reverse futility pruning, razoring, null move pruning, internal iterative reduction, late move reductions, late move pruning, futility pruning, SEE pruning, check extensions and singular extensions with multi-cut and negative extensions.
- **Move ordering**: TT move, MVV-LVA with SEE classification of captures, killer moves, countermoves, butterfly, continuation and capture histories, and pawn correction history for the static evaluation.
- **Parallel search**: Lazy SMP with up to 256 threads.
- **Time management** for sudden death, increment and moves-to-go controls, with a configurable move overhead and an early exit on a single legal move.
- **Evaluation**: NNUE (768 inputs, 512 hidden units per perspective, SCReLU activation) with incremental accumulator updates and an AVX2 path, plus a portable fallback. Networks can be loaded from a file or embedded at build time with the `embed-net` feature. When no network is available the engine falls back to PeSTO piece-square tables.
- **Syzygy tablebases**: WDL probing during search and DTZ-based root move ranking, with `tbhits` reported in search info.
- **UCI protocol**: `go` with `depth`, `nodes`, `mate`, `movetime`, `wtime`/`btime`/`winc`/`binc`/`movestogo`, `infinite` and `ponder`; `ponderhit` and `stop`; plus the `d` and `eval` debugging commands.
- **UCI options**: `Hash`, `Threads`, `EvalFile`, `MoveOverhead`, `MultiPV`, `Ponder`, `SyzygyPath` and `SyzygyProbeLimit`.
- **Command line**: `uci`, `bench`, `perft`, `divide`, `suite`, `help`, and `--version` / `-V`.
- Startup check that refuses to run on a CPU missing instruction sets the build was compiled for.
