# Changelog

All notable changes to this project are documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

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
