# Running the solver

The solver is a research command-line program. It starts Gold Stake runs in Jackdaw. It has no UI automation, network service, training loop or dependency on an installed copy of the game.

## Check the published results first

From the repository root, use Python 3.12 or newer with assertions enabled. The verifier uses only the standard library.

```bash
python tools/verify_results.py --panel main --by-deck
```

Expected summary for `raw` to `D-finish` is 225 gains, 69 losses and +5.42 percentage points. The program verifies all five panels even when displaying just one.

## Build from pinned external sources

Use Git, a recent stable Rust toolchain with Cargo (edition 2024), a native C/C++ toolchain for the target platform, and [uv](https://github.com/astral-sh/uv). Use 64-bit CPython 3.12 for the extension and the runner. On Windows use a short working path and a Visual Studio developer shell with the C++ build tools enabled. The experimental platform was Windows x64. Other platforms have not been validated.

Clone three sibling directories. The upstream checkouts remain unmodified.

```bash
git clone https://github.com/JayJiangEcon/balatro-solver.git
git clone --branch v1.3.0 --depth 1 https://github.com/TylerFlar/jackdaw-balatro.git
git clone --branch v0.3.1 --depth 1 https://github.com/WalterSumbon/balatro-ai.git
cd balatro-solver
uv sync --python 3.12
uv run --python 3.12 python prepare.py --jackdaw ../jackdaw-balatro --upstream ../balatro-ai --jobs 1
```

`prepare.py` obtains the specified Git objects locally, checks input and output hashes, and builds five PyO3 adapters under `.runtime/`. The first build needs network access for Rust dependencies. Each adapter has its own build directory to avoid loading a stale library of the same name. To inspect staged files without compiling, add `--prepare-only` to the last command. Run the regular build before playing. The native manifest in `native/` is a template. The build script supplies the path to the staged dependencies.

| Component | Pinned revision or SHA-256 |
| --- | --- |
| [Jackdaw v1.3.0](https://github.com/TylerFlar/jackdaw-balatro/tree/8a26e59a9675eb4bb63a3ae94ca9cf43f1e6e975) | `8a26e59a9675eb4bb63a3ae94ca9cf43f1e6e975` |
| [balatro-ai v0.3.1](https://github.com/WalterSumbon/balatro-ai/tree/88984cc6c0b05b8d5385324bc5ae6c27dfdb8805) | `88984cc6c0b05b8d5385324bc5ae6c27dfdb8805` |
| U33550 `model_ema.pt` | `325f1db617e9fd53db23c1c2f1f09433fd06a3326489f9d9c4008b444a753f9c` |
| Fast preview bridge, research build `fgt01` | `1b56a86d625eac25d05b1a6aa7fd42f5737e1bd3162bb93957fc92f6f7eee173` |

The two checkouts supply the engine, the reference encoder and the model. Review the upstream repositories and their respective terms. These files and the locally built libraries stay in the ignored `.runtime/` directory. The Python loader verifies the external model source and weights before loading them. The historical evaluation used FP32 inference. PyTorch and NumPy versions are allowed to vary for the local runner, so small numerical differences can affect later decisions.

## Quick CPU checks

```bash
uv run --python 3.12 python tests/check_preview.py
uv run --python 3.12 python solve.py --policy D-finish --deck red --seed PUBLIC01 --smoke
```

The first check loads all adapters, constructs seven search configurations and compares the 218 legal one-to-five-card subsets of an eight-card start using two preview paths. It checks the legality masks, all eight returned features and the original state hash. The second check runs the first actor command and replays it. Neither estimates a win rate.

## Start a game

```bash
uv run --python 3.12 python solve.py --deck red --seed PUBLIC01 --policy D-finish
uv run --python 3.12 python solve.py --deck blue --seed PUBLIC02 --policy G
uv run --python 3.12 python solve.py --help
```

- `--policy` accepts `raw`, `two`, `B`, `D`, `D-finish` (default), `E`, `E-review`, `F` and `G`. See the [method guide](METHOD.md).
- `--deck all` assigns the same identifier once to each of 15 decks. This is a convenience check. A study needs many different starts, and each policy must receive the identical assignments.
- By default the runner uses the CPU and one Rayon worker. Full search can be slow. CUDA is optional and requires a suitable PyTorch installation. Use `--device cuda` to enable it. `--threads` controls Rayon workers, from 1 to 20. Set `.runtime/STOP` to a file to interrupt between decisions and remove that file before a later run.
- The output is JSON. A complete game reports the deck, result, Ante and command count. The harness replays the chosen commands from the beginning with the same engine and compares state hashes. It raises on the step limit or a non-advancing pack instead of silently reporting an ordinary loss. Use a fresh process per invocation.

The public runner is a portable extraction of the policy logic. The original batch scheduler, protected seed lists, raw command archives and independent reference build are outside this release. The published CSVs provide direct statistical reproduction. Independent gameplay replication requires new starts. Packaging checks used the existing Windows native builds with matching staged source and CPU-only smoke tests. A clean native rebuild and a fresh full evaluation were not performed for this release.
