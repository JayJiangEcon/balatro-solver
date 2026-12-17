# Balatro Solver

**English** · [简体中文](README.zh-CN.md)

Balatro Solver adds selective search to the U33550 policy for Gold Stake runs. With the same network weights, **the win rate rose from 62.08% to 67.50%** across 2,880 matched starts, evenly split across all 15 decks.

The network alone won 1,788 runs. With search and a final check before committing the last hand, it won 1,944. The solver turned **225 losses into wins** and 69 wins into losses, for a net gain of **156 wins (+5.42 percentage points)**. Every deck recorded a net gain.

> **Preliminary results.** We used these simulator runs to develop and select strategies. We plan to keep improving the solver and test it on fresh, held-out starts. The current results do not establish a ranking against human players or public leaderboards.

[Setup guide](docs/RUN.md) · [Paired outcomes](results/paired.csv) · [Results by deck and evaluation notes (Chinese)](results/README.md)

## Gold Stake results

Each policy played the same 192 starts per deck from the beginning. A win required beating the Ante 8 Boss Blind. The last column shows the change in percentage points relative to `raw`.

| Policy | What changed | Wins / 2,880 | Win rate | Gain (pp) |
| --- | --- | ---: | ---: | ---: |
| `raw` | Use the published U33550 network directly | 1,788 | 62.08% | — |
| `two` | Search the last two hands of a blind | 1,839 | 63.85% | +1.77 |
| `B` | Screen for risk, compare plays and discards, and check card copies and payouts | 1,903 | 66.08% | +3.99 |
| `D` | Consider more moves and weigh blind survival alongside the value of the resulting position | 1,933 | 67.12% | +5.03 |
| **`D-finish`** | **Recheck discards, consumable use and sales before the last hand** | **1,944** | **67.50%** | **+5.42** |

**`D-finish` is the default.** It won the most runs in this comparison. We also include the later experimental policies `E`, `E-review`, `F` and `G`. In a separate, unfinished pilot, seven policies completed the same 360 starts. D and E each won 250, F won 247 and G won 245. This small pilot did not include D-finish.

Two additional Gold Stake comparisons tested **D** against `raw`. On Red Deck, the win rate rose from 66.84% to **71.53%** over 2,880 starts. On Blue Deck, it rose from 79.65% to **82.71%** over 1,440 starts. Both sets are separate from the 15-deck results above.

## What we added

[WalterSumbon's balatro-ai](https://github.com/WalterSumbon/balatro-ai/tree/v0.3.1) supplies the U33550 network and its observation and action interfaces. [Tyler Flar's Jackdaw](https://github.com/TylerFlar/jackdaw-balatro/tree/v1.3.0) supplies the Rust simulator. Our solver takes the network's proposed move as a starting point and checks whether another move looks better.

1. **Focus search on risky decisions.** A small risk model uses the remaining hands and discards, progress toward the blind, cash and the network's recurrent state to decide when to spend more computation.
2. **Compare what each move leaves behind.** The solver considers high-scoring plays, different discards and ways to hold key cards for a later hand. It tests alternatives under the same hypothetical draws, then checks promising moves on a fresh sample. It considers both the chance of clearing the blind and the estimated chance of winning the run afterward.
3. **Look for ways to finish the blind.** With one hand left, the network may want to discard even though a winning combination is already available. The solver compares playing now with discarding. If the hand falls short, it also checks whether using a consumable or selling an item or Joker could make the play work. Adding this check to D rescued 17 runs and cost 6.
4. **Use information available to the player.** The solver considers targets for the Death Tarot card, possible identities of face-down cards, card order and Joker positions. Against Amber Acorn, it uses scores already observed to narrow down possible Joker orders. Search branches start from the player view. The actual run seed stays in the environment.
5. **Score candidates in batches.** Our [Rust preview code](native/bridge.rs) scores complete card selections together. Temporary previews stop once the score is available. Actions in the live run go through the full resolution process. The solver also supports batched inference, GPU buffer reuse and optional CUDA Graphs.

Search takes extra time. On the original test machine, a batch of 120 runs averaged 8.8 seconds with `raw` and 111.3 seconds with `D-finish`. These batch timings can differ substantially from the time it takes to play a single run from the command line.

## Verify the results

The verifier uses only the Python standard library. You can recompute the published statistics without the model, Rust or a GPU.

```bash
python tools/verify_results.py --panel main --by-deck
python tools/verify_results.py
```

The [paired results](results/paired.csv) and [batch records](results/blocks.csv) support statistical checks. The original seeds and action logs remain private.

## Run the solver

Follow the [setup guide](docs/RUN.md) to obtain the upstream model and simulator. Then compare two policies on the same new start.

```bash
uv run --python 3.12 python solve.py --deck red --seed PUBLIC01 --policy raw
uv run --python 3.12 python solve.py --deck red --seed PUBLIC01 --policy D-finish
```

The [implementation guide (Chinese)](docs/METHOD.md) describes candidate generation, the rules for overriding a move and the fast scoring path. Our next priorities are to reduce losses caused by search, better balance long-term growth against clearing the current blind, and validate the gains on held-out starts.

## Acknowledgments and license

Thank you to **[WalterSumbon](https://github.com/WalterSumbon/balatro-ai/tree/v0.3.1) (夏寒)** for publishing the trained policy and interfaces that made this work possible, and to **[Tyler Flar](https://github.com/TylerFlar/jackdaw-balatro/tree/v1.3.0)** for open-sourcing Jackdaw, which enabled large-scale matched comparisons and action-by-action replay.

Our contributions are available under the [MIT License](LICENSE). We retain [Jackdaw's MIT notice](native/LICENSE-Jackdaw). This independent research project does not redistribute model weights, upstream reference implementations or game assets. Upstream materials remain subject to their authors' terms.
