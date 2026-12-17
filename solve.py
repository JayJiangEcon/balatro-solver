"""Run a Gold Stake policy on fresh Jackdaw starts. No training."""

from pathlib import Path
import argparse
import json
import os
import sys

DECKS = "red blue yellow green black magic nebula ghost abandoned checkered zodiac painted anaglyph plasma erratic".split()
POLICIES = ("raw", "two", "B", "D", "D-finish", "E", "E-review", "F", "G")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--policy", choices=POLICIES, default="D-finish")
    parser.add_argument("--deck", choices=DECKS + ["all"], default="red")
    parser.add_argument(
        "--seed",
        default="PUBLIC01",
        help="Environment seed only. With --deck all the same identifier is used once per deck.",
    )
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument(
        "--threads", type=int, default=1, help="Number of Rayon workers"
    )
    parser.add_argument(
        "--smoke",
        action="store_true",
        help="Exercise the first command and its replay only. No win-rate estimate.",
    )
    args = parser.parse_args()
    if not __debug__:
        parser.error("Assertions are required. Disable Python optimization.")
    if not 1 <= args.threads <= 20:
        parser.error("Use 1 to 20 threads")
    if not args.seed or not args.seed.isascii() or not args.seed.isalnum():
        parser.error("Use an alphanumeric seed")
    for name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        os.environ[name] = "1"
    os.environ["RAYON_NUM_THREADS"] = str(args.threads)
    if args.device == "cpu":
        os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
    sys.path.insert(0, str(Path(__file__).resolve().parent / "solver"))
    import play

    deck_names = DECKS if args.deck == "all" else [args.deck]
    result = play.run(args.policy, deck_names, args.seed, args.device, args.smoke)
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
