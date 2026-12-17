"""Stage pinned external sources and build the optional simulation extensions.

Use an existing checkout of each dependency. This script never uploads files,
changes either checkout, or launches a game. No downloads in --prepare-only.
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import os
import shutil
import subprocess
import sys
import sysconfig
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent
NATIVE = ROOT / "native"
WORK = ROOT / ".runtime"
JACKDAW = "8a26e59a9675eb4bb63a3ae94ca9cf43f1e6e975"
WALTER = "88984cc6c0b05b8d5385324bc5ae6c27dfdb8805"
BUNDLE = "balatro_v4_mod_bundle/"
MODEL = {
    "model_ema.pt": "325f1db617e9fd53db23c1c2f1f09433fd06a3326489f9d9c4008b444a753f9c",
    "balatro_v4_model.py": "53552f7a4a898afca27a827822f5da798dc6b21ac6534267120c76bf95196f56",
    "model_config.json": "be897daabd0e445892387255bc1f236e6dc44283e8026c6ea28bd480fd12b416",
}


def checked(raw: bytes, expected: str, key: str) -> bytes:
    if hashlib.sha256(raw).hexdigest() != expected:
        raise ValueError(f"Source digest mismatch for {key}")
    return raw


def reference(folder: Path, name: str, digest: str) -> bytes:
    if (folder / ".git").exists():
        raw = subprocess.check_output(
            ["git", "-C", str(folder), "show", WALTER + ":" + name]
        )
    else:
        raw = (folder / name).read_bytes()
    return checked(raw, digest, name)


def overlay(tree: Path) -> None:
    # The edits contain only replacement lines and zero-based half-open
    # line ranges. Check the exact old and new bytes before accepting them.
    changes = json.loads((NATIVE / "overlays.json").read_text(encoding="utf-8"))
    for name, recipe in changes.items():
        target = (tree / name).resolve()
        if not target.is_relative_to(tree.resolve()):
            raise ValueError(name)
        raw = checked(target.read_bytes(), recipe["before"], name)
        lines = raw.splitlines(keepends=True)
        for change in reversed(recipe["edits"]):
            lines[change["start"] : change["stop"]] = [
                s.encode() for s in change["add"]
            ]
        target.write_bytes(checked(b"".join(lines), recipe["after"], name))


def projects() -> dict[str, bytes]:
    main = (NATIVE / "bridge.rs").read_bytes()
    # The two public Amber Acorn observers extend the same Batch API.
    acorn = (
        main[:10165]
        + (NATIVE / "amber_extension.rs").read_bytes()
        + b"\n"
        + main[10165:]
    )
    score = (
        acorn[:13653] + (NATIVE / "amber_trace.rs").read_bytes() + b"\n" + acorn[13653:]
    )
    return {
        "core": checked(
            main,
            "1b56a86d625eac25d05b1a6aa7fd42f5737e1bd3162bb93957fc92f6f7eee173",
            "core",
        ),
        "draw": (NATIVE / "draw_plans.rs").read_bytes(),
        "finish": (NATIVE / "finish22.rs").read_bytes(),
        "acorn": checked(
            acorn,
            "10d19c752df9e6121336b9715680113f7e7117dd32b1b7cb3d194900a9676bb9",
            "acorn",
        ),
        "score": checked(
            score,
            "8b4b6f9b87acb0e8989d3611da1360ce64cc4b19865f722f30c2c3972d87513d",
            "score",
        ),
    }


def stage(jackdaw: Path, upstream: Path) -> None:
    tree = WORK / "jd"
    packed = subprocess.check_output(
        [
            "git",
            "-c",
            "core.autocrlf=false",
            "-c",
            "core.eol=lf",
            "-C",
            str(jackdaw),
            "archive",
            "--format=zip",
            JACKDAW,
            "Cargo.toml",
            "crates",
        ]
    )
    with zipfile.ZipFile(io.BytesIO(packed)) as z:
        z.extractall(tree)
    source = tree / "crates" / "jackdaw-env" / "src"
    (source / "vfour").mkdir(exist_ok=True)
    for target, name, digest in [
        (
            "vfour.rs",
            BUNDLE + "reference/observation.rs",
            "9088f0ae5e2b7c521282aa589ebd6474802bdfb5060394876adfbdce87c81dc4",
        ),
        (
            "vfour/analysis.rs",
            BUNDLE + "reference/analysis.rs",
            "0b52998a493ac8b8e4727ce719e71cb0b5e02041ba47e3d56f0cddde27edbb77",
        ),
        (
            "red_deck.rs",
            "RedDeckAI/red_deck.rs",
            "30dd62e6d74ad747c0a739db782783e78db7fe0a0aa3536375a986d5db2055bd",
        ),
    ]:
        raw = reference(upstream, name, digest)
        if target == "red_deck.rs":
            raw = raw.replace(
                b"crate::observation::interest_units", b"crate::vfour::interest_units"
            )
            raw = raw.replace(
                b"\nfn global_to_local_entity(", b"\npub fn global_to_local_entity("
            )
        (source / target).write_bytes(raw)
    overlay(tree)
    model = WORK / "model"
    model.mkdir(exist_ok=True)
    for name, digest in MODEL.items():
        (model / name).write_bytes(reference(upstream, BUNDLE + name, digest))
    manifest = (
        (NATIVE / "Cargo.toml")
        .read_text(encoding="utf-8")
        .replace('path="jd/', 'path="../jd/')
    )
    for name, raw in projects().items():
        folder = WORK / name
        folder.mkdir(exist_ok=True)
        (folder / "bridge.rs").write_bytes(raw)
        (folder / "Cargo.toml").write_text(manifest, encoding="utf-8", newline="\n")
        for item in ("Cargo.lock", "acorn_button.rs"):
            shutil.copyfile(NATIVE / item, folder / item)


def build(jobs: int) -> None:
    target = WORK / "target"
    suffix = sysconfig.get_config_var("EXT_SUFFIX")
    filename = {"win32": "gold_jd.dll", "darwin": "libgold_jd.dylib"}.get(
        sys.platform, "libgold_jd.so"
    )
    env = dict(os.environ, PYO3_PYTHON=sys.executable)
    if sys.platform == "darwin":
        env["RUSTFLAGS"] = (
            env.get("RUSTFLAGS", "")
            + " -C link-arg=-undefined -C link-arg=dynamic_lookup"
        )
    for name in projects():
        folder = WORK / name
        # All five crates export the same PyO3 module name. Isolate build
        # artifacts by adapter so Cargo cannot reuse a stale DLL.
        subprocess.run(
            [
                "cargo",
                "build",
                "--release",
                "--locked",
                "--jobs",
                str(jobs),
                "--target-dir",
                str(target / name),
            ],
            cwd=folder,
            env=env,
            check=True,
        )
        shutil.copyfile(
            target / name / "release" / filename, folder / ("gold_jd" + suffix)
        )


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--jackdaw", type=Path, required=True)
    ap.add_argument("--upstream", type=Path, required=True)
    ap.add_argument("--jobs", type=int, default=1)
    ap.add_argument("--prepare-only", action="store_true")
    args = ap.parse_args()
    if args.jobs < 1:
        ap.error("Use a positive job count")
    stage(args.jackdaw, args.upstream)
    print("Verified engine overlay and external U33550 sources.")
    if not args.prepare_only:
        build(args.jobs)
        print("Ready. See python solve.py --help")


if __name__ == "__main__":
    main()
