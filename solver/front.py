"""Runtime utilities shared by the public-information policies."""

import hashlib
import importlib.util
import json
import sys
import sysconfig
import time
from collections import Counter
from contextlib import contextmanager
from functools import lru_cache
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT_DIR = HERE.parent
RUNTIME = ROOT_DIR / ".runtime"
WEIGHT = "325f1db617e9fd53db23c1c2f1f09433fd06a3326489f9d9c4008b444a753f9c"


def read(path):
    return json.loads(path.read_bytes())


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def pack(obj):
    return json.dumps(
        obj, sort_keys=True, separators=(",", ":"), allow_nan=False
    ).encode()


def digest(obj):
    return hashlib.sha256(pack(obj)).hexdigest()


def standard(x):
    if isinstance(x, dict):
        return {str(k): standard(v) for k, v in x.items()}
    if isinstance(x, (tuple, list)):
        return [standard(v) for v in x]
    if isinstance(x, np.ndarray):
        return standard(x.tolist())
    if isinstance(x, np.generic):
        return x.item()
    return x


def stop():
    if (RUNTIME / "STOP").exists():
        raise SystemExit("Stopped by .runtime/STOP")


def binary(name):
    return RUNTIME / name / ("gold_jd" + sysconfig.get_config_var("EXT_SUFFIX"))


@lru_cache(None)
def native(name):
    path = binary(name)
    if not path.is_file():
        raise FileNotFoundError(f"Missing {name} adapter. Run prepare.py first.")
    spec = importlib.util.spec_from_file_location("solver_" + name + ".gold_jd", path)
    lib = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(lib)
    return lib
