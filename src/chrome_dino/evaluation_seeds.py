"""Phase 1 seed sets and the separate final-evaluation vault."""

import hashlib
import json
import secrets
from pathlib import Path

from .chromium_browser import chrome_seed

PROTOCOL = "phase1-v1"
PHASE1_COUNTS = {"development": 32, "validation": 64}
FINAL_COUNT = 128


def derive(namespace: str, index: int, salt: str = "") -> int:
    key = f"{PROTOCOL}/{namespace}/{index}/{salt}".encode()
    return int.from_bytes(hashlib.sha256(key).digest()[:8], "big")


def check_distinct(seeds) -> None:
    raw, effective = set(), set()
    for seed in seeds:
        mapped = chrome_seed(seed)
        if seed in raw or mapped in effective:
            raise ValueError("duplicate original or effective 32-bit Chrome seed")
        raw.add(seed)
        effective.add(mapped)


def phase1_seeds() -> dict[str, list[int]]:
    return {name: [derive(name, i) for i in range(count)] for name, count in PHASE1_COUNTS.items()}


def prepare_vault(vault: Path) -> dict:
    public = phase1_seeds()
    available = [seed for seeds in public.values() for seed in seeds]
    if vault.exists():
        secret = json.loads(vault.read_text(encoding="utf-8"))
        salt = secret["salt"]
        final = [derive("final", i, salt) for i in range(FINAL_COUNT)]
        if secret != {"protocol": PROTOCOL, "salt": salt, "final": final}:
            raise ValueError("invalid final seed vault")
    else:
        while True:
            salt = secrets.token_hex(32)
            final = [derive("final", i, salt) for i in range(FINAL_COUNT)]
            try:
                check_distinct([*available, *final])
            except ValueError:
                continue
            break
        secret = {"protocol": PROTOCOL, "salt": salt, "final": final}
        vault.parent.mkdir(parents=True, exist_ok=True)
        with vault.open("x", encoding="utf-8") as file:
            json.dump(secret, file, sort_keys=True)
    check_distinct([*available, *final])
    return {
        "protocol": PROTOCOL,
        "phase1": public,
        "final_count": FINAL_COUNT,
        "final_commitment": hashlib.sha256(json.dumps(secret, sort_keys=True).encode()).hexdigest(),
    }


def training_seeds(count: int, reserved):
    used = {chrome_seed(seed) for seed in reserved}
    result = []
    index = 0
    while len(result) < count:
        seed = derive("training", index)
        index += 1
        mapped = chrome_seed(seed)
        if mapped not in used:
            used.add(mapped)
            result.append(seed)
    return result
