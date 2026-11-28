"""Blockchain Audit Layer: lightweight local hash-linked ledger (Section 3.8).

Each block stores governance events and the SHA-256 hash of the previous block.
validate() recomputes every hash; any modification of a past block breaks the chain.
No distributed consensus / smart contracts (as stated in the thesis).
"""
from __future__ import annotations

import hashlib
import json
import time
from pathlib import Path


def _hash(block: dict) -> str:
    body = {k: v for k, v in block.items() if k != "hash"}
    return hashlib.sha256(json.dumps(body, sort_keys=True, default=str).encode()).hexdigest()


class AuditLedger:
    def __init__(self):
        genesis = {"index": 0, "timestamp": time.time(), "events": [], "prev_hash": "0" * 64}
        genesis["hash"] = _hash(genesis)
        self.chain = [genesis]

    def add_block(self, events: list[dict]) -> dict:
        blk = {"index": len(self.chain), "timestamp": time.time(), "events": events,
               "prev_hash": self.chain[-1]["hash"]}
        blk["hash"] = _hash(blk)
        self.chain.append(blk)
        return blk

    def validate(self) -> tuple[bool, int | None]:
        """Returns (is_valid, index_of_first_invalid_block)."""
        for i, blk in enumerate(self.chain):
            if blk["hash"] != _hash(blk):
                return False, i
            if i > 0 and blk["prev_hash"] != self.chain[i - 1]["hash"]:
                return False, i
        return True, None

    def size_bytes(self) -> int:
        return len(json.dumps(self.chain, default=str).encode())

    def save(self, path: str | Path):
        Path(path).write_text(json.dumps(self.chain, indent=1, default=str), encoding="utf-8")

    @classmethod
    def load(cls, path: str | Path) -> "AuditLedger":
        obj = cls.__new__(cls)
        obj.chain = json.loads(Path(path).read_text(encoding="utf-8"))
        return obj
