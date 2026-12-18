"""Proof that a bench run never touched the host session's AT-SPI bus sockets."""
from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class SockStat:
    path: str
    inode: int
    mtime_ns: int


def snapshot(uid: int | None = None) -> list[SockStat]:
    d = Path(f"/run/user/{os.getuid() if uid is None else uid}/at-spi")
    out = []
    for p in sorted(d.glob("bus*")):
        st = p.stat()
        out.append(SockStat(str(p), st.st_ino, st.st_mtime_ns))
    return out


def unchanged(before: list[SockStat], after: list[SockStat]) -> bool:
    return before == after
