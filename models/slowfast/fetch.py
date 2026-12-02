"""HTTP downloads."""

import urllib.request
from pathlib import Path

from config import log


def download(url: str, dest: Path) -> None:
    log.info("Downloading %s -> %s", url, dest)
    dest.parent.mkdir(parents=True, exist_ok=True)
    temporary = dest.with_suffix(dest.suffix + ".part")
    seen = {"tenth": -1}

    def progress(block, block_size, total):
        if total <= 0:
            return
        tenth = min(10, (block * block_size * 10) // total)
        if tenth != seen["tenth"]:
            seen["tenth"] = tenth
            log.info("  %s: %d%% of %.2f GB", dest.name, tenth * 10, total / 1e9)

    try:
        urllib.request.urlretrieve(url, temporary, reporthook=progress)
        temporary.replace(dest)
    except Exception:
        temporary.unlink(missing_ok=True)
        raise


def remote_size(url: str) -> int:
    request = urllib.request.Request(url, method="HEAD")
    with urllib.request.urlopen(request, timeout=60) as response:
        length = response.headers.get("Content-Length")
    return int(length or 0)
