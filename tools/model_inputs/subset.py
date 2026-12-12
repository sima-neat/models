"""Select the samples an accuracy run scores: all of them, or the seeded sample that --limit asks for.

Every accuracy.py draws its --limit sample through this module, and no script seeds a draw of its own, so the
subset that a dataset's samples in model.yaml declares is the same draw for every model. It is therefore an accuracy
fingerprint input of every model. A speech model draws from its recordings with fleurs.sample, which selects the
same way.
"""

from __future__ import annotations

import random
from collections.abc import Sequence
from typing import TypeVar

T = TypeVar("T")


def sample(available: Sequence[T], limit: int | None) -> list[T]:
    """Every item of available, or with a limit the same seeded draw of that many, in available's order.

    The draw picks positions, so for a sorted population it selects what sorted(random.Random(0).sample(available,
    limit)) does, and it needs no order on the items themselves.

    Raises:
        ValueError: the limit is below 1 or above the number of available items.
    """
    if limit is None:
        return list(available)
    if not 1 <= limit <= len(available):
        raise ValueError(f"cannot select {limit} samples from {len(available)}: expected 1 to {len(available)}")
    return [available[index] for index in sorted(random.Random(0).sample(range(len(available)), limit))]
