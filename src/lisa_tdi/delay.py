# SPDX-License-Identifier: GPL-3.0-only
from collections import deque
from typing import Iterable, Iterator


def integer_delay(values: Iterable[float], samples: int, *, fill: float = 0.0) -> Iterator[float]:
    """Yield a same-length delay with explicit leading boundary fill."""
    if type(samples) is not int or samples < 0:
        raise ValueError("samples must be a nonnegative integer")
    if samples == 0:
        yield from values
        return
    pending: deque[float] = deque()
    for value in values:
        if len(pending) < samples:
            pending.append(value)
            yield fill
        else:
            delayed = pending.popleft()
            pending.append(value)
            yield delayed
