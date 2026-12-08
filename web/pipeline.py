"""Embedded-report batch pipeline.

The offline probe (``bench/probe.py``) and the objective suite
(``tests/test_objectives.py``) fix the workload and the contract:

* each inbound item is ``{"values": [v0, ..., v8]}`` with ``0 <= vi < 48``;
* the required result is exactly ``{"label": sum(values) % 11}``.

The module is the single implementation point for that contract.  The design
mirrors the embed-budget requirements from the task brief:

* **Batching, one pass** -- ``process`` transforms the whole batch in a single
  comprehension.  There is no per-message round trip, no per-item scheduling
  and no artificial delay: throughput is bound only by arithmetic.
* **Nothing dropped, nothing reduced** -- output cardinality and order match
  the input exactly (including the empty batch), and every result carries the
  full contracted schema.  Stability is never bought by skipping items.
* **Pure and deterministic** -- inputs are only read, never mutated; the same
  batch always yields ``==`` results, so repeated runs and ``reset``
  isolation are identical.
* **Bounded memory** -- the only per-item allocation is the result dict.  No
  per-batch caches, buffers or retained message queues live in module state, so
  ``tracemalloc`` peak stays flat across seeds and repeated measurements.
* **Explicit lifecycle** -- ``prepare`` is a cheap validation/priming hook
  (the analogue of protocol negotiation / batch setup); ``reset`` clears the
  tiny session handle.  ``process`` is self-contained and correct even when
  called without ``prepare``, as the test-suite does.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence

# Contract constants -- must stay aligned with bench/probe.py PARAMS.
LABEL_MODULUS = 11
VALUES_KEY = "values"
LABEL_KEY = "label"

__all__ = ("prepare", "process", "reset")

# Session lifecycle handle only.  It never retains payloads or outputs, which
# is what keeps peak memory flat and reset isolation exact.
_state: dict[str, int] = {"prepared_items": 0, "prepare_calls": 0}


def prepare(items: Iterable[Mapping[str, object]]) -> int:
    """Validate and prime a batch before the measured processing window.

    This is the setup/negotiation step: it walks the batch once to fail fast
    on a malformed item (missing ``values`` or a non-sequence) and records the
    batch size.  It does **not** copy or mutate ``items`` and does not cache
    per-item results -- the hot path in :func:`process` remains a pure
    whole-batch transform that works with or without this call.

    Returns the number of items prepared.
    """
    count = 0
    for item in items:
        values = item[VALUES_KEY]
        if not isinstance(values, Sequence) or isinstance(values, (str, bytes)):
            raise TypeError(
                f"item {count!r}: {VALUES_KEY!r} must be a sequence of integers"
            )
        count += 1
    _state["prepared_items"] = count
    _state["prepare_calls"] += 1
    return count


def process(
    batch: Sequence[Mapping[str, object]],
    options: Mapping[str, object] | None = None,
) -> list[dict[str, int]]:
    """Transform a batch of report items into ``{"label": ...}`` results.

    Args:
        batch: ordered input items, each ``{"values": [int, ...]}``.
        options: reserved for future protocol/batch negotiation; accepted and
            ignored so the probe's one-argument calls and the documented
            signature remain compatible.

    Returns:
        A new list with exactly one ``{"label": int}`` dict per input item,
        in the same order.  An empty batch returns ``[]``.
    """
    if not batch:
        return []

    modulus = LABEL_MODULUS
    values_key = VALUES_KEY
    label_key = LABEL_KEY

    # Single whole-batch pass: C-level list iteration over the payload and
    # built-in sum over the small value list.  No intermediate containers, no
    # retained state, no branching per item beyond the arithmetic.
    return [
        {label_key: sum(item[values_key]) % modulus}  # type: ignore[arg-type]
        for item in batch
    ]


def reset() -> None:
    """Clear all session state.

    The transform itself is stateless; resetting the lifecycle handle makes
    every post-reset run indistinguishable from a fresh interpreter.
    """
    _state["prepared_items"] = 0
    _state["prepare_calls"] = 0
