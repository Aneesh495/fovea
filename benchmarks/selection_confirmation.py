"""Select a frozen image-pipeline benchmark candidate using paired batches."""
from math import isfinite
from statistics import fmean


def _batches(samples):
    if not samples or any(type(k) is not str or not k for k in samples):
        raise ValueError("Require nonempty named measurement batches")
    means = {}
    for k, values in samples.items():
        values = tuple(values)
        if not values or any(type(v) not in (float, int) or not isfinite(v) or v <= 0 for v in values):
            raise ValueError("Require positive finite frame times")
        means[k] = fmean(values)
    return means


def benchmark_selection_audit(selection, confirmation, *, baseline):
    """Selection maps candidate -> batch ID -> frame times in milliseconds.

    Confirmation has the same candidate keys, disjoint fresh batch IDs.
    Compare just the chosen candidate with a fixed baseline on both sets.
    Equally weight batches, not frames; no timing independence or guarantees
    are inferred from identifiers, and no image quality conclusion is made.
    """
    if not selection or set(selection) != set(confirmation) or baseline not in selection:
        raise ValueError("Require matching candidates and a fixed baseline")
    if any(type(name) is not str or not name for name in selection):
        raise ValueError("Require named benchmark candidates")
    dev = {name: _batches(batches) for name, batches in selection.items()}
    ids = set(dev[baseline])
    if any(set(batches) != ids for batches in dev.values()):
        raise ValueError("Selection candidates must use identical batch IDs")
    winner = min(dev, key=lambda name: (fmean(dev[name].values()), name))
    hold = {name: _batches(confirmation[name]) for name in {winner, baseline}}
    hold_ids = set(hold[baseline])
    if ids & hold_ids or any(set(batches) != hold_ids for batches in hold.values()):
        raise ValueError("Confirmation must use disjoint paired batch IDs")
    dev_gap = fmean(dev[baseline].values()) - fmean(dev[winner].values())
    held_gap = fmean(hold[baseline].values()) - fmean(hold[winner].values())
    return {"selected": winner, "baseline": baseline, "candidate_count": len(dev),
            "selection_ms_saved": dev_gap, "confirmation_ms_saved": held_gap,
            "selection_optimism_ms": dev_gap-held_gap, "selection_batches": len(ids),
            "confirmation_batches": len(hold_ids)}
