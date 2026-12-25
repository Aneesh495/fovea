"""Spatially stratified error metrics for equal-shaped RGB buffers."""
import math


def _rms(values, counts=None):
    """Scale by the maximum magnitude before squaring, preserving subnormals."""
    scale = max(values, default=0.)
    if scale == 0:
        return 0.
    if counts is None:
        return scale * math.sqrt(math.fsum((value/scale)**2 for value in values)/len(values))
    total = sum(counts)
    return scale * math.sqrt(math.fsum((value/scale)**2 * count/total
                                       for value, count in zip(values, counts)))


def regional_rmse(width, height, reference, candidate, tile_size=32):
    """Return pooled, equal-tile, and worst-tile RMSE in sample units.

    A tile is a clipped nonoverlapping rectangle, including partial edge
    tiles. Equal-tile RMSE estimates a different weighting from pooled
    sample RMSE; neither is a substitute for listing the worst region.
    """
    if (type(width) is not int or width <= 0 or type(height) is not int or height <= 0
            or type(tile_size) is not int or tile_size <= 0):
        raise ValueError("Image dimensions and tile size must be positive integers")
    expected = width * height * 3
    if len(reference) != expected or len(candidate) != expected:
        raise ValueError("RGB buffers must match image dimensions")
    if any(not math.isfinite(v) for v in reference) or any(not math.isfinite(v) for v in candidate):
        raise ValueError("RGB samples must be finite")

    tiles = []
    for y in range(0, height, tile_size):
        h = min(tile_size, height - y)
        for x in range(0, width, tile_size):
            w = min(tile_size, width - x)
            def differences(halve=False):
                for row in range(y, y+h):
                    for i in range((row*width+x)*3, (row*width+x+w)*3):
                        if halve:
                            yield abs(candidate[i]*.5 - reference[i]*.5)
                        else:
                            yield abs(candidate[i] - reference[i])

            errors = list(differences())
            factor = 1.
            if any(not math.isfinite(value) for value in errors):
                errors = list(differences(halve=True))
                factor = 2.
            rmse = _rms(errors) * factor
            if not math.isfinite(rmse):
                raise ValueError("Tile RMSE is not representable as a finite float")
            count = w*h*3
            tiles.append((rmse, count, {"x":x,"y":y,"width":w,"height":h,
                                       "rmse":rmse}))
    magnitudes = [t[0] for t in tiles]
    return {
        "pooled_rmse": _rms(magnitudes, [t[1] for t in tiles]),
        "balanced_tile_rmse": _rms(magnitudes),
        "worst_tile": max((t[2] for t in tiles),key=lambda t:t["rmse"]),
        "tile_count":len(tiles),
        "tile_size":tile_size,
    }
