"""
High Dynamic Range (HDR) exposure fusion algorithms.
Implements the Mertens-Kautz-Van Reeth multi-exposure fusion technique.
"""
import math
from typing import List

def _compute_weight_map(
    rgb: List[float],
    width: int,
    height: int,
    w_contrast: float = 1.0,
    w_saturation: float = 1.0,
    w_exposedness: float = 1.0,
    sigma_exp: float = 0.2,
    logarithmic: bool = False
) -> List[float]:
    """Computes quality weight for each pixel based on contrast, saturation, and well-exposedness."""
    weights = [0.0] * (width * height)
    two_sig2 = 2.0 * sigma_exp * sigma_exp
    luma = [0.2126 * rgb[i] + 0.7152 * rgb[i + 1] + 0.0722 * rgb[i + 2]
            for i in range(0, width * height * 3, 3)] if w_contrast else None

    for y in range(height):
        for x in range(width):
            p_idx = (y * width + x) * 3
            r, g, b = rgb[p_idx], rgb[p_idx + 1], rgb[p_idx + 2]

            # 1. Saturation: standard deviation across RGB channels
            mean_rgb = (r + g + b) / 3.0
            var = ((r - mean_rgb)**2 + (g - mean_rgb)**2 + (b - mean_rgb)**2) / 3.0
            sat = math.sqrt(var)

            # 2. Well-exposedness: Gaussian curve centered at 0.5
            e_r = math.exp(-((r - 0.5)**2) / two_sig2)
            e_g = math.exp(-((g - 0.5)**2) / two_sig2)
            e_b = math.exp(-((b - 0.5)**2) / two_sig2)
            exposedness = e_r * e_g * e_b

            # 3. Absolute luminance Laplacian, with edge replication.
            i = y * width + x
            contrast = 1.0
            if luma is not None:
                left = y * width + max(0, x - 1)
                right = y * width + min(width - 1, x + 1)
                above = max(0, y - 1) * width + x
                below = min(height - 1, y + 1) * width + x
                contrast = abs((luma[i] - luma[left]) + (luma[i] - luma[right])
                               + (luma[i] - luma[above]) + (luma[i] - luma[below]))

            # Floor each factor so grayscale saturation cannot erase contrast.
            factors = (max(1e-12, contrast), max(1e-12, sat),
                       max(1e-12, exposedness))
            if logarithmic:
                weights[i] = math.fsum((
                    w_contrast * math.log(factors[0]),
                    w_saturation * math.log(factors[1]),
                    w_exposedness * math.log(factors[2]),
                ))
            else:
                weights[i] = (factors[0] ** w_contrast
                              * factors[1] ** w_saturation
                              * factors[2] ** w_exposedness)

    return weights

def fuse_exposure_brackets(
    brackets: List[List[float]],
    width: int,
    height: int,
    w_contrast: float = 1.0,
    w_saturation: float = 1.0,
    w_exposedness: float = 1.0
) -> List[float]:
    """Fuses N exposure brackets into a single high dynamic range image."""
    num_brackets = len(brackets)
    if num_brackets == 0:
        raise ValueError("At least one bracket required for fusion")
    if num_brackets == 1:
        return list(brackets[0])

    num_pixels = width * height
    # Normalize relative weights before exponentiating. Multiplying the raw
    # factors can underflow all exposures (or overflow the strongest one),
    # even when their normalized ratios remain well-defined.
    log_weights = [
        _compute_weight_map(b, width, height, w_contrast, w_saturation,
                            w_exposedness, logarithmic=True)
        for b in brackets
    ]

    norm_weights = [[0.0] * num_pixels for _ in range(num_brackets)]
    for i in range(num_pixels):
        peak = max(log_weights[k][i] for k in range(num_brackets))
        if not math.isfinite(peak):
            raise ValueError("Exposure fusion weights must be finite in log space")
        relative = [math.exp(log_weights[k][i] - peak) for k in range(num_brackets)]
        sum_w = math.fsum(relative)
        for k in range(num_brackets):
            norm_weights[k][i] = relative[k] / sum_w

    # Blend brackets using normalized weights
    fused = [0.0] * (num_pixels * 3)
    for i in range(num_pixels):
        p = i * 3
        for c in range(3):
            blended_val = sum(norm_weights[k][i] * brackets[k][p + c] for k in range(num_brackets))
            fused[p + c] = min(1.0, max(0.0, blended_val))

    return fused
