"""Stage 6 Statistical Validation: multi-seed CI, paired Wilcoxon & t-tests, Holm correction, effect sizes."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from scipy import stats


def summarize_with_ci(values: list[float] | np.ndarray, confidence: float = 0.95) -> dict[str, float]:
    """Return mean, std, and Student-t 95% confidence interval for small-sample multi-seed runs."""
    arr = np.asarray([float(v) for v in values if np.isfinite(v)], dtype=np.float64)
    n = len(arr)
    if n == 0:
        return {"n": 0, "mean": float("nan"), "std": float("nan"), "ci_low": float("nan"), "ci_high": float("nan")}
    mean = float(np.mean(arr))
    if n == 1:
        return {"n": 1, "mean": mean, "std": 0.0, "ci_low": mean, "ci_high": mean}
    std = float(np.std(arr, ddof=1))
    se = std / np.sqrt(float(n))
    t_crit = float(stats.t.ppf(0.5 + 0.5 * confidence, df=n - 1))
    margin = t_crit * se
    return {
        "n": int(n),
        "mean": round(mean, 4),
        "std": round(std, 4),
        "ci_low": round(mean - margin, 4),
        "ci_high": round(mean + margin, 4),
    }


def cliffs_delta(x: np.ndarray, y: np.ndarray) -> float:
    """Compute non-parametric Cliff's delta effect size in [-1, 1] for x vs y."""
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    if len(x) == 0 or len(y) == 0:
        return float("nan")
    diffs = x[:, None] - y[None, :]
    gt = float(np.sum(diffs > 0))
    lt = float(np.sum(diffs < 0))
    return (gt - lt) / float(len(x) * len(y))


def holm_bonferroni_adjust(p_values: list[float]) -> list[float]:
    """Adjust raw p-values using Holm-Bonferroni step-down procedure."""
    m = len(p_values)
    if m == 0:
        return []
    indexed = sorted(enumerate(p_values), key=lambda pair: (1.0 if not np.isfinite(pair[1]) else pair[1]))
    adj = [float("nan")] * m
    prev_max = 0.0
    for rank, (orig_idx, p) in enumerate(indexed):
        if not np.isfinite(p):
            adj[orig_idx] = float("nan")
            continue
        scaled = min(1.0, float(p) * float(m - rank))
        prev_max = max(prev_max, scaled)
        adj[orig_idx] = prev_max
    return adj


def paired_comparison_metrics(
    a_vals: np.ndarray,
    b_vals: np.ndarray,
    higher_is_better: bool = True,
    seed: int = 42,
    n_boot: int = 2000,
) -> dict[str, float]:
    """Run paired t-test, Wilcoxon signed-rank, Cohen's d_z, Cliff's delta, and bootstrap CI on (A - B)."""
    a = np.asarray(a_vals, dtype=np.float64)
    b = np.asarray(b_vals, dtype=np.float64)
    valid = np.isfinite(a) & np.isfinite(b)
    a = a[valid]
    b = b[valid]
    n = len(a)
    if n < 2:
        return {
            "n": n,
            "mean_a": float("nan"),
            "mean_b": float("nan"),
            "mean_diff": float("nan"),
            "ci95_low": float("nan"),
            "ci95_high": float("nan"),
            "t_p_value": float("nan"),
            "wilcoxon_p_value": float("nan"),
            "cohens_d_paired": float("nan"),
            "cliffs_delta": float("nan"),
        }

    diff = a - b
    mean_diff = float(np.mean(diff))
    sd_diff = float(np.std(diff, ddof=1))

    # Bootstrap 95% CI on mean paired difference
    rng = np.random.Generator(np.random.PCG64(seed))
    boot_means = np.empty(n_boot, dtype=np.float64)
    for i in range(n_boot):
        idx = rng.integers(0, n, size=n)
        boot_means[i] = float(np.mean(diff[idx]))
    ci_low, ci_high = np.percentile(boot_means, [2.5, 97.5])

    if sd_diff > 1e-12:
        t_res = stats.ttest_rel(a, b)
        t_p = float(t_res.pvalue)
        d_paired = mean_diff / sd_diff
    else:
        t_p = 1.0
        d_paired = 0.0

    nz = diff[np.abs(diff) > 1e-12]
    if len(nz) >= 5:
        try:
            w_res = stats.wilcoxon(a, b, zero_method="wilcox")
            w_p = float(w_res.pvalue)
        except ValueError:
            w_p = 1.0
    else:
        w_p = 1.0

    c_delta = cliffs_delta(a, b)
    if not higher_is_better:
        # Keep sign semantics explicit in mean_diff = A - B, caller interprets negative diff as improvement for HD95
        pass

    return {
        "n": int(n),
        "mean_a": round(float(np.mean(a)), 4),
        "mean_b": round(float(np.mean(b)), 4),
        "mean_diff": round(mean_diff, 4),
        "ci95_low": round(float(ci_low), 4),
        "ci95_high": round(float(ci_high), 4),
        "t_p_value": float(t_p),
        "wilcoxon_p_value": float(w_p),
        "cohens_d_paired": round(float(d_paired), 4),
        "cliffs_delta": round(float(c_delta), 4),
    }


def apply_holm_to_dataframe(df: pd.DataFrame, p_col: str = "wilcoxon_p_value") -> pd.DataFrame:
    """Return copy of comparison dataframe with Holm-Bonferroni adjusted p-values."""
    out = df.copy()
    if p_col in out.columns and len(out) > 0:
        out[f"{p_col}_holm"] = holm_bonferroni_adjust(out[p_col].tolist())
        out["significant_holm_0_05"] = out[f"{p_col}_holm"].apply(
            lambda p: bool(np.isfinite(p) and float(p) < 0.05)
        )
    return out
