"""Pure scalar development-only planning, with no data, model or device loader.

There is intentionally no CLI or actual-run admission. A future independently
reviewed validation-only producer must authenticate the paired family ordering,
fixed native A/D identities and common scorer before calling this function.
"""
import math
import random
import statistics

FAMILIES = 19
EVENTS = 1850
WINDOWS = 24
BOOTSTRAP_SEED = 20261226
BOOTSTRAP_REPLICATES = 5000
EFFECT_SCENARIOS = (0.05, 0.10, 0.20)
POWERS = (0.8, 0.9)
FIELDS = {"events", "endings", "windows", "raw_joint_nll_nats", "legal_joint_nll_nats"}


def _paired_rows(a, d):
    if len(a) != FAMILIES or len(d) != FAMILIES:
        raise ValueError("Exact development-only paired family count required")
    rows = []
    for x, y in zip(a, d):
        for r in (x, y):
            if set(r) != FIELDS or any(type(r[k]) is not int or r[k] <= 0 for k in ("events", "endings", "windows")):
                raise ValueError("Invalid scalar row")
            if r["endings"] != 1 or r["windows"] != math.ceil(r["events"] / 127):
                raise ValueError("Invalid common-scorer coverage")
            raw, legal = (r[k] for k in ("raw_joint_nll_nats", "legal_joint_nll_nats"))
            if not all(type(v) in (float, int) and math.isfinite(v) and 0 <= v < 1e9 for v in (raw, legal)) or legal > raw + 1e-5:
                raise ValueError("Invalid finite likelihood")
        if any(x[k] != y[k] for k in ("events", "endings", "windows")):
            raise ValueError("Mismatched paired coverage")
        rows.append((x["events"], (y["raw_joint_nll_nats"] - x["raw_joint_nll_nats"]) / math.log(2)))
    if sum(n for n, _ in rows) != EVENTS or sum(r["windows"] for r in a) != WINDOWS:
        raise ValueError("Exact development-only aggregate coverage required")
    return rows


def _ratio_influence_sd(rows):
    """First-order SD of family influence for event-weighted paired ratio."""
    total_n = sum(n for n, _ in rows)
    ratio = math.fsum(d for _, d in rows) / total_n
    mean_n = total_n / len(rows)
    return statistics.stdev((d - ratio * n) / mean_n for n, d in rows)


def _percentile(xs, p):
    ys = sorted(xs)
    ix = p * (len(ys) - 1)
    low = int(ix)
    return ys[low] + (ys[min(low + 1, len(ys) - 1)] - ys[low]) * (ix - low)


def _n(sd, effect, power):
    if sd <= 0:
        return None  # zero observed dispersion is not evidence zero variability
    normal = statistics.NormalDist()
    z = normal.inv_cdf(.975) + normal.inv_cdf(power)
    return max(2, math.ceil((z * sd / effect) ** 2))


def plan_from_paired_development_scalars(a, d):
    """Fixed hypothetical improvement grid; emits aggregate uncertainty only.

    No empirical effect used to select a margin, power, or target. Input is
    expected to be in-memory scalar rows from the exact fixed validation scorer,
    not arbitrary claims of provenance. Counts alone do not authenticate rows.
    """
    rows = _paired_rows(a, d)
    sd = _ratio_influence_sd(rows)
    rng = random.Random(BOOTSTRAP_SEED)
    sds = [_ratio_influence_sd(rng.choices(rows, k=FAMILIES)) for _ in range(BOOTSTRAP_REPLICATES)]
    q10, q90 = (_percentile(sds, p) for p in (.10, .90))
    scenarios = [
        dict(hypothetical_raw_improvement_bits_per_event=effect, nominal_power=power,
             plug_in_families=_n(sd, effect, power),
             variance_sensitivity_families_p10=_n(q10, effect, power),
             variance_sensitivity_families_p90=_n(q90, effect, power))
        for effect in EFFECT_SCENARIOS for power in POWERS
    ]
    return dict(schema="rtttl-development-only-sample-size-planning-v1",
                development_families=FAMILIES, development_events=EVENTS,
                development_windows=WINDOWS, development_endings=FAMILIES,
                family_ratio_influence_sd=sd,
                bootstrap_sd_sensitivity_p10_p90=[q10, q90],
                sensitivity_replicates=BOOTSTRAP_REPLICATES, sensitivity_seed=BOOTSTRAP_SEED,
                alpha_two_sided=.05, scenarios=scenarios,
                design="normal approximation; empirical paired-family dispersion sensitivity, not exact power or confidence bounds",
                admission="synthetic-tested calculation only; no actual producer or dispatch",
                empirical_effect_used_for_design=False, target_selected=False,
                test_opened=False, generation=False, release_authorized=False)
