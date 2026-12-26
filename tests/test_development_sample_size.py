import math
import pytest
from rtttl_gen import development_sample_size as m

def fixture(deltas=None):
    # 19 artificial scalar rows, total 1850, exactly 24 windows. No music.
    ns = [200] * 5 + [61] * 10 + [60] * 4
    assert sum(ns) == 1850 and sum(math.ceil(n/127) for n in ns) == 24
    if deltas is None:
        deltas = [(-1)**i * .2 for i in range(19)]
    a = [dict(events=n, endings=1, windows=math.ceil(n/127),
              raw_joint_nll_nats=n*5*math.log(2), legal_joint_nll_nats=n*4*math.log(2)) for n in ns]
    d = [dict(x, raw_joint_nll_nats=x["raw_joint_nll_nats"]+n*z*math.log(2)) for x,n,z in zip(a,ns,deltas)]
    return a,d

def test_ratio_influence_equal_sizes_known_variance():
    assert m._ratio_influence_sd([(10,-10),(10,10)]) == pytest.approx(math.sqrt(2))
    assert m._ratio_influence_sd([(10,10),(20,20)]) == pytest.approx(0)

def test_deterministic_aggregate_only_sensitivity_and_monotonicity():
    a,d=fixture()
    r=m.plan_from_paired_development_scalars(a,d)
    assert r==m.plan_from_paired_development_scalars(a,d)
    assert r["development_families"]==19 and r["development_events"]==1850
    assert r["family_ratio_influence_sd"]>0
    assert len(r["scenarios"])==6
    assert not r["target_selected"] and not r["test_opened"] and not r["empirical_effect_used_for_design"]
    assert r["scenarios"][0]["plug_in_families"] >= r["scenarios"][2]["plug_in_families"] >= r["scenarios"][4]["plug_in_families"]
    assert r["scenarios"][1]["plug_in_families"]>=r["scenarios"][0]["plug_in_families"]
    assert set(r["scenarios"][0])=={"hypothetical_raw_improvement_bits_per_event","nominal_power","plug_in_families","variance_sensitivity_families_p10","variance_sensitivity_families_p90"}

def test_zero_dispersion_no_invented_power():
    a,d=fixture([0.]*19)
    r=m.plan_from_paired_development_scalars(a,d)
    assert r["family_ratio_influence_sd"]==0
    assert all(s["plug_in_families"] is None for s in r["scenarios"])

@pytest.mark.parametrize("mutate",[
    lambda a,d:d.pop(),
    lambda a,d:d[0].update(events=199),
    lambda a,d:d[0].update(raw_joint_nll_nats=float("nan")),
    lambda a,d:d[0].update(family_id="not-allowed"),
    lambda a,d:a[0].update(endings=2),
    lambda a,d:d[0].update(windows=1),
])
def test_refuse_malformed_coverage(mutate):
    a,d=fixture();mutate(a,d)
    with pytest.raises(ValueError):m.plan_from_paired_development_scalars(a,d)
