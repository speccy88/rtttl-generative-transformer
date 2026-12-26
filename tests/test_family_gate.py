import pytest
from rtttl_gen.family_gate import real_training_family_count
def receipt(n):
    rows=[dict(status="retained",id=f"r{i}",normalized_id=f"n{i}",family_id=f"f{i}",split="train" if i<n else "validation" if i<100 else "test") for i in range(101)]
    # Additional retained same-family duplicate and synthetic train entry cannot inflate unique real families.
    rows.extend([dict(status="retained",id="var",normalized_id="var",family_id="f0",split="train"),
                 dict(status="synthetic_retained",id="s",normalized_id="s",family_id="synthetic",split="train")])
    stats=dict(independent_real_families=101,split_counts={})
    for k,split in (("train","train"),("val","validation"),("test","test")):
        subset=[r for r in rows if r["split"]==split]
        stats["split_counts"][k]=dict(records=len(subset),families=len({r["family_id"] for r in subset}),real_melodies=sum(r["status"]=="retained" for r in subset),synthetic_exercises=sum(r["status"]=="synthetic_retained" for r in subset))
    return rows,stats
def test_exact_train_count_distinct_from_total():
    r,s=receipt(99);assert real_training_family_count(r,s)==99
    r,s=receipt(100);assert real_training_family_count(r,s)==100
    r[-1]["normalized_id"]=r[0]["normalized_id"]
    with pytest.raises(ValueError,match="duplicate"):real_training_family_count(r,s)
def test_metadata_and_cross_split_drift():
    r,s=receipt(99);s["split_counts"]["train"]["real_melodies"]+=1
    with pytest.raises(ValueError,match="count drift"):real_training_family_count(r,s)
    r,s=receipt(99);r[100]["family_id"]=r[0]["family_id"]
    with pytest.raises(ValueError,match="Cross-split"):real_training_family_count(r,s)
