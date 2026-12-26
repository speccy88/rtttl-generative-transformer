"""Pure metadata verification of distinct retained real TRAINING families."""
def real_training_family_count(manifest,stats):
    ids=set();normalized=set();families={};real=set();train=set()
    counts={k:dict(records=0,real_melodies=0,synthetic_exercises=0,families=set()) for k in ("train","val","test")}
    for r in manifest:
        status=r.get("status")
        if status not in ("retained","synthetic_retained"):continue
        ident,family,split,norm=(r.get(k) for k in ("id","family_id","split","normalized_id"))
        if any(not isinstance(v,str) or not v for v in (ident,family,norm)) or ident in ids or norm in normalized or split not in ("train","validation","test"):
            raise ValueError("Invalid or duplicate retained family roster")
        if family in families and families[family]!=split:raise ValueError("Cross-split family leakage")
        if status=="synthetic_retained" and split!="train":raise ValueError("Synthetic heldout leakage")
        ids.add(ident);normalized.add(norm);families[family]=split
        c=counts["val" if split=="validation" else split];c["records"]+=1;c["families"].add(family)
        if status=="retained":
            real.add(family);c["real_melodies"]+=1
            if split=="train":train.add(family)
        else:c["synthetic_exercises"]+=1
    if type(stats.get("independent_real_families")) is not int or stats["independent_real_families"]!=len(real):
        raise ValueError("Total independent real family count drift")
    for k,c in counts.items():
        expected=stats.get("split_counts",{}).get(k,{})
        for field,value in c.items():
            value=len(value) if isinstance(value,set) else value
            if type(expected.get(field)) is not int or expected[field]!=value:
                raise ValueError("Retained split metadata count drift: "+k+"/"+field)
    return len(train)
