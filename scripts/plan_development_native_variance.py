#!/usr/bin/env python3
"""Disabled development-only native producer plan; no execution interface."""
import argparse
import hashlib
import json
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
APPROVED_EXECUTION=False
SOURCE_PINS={
    "scripts/evaluate_standard_matched.py":(19009,"aa83eda3ce85f0bba9ac52f46989b762ac0fc4be757eb8676ef189dc9f6db510"),
    "scripts/evaluate_standard_v1_a_native.py":(9494,"144ad46f3e94d0b7d1282d38f2a41b2ce5070e4242e76ebbbef44eb8568d53c0"),
    "src/rtttl_gen/matched_likelihood.py":(4659,"adb20c6282fa79450a99d354bcdfdf3ac5bb528035734bfc714f2d85860e64fc"),
    "src/rtttl_gen/matched_protocol.py":(726,"54a3d7eac20fc1494166c6d8a718fadb15dba76925f120dce2da0fcd3632e969"),
    "src/rtttl_gen/checkpoint_direct.py":(9142,"3aca64bf5fd8d9a2c4ac6214009a6eebed5b4ac2c4a2ea75d12552c4c54601d2"),
    "src/rtttl_gen/development_sample_size.py":(4449,"e4189534352b63c22d67268660b7e88d35aa5cfee4e0216c9e88510b87fd3ecd"),
}
VAL_MEMBERS={
    "checksums.json":(571,"73771b0369cf0c34f1740848a51ef519c4462ff417f7a1a398a693e9a57727ff"),
    "manifest.jsonl":(34756,"ffdec0d8ee27c35ab8352bcb67884ef9a4f722ca885c11f4ee06b39883e72880"),
    "stats.json":(11324,"486238680eb3a46772bd397dbb0958faf10c14bb78d0a1bf1204c9fad005908c"),
    "val.jsonl":(117674,"b9793b5b14e291da72d50258a7954b2f841285c797e705c9f8f4fb4d52228cb2"),
}
A=dict(model_revision="6b703647b135f1e857bf6e77b1d751cd3c137b23",
       model_artifacts={
           "config.json":(118,"2655cd771357e4d568c0191991f7aa2c5175c4863e5f5f182d7842aa845eda46"),
           "tokenizer.json":(16081,"0d294b28e14689544db7ab74f690e432f5dd02bb7dbcfc620b0f5937fe31252b"),
           "model.safetensors":(8042632,"80ca4903e453d84ced365107869b696722afc614b8a4b157023db01f451eb667")},
       validation_source="7cc678c4aedbe4efb2671570696745e119b10ebd",
       validation_tree="9ce204ca6d7db96eb85e189c4fcf565ad03a6011",
       validation_terminal_sha256="0ebb8b226ba325addc63afac4c6aa5a25883a55ce024be3762fc268177b23dac",
       validation_result_sha256="82fee3072bc9663e99416f5b178d5dc0f3aa0ccd486f2812cafdebfc46b940e5",
       legacy_training_membership="unknown")
D=dict(training_source="25f7d304b8e9c898b7b81d25b20a9f9c30fe4335",
       training_tree="789799577d04806433006d541954e46c817b27c2",
       training_terminal_sha256="2d68259841bd20fc6f0d0ac5fa83c6ab14106ab23e4004bcd254b0ed231f2ebd",
       identity="6e82f533d3517a4410b23feaeab4698cd520c7921db26c8ea03ac5fa1ebc97db",
       best_step=232,checkpoint_bytes=23746939,best_sha256="d02ea76d361636ee58658df43754cf338ca0b4aaf2006a632401daf0eeb52a86",
       ledger=dict(run_sha256="a62a575021f8a65126532ce55c9cb844300f4bc6ecea5b1881f4f40619dd265e",
                   status_sha256="ab494315886bce15d419a90c283195cf8015c2d66d6990bf98dbe44d69f8a04c",
                   index_sha256="919c32cfa9ad74adfd99a36170ce123c715f2040fdd7e612fa4da1733a887479",
                   updates_sha256="5ef54bdb45b3b38460d3f6ba2ac3cfdfe3ad7668309c202bff7f642e481fe55a",
                   validation_sha256="9b40aa4e1284bed0b840c86d85af8f756a873d6b1a0ab4675ee9e66bb52476ff",
                   latest_checkpoint_sha256="8df57c4bddd3dcec9fe72754cae445702ba4999f07fe23f8aa7d5c136bf060d6",
                   best_checkpoint_sha256="d02ea76d361636ee58658df43754cf338ca0b4aaf2006a632401daf0eeb52a86"),
       validation_source="2070bda4e2aac0183f03f8e31ff949604fc81b1c",
       validation_tree="734a31611d0a93b7a39425ac658743527016ede4",
       validation_terminal_sha256="d91b2cec96b96810f47943bc00baf47f8b741880d8b3b52be0654bca71b0b45e",
       validation_result_sha256="20c10c57c66e3e68307acd65c3bf754e77c2dc6745c84912df9deb2ae7ad3cca")
PROTOCOL="d16cc722c2820bbe50522b819f2ff14773df5f83c0dc7bb985542860be79a653"
GUARD=dict(cgroup_memory_max_bytes=2147483648,cgroup_swap_max_bytes=0,
           qualification_seconds=60,scope_seconds=240,child_seconds=145,stop_seconds=20,
           gpu_free_floor_mib=6144,gpu_max_used_mib=1024,gpu_max_temp_c=80,
           host_reserve_bytes=2147483648,disk_reserve_bytes=2147483648,global_swapout_delta=0,
           install_manifest_sha256="497f0f8450b1a4c716b14da9732f34e36d9600955a86df3091e3f57387473817",
           fp32_terminal_sha256="7823f0c7d4be30697cc1cbcc794a8ec6c626ae54847311b91551cbc007bed867",
           causal_terminal_sha256="817e5b166b5ac10360e828aca5c9ddbeefa81e272d7d21f2d9cc47289dc8486d")


def plan():
    # These six fixed source files alone may be read in this source-review plan.
    for name,(length,sha) in SOURCE_PINS.items():
        with (ROOT/name).open("rb") as f:
            data=f.read(length+1)
        if len(data)!=length or hashlib.sha256(data).hexdigest()!=sha:
            raise ValueError("Exact reviewed source pin drift")
    return dict(schema="rtttl-development-native-variance-plan-v1",
                status="disabled-source-plan-only",actual_execution=False,approved_execution=False,
                external_guard_required=True,source_pins=SOURCE_PINS,protocol_sha256=PROTOCOL,
                validation_members=VAL_MEMBERS,phase="development-validation-only",
                families=19,events=1850,endings=19,windows=24,
                arms={"A":A,"D":D},torch="2.13.0+cu126",cuda="12.6",compute=[7,5],precision="fp32",
                model_order=["A","D"],model_load="reuse exact native direct A and standard D adapters",
                scalar_only=True,per_family_output=False,generation=False,release_authorized=False,
                guard=GUARD,remaining="review full source closure, actual producer, independent external guard and exact runtime terminal; no dispatch")


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--plan",action="store_true")
    p.add_argument("--execute",action="store_true")
    a=p.parse_args()
    if a.execute or not a.plan:
        print(json.dumps(dict(status="withheld",reason="execution-disabled",actual_execution=False)))
        return 2
    try:
        print(json.dumps(plan(),sort_keys=True,allow_nan=False))
        return 0
    except (OSError,ValueError):
        print(json.dumps(dict(status="withheld",reason="source-pin-refusal",actual_execution=False)))
        return 2

if __name__=="__main__":
    raise SystemExit(main())
