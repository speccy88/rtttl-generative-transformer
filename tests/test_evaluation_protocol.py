"""Pure protocol regression tests; no real music, model, or torch required."""
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"src"))
from rtttl_gen import evaluation_protocol as p

class ProtocolTests(unittest.TestCase):
    def test_frozen_schedules_and_shipped_distinct(self):
        h=p.prompts("historical","fixed")
        self.assertEqual([r["seed"] for r in h],list(range(1000,1100)))
        self.assertEqual(h[0]["settings"]["bpm"],120)
        self.assertEqual(h[0]["settings"]["min_events"],16)
        self.assertEqual(h[0]["settings"]["max_events"],64)
        v=p.prompts("validation","fixed");f=p.prompts("confirmation","fixed")
        self.assertGreaterEqual(len(v),100)
        self.assertGreaterEqual(len(f),1000)
        self.assertFalse(set(r["seed"] for r in v)&set(r["seed"] for r in f))
        self.assertEqual(p.STUDIO_DEFAULT["temperature"],.85)
        self.assertEqual(p.STUDIO_DEFAULT["profile"],"mixed")
        self.assertEqual(p.STUDIO_DEFAULT["numSongs"],4)
        self.assertEqual(p.CONTROLS["fixed"]["temperature"],.8)
        self.assertEqual(p.CONTROLS["fixed"]["max_motif_repeats"],0)
        self.assertEqual(p.CONTROLS["guarded"]["max_motif_repeats"],3)
        s=p.prompts("confirmation","studio")
        self.assertEqual(set(r["settings"]["profile"] for r in s),set(p.GUIDES))
        self.assertEqual(set(r["settings"]["tonic"] for r in s if r["settings"]["profile"]),set(p.KEYS))
        self.assertEqual(p.protocol_sha(),p.protocol_sha())
    def test_validation_does_not_open_test_even_for_hash(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            for name in ("train.jsonl","val.jsonl","tokenizer.json"): (root/name).write_text(name)
            expected={name:p.sha_file(root/name) for name in ("train.jsonl","val.jsonl","tokenizer.json")}
            expected["test.jsonl"]="a"*64
            seen=[];actual=p.sha_file
            def strict(path):
                self.assertNotEqual(Path(path).name,"test.jsonl")
                seen.append(Path(path).name);return actual(path)
            with patch.object(p,"sha_file",strict):
                self.assertEqual(set(p.verified_split(root,expected,"validation")),set(seen))
            with self.assertRaises(FileNotFoundError):p.verified_split(root,expected,"final-test")
            (root/"val.jsonl").write_text("changed")
            with self.assertRaises(ValueError):p.verified_split(root,expected,"validation")
    def test_confirmation_binds_exact_model_and_split(self):
        seal=dict(schema="rtttl-confirmation-selection-v1",protocol_sha256=p.protocol_sha(),
            test_sha256="b"*64,arms={"A":"a"*64},source_commit="1"*40,samplers={"A":["fixed"]},selection_rule="validation-only-frozen-before-final")
        self.assertEqual(p.verify_confirmation_seal(seal,"a"*64,"b"*64,arm_id="A",source_commit="1"*40,sampler="fixed"),p.digest(seal))
        for model,split in (("c"*64,"b"*64),("a"*64,"c"*64)):
            with self.assertRaises(ValueError):p.verify_confirmation_seal(seal,model,split,arm_id="A",source_commit="1"*40,sampler="fixed")
    def test_failure_union_and_missing_not_zero(self):
        expected=[{"id":"a"},{"id":"b"}]
        good=dict(status="measured",valid=True,timed_out=False,degenerate=False,forced_eos=False)
        rows=[dict(id="a",**good),dict(id="b",**good)]
        self.assertEqual(p.summarize(rows,expected)["primary_failure_rate"],0)
        bad=dict(rows[1],degenerate=True,forced_eos=True)
        r=p.summarize([rows[0],bad],expected)
        self.assertEqual(r["failed_observed_attempts"],1)
        self.assertEqual(r["primary_failure_rate"],.5)
        self.assertEqual(r["novelty_checked"],0)
        self.assertIsNone(p.summarize(rows[:1],expected)["primary_failure_rate"])
        self.assertIsNone(p.paired_delta(rows[:1],rows,expected))
        with self.assertRaises(ValueError):p.summarize([rows[0],rows[0]],expected)
        self.assertEqual(p.paired_delta([rows[0],bad],rows,expected)["mean"],.5)
    def test_actual_cli_plan_no_model_and_browser_refusal(self):
        script=ROOT/"scripts/evaluate_protocol.py"
        cmd=[sys.executable,"-B",str(script),"--phase","validation","--suite","shipped","--sampler","guarded"]
        r=subprocess.run(cmd+["--plan"],capture_output=True,text=True,check=True)
        v=json.loads(r.stdout)
        self.assertEqual(v["status"],"plan-only");self.assertTrue(v["browser_execution_required"])
        r=subprocess.run(cmd,capture_output=True,text=True)
        self.assertNotEqual(r.returncode,0);self.assertIn("browser adapter",r.stderr)

if __name__=="__main__":unittest.main()
