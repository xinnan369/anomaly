import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from tools.attribution import efficiency_v2_audit as audit


class ObservedBudgetTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.repo = Path(__file__).resolve().parents[2]
        cls.tmp = TemporaryDirectory()
        cls.addClassCleanup(cls.tmp.cleanup)
        cls.directory = Path(cls.tmp.name)
        audit.synthetic_fixture(cls.repo,cls.directory)
        cls.report = audit.audit(cls.repo,cls.directory)
        cls.method = next(audit.v1.position_sequence())[-1]
        cls.plans, cls.gamma = audit.v1.read_plan(cls.repo), audit.read_gamma(cls.repo)
        cls.expected = audit.plan_trace(cls.plans,"Bird",cls.method)

    def load(self, filename):
        return json.loads((self.directory/filename).read_text(encoding="utf-8"))

    def test_complete_fixture(self):
        self.assertEqual(self.report["schedule_rows_verified"],1475)
        self.assertEqual(self.report["deployment_banks_verified"],50)
        self.assertEqual(self.report["status"],"PASS")
        self.assertGreater(self.report["paired_statistics"]["saving_pct_c20_vs_b40"],30)

    def test_wrong_lamp_and_phase_at_same_encoded_shape(self):
        bank = self.load("bank-bindings.json")["Bird"][self.method]
        for index in (1,2):
            row = self.load("budgets.json")["Bird"][0]
            row["encode_batches"][0][0][index] += 1
            with self.assertRaisesRegex(ValueError,"encode_batches mismatch"):
                audit.check_trace(row,self.expected,bank)

    def test_match_and_library_trace_are_checked_separately(self):
        bank = self.load("bank-bindings.json")["Bird"][self.method]
        for field in ("match_keys","reference_keys"):
            row = self.load("budgets.json")["Bird"][0]
            row[field][0][2][0] += 1
            with self.assertRaisesRegex(ValueError,field+" mismatch"):
                audit.check_trace(row,self.expected,bank)

    def test_same_shape_reference_substitution_fails(self):
        bank = self.load("bank-bindings.json")["Bird"][self.method]
        row = self.load("budgets.json")["Bird"][0]
        self.assertNotEqual(row["reference_blob_sha256"][0],"f"*64)
        row["reference_blob_sha256"][0] = "f" * 64
        with self.assertRaisesRegex(ValueError,"reference bank substitution"):
            audit.check_trace(row,self.expected,bank)

    def test_replaced_deploy_bank_fails_gate_binding_before_reading_rows(self):
        bindings = self.load("bank-bindings.json")
        gate = self.load("bank-gate-bindings.json")
        bindings["Bird"]["A"][0]["sha256"] = "e"*64
        with self.assertRaisesRegex(ValueError,"differs from validated gate"):
            audit.check_tables([],{},bindings,gate,self.plans,self.gamma)

    def test_swapped_gamma_or_non_integer_key_fails(self):
        for field,bad in (("gamma",5),("phase",False)):
            bindings = self.load("bank-bindings.json")
            bindings["Bird"]["A"][0][field] = bad
            with self.assertRaises(ValueError):
                audit.check_binding_table(bindings,self.plans,self.gamma)


if __name__ == "__main__":
    unittest.main()
