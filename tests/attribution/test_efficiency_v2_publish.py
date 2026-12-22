"""Synthetic-only linkage from production ledger structure to audited SVGs."""
import copy
import json
from pathlib import Path
import tempfile
import unittest
from xml.etree import ElementTree

from tools.attribution import efficiency_v2_publish as p


def raw_shapes():
    bank, diag, warm = {}, {}, {}
    for ci, c in enumerate(p.CATEGORIES):
        bank[c], diag[c], warm[c] = {}, {}, {}
        for mi, m in enumerate(p.METHODS):
            bank[c][m] = dict(bank_seconds=42 + ci + mi, bank_bytes=1024, bank_reads=2160,
                              bank_encoded=p.BUDGET[m]*18,bank_batches=108,files=1,
                              bank_digests=[["00-0.npy", "a"*64]], peak_host_rss=50,
                              allocated=100, reserved=200, design_seconds=0.0, gamma_seconds=None)
            segments = dict(io=.21,preprocess=.31,transfer=.07,encode=.55,reference=.29,
                            match=.27,fusion=.03)
            if m == 'P':
                segments['sort'] = .09
            diag[c][m] = dict(segments=segments, diagnostic_wall=sum(segments.values())+.04,
                              unassigned=.04,budget={"fixture": True})
            warm[c][m] = {"seconds":2+mi,"budget":{"fixture":True}}
        bank[c]['P'] = dict(bank[c]['B'], shared_with='B')
        bank[c]['C20'].update(design_seconds=5.5,fit_design=dict(seconds=5.5,gamma_seconds_shared=1.25))
    return bank, diag, warm


class PublicationTests(unittest.TestCase):
    def test_charges_do_not_double_count(self):
        b,_,_ = raw_shapes()
        c = p.normalize_costs(b)
        c20 = c['Bird']['C20']
        self.assertEqual(c20['gamma_seconds'], {'status':'included','in':'design_seconds'})
        self.assertEqual(c20['design_seconds'], 5.5)
        self.assertIsNone(c['Bird']['B40']['gamma_seconds'])
        self.assertEqual(c['Bird']['B']['bank_seconds'],c['Bird']['P']['bank_seconds'])
        self.assertIsNone(c['Bird']['shared']['bp_gamma'])
        self.assertEqual(p.frozen_configuration_only(c)['Bird']['C20']['design_seconds'],p.NA)
        b['Bird']['C20']['gamma_seconds']=2.5
        with self.assertRaisesRegex(ValueError,'overlaps'):
            p.normalize_costs(b)

    def test_mismatched_shared_bank_and_bad_budget_fail(self):
        b,_,_ = raw_shapes()
        bad = copy.deepcopy(b)
        bad['Bird']['P']['bank_digests'] = [["00-0.npy", "b"*64]]
        with self.assertRaisesRegex(ValueError,'not bound'):
            p.normalize_costs(bad)
        b['Bird']['A']['bank_encoded'] += 1
        with self.assertRaisesRegex(ValueError,'bank image counts'):
            p.normalize_costs(b)

    def test_measured_stage_only_no_legacy_proportions(self):
        _, d, _ = raw_shapes()
        observed=p.normalize_diagnostics(d)['Bird']['A']
        self.assertEqual(observed['preprocess'],.31)
        self.assertEqual(observed['encode'],.55)
        self.assertNotIn('sort',observed)
        d['Bird']['A']['segments'].pop('encode')
        d['Bird']['A']['segments']['preprocess_transfer_encode']=.55
        with self.assertRaisesRegex(ValueError,'legacy combined timing'):
            p.normalize_diagnostics(d)

    def test_independent_audit_to_amortization_and_three_svgs(self):
        from tools.attribution.efficiency_v2_audit import synthetic_fixture
        repo=Path.cwd()
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            raw=root/'synthetic_raw'
            raw.mkdir()
            synthetic_fixture(repo,raw)
            bank, diag, warm = raw_shapes()
            bindings = json.loads((raw/'bank-bindings.json').read_text())
            for c in p.CATEGORIES:
                for m in p.METHODS:
                    reg = bindings[c][m]
                    bank[c][m].update(bank_bytes=sum(r['bytes'] for r in reg),files=len(reg),
                                     bank_digests=[[f"{r['view']:02d}-{r['phase']}.npy",r['sha256']] for r in reg])
            for n,v in zip(("costs.json","diagnostics.json","warmups.json"),(bank,diag,warm)):
                (raw/n).write_text(json.dumps(v),encoding='utf-8')
            dest=root/'synthetic_artifacts'
            result=p.publish(repo,raw,dest)
            self.assertEqual(len(list(dest.glob('*.svg'))),3)
            for svg in dest.glob('*.svg'):
                self.assertTrue(ElementTree.parse(svg).getroot().tag.endswith('svg'))
            audit=json.loads((dest/'independent-audit.json').read_text())
            self.assertEqual(audit['schedule_rows_verified'],1475)
            amor=json.loads((dest/'amortization.json').read_text())['by_category']['Bird']
            self.assertEqual(amor['methods']['C20']['setup_seconds'],50.5)
            self.assertEqual(amor['methods']['B40']['setup_status'],'unknown')
            self.assertEqual(amor['c20_vs_b40']['status'],'unknown_setup')
            frozen=json.loads((dest/'amortization-frozen-configuration.json').read_text())
            self.assertEqual(frozen['by_category']['Bird']['methods']['C20']['setup_seconds'],45)
            historical=json.loads((dest/'historical-ap.json').read_text())
            self.assertAlmostEqual(historical['macro_pixel_ap_percent']['C20'],15.92735,5)
            self.assertEqual(len(result['input_sha256']),8)
            with self.assertRaisesRegex(ValueError,'refuse to overwrite'):
                p.publish(repo,raw,dest)
            (raw/'latency.csv').write_text('corrupted',encoding='utf-8')
            failed=root/'no-artifact'
            with self.assertRaises(ValueError):
                p.publish(repo,raw,failed)
            self.assertFalse(failed.exists())


if __name__=='__main__':
    unittest.main()
