import sys
import unittest
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from audit_graphormer_rt import ROOT, probe

class GraphormerProbeTests(unittest.TestCase):
    @unittest.skipUnless(ROOT.exists(),'upstream checkout not installed')
    def test_actual_train_and_eval_encoders(self):
        for path in [ROOT/'examples/property_prediction/RP_training_dataset/RP_loader_train.py', ROOT/'graphormer/evaluate/rp_test/RP_loader_train.py']:
            r=probe(path)
            self.assertTrue(r['all_finite'])
            self.assertTrue(r['salt_5_vs_10_identical'])
            self.assertFalse(r['pH_3_vs_4_identical'])
            self.assertFalse(r['salt_present_vs_absent_identical'])

if __name__=='__main__':unittest.main()
