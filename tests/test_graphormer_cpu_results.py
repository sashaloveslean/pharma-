"""Checks the saved CPU smoke test, not model generalization."""
import csv
import math
from pathlib import Path
import unittest

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'reports/graphormer_rt_cpu'

@unittest.skipUnless((OUT/'smoke_predictions_minutes.csv').exists(),'Run CPU smoke test first')
class CpuResultsTests(unittest.TestCase):
    def test_all_inputs_preserved_and_units_minutes(self):
        inputs=list(csv.reader((OUT/'smoke_input.csv').read_text().splitlines()))
        results=list(csv.DictReader((OUT/'smoke_predictions_minutes.csv').read_text().splitlines()))
        self.assertEqual(len(inputs),len(results))
        expected={(r[0],r[1]):float(r[2]) for r in inputs}
        self.assertEqual(set(expected),{(r['Method'],r['SMILES']) for r in results})
        for r in results:
            self.assertAlmostEqual(expected[r['Method'],r['SMILES']],float(r['True RT']),places=5)
            self.assertTrue(math.isfinite(float(r['Predicted RT'])))
            self.assertTrue(math.isfinite(float(r['STD'])))

if __name__=='__main__':unittest.main()
