import sys
import unittest
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from benchmark_graphormer_rt import chronological_encoding

class GradientEncodingTests(unittest.TestCase):
    def test_customer_program_matches_author_sorted_algorithm(self):
        p=[{'t [min]':t,'B [%]':b} for t,b in [(0,10),(4,50),(17,95),(25,95),(25.1,10),(30,10)]]
        self.assertEqual(chronological_encoding(p),[0,10,0,10,4,50,17,95])
    def test_wash_does_not_enter_encoded_analytical_segment(self):
        p=[{'t [min]':t,'B [%]':b} for t,b in [(0,5),(20,100),(25,100),(26,5)]]
        self.assertEqual(chronological_encoding(p),[0,5,0,5,20,100,0,0])
    def test_too_many_points_not_silently_truncated(self):
        with self.assertRaises(ValueError):chronological_encoding([{'t [min]':t,'B [%]':b} for t,b in [(0,5),(2,20),(4,50),(8,95)]])

if __name__=='__main__':unittest.main()
