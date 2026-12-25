import unittest
from lab_analysis import analyze_lab, analyze_panel, TESTS

class LabTests(unittest.TestCase):
    def test_all_tests(self):
        for name in TESTS:
            for value, expected in [(1,"Below range"),(2,"Within range"),(3,"Within range"),(4,"Above range")]:
                self.assertEqual(analyze_lab(name,value,"example unit",2,3)["status"],expected)
    def test_invalid(self):
        for args in [("TSH",1,"",0,2),("TSH",1,"x",3,2),("TSH",float("nan"),"x",0,2),("unknown",1,"x",0,2)]:
            with self.assertRaises(ValueError):
                analyze_lab(*args)
    def test_empty(self):
        self.assertEqual(analyze_panel([]),[])
if __name__ == "__main__":
    unittest.main()
