import unittest
from prediction import predict
from assistant_engine import retrieve,answer
from reporting import make_report
class Integration(unittest.TestCase):
    def test_prediction(self):
        r=predict({"Age":40,"Gender":1})
        self.assertTrue(0<=r["score"]<=1)
    def test_retrieval(self):
        self.assertTrue(any(d["id"]=="K3" for d in retrieve("EEG spectral power")))
        self.assertIn("Offline",answer("EEG",{},use_local=False))
    def test_pdf(self):
        self.assertTrue(make_report({"demo":{"score":0.1}}).startswith(b"%PDF"))
if __name__=="__main__": unittest.main()
