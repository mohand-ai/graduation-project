import unittest
from unittest.mock import patch
from assistant_engine import answer
from lab_analysis import analyze_lab
from eeg_analysis import analyze_signal
import numpy as np
class AssistantTests(unittest.TestCase):
    def setUp(self):
        t=np.arange(256*20)/256
        _,_,table=analyze_signal(np.array([np.sin(2*np.pi*10*t),np.sin(2*np.pi*20*t)]),256,["Synthetic alpha","Synthetic beta"])
        self.r={"Depression model":{"model":"demo","score":.251261,"threshold":.07376},"Laboratory":{"Vitamin D":analyze_lab("Vitamin D",12,"ng/mL",30,100)},"EEG":{"synthetic":True,"sampling_hz":256,"bands":table.to_dict("records")}}
    @patch("assistant_engine.urlopen",side_effect=AssertionError("Result route must not call LLM"))
    def test_results(self,m):
        p=answer("Explain my depression prediction results, including the model score, threshold, and limitations.",self.r)
        self.assertIn("0.251261",p);self.assertIn("0.073760",p);self.assertIn("positive",p)
        l=answer("Explain my vitamin D laboratory result, including its value, reference range, and possible relationship with depressive symptoms.",self.r)
        self.assertIn("12 ng/mL",l);self.assertIn("Below range",l);self.assertNotIn("0.251261",l)
        e=answer("Explain my EEG analysis results and identify the dominant frequency bands in each channel.",self.r)
        self.assertIn("**Alpha**",e);self.assertIn("**Beta**",e);self.assertIn("synthetic",e)
        self.assertIn("No depression prediction",answer("Can you explain my depression prediction?",{}))
        self.assertIn("no combined clinical risk score",answer("Summarize all my results",self.r))
    @patch("assistant_engine.urlopen",side_effect=OSError("offline"))
    def test_fallback(self,m):
        self.assertIn("Offline reference notes",answer("What is depression and how is it related to sleep?",{}))
