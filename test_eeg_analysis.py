import unittest
import numpy as np
from eeg_analysis import analyze_signal

class EEGTests(unittest.TestCase):
    def test_known_frequencies(self):
        t=np.arange(256*8)/256
        data=np.array([np.sin(2*np.pi*10*t),np.sin(2*np.pi*20*t)])
        _,_,table=analyze_signal(data,256,["A","B"])
        for name,band in [("A","Alpha"),("B","Beta")]:
            rows=table[table.Channel==name]
            self.assertEqual(rows.loc[rows.Power_V2.idxmax(),"Band"],band)
            self.assertGreater(rows.Relative_Percent.max(),99)
            self.assertAlmostEqual(rows.Relative_Percent.sum(),100)
    def test_short(self):
        with self.assertRaises(ValueError):
            analyze_signal(np.zeros(20),256)
    def test_zero(self):
        _,_,table=analyze_signal(np.zeros(2048),256)
        self.assertTrue(table.Relative_Percent.isna().all())
