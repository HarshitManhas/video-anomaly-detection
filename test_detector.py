import unittest
from detector import (HISTORY, METHODS, OUT, GRID, load_detector, sequences, load_ped2,
                      np, pd, torch, roc_auc_score, average_precision_score,Path)

class Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.detector,cls.th = load_detector()
        cls.table = pd.read_csv(OUT/'frames.csv')

    def test_target_alignment(self):
        seq = torch.arange(10).reshape(10,1,1)
        a,b = sequences(seq)
        self.assertEqual(a[0].flatten().tolist(),list(range(HISTORY)))
        self.assertEqual(b.flatten().tolist(),list(range(HISTORY,10)))

    def test_no_future_input(self):
        clip=np.random.default_rng(9).integers(0,256,(18,60,90),dtype=np.uint8)
        a,_ = self.detector.score(clip)
        short,maps = self.detector.score(clip[:13])
        self.assertEqual(maps['RNN'].shape,(13-HISTORY,*GRID))
        np.testing.assert_allclose(a.iloc[:len(short)],short,rtol=1e-4,atol=1e-5)

    def test_short_clip(self):
        with self.assertRaises(ValueError):
            self.detector.score(np.zeros((HISTORY,60,90),dtype=np.uint8))

    def test_metrics(self):
        data = self.table
        self.assertEqual(len(data),1938)
        self.assertTrue((data.groupby('clip').frame.min()==7).all())
        self.assertEqual(data.label.sum(),1606)
        ref = pd.read_csv(OUT/'metrics.csv').set_index('model')
        y = data.label.astype(bool)
        for k in METHODS:
            alarms = data[k]>self.th[k]
            np.testing.assert_allclose([roc_auc_score(y,data[k]),average_precision_score(y,data[k]),
              alarms[y].mean(),alarms[~y].mean(),alarms[y].sum(),alarms[~y].sum()],ref.loc[k])

    @unittest.skipUnless(Path('ped2.tar.gz').is_file(),'Run train.py or download the archive first')
    def test_replay(self):
        _,test,labels = load_ped2()
        for i,clip in enumerate(test,1):
            a,_ = self.detector.score(clip)
            ref = self.table[self.table['clip']==i]
            np.testing.assert_array_equal(labels[i-1][HISTORY:],ref.label)
            np.testing.assert_allclose(a,ref[METHODS],rtol=1e-4,atol=1e-5)

if __name__=='__main__':
    unittest.main()
