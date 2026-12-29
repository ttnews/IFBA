from pathlib import Path
import numpy as np, zipfile,openpyxl
from scipy.stats import kendalltau, spearmanr
from PIL import Image
c=np.load('common.npz')
assert np.min(1-c['mu']-c['nu'])>0
for fn in Path('Reference').glob('*.xlsx'):
    f=np.load(fn.stem+'.npz')
    with zipfile.ZipFile(fn) as z:
        assert z.testzip()==None
        assert [z.read('xl/worksheets/sheet%d.xml'%i).count(b'<row ') for i in range(1,8)]==[13,10,10001,40001,61,56,10001]
    x=openpyxl.load_workbook(fn,read_only=True)
    vals=np.array(list(x['Predictions'].values)[1:],dtype=float)
    assert np.allclose(vals[:,6:10],f['R'])
    assert np.allclose(vals[:,14:18],c['B'][np.arange(10000),f['sel']])
    assert np.allclose(vals[:,25],f['T'].max(1))
    assert (vals[:,24]<=vals[:,25]+1e-13).all()
    assert np.allclose(vals[8500:,[24,26,27,28]].mean(0),list(x['Summary'].values)[11][3:])
    for r in vals[::127]:
        assert abs(kendalltau(r[6:10],r[14:18]).statistic-r[24])<1e-12
        assert abs(spearmanr(r[6:10],r[14:18]).statistic-r[28])<1e-12
    x.close()
    print(fn,'OK',flush=True)
for fn in Path('Reference').glob('*.png'):Image.open(fn).verify()

