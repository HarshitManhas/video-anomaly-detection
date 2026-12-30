"""Generate a static, reproducible Ped2 demo without shipping the camera frames."""
import base64
import io
import json
import shutil
from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED

import numpy as np
from PIL import Image
from detector import (Detector, HISTORY, METHODS, OUT, calibrate, evaluate,
                      load_ped2, resize_clip, train_all)

PUBLIC = Path("public")
PUBLIC.mkdir(exist_ok=True)
train, test, labels = load_ped2()
bundle, history = train_all(train)
detector = Detector(bundle)
thresholds = calibrate(detector, train[14:])
metrics, frames, regions = evaluate(detector, test, labels, thresholds)
print(metrics.to_string(index=False))

def motion_maps(clip):
    """Encode temporal change with a consistent scale across all clips."""
    raw = resize_clip(clip).numpy()[:, 0]
    delta = np.abs(raw[HISTORY:] - raw[HISTORY-2:-2])
    stops = [0, .025, .08, .20, .45]
    colors = np.array([[10,22,30],[17,55,68],[27,144,151],[112,236,199],[255,202,129]])
    for cell in delta:
        rgb = np.stack([np.interp(cell, stops, v) for v in colors.T], axis=-1)
        buffer = io.BytesIO()
        Image.fromarray(rgb.astype('uint8')).save(buffer,'JPEG',quality=86)
        yield base64.b64encode(buffer.getvalue()).decode('ascii')

payload = dict(methods=METHODS, thresholds=thresholds, clips=[],
               metrics=metrics.set_index("model").to_dict("index"))
for i, clip in enumerate(test):
    g = frames[frames['clip']==i+1]
    payload['clips'].append({
        'images':list(motion_maps(clip)),
        'labels':g.label.tolist(),
        'ratios':{m:(g[m]/thresholds[m]).tolist() for m in METHODS},
        'patch':{m:regions[i][m].reshape(len(g),-1).argmax(1).tolist() for m in METHODS}
    })
template = Path('viewer.template.html').read_text()
template = template.replace('/*PAYLOAD*/','window.ped2')
template = template.replace('<script>', '<script src="data.js"></script>\n<script>')
template = template.replace('Compare the forecast with the observed frame. Explore clip 02 for a strong response and clip 12 for a misleading one.', 'The motion map shows changes between frames. Brighter areas mean more movement. Try clip 02, then compare the false alarm in clip 12.')
template = template.replace('Ped2 walkway frame', 'Motion between Ped2 frames')
template = template.replace('Offline learning demo','Motion maps from the UCSD Ped2 benchmark')
template = template.replace('<footer>', """<section style="margin-top:16px">
<h2>Reproduce the experiment</h2>
<p>Each forecast uses six previous frames. The four neural models share a CNN trained on normal footage. Results on this page come from a CPU run during the site build.</p>
<div class="row"><a href="https://github.com/HarshitManhas/video-anomaly-detection">GitHub ↗</a>
<a href="https://colab.research.google.com/github/HarshitManhas/video-anomaly-detection/blob/main/Project_2_Ped2.ipynb">Run in Colab ↗</a>
<a href="frames.csv" download>Frame scores (CSV)</a>
<a href="results.zip" download>Weights and results (ZIP)</a></div>
</section><footer>""")
(PUBLIC/'index.html').write_text(template)
(PUBLIC/'data.js').write_text('window.ped2='+json.dumps(payload,allow_nan=False,separators=(',',':'))+';')
shutil.copy(OUT/'frames.csv',PUBLIC)
shutil.copy(OUT/'metrics.csv',PUBLIC)
with ZipFile(PUBLIC/'results.zip','w',ZIP_DEFLATED) as z:
    for item in ['ped2.pt','thresholds.json','metrics.csv','history.csv','frames.csv']:
        z.write(OUT/item)
print('Exported',len(frames),'scores across',len(test),'clips')
