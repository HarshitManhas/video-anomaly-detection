"""Build an offline educational review page. Run after train.py."""
from detector import *
from predict import write_review
import base64

def make_viewer():
    _,test,labels=load_ped2()
    detector,thresholds=load_detector()
    metadata = {'methods':METHODS,'thresholds':thresholds,'clips':[],
                'metrics':pd.read_csv(OUT/'metrics.csv').set_index('model').to_dict('index')}
    for i,clip in enumerate(test):
        scores,maps=detector.score(clip)
        frames=[]
        for image in clip[HISTORY:]:
            buf=io.BytesIO()
            Image.fromarray(image).resize((288,192)).save(buf,'JPEG',quality=65,optimize=True)
            frames.append(base64.b64encode(buf.getvalue()).decode('ascii'))
        metadata['clips'].append({
            'images':frames, 'labels':labels[i][HISTORY:].tolist(),
            'ratios':{k:(scores[k]/thresholds[k]).round(7).tolist() for k in METHODS},
            'patch':{k:maps[k].reshape(len(frames),-1).argmax(1).tolist() for k in METHODS}})
        if i==1:
            write_review(clip,scores,maps,thresholds,'Mamba',OUT/'example.mp4',labels=labels[i])
        print(i+1,flush=True)
    template=Path('viewer.template.html').read_text()
    Path('Ped2_explorer.html').write_text(template.replace('/*PAYLOAD*/',json.dumps(metadata,separators=(',',':'))))

if __name__=='__main__':
    make_viewer()
