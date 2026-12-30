"""Score short, silent video segments using the trained Ped2 detectors."""
from detector import HISTORY, METHODS, GRID, load_detector
# %% video
import subprocess
from pathlib import Path
import json
import numpy as np
from PIL import Image, ImageDraw

def read_video(path,limit=600):
    path = str(Path(path).resolve(strict=True))
    info = subprocess.check_output(['ffprobe','-v','error','-select_streams','v:0',
        '-show_entries','stream=avg_frame_rate','-of','json',path])
    num,den = map(float,json.loads(info)['streams'][0]['avg_frame_rate'].split('/'))
    fps = num/den if num and den else 25
    data = subprocess.check_output(['ffmpeg','-nostdin','-loglevel','error','-i',path,
        '-map','0:v:0','-vf','scale=360:240','-frames:v',str(limit),
        '-pix_fmt','gray','-f','rawvideo','-'])
    return np.frombuffer(data,dtype=np.uint8).reshape(-1,240,360).copy(),fps

def write_review(clip,score,maps,thresholds,model,filename,fps=12,labels=None):
    # Mark the strongest current patch. The alert uses five causal scores.
    command = ['ffmpeg','-nostdin','-loglevel','error','-y','-f','rawvideo',
        '-pixel_format','rgb24','-video_size','720x560','-framerate',str(fps),'-i','-',
        '-an','-vcodec','libx264','-crf','19','-pix_fmt','yuv420p','-movflags','+faststart',str(filename)]
    threshold = thresholds[model]
    with subprocess.Popen(command,stdin=subprocess.PIPE) as process:
        for i,frame in enumerate(clip):
            img = Image.new('RGB',(720,560),'#102532')
            img.paste(Image.fromarray(frame).resize((720,480)),(0,0))
            draw = ImageDraw.Draw(img)
            j = i-HISTORY
            status,color = 'WARM-UP','#cee0ef'
            if j>=0:
                ratio = score[model].iloc[j]/threshold
                status = f'{"ALERT" if ratio>1 else "BELOW THRESHOLD"}   {ratio:.2f}x'
                color = '#ff795f' if ratio>1 else '#70e2c8'
                row,col = np.unravel_index(maps[model][j].argmax(),GRID)
                x,y = int(col*120),int(row*120)
                draw.rectangle((x,y,x+119,y+119),outline=color,width=4)
            draw.text((18,490),f'{model}    /    FRAME {i+1:03d}    /    {status}',font_size=22,fill=color)
            note = 'Highest-error cell' if model!='Motion' else 'Strongest motion cell'
            if labels is not None:
                note += '     |     Reference label    '+('anomaly' if labels[i] else 'normal')
            draw.text((18,523),note,font_size=17,fill='white')
            process.stdin.write(img.tobytes())
        process.stdin.close()
        if process.wait():
            raise RuntimeError('Video export failed')

def review(path,detector,thresholds,model='LSTM',prefix='review',limit=600):
    if model not in METHODS or not 7<=limit<=3000:
        raise ValueError('Choose a valid method and a frame limit from 7 to 3000')
    clip,fps = read_video(path,limit)
    scores,maps = detector.score(clip)
    table = scores.copy()
    table.insert(0,'frame',np.arange(HISTORY+1,len(clip)+1))
    table['alert'] = table[model]>thresholds[model]
    table.to_csv(str(prefix)+'.csv',index=False)
    write_review(clip,scores,maps,thresholds,model,str(prefix)+'.mp4',fps)
    print(f'{len(clip)} frames processed | {table.alert.sum()} alerts | {model}')
    return table

# %% cli
if __name__=='__main__':
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('video')
    parser.add_argument('--model',choices=METHODS,default='LSTM')
    parser.add_argument('--prefix',default='review')
    parser.add_argument('--limit',type=int,default=600)
    args = parser.parse_args()
    detector, thresholds = load_detector(Path(__file__).resolve().parent/'results')
    review(args.video,detector,thresholds,args.model,args.prefix,args.limit)
