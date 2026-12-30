"""Frame-level anomaly scoring on UCSD Ped2."""
# %% setup
from pathlib import Path
from collections import defaultdict
import hashlib
import io
import json
import random
import re
import tarfile
from urllib.request import urlretrieve

import numpy as np
import pandas as pd
from PIL import Image
from scipy.io import loadmat
from sklearn.metrics import roc_auc_score, average_precision_score
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader, TensorDataset

DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
HEIGHT, WIDTH, HISTORY, CHANNELS = 64, 96, 6, 16
GRID = (4, 6)
KINDS = ['RNN', 'LSTM', 'Transformer', 'Mamba']
METHODS = ['Motion', 'Persistence'] + KINDS
URL = 'https://huggingface.co/datasets/123zdm/ped2_datasets/resolve/main/ped2.tar.gz'
DIGEST = '5fee2130539942ebf0a948bc3907ffdcb2a51f559dbfeeb6163a990391946042'
OUT = Path('results')
OUT.mkdir(exist_ok=True)

def seed_everything(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

# %% load
def load_ped2(path='ped2.tar.gz'):
    path = Path(path)
    if not path.is_file():
        tmp = path.with_suffix('.part')
        urlretrieve(URL, tmp)
        if hashlib.sha256(tmp.read_bytes()).hexdigest() != DIGEST:
            raise ValueError('Archive differs from the reference download')
        tmp.replace(path)
    assert hashlib.sha256(path.read_bytes()).hexdigest() == DIGEST
    raw = defaultdict(dict)
    with tarfile.open(path, 'r|gz') as archive:
        for entry in archive:
            if not entry.isfile():
                continue
            if entry.name == 'ped2/ped2.mat':
                intervals = loadmat(io.BytesIO(archive.extractfile(entry).read()))['gt'].ravel()
            match = re.fullmatch(r'ped2/(training|testing)/frames/(\d+)/(\d+)\.jpg',entry.name)
            if match:
                split,clip,index = match.groups()
                data = archive.extractfile(entry).read()
                gray = Image.open(io.BytesIO(data)).convert('L')
                raw[split,int(clip)][int(index)] = np.array(gray)
    def collect(split,count):
        clips = []
        for clip in range(1,count+1):
            frames = raw[split,clip]
            assert sorted(frames) == list(range(len(frames))) and len(frames)>HISTORY
            clips.append(np.stack([frames[i] for i in sorted(frames)]))
        return clips
    train,test = collect('training',16),collect('testing',12)
    labels = []
    for clip,interval in zip(test,intervals):
        label = np.zeros(len(clip),dtype=int)
        for start,end in interval.T:
            assert 1 <= start <= end <= len(clip)
            label[int(start)-1:int(end)] = 1
        labels.append(label)
    assert len(labels)==12 and sum(map(len,test))==2010 and sum(map(sum,labels))==1648
    return train,test,labels

def resize_clip(clip):
    x = torch.as_tensor(clip,dtype=torch.float32)[:,None]/255
    return F.interpolate(x,(HEIGHT,WIDTH),mode='area')

def inputs(x,background):
    # The reference background is a single image estimated from fit clips only.
    delta = x - torch.cat([x[:1].repeat(2,1,1,1),x[:-2]])
    return torch.cat([(x-background)*2,delta*5,delta.abs()*5],1).clamp(-2,2)

# %% cnn
class MotionAE(nn.Module):
    def __init__(self):
        super().__init__()
        enc,dec = [],[]
        dims = [3,8,12,16,CHANNELS]
        for a,b in zip(dims,dims[1:]):
            enc += [nn.Conv2d(a,b,4,2,1),nn.LeakyReLU(0.1)]
            dec = [nn.ConvTranspose2d(b,a,4,2,1),nn.LeakyReLU(0.1)] + dec
        self.encoder = nn.Sequential(*enc)
        self.decoder = nn.Sequential(*dec[:-1])

    def forward(self,x):
        return self.decoder(self.encoder(x))

def fit_cnn(frames, epochs=5):
    seed_everything()
    net = MotionAE().to(DEVICE)
    opt = torch.optim.Adam(net.parameters(),lr=0.003)
    for epoch in range(epochs):
        total = 0.
        for batch in DataLoader(frames,batch_size=64,shuffle=True):
            batch = batch.to(DEVICE)
            loss = F.mse_loss(net(batch),batch)
            opt.zero_grad()
            loss.backward()
            opt.step()
            total += loss.item()*len(batch)
        print(f'CNN epoch {epoch+1} | reconstruction MSE {total/len(frames):.5f}',flush=True)
    return net.eval().cpu()

@torch.no_grad()
def encode(net,frames):
    z = torch.cat([net.encoder(b) for b in frames.split(64)])
    return z.permute(0,2,3,1).reshape(len(z),-1,CHANNELS).contiguous()

def sequences(z,stride=1):
    # [time, position, channel] -> [target time, position, history, channel]
    blocks = z.unfold(0,HISTORY+1,stride).transpose(-1,-2)
    return blocks[:,:,:-1], blocks[:,:,-1]

# %% temporal
class MambaBlock(nn.Module):
    def __init__(self, d, n=8):
        super().__init__()
        h = 2*d
        self.norm = nn.LayerNorm(d)
        self.project = nn.Linear(d,2*h)
        self.conv = nn.Conv1d(h,h,4,padding=3,groups=h)
        self.select = nn.Linear(h,2*n+2,bias=False)
        self.step = nn.Linear(2,h)
        nn.init.constant_(self.step.bias,-3.)
        self.logA = nn.Parameter(torch.arange(1,n+1.).log().repeat(h,1))
        self.skip = nn.Parameter(torch.ones(h))
        self.out = nn.Linear(h,d)

    def forward(self,x):
        u, gate = self.project(self.norm(x)).chunk(2,-1)
        u = F.silu(self.conv(u.transpose(1,2))[:,:,:x.size(1)].transpose(1,2))
        n = self.logA.size(1)
        r,b,c = self.select(u).split([2,n,n],-1)
        dt = F.softplus(self.step(r))
        A = -self.logA.exp()
        state = u.new_zeros(len(x),u.size(-1),n)
        outputs = []
        for t in range(x.size(1)):
            delta = dt[:,t,:,None]
            state = (delta*A).exp()*state + delta*u[:,t,:,None]*b[:,t,None,:]
            outputs.append((state*c[:,t,None,:]).sum(-1))
        y = torch.stack(outputs,1) + self.skip*u
        return x + self.out(y*F.silu(gate))

class Forecaster(nn.Module):
    def __init__(self,kind,width=24):
        super().__init__()
        self.kind = kind
        self.inp = nn.Linear(CHANNELS,width)
        if kind in ('RNN','LSTM'):
            self.core = getattr(nn,kind)(width,width,batch_first=True)
        elif kind == 'Transformer':
            self.pos = nn.Parameter(torch.randn(1,HISTORY,width)*0.02)
            self.core = nn.TransformerEncoderLayer(width,4,2*width,0.05,batch_first=True)
        elif kind == 'Mamba':
            self.core = MambaBlock(width,n=4)
        else:
            raise ValueError(kind)
        self.head = nn.Linear(width,CHANNELS)

    def forward(self,x):
        h = self.inp(x)
        if self.kind in ('RNN','LSTM'):
            h,_ = self.core(h)
        elif self.kind == 'Transformer':
            h = self.core(h+self.pos)
        else:
            h = self.core(h)
        return self.head(h[:,-1])

# %% training
def dataset(clips, stride):
    pairs = [sequences(z,stride) for z in clips]
    return TensorDataset(*(torch.cat(part).flatten(0,1) for part in zip(*pairs)))

def fit_forecaster(kind, fit, valid, epochs=5):
    seed_everything()
    model = Forecaster(kind).to(DEVICE)
    opt = torch.optim.AdamW(model.parameters(),lr=0.003)
    loader = DataLoader(fit,512,shuffle=True,generator=torch.Generator().manual_seed(42))
    history,best = [],float('inf')
    for epoch in range(1,epochs+1):
        model.train()
        total = 0.
        for x,y in loader:
            loss = F.mse_loss(model(x.to(DEVICE)),y.to(DEVICE))
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(),1.)
            opt.step()
            total += loss.item()*len(x)
        model.eval()
        with torch.no_grad():
            vx,vy = valid.tensors
            pred = torch.cat([model(b.to(DEVICE)).cpu() for b in vx.split(512)])
            error = F.mse_loss(pred,vy).item()
        history.append([kind,epoch,total/len(fit),error])
        if error < best:
            best = error
            weights = {k:v.detach().cpu().clone() for k,v in model.state_dict().items()}
    model.load_state_dict(weights)
    print(f'{kind:12} | minimum validation MSE {best:.4f}',flush=True)
    return model.eval().cpu(),history

# %% pipeline
def train_all(train):
    frames = [resize_clip(c) for c in train]
    bg = torch.cat(frames[:12])[::5].median(0,keepdim=True).values
    raw = [inputs(c,bg) for c in frames]
    net = fit_cnn(torch.cat(raw[:12]))
    embeddings = [encode(net,c) for c in raw]
    features = torch.cat(embeddings[:12])
    mu = features.mean((0,1))
    sd = features.std((0,1)).clamp_min(0.01)
    z = [(f-mu)/sd for f in embeddings]
    fit = dataset(z[:12],3)
    valid = dataset(z[12:14],1)
    print(len(fit),'training patch sequences |',len(valid),'validation patch sequences')
    models,records = {},[]
    for kind in KINDS:
        models[kind],log = fit_forecaster(kind,fit,valid)
        records.extend(log)
    history = pd.DataFrame(records,columns=['model','epoch','train_mse','val_mse'])
    history.to_csv(OUT/'history.csv',index=False)
    bundle = dict(background=bg,mean=mu,std=sd,cnn=net.state_dict(),
                  models={k:m.state_dict() for k,m in models.items()})
    torch.save(bundle,OUT/'ped2.pt')
    return bundle, history

# %% scoring
class Detector:
    def __init__(self,bundle):
        self.bundle = bundle
        self.net = MotionAE()
        self.net.load_state_dict(bundle['cnn'])
        self.net.eval()
        self.models = {}
        for kind,weights in bundle['models'].items():
            model = Forecaster(kind)
            model.load_state_dict(weights)
            self.models[kind] = model.eval()

    @torch.inference_mode()
    def score(self,clip):
        if len(clip)<=HISTORY:
            raise ValueError('At least seven frames required')
        b = self.bundle
        raw = inputs(resize_clip(clip),b['background'])
        z = (encode(self.net,raw)-b['mean'])/b['std']
        x,target = sequences(z)
        motion = F.avg_pool2d(raw[HISTORY:,2:3],16).flatten(1)
        maps = {'Motion':motion,'Persistence':(x[:,:,-1]-target).square().mean(-1)}
        for kind,model in self.models.items():
            pred = torch.cat([model(batch) for batch in x.flatten(0,1).split(512)])
            maps[kind] = (pred.reshape_as(target)-target).square().mean(-1)
        scores = {}
        for name,values in maps.items():
            peak = values.topk(2,dim=1).values.mean(1).numpy()
            scores[name] = pd.Series(peak).rolling(5,min_periods=1).mean().to_numpy()
        return pd.DataFrame(scores), {k:m.reshape(-1,*GRID).numpy() for k,m in maps.items()}

def calibrate(detector,normal):
    scores = pd.concat([detector.score(c)[0] for c in normal],ignore_index=True)
    thresholds = scores.quantile(.95).to_dict()
    (OUT/'thresholds.json').write_text(json.dumps(thresholds,indent=2))
    return thresholds

# %% evaluation
def evaluate(detector,test,labels,thresholds):
    rows,regions = [],[]
    for i,(clip,truth) in enumerate(zip(test,labels),1):
        scores,maps = detector.score(clip)
        scores.insert(0,'label',truth[HISTORY:])
        scores.insert(0,'frame',np.arange(HISTORY+1,len(clip)+1))
        scores.insert(0,'clip',i)
        rows.append(scores)
        regions.append(maps)
    table = pd.concat(rows,ignore_index=True)
    y = table.label.to_numpy().astype(bool)
    report = []
    for name in METHODS:
        score = table[name].to_numpy()
        flag = score > thresholds[name]
        report.append([name,roc_auc_score(y,score),average_precision_score(y,score),
                       flag[y].mean(),flag[~y].mean(),int(flag[y].sum()),int(flag[~y].sum())])
    metrics = pd.DataFrame(report,columns=['model','AUROC','AP','recall','false_alarm_rate','TP','FP'])
    metrics.to_csv(OUT/'metrics.csv',index=False)
    table.to_csv(OUT/'frames.csv',index=False)
    return metrics,table,regions

def load_detector(folder=OUT):
    folder = Path(folder)
    bundle = torch.load(folder/'ped2.pt',map_location='cpu',weights_only=True)
    return Detector(bundle),json.loads((folder/'thresholds.json').read_text())
