"""Research baseline: clip-level facial expression PSPI regression, not a pain diagnosis.
CSV columns: subject, clip_dir, pspi, split. Each clip_dir holds ordered, cropped face frames.
pspi is the mean annotated frame PSPI over the clip. Splits: train,val,test; subjects disjoint.

Scale (dev/three-modality, Phase 1): output is PSPI on the 0-16 contract
(face.pspi_contract.PSPI_MAX), matching the rest of the Face stack. This head
historically emitted 0-15; `output_scale` and `scale_version` are now written into
the checkpoint so a 0-15 legacy weight is converted with face.pspi_contract.
rescale_legacy, never reinterpreted silently.
"""
import argparse, csv, random
from pathlib import Path
import torch
from torch import nn
from torch.utils.data import Dataset, DataLoader
from torchvision import models, transforms
from PIL import Image

try:  # versioned 0-16 PSPI contract; fallback keeps this script runnable standalone
    from face.pspi_contract import PSPI_MAX, PSPI_SCALE_VERSION
except Exception:
    PSPI_MAX, PSPI_SCALE_VERSION = 16.0, "pspi-0to16-v1"

class FaceModel(nn.Module):
    def __init__(self, pretrained=True, output_scale=PSPI_MAX):
        super().__init__()
        self.output_scale = float(output_scale)  # 0-16 contract; pass 15 only for legacy weights
        self.encoder = models.resnet18(weights=models.ResNet18_Weights.DEFAULT if pretrained else None)
        self.encoder.fc = nn.Identity()
        self.encoder.requires_grad_(False)
        self.temporal = nn.LSTM(512, 128, batch_first=True)
        self.head = nn.Linear(128, 1)
    def forward(self, x):
        b,t,c,h,w = x.shape
        self.encoder.eval()
        with torch.no_grad():
            z = self.encoder(x.reshape(b*t,c,h,w)).reshape(b,t,512)
        z,_ = self.temporal(z)
        return self.output_scale * torch.sigmoid(self.head(z.mean(dim=1))).squeeze(-1)

transform = transforms.Compose([transforms.Resize((224,224)),transforms.ToTensor(),
    transforms.Normalize([.485,.456,.406],[.229,.224,.225])])

class Clips(Dataset):
    def __init__(self, rows, root, frames):
        self.rows, self.root, self.frames = rows, root, frames
    def __len__(self): return len(self.rows)
    def __getitem__(self,i):
        r = self.rows[i]
        files = sorted(p for p in (self.root/r['clip_dir']).iterdir() if p.suffix.lower() in {'.png','.jpg','.jpeg'})
        if not files: raise ValueError(f"No images: {r['clip_dir']}")
        indices = torch.linspace(0,len(files)-1,self.frames).round().long().tolist()
        images = []
        for j in indices:
            with Image.open(files[j]) as im: images.append(transform(im.convert('RGB')))
        return torch.stack(images), torch.tensor(float(r['pspi']),dtype=torch.float32)

def read_manifest(path):
    with path.open(newline='',encoding='utf-8-sig') as f: rows = list(csv.DictReader(f))
    splits = {s:[] for s in ('train','val','test')}
    subjects, clips = {}, set()
    for r in rows:
        s = r['split'].strip().lower(); person = r['subject'].strip()
        if s not in splits or not person or not 0 <= float(r['pspi']) <= PSPI_MAX: raise ValueError(f'Invalid row: {r}')
        if person in subjects and subjects[person]!=s: raise ValueError(f'Subject leakage: {person}')
        subjects[person]=s
        clip = (path.parent/r['clip_dir']).resolve()
        if clip in clips: raise ValueError(f'Duplicate clip: {clip}')
        clips.add(clip); splits[s].append(r)
    if any(not v for v in splits.values()): raise ValueError('All three splits must contain clips from distinct subjects.')
    return splits

def epoch(model, loader, device, optimizer=None):
    model.train(optimizer is not None)
    mse, mae, count = 0.,0.,0
    for x,y in loader:
        x,y=x.to(device),y.to(device)
        with torch.set_grad_enabled(optimizer is not None):
            pred=model(x); loss=nn.functional.mse_loss(pred,y)
            if optimizer is not None:
                optimizer.zero_grad(); loss.backward(); optimizer.step()
        mse+=loss.item()*len(y); mae+=(pred.detach()-y).abs().sum().item(); count+=len(y)
    return mse/count,mae/count

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--manifest',type=Path); p.add_argument('--epochs',type=int,default=10)
    p.add_argument('--batch-size',type=int,default=4); p.add_argument('--frames',type=int,default=8)
    p.add_argument('--output',type=Path,default=Path('face_model.pt'))
    p.add_argument('--smoke-test',action='store_true'); args=p.parse_args()
    random.seed(42); torch.manual_seed(42)
    device=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    if args.smoke_test:
        torch.set_num_threads(2)
        model=FaceModel(pretrained=False).to(device)
        opt=torch.optim.AdamW(model.temporal.parameters(),lr=.001)
        x=torch.rand(2,2,3,64,64,device=device); y=torch.tensor([0.,6.],device=device)
        pred=model(x); loss=nn.functional.mse_loss(pred,y); opt.zero_grad(); loss.backward(); opt.step()
        assert pred.shape==(2,) and torch.isfinite(loss) and model.temporal.weight_ih_l0.grad is not None
        print('PASS: forward, backward and optimizer step on random synthetic tensors. No clinical training.')
        return
    if args.manifest is None: p.error('--manifest required unless --smoke-test is set')
    if min(args.epochs,args.batch_size,args.frames)<1: p.error('epochs, batch size and frames must be positive')
    splits=read_manifest(args.manifest)
    loaders={s:DataLoader(Clips(r,args.manifest.parent,args.frames),batch_size=args.batch_size,shuffle=s=='train') for s,r in splits.items()}
    model=FaceModel().to(device)
    opt=torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],lr=.001)
    best=float('inf'); args.output.parent.mkdir(parents=True,exist_ok=True)
    for i in range(args.epochs):
        tr,_=epoch(model,loaders['train'],device,opt); va,mae=epoch(model,loaders['val'],device)
        print(f'Epoch {i+1}: train MSE={tr:.4f}, val MSE={va:.4f}, val MAE={mae:.4f}')
        if va<best:
            best=va; torch.save({'state_dict':model.state_dict(),'frames':args.frames,'target':'clip_mean_PSPI','output_scale':model.output_scale,'scale_version':PSPI_SCALE_VERSION},args.output)
    model.load_state_dict(torch.load(args.output,map_location=device,weights_only=True)['state_dict'])
    mse,mae=epoch(model,loaders['test'],device)
    baseline=sum(float(r['pspi']) for r in splits['train'])/len(splits['train'])
    base_mae=sum(abs(float(r['pspi'])-baseline) for r in splits['test'])/len(splits['test'])
    print(f'Held-out test: MAE={mae:.4f}, RMSE={mse**.5:.4f}, train-mean baseline MAE={base_mae:.4f}')

if __name__=='__main__': main()
