from pathlib import Path
import argparse, random
import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset
from sklearn.metrics import classification_report
from network import MotionNet

ROOT=Path(__file__).resolve().parent
LABELS=('still','repositioning','repeated_movement','guarding_like')

def main():
    p=argparse.ArgumentParser(); p.add_argument('--epochs',type=int,default=25); a=p.parse_args()
    torch.manual_seed(42); np.random.seed(42)
    subjects=sorted([d for d in (ROOT/'data').glob('*') if d.is_dir()])
    if len(subjects)<5: raise SystemExit('Collect at least 5 distinct consenting volunteers with all four labels; 10+ recommended.')
    random.Random(42).shuffle(subjects)
    n=max(1,len(subjects)//5); splits=[subjects[2*n:],subjects[:n],subjects[n:2*n]]
    def load(group):
        xs=[]; ys=[]
        for subject in group:
            for i,label in enumerate(LABELS):
                files=sorted((subject/label).glob('*.npy'))
                if not files: raise ValueError(f'Missing {subject.name}/{label}')
                for file in files:
                    x=np.load(file,allow_pickle=False)
                    if x.shape!=(30,99) or not np.isfinite(x).all(): raise ValueError(str(file))
                    xs.append(x); ys.append(i)
        return TensorDataset(torch.tensor(np.stack(xs),dtype=torch.float32),torch.tensor(ys,dtype=torch.long))
    train,val,test=map(load,splits)
    print('Subject split:',[[s.name for s in group] for group in splits])
    device='cuda' if torch.cuda.is_available() else 'cpu'
    net=MotionNet().to(device); opt=torch.optim.AdamW(net.parameters(),lr=.001); loss_fn=nn.CrossEntropyLoss()
    def evaluate(ds):
        net.eval(); pred=[]; true=[]; total=0
        with torch.no_grad():
            for x,y in DataLoader(ds,batch_size=32):
                z=net(x.to(device)); total+=loss_fn(z,y.to(device)).item()*len(y); pred.extend(z.argmax(1).cpu().tolist()); true.extend(y.tolist())
        return total/len(ds),true,pred
    best=float('inf'); path=ROOT/'models'/'motion.pt'; path.parent.mkdir(exist_ok=True)
    for epoch in range(a.epochs):
        net.train()
        for x,y in DataLoader(train,batch_size=16,shuffle=True):
            opt.zero_grad(); loss=loss_fn(net(x.to(device)),y.to(device)); loss.backward(); opt.step()
        v,_,_=evaluate(val); print(f'Epoch {epoch+1}: validation loss={v:.4f}')
        if v<best:
            best=v; torch.save({'state':net.state_dict(),'labels':list(LABELS)},path)
    net.load_state_dict(torch.load(path,map_location=device,weights_only=True)['state'])
    _,y,pred=evaluate(test); print('Held-out volunteer results:'); print(classification_report(y,pred,labels=list(range(4)),target_names=LABELS,zero_division=0))

if __name__=='__main__': main()
