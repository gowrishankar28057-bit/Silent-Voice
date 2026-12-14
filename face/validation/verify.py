from face.models import *
from train_v02 import metrics
import json,numpy as np
torch.set_num_threads(2)
root=Path("legacy_arpt/hybrid_results")
old=json.loads((root/"metrics.json").read_text())
new=json.loads(Path("reports/reproduction/metrics.json").read_text())
assert len(old)==len(new)==3
assert torch.equal(pspi(torch.stack([SCALE*0,SCALE])),torch.tensor([0.,16.]))
for a,b in zip(old,new):
    seed=a["seed"]
    assert seed==b["seed"]
    test=synthetic(16,seed)["test"]
    for k,m in [("gru",GRUBaseline()),("gru_wide",GRUBaseline(67)),("hybrid",Hybrid())]:
        ck=torch.load(root/f"{k}_{seed}.pt",weights_only=True,map_location="cpu")
        assert ck["mode"]=="synthetic" and ck["window"]==16
        m.load_state_dict(ck["state_dict"])
        error=metrics(m,test)["mae"]
        assert abs(error-a["models"][k]["mae"])<1e-5
        print(seed,k,"archived weights MAE",error)
    print(seed,"max absolute metric change",max(abs(val-b["models"][k][metric]) for k,d in a["models"].items() for metric,val in d.items()))
for k in old[0]["models"]:
    print(k,*[np.mean([d["models"][k]["mae"] for d in runs]) for runs in (old,new)])
