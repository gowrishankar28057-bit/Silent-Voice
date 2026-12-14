from pathlib import Path
import csv,json
import sys
p=Path("reports/compute") / ("large" if "--large" in sys.argv else ".")
cpu=json.loads((p/"cpu.json").read_text())["results"]
gpu=json.loads((p/"cuda.json").read_text())["results"] if (p/"cuda.json").exists() else {}
with (p/"comparison.csv").open("w",newline="") as stream:
    w=csv.writer(stream)
    w.writerow(["model","batch","CPU_single_ms","GPU_single_ms","CPU_infer_per_s","GPU_infer_per_s","CPU_train_per_s","GPU_train_per_s","GPU_train_speedup","GPU_peak_tensor_MiB","max_output_delta"])
    for k,c in cpu.items():
        g=gpu.get(k,{})
        speed=g["train_per_s"]/c["train_per_s"] if "train_per_s" in g else None
        values=[c["ms_one"],g.get("ms_one"),c["inference_per_s"],g.get("inference_per_s"),c.get("train_per_s"),g.get("train_per_s"),speed,g.get("peak_allocated_MiB"),g.get("max_diff")]
        w.writerow([k,c["batch"],*[f"{v:.6g}" if v!=None else "" for v in values]])
