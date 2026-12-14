import os
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG",":4096:8")
import torch

def resolve(device):
    if device=="auto": device="cuda" if torch.cuda.is_available() else "cpu"
    if device=="cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable. Use .venv-gpu or --device cpu")
    return device

def options(parser):
    parser.add_argument("--device",choices=["auto","cpu","cuda"],default="auto")
    parser.add_argument("--batch",type=int,choices=[32,64,128,256],default=32)
    args=parser.parse_args()
    args.device=resolve(args.device)
    return args
