import torch
from torch import nn

class MotionNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder = nn.Sequential(nn.Linear(99,64),nn.LayerNorm(64),nn.ReLU(),nn.Dropout(.15))
        self.temporal = nn.LSTM(64,64,num_layers=2,dropout=.2,batch_first=True)
        self.head = nn.Linear(64,4)
    def forward(self,x):
        x,_ = self.temporal(self.encoder(x))
        return self.head(x[:,-1])
