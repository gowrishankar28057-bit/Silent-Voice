"""Train and export the synthetic-window detector. PyTorch is needed only here."""

import argparse
import json
import math
import random
from pathlib import Path

import torch
from torch import nn

if __package__:
    from .virtual_model import MODEL_PATH, WINDOW_SIZE, amplify, burst, predict
else:
    from virtual_model import MODEL_PATH, WINDOW_SIZE, amplify, burst, predict


class VirtualSignalCNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv1 = nn.Conv1d(1, 6, 7)
        self.conv2 = nn.Conv1d(6, 6, 5)
        self.head = nn.Linear(12, 1)

    def forward(self, waveforms):
        hidden = self.conv2(self.conv1(waveforms.unsqueeze(1)).relu()).relu()
        features = torch.cat((hidden.amax(dim=2), hidden.mean(dim=2)), dim=1)
        return self.head(features).squeeze(1)


def make_split(count, seed, shifted=False):
    rng = random.Random(seed)
    waveforms = []
    labels = []
    for example in range(count):
        label = example % 2
        center = rng.uniform(18, 45)
        amplitude = rng.uniform(0.12, 0.32)
        width = rng.uniform(5, 11)
        period = rng.uniform(6, 12 if shifted else 10)
        phase = rng.uniform(-math.pi, math.pi)
        drift = rng.uniform(-0.055, 0.055)
        noise = rng.uniform(0.005, 0.035 if shifted else 0.022)
        interference = rng.uniform(0, 0.035)
        interference_phase = rng.uniform(-math.pi, math.pi)
        artifact_center = rng.uniform(8, 54)
        artifact_width = rng.uniform(0.5, 1.8)
        # Include short transients with peaks overlapping the target burst.
        artifact = rng.choice([0.0, 0.0, rng.uniform(-0.45, 0.45)])
        waveform = []
        for index in range(WINDOW_SIZE):
            sample = drift * (2 * index / (WINDOW_SIZE - 1) - 1)
            sample += rng.gauss(0, noise)
            sample += interference * math.sin(index / 1.9 + interference_phase)
            sample += artifact * math.exp(-((index - artifact_center) / artifact_width) ** 2)
            if label:
                sample += burst(index, center, amplitude, width, period, phase)
            waveform.append(sample)
        waveforms.append(amplify(waveform))
        labels.append(label)
    return torch.tensor(waveforms), torch.tensor(labels, dtype=torch.float32)


def confusion(predicted, labels):
    positive = labels.bool()
    return dict(
        tp=int((predicted & positive).sum()),
        tn=int((~predicted & ~positive).sum()),
        fp=int((predicted & ~positive).sum()),
        fn=int((~predicted & positive).sum()),
    )


def train(output, epochs):
    torch.set_num_threads(1)
    torch.manual_seed(63)
    torch.use_deterministic_algorithms(True)
    x, y = make_split(12_000, 63)
    val_x, val_y = make_split(2_000, 907)
    model = VirtualSignalCNN()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.003)
    loss_function = nn.BCEWithLogitsLoss()
    best_loss = math.inf
    saved = None
    for epoch in range(1, epochs + 1):
        model.train()
        for batch in torch.randperm(len(x)).split(128):
            optimizer.zero_grad()
            loss = loss_function(model(x[batch]), y[batch])
            loss.backward()
            optimizer.step()

        model.eval()
        with torch.no_grad():
            loss = loss_function(model(val_x), val_y).item()
        if loss < best_loss:
            best_loss = loss
            saved = {key: values.tolist() for key, values in model.state_dict().items()}
        print(f"Epoch {epoch:2d}  validation loss {loss:.5f}", flush=True)

    checkpoint = {
        "id": "neurotwin-synthetic-cnn-v1",
        "cutoff": 0.5,
        **saved,
    }
    model.load_state_dict({key: torch.tensor(values) for key, values in saved.items()})
    for name, seed, shifted in [("held-out", 2833, False), ("shifted", 4801, True)]:
        test_x, test_y = make_split(3_000, seed, shifted=shifted)
        with torch.no_grad():
            scores = model(test_x).sigmoid()
        print(name, "CNN", confusion(scores >= checkpoint["cutoff"], test_y))
        print(name, "peak rule", confusion(test_x.abs().amax(dim=1) >= 0.45, test_y))
        exported = [predict(row.tolist(), checkpoint) for row in test_x[:100]]
        max_error = max(abs(a - b) for a, b in zip(exported, scores[:100].tolist()))
        assert max_error < 1e-5, f"Exported model differs by {max_error}"
    output.write_text(json.dumps(checkpoint, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=MODEL_PATH)
    parser.add_argument("--epochs", type=int, default=18)
    args = parser.parse_args()
    if args.epochs < 1:
        parser.error("--epochs must be positive")
    train(args.output, args.epochs)
