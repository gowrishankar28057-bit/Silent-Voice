"""Train NSTF-Net on synthetic replay windows with separate validation and tests."""

import argparse
from pathlib import Path

import torch
from torch import nn

if __package__:
    from .nstf_model import NSTFNet
    from .spinal_replay import CHANNELS, SAMPLES, SCHEMA
else:
    from nstf_model import NSTFNet
    from spinal_replay import CHANNELS, SAMPLES, SCHEMA


DEFAULT_CHECKPOINT = Path("local_data/nstf-synthetic.pt")
CHECKPOINT_VERSION = "nstf-synthetic-v1"


def make_split(count, seed, shifted=False):
    rng = torch.Generator().manual_seed(seed)
    time = torch.arange(SAMPLES).view(1, 1, -1)
    channel = torch.arange(len(CHANNELS)).view(1, -1, 1)
    labels = torch.arange(count).remainder(2).float()
    def random():
        return torch.rand(count, 1, 1, generator=rng)

    samples = (0.6 + 0.6 * random()) * torch.sin(time / 13 + channel / 5 + random() * 6)
    samples += (0.25 + 0.3 * random()) * torch.sin(time / 3.1 + channel / 7 + random() * 6)
    samples += torch.randn(count, len(CHANNELS), SAMPLES, generator=rng) * (0.6 if shifted else 0.3)
    offset = time - (195 + random() * 85 + channel / 2)
    period = 15 + random() * (10 if shifted else 6)
    envelope = torch.exp(-(offset / (22 + 16 * random())).square())
    samples += labels.view(-1, 1, 1) * (4 + 6 * random() + channel / 8) * envelope * torch.sin(
        offset * 2 * torch.pi / period + random() * 6
    )
    # Brief artifacts are present in both classes.
    transient = (time - (100 + 270 * random())) / (1.5 + 3 * random())
    samples += (random() - 0.5) * 45 * torch.exp(-transient.square())
    return samples, labels


def evaluate(model, samples, labels, normalizer, loss_fn):
    model.eval()
    with torch.inference_mode():
        logits = torch.cat([model(normalizer(batch)) for batch in samples.split(32)])
    correct = (logits >= 0) == labels.bool()
    return float(loss_fn(logits, labels)), int(correct.sum())


def train(output, epochs):
    torch.manual_seed(137)
    torch.set_num_threads(2)
    samples, labels = make_split(512, 137)
    validation = make_split(128, 243)
    mean = samples.mean((0, 2)).view(1, -1, 1)
    scale = samples.std((0, 2)).view(1, -1, 1).clamp_min(1e-6)

    def normalize(batch):
        return (batch - mean) / scale

    model = NSTFNet()
    loss_fn = nn.BCEWithLogitsLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    best_loss = float("inf")
    best_state = None
    for epoch in range(1, epochs + 1):
        model.train()
        for indexes in torch.randperm(len(samples)).split(16):
            optimizer.zero_grad()
            loss = loss_fn(model(normalize(samples[indexes])), labels[indexes])
            loss.backward()
            optimizer.step()
        loss, correct = evaluate(model, *validation, normalize, loss_fn)
        if loss < best_loss:
            best_loss = loss
            best_state = {key: value.detach().clone() for key, value in model.state_dict().items()}
        print(f"Epoch {epoch}: validation loss {loss:.4f}, correct {correct}/128", flush=True)

    model.load_state_dict(best_state)
    for name, seed, shifted in [("held-out", 491, False), ("shifted", 683, True)]:
        test = make_split(192, seed, shifted)
        loss, correct = evaluate(model, *test, normalize, loss_fn)
        print(f"{name}: {correct}/192 correct, loss {loss:.4f}", flush=True)
    print(f"Parameters: {sum(p.numel() for p in model.parameters()):,}", flush=True)
    output.parent.mkdir(parents=True, exist_ok=True)
    torch.save({
        "model_version": CHECKPOINT_VERSION,
        "schema_version": SCHEMA,
        "channels": list(CHANNELS),
        "mean": mean,
        "scale": scale,
        "state_dict": best_state,
    }, output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", default=DEFAULT_CHECKPOINT, type=Path)
    parser.add_argument("--epochs", default=6, type=int)
    args = parser.parse_args()
    if args.epochs < 1:
        parser.error("--epochs must be positive")
    train(args.output, args.epochs)
