"""Dependency-free inference for the synthetic NeuroTwin waveform model."""

from functools import lru_cache
import json
import math
from pathlib import Path

WINDOW_SIZE = 64
MODEL_PATH = Path(__file__).with_name("virtual_model.json")


def amplify(samples, gain=4):
    return [max(-1.0, min(1.0, gain * sample)) for sample in samples]


def burst(index, center, amplitude, width, period, phase=0):
    offset = index - center
    return amplitude * math.exp(-(offset / width) ** 2) * math.sin(
        2 * math.pi * offset / period + phase
    )


def relu_convolution(channels, weights, biases):
    """Valid stride-one cross-correlation, matching torch Conv1d."""
    width = len(weights[0][0])
    return [
        [
            max(0.0, bias + sum(
                coefficient * channel[start + offset]
                for channel, kernel in zip(channels, filters)
                for offset, coefficient in enumerate(kernel)
            ))
            for start in range(len(channels[0]) - width + 1)
        ]
        for filters, bias in zip(weights, biases)
    ]


def predict(samples, model):
    if len(samples) != WINDOW_SIZE or not all(map(math.isfinite, samples)):
        raise ValueError("Expected a 64-sample finite synthetic waveform")

    first = relu_convolution([samples], model["conv1.weight"], model["conv1.bias"])
    second = relu_convolution(first, model["conv2.weight"], model["conv2.bias"])
    features = [max(channel) for channel in second] + [
        sum(channel) / len(channel) for channel in second
    ]
    logit = model["head.bias"][0] + sum(
        weight * feature for weight, feature in zip(model["head.weight"][0], features)
    )
    return 1.0 / (1.0 + math.exp(-max(-60.0, min(60.0, logit))))


@lru_cache(maxsize=1)
def load_model():
    return json.loads(MODEL_PATH.read_text(encoding="utf-8"))
