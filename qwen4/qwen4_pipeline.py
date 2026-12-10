"""Contiguous decoder stages for a single Qwen4 model across four P800 cards."""
import torch


def move_inputs(device):
    def move(value):
        if isinstance(value, torch.Tensor):
            return value.to(device)
        if isinstance(value, tuple):
            return tuple(move(item) for item in value)
        return value

    def pre_forward(module, args, kwargs):
        torch.cuda.set_device(device)
        return tuple(move(arg) for arg in args), {name: move(value) for name, value in kwargs.items()}

    return pre_forward


def place_pipeline(model, devices):
    text_model = model.model.language_model
    layers = text_model.layers
    if len(layers) % len(devices) != 0:
        raise ValueError("Decoder stages must have the same number of layers")
    stage_size = len(layers) // len(devices)

    # Keep the embeddings, output projection, and shared position calculations on the first card.
    text_model.layers = torch.nn.ModuleList()
    try:
        model.to(devices[0])
    finally:
        text_model.layers = layers
    for index, layer in enumerate(layers):
        device = devices[index // stage_size]
        layer.to(device)
        layer.register_forward_pre_hook(move_inputs(device), with_kwargs=True)
    text_model.hyper_connection_mixer.register_forward_pre_hook(move_inputs(devices[0]), with_kwargs=True)
