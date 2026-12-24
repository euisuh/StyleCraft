import hashlib
import os
import pickle
import tempfile
from pathlib import Path

import torch
from torchvision import models

VGG19_SHA256 = "dcbb9e9dad569fff7a846263a77324fc34978fea2bfb039c012d710e1776ae44"


def load_model():
    url = models.VGG19_Weights.IMAGENET1K_V1.url
    checkpoint = Path(torch.hub.get_dir()) / "checkpoints" / url.rsplit("/", 1)[-1]
    if not checkpoint.exists():
        checkpoint.parent.mkdir(parents=True, exist_ok=True)
        torch.hub.download_url_to_file(url, str(checkpoint), hash_prefix=VGG19_SHA256)
    stamp = checkpoint.with_name(checkpoint.name + ".sha256ok")
    with checkpoint.open("rb") as handle:
        info = os.fstat(handle.fileno())
        expected = f"{info.st_size} {info.st_mtime_ns} {VGG19_SHA256}"
        try:
            stamped = stamp.read_text() == expected
        except OSError:
            stamped = False
        if not stamped:
            digest = hashlib.sha256()
            for chunk in iter(lambda: handle.read(1024 * 1024), b""):
                digest.update(chunk)
            if digest.hexdigest() != VGG19_SHA256:
                raise ValueError(
                    f"VGG-19 checksum mismatch. Remove {checkpoint} and retry."
                )
            try:
                stamp.write_text(expected)
            except OSError:
                pass  # read-only cache: just rehash next run
            handle.seek(0)
        try:
            state = torch.load(handle, map_location="cpu", weights_only=True)
        except pickle.UnpicklingError as error:
            if "not in the zipfile format" not in str(error):
                raise
            # Verify a private copy before using the legacy pickle loader.
            handle.seek(0)
            with tempfile.TemporaryFile() as verified:
                digest = hashlib.sha256()
                for chunk in iter(lambda: handle.read(1024 * 1024), b""):
                    digest.update(chunk)
                    verified.write(chunk)
                if digest.hexdigest() != VGG19_SHA256:
                    raise ValueError(
                        f"VGG-19 checksum mismatch. Remove {checkpoint} and retry."
                    )
                verified.seek(0)
                state = torch.load(verified, map_location="cpu", weights_only=False)

    model = models.vgg19(weights=None, init_weights=False).features
    model.load_state_dict(
        {
            key.removeprefix("features."): value
            for key, value in state.items()
            if key.startswith("features.")
        }
    )
    for index, layer in enumerate(model):
        if isinstance(layer, torch.nn.MaxPool2d):
            model[index] = torch.nn.AvgPool2d(kernel_size=2, stride=2)
    return model


def resolve_device(requested):
    available = {
        "cuda": torch.cuda.is_available(),
        "mps": torch.backends.mps.is_available(),
        "cpu": True,
    }
    if requested == "auto":
        return next(device for device, enabled in available.items() if enabled)
    if requested not in available:
        raise ValueError(f"unknown device: {requested}")
    if not available[requested]:
        raise ValueError(f"requested device is unavailable: {requested}")
    return requested
