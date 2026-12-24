import math
from contextlib import nullcontext

import torch
from tqdm import tqdm

from .images import NORMALIZE, luminance, normalization_stats, save_image

# Use the ReLU output after the first convolution in each VGG block.
LAYERS = {1: "conv1_1", 6: "conv2_1", 11: "conv3_1", 20: "conv4_1", 29: "conv5_1"}
STYLE_WEIGHTS = dict(zip(LAYERS.values(), (1.0, 0.75, 0.2, 0.2, 0.2)))


def get_features(image, model):
    features = {}
    for index, layer in enumerate(model):
        image = layer(image)
        if index in LAYERS:
            features[LAYERS[index]] = image
        if index == max(LAYERS):
            break
    return features


def gram_matrix(tensor):
    _, channels, height, width = tensor.shape
    flat = tensor.reshape(channels, height * width)
    return (flat @ flat.T) / (channels * height * width)


def validate_optimization(steps, lr, init, optimizer_name, weights, seed=None):
    if init not in ("content", "noise"):
        raise ValueError("init must be content or noise")
    if optimizer_name not in ("adam", "lbfgs"):
        raise ValueError("optimizer_name must be adam or lbfgs")
    if type(steps) is not int or steps < 1:
        raise ValueError("--steps must be a positive integer")
    if seed is not None and (type(seed) is not int or not 0 <= seed < 2**64):
        raise ValueError("--seed must be between 0 and 2**64 - 1")
    if lr is not None and not 0 < lr <= torch.finfo(torch.float32).max:
        raise ValueError("--lr must be finite, positive, and fit in float32")
    if any(not math.isfinite(weight) or weight < 0 for weight in weights):
        raise ValueError("loss weights must be finite and non-negative")


def stylize(
    content,
    style,
    model,
    *,
    steps=300,
    lr=None,
    content_weight=1.0,
    style_weight=1e6,
    init="content",
    seed=None,
    save_every=None,
    frames=None,
    initial=None,
    optimizer_name="adam",
    tv_weight=0.0,
    step_offset=0,
    preserve_color=False,
    progress=True,
):
    """Optimize an image toward content and style.

    Puts ``model`` in eval mode and freezes its parameters (``requires_grad=False``)
    in place. Pass a copy if the model is shared with training code.
    """
    validate_optimization(
        steps,
        lr,
        init,
        optimizer_name,
        (content_weight, style_weight, tv_weight),
        seed,
    )
    if (
        content.shape[0] != 1
        or style.shape[0] != 1
        or (initial is not None and initial.shape[0] != 1)
    ):
        raise ValueError("stylize requires batch size 1")
    if initial is not None and initial.shape != content.shape:
        raise ValueError("initial must match the content tensor shape")
    if frames is not None and (save_every is None or save_every < 1):
        raise ValueError("frames requires a positive save_every")
    if lr is None:
        lr = 1.0 if optimizer_name == "lbfgs" else 0.02
    chroma = None
    if preserve_color:
        mean, std = normalization_stats(content)
        content_rgb = content * std + mean
        chroma = content_rgb - luminance(content_rgb)
        content = NORMALIZE(luminance(content_rgb).expand_as(content))
        style = NORMALIZE(luminance(style * std + mean).expand_as(style))
        if initial is not None:
            initial = NORMALIZE(luminance(initial * std + mean).expand_as(initial))

    model.eval().requires_grad_(False)
    with torch.no_grad():
        content_reference = get_features(content, model)["conv4_1"]
        style_reference = {
            layer: gram_matrix(feature)
            for layer, feature in get_features(style, model).items()
        }

    target = content.detach().clone()
    if initial is not None:
        target = initial.detach().clone()
    elif init == "noise":
        if seed is not None:
            # CPU generator on every backend so a seed gives the same noise everywhere.
            generator = torch.Generator("cpu").manual_seed(seed)
            target = torch.rand(target.shape, generator=generator).to(target)
        else:
            target.uniform_()
        target = NORMALIZE(target)
    target.requires_grad_(True)
    mean, std = normalization_stats(target)
    minimum, maximum = -mean / std, (1 - mean) / std
    if optimizer_name == "lbfgs":
        optimizer = torch.optim.LBFGS(
            [target],
            lr=lr,
            max_iter=1,
            history_size=10,
            line_search_fn="strong_wolfe",
        )
    else:
        optimizer = torch.optim.Adam([target], lr=lr)

    def output_image():
        if chroma is None:
            return target.detach()
        luma = luminance(target.detach() * std + mean)
        luma = luma.clamp(
            -chroma.amin(dim=1, keepdim=True), 1 - chroma.amax(dim=1, keepdim=True)
        )
        return NORMALIZE(luma + chroma)

    if frames is not None and step_offset == 0:
        save_image(output_image(), frames / "step-000000.png")

    def closure():
        optimizer.zero_grad()
        candidate = target
        if chroma is not None:
            candidate = NORMALIZE(luminance(target * std + mean).expand_as(target))
        features = get_features(candidate, model)
        content_loss = (features["conv4_1"] - content_reference).square().mean()
        style_loss = sum(
            weight
            * (gram_matrix(features[layer]) - style_reference[layer]).square().mean()
            for layer, weight in STYLE_WEIGHTS.items()
        )
        loss = content_weight * content_loss + style_weight * style_loss
        if tv_weight:
            rgb = candidate * std
            loss = loss + tv_weight * (
                rgb.diff(dim=-1).abs().mean() + rgb.diff(dim=-2).abs().mean()
            )
        # Only NaN aborts here: L-BFGS line search probes trial points and may back
        # off from an inf loss. The post-step check on `target` catches real divergence.
        if torch.isnan(loss):
            raise ValueError(
                f"optimization diverged at step {checkpoint}. Lower --lr or the loss weights."
            )
        loss.backward()
        return loss

    step_range = range(1, steps + 1)
    with tqdm(step_range) if progress else nullcontext(step_range) as bar:
        for step in bar:
            checkpoint = step_offset + step
            loss = optimizer.step(closure)
            with torch.no_grad():
                if not torch.isfinite(target).all():
                    raise ValueError(
                        f"optimization diverged at step {checkpoint}. Lower --lr or the loss weights."
                    )
                target.clamp_(minimum, maximum)
            if progress:
                bar.set_postfix(loss=f"{loss.item():.3g}")
            if frames is not None and (checkpoint % save_every == 0 or step == steps):
                save_image(output_image(), frames / f"step-{checkpoint:06d}.png")
    return output_image()
