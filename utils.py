from pathlib import Path
from tempfile import NamedTemporaryFile

from PIL import Image, ImageOps
from torchvision import transforms

MEAN = (0.485, 0.456, 0.406)
STD = (0.229, 0.224, 0.225)
MAX_INPUT_PIXELS = 16_000_000
MAX_RESIZED_PIXELS = 1_048_576
NORMALIZE = transforms.Normalize(MEAN, STD)
INPUT_FORMATS = ("PNG", "JPEG", "WEBP", "BMP", "GIF", "TIFF")
OUTPUT_FORMATS = {
    ".png": "PNG",
    ".jpg": "JPEG",
    ".jpeg": "JPEG",
    ".webp": "WEBP",
    ".bmp": "BMP",
    ".tif": "TIFF",
    ".tiff": "TIFF",
}


def load_image(image_path, size=512, *, min_side=1):
    with Image.open(image_path, formats=INPUT_FORMATS) as image:
        # Check the pixel count before EXIF transposition decodes the image.
        if image.width * image.height > MAX_INPUT_PIXELS:
            raise ValueError(f"{image_path}: input exceeds {MAX_INPUT_PIXELS:,} pixels")
        image = ImageOps.exif_transpose(image)
        short, long = sorted(image.size)
        if short < min_side:
            raise ValueError(f"{image_path}: each side must be at least {min_side} px")
        if size * (size * long // short) > MAX_RESIZED_PIXELS:
            raise ValueError(
                f"{image_path}: resized image exceeds {MAX_RESIZED_PIXELS:,} pixels; reduce the size"
            )
        if (
            any(band.lower() == "a" for band in image.getbands())
            or "transparency" in image.info
        ):
            rgba = image.convert("RGBA")
            image = Image.new("RGB", rgba.size, "white")
            image.paste(rgba, mask=rgba.getchannel("A"))
        image = transforms.Resize(size)(image.convert("RGB"))
    return NORMALIZE(transforms.ToTensor()(image)).unsqueeze(0)


def normalization_stats(tensor):
    return tensor.new_tensor(MEAN).view(3, 1, 1), tensor.new_tensor(STD).view(3, 1, 1)


def tensor_to_image(tensor):
    image = tensor.detach().cpu().squeeze(0)
    mean, std = normalization_stats(image)
    return transforms.ToPILImage()((image * std + mean).clamp_(0, 1))


def save_image(image_tensor, output_path):
    output_path = Path(output_path)
    image_format = OUTPUT_FORMATS.get(output_path.suffix.lower())
    if image_format is None:
        raise ValueError(f"unsupported output extension: {output_path.suffix}")
    temporary = None
    try:
        with NamedTemporaryFile(dir=output_path.parent, delete=False) as handle:
            temporary = Path(handle.name)
            tensor_to_image(image_tensor).save(handle, format=image_format)
        temporary.replace(output_path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)
