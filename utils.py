from PIL import Image
from torchvision import transforms

MEAN = (0.485, 0.456, 0.406)
STD = (0.229, 0.224, 0.225)
MAX_INPUT_PIXELS = 16_000_000
MAX_RESIZED_PIXELS = 1_048_576
NORMALIZE = transforms.Normalize(MEAN, STD)


def load_image(image_path, size=512, *, min_side=1):
    with Image.open(image_path) as image:
        short, long = sorted(image.size)
        if short < min_side:
            raise ValueError(f"{image_path}: each side must be at least {min_side} px")
        if short * long > MAX_INPUT_PIXELS:
            raise ValueError(f"{image_path}: input exceeds {MAX_INPUT_PIXELS:,} pixels")
        if size * (size * long // short) > MAX_RESIZED_PIXELS:
            raise ValueError(
                f"{image_path}: resized image exceeds {MAX_RESIZED_PIXELS:,} pixels; reduce the size"
            )
        image = transforms.Resize(size)(image.convert("RGB"))
    return NORMALIZE(transforms.ToTensor()(image)).unsqueeze(0)


def normalization_stats(tensor):
    return tensor.new_tensor(MEAN).view(3, 1, 1), tensor.new_tensor(STD).view(3, 1, 1)


def tensor_to_image(tensor):
    image = tensor.detach().cpu().squeeze(0)
    mean, std = normalization_stats(image)
    return transforms.ToPILImage()((image * std + mean).clamp_(0, 1))


def save_image(image_tensor, output_path):
    tensor_to_image(image_tensor).save(output_path)
