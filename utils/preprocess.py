import cv2
import numpy as np

RADIUS = 900
GRID_SIZE = 4
INPUT_SIZE = 224
# tf_mobilenetv3_small_100 expects Inception-style normalization (timm's
# IMAGENET_INCEPTION_MEAN/STD), not the torchvision ImageNet values.
NORMALIZATION_MEAN = (0.5, 0.5, 0.5)
NORMALIZATION_STD = (0.5, 0.5, 0.5)

# CLAHE on the lightness channel only: evens out local contrast, leaves colour (a*, b*) alone.
CLAHE_CLIP_LIMIT = 2.0
CLAHE_TILES = (8, 8)
OUTSIDE_FILL = (124, 116, 104)  # colour outside the dish circle


def apply_clahe(image):
    lab = cv2.cvtColor(image, cv2.COLOR_RGB2LAB)
    lightness, a, b = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=CLAHE_CLIP_LIMIT, tileGridSize=CLAHE_TILES)
    return cv2.cvtColor(cv2.merge((clahe.apply(lightness), a, b)), cv2.COLOR_LAB2RGB)


def circular_crop(image, radius=RADIUS):
    h, w = image.shape[:2]
    cx, cy = w // 2, h // 2

    square = image[cy - radius:cy + radius, cx - radius:cx + radius].copy()

    mask = np.zeros(square.shape[:2], dtype=np.uint8)
    cv2.circle(mask, (radius, radius), radius, 255, -1)

    square[mask == 0] = OUTSIDE_FILL

    return square, mask


def extract_patches(image, mask):
    h, w = image.shape[:2]

    if mask.shape != (h, w) or h % GRID_SIZE or w % GRID_SIZE:
        raise ValueError(f"Mask dimensions must match image dimensions or be divisible by {GRID_SIZE}.")

    patch_h, patch_w = h // GRID_SIZE, w // GRID_SIZE
    patches, coverages = [], []

    for row in range(GRID_SIZE):
        for col in range(GRID_SIZE):
            y, x = row * patch_h, col * patch_w
            patch = image[y:y + patch_h, x:x + patch_w]
            patch_mask = mask[y:y + patch_h, x:x + patch_w]

            patches.append(patch)
            coverages.append(float((patch_mask > 0).mean()))

    return patches, coverages


def resize_image(image, input_size=INPUT_SIZE):
    return cv2.resize(
        image,
        (input_size, input_size),
        interpolation=cv2.INTER_AREA,
    )


def split_views(image, radius=RADIUS):
    """An image that already had CLAHE -> (whole, patches, coverages), all resized to INPUT_SIZE.

    The model reads only the patches; the whole dish view is kept for previews and for the
    app's (whole, patches) input format.
    """
    cropped, mask = circular_crop(image, radius)
    patches, coverages = extract_patches(cropped, mask)
    return resize_image(cropped), [resize_image(patch) for patch in patches], coverages


def prepare_photo(rgb, radius=RADIUS):
    """Raw RGB photo -> model views: the full pipeline the app must copy."""
    return split_views(apply_clahe(rgb), radius)


def image_to_tensor(image):
    import torch

    tensor = torch.from_numpy(image.copy()).permute(2, 0, 1).float() / 255.0
    mean = tensor.new_tensor(NORMALIZATION_MEAN)[:, None, None]
    std = tensor.new_tensor(NORMALIZATION_STD)[:, None, None]
    return (tensor - mean) / std


def load_prepared_image(path):
    import torch

    image = cv2.imread(str(path))
    if image is None:
        raise ValueError(f"Cannot read image: {path}")
    if image.shape != (INPUT_SIZE, INPUT_SIZE, 3):
        raise ValueError(f"Unexpected image dimensions: {path}")

    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    return torch.from_numpy(image).permute(2, 0, 1).contiguous()


def normalize_images(images):
    images = images.float() / 255.0
    mean = images.new_tensor(NORMALIZATION_MEAN)[:, None, None]
    std = images.new_tensor(NORMALIZATION_STD)[:, None, None]
    return (images - mean) / std
