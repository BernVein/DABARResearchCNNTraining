"""Training copies of each photo, written by prepare_dataset.py and read by dataset.py.

Two kinds (research/grid_m0_m5_m10/squeeze_clahe, Dec 2026):

1. Small edits, applied AFTER CLAHE: contrast, gamma, saturation, brightness, noise (AUGMENTS).
2. Lamp copies, applied to the raw photo BEFORE CLAHE (vary_lighting): a different lamp colour, exposure,
   an uneven light ramp and a hotspot. Without them the model reads lamp colour as hull: a lamp 20%
   bluer made 0% bran read ~8.5% hull in 5 of 5 rounds. With them the error stayed <=1.8 under every
   lamp tested, at a cost of ~0.2 on normal light.

Light changes act on approximately LINEAR light (sRGB decoded with gamma 2.2), because a lamp,
white balance or exposure multiplies the light reaching the sensor, not the JPEG values.
Every function takes a numpy Generator, so prepared copies are reproducible.
"""
import cv2
import numpy as np

from utils.preprocess import RADIUS

# How many lamp copies each training photo gets. Each epoch draws its augmented samples at random
# from the AUGMENTS copies and these, so more copies = more lamp variety on disk, same epoch length.
LIGHTING_COPIES = 10


# ---------------------------------------------------------------- small edits (after CLAHE)
def augment_contrast(image, rng):
    pixels = image.astype(np.float32)

    # Use average grayscale intensity as the contrast centre.
    mean = float(cv2.cvtColor(pixels, cv2.COLOR_RGB2GRAY).mean())
    factor = rng.uniform(0.90, 1.10)

    pixels = mean + (pixels - mean) * factor
    return np.rint(np.clip(pixels, 0, 255)).astype(np.uint8)


def augment_saturation(image, rng):
    pixels = image.astype(np.float32)
    gray = cv2.cvtColor(pixels, cv2.COLOR_RGB2GRAY)[..., None]
    factor = rng.uniform(0.90, 1.10)

    pixels = gray + (pixels - gray) * factor
    return np.rint(np.clip(pixels, 0, 255)).astype(np.uint8)


def augment_gamma(image, rng):
    gamma = rng.uniform(0.90, 1.10)

    # A lookup table applies the same brightness curve to every channel.
    values = np.arange(256, dtype=np.float32) / 255.0
    table = np.rint(255.0 * values ** gamma).astype(np.uint8)

    return cv2.LUT(image, table)


def augment_brightness(image, rng):
    offset = rng.uniform(-15.0, 15.0)
    pixels = image.astype(np.float32) + offset
    return np.rint(np.clip(pixels, 0, 255)).astype(np.uint8)


def augment_noise(image, rng):
    sigma = rng.uniform(1.0, 5.0)
    noise = rng.normal(0.0, sigma, image.shape)
    pixels = image.astype(np.float32) + noise
    return np.rint(np.clip(pixels, 0, 255)).astype(np.uint8)


AUGMENTS = [
    augment_contrast,
    augment_gamma,
    augment_saturation,
    augment_brightness,
    augment_noise,
]


# ---------------------------------------------------------------- lamp copies (before CLAHE)
GAMMA = 2.2
_DECODE = ((np.arange(256, dtype=np.float32) / 255.0) ** GAMMA).astype(np.float32)


def to_linear(rgb):
    return _DECODE[rgb]


def to_srgb(linear):
    return np.rint(255.0 * np.clip(linear, 0.0, 1.0) ** (1.0 / GAMMA)).astype(np.uint8)


def light_field(shape, radius, ramp=0.0, angle=0.0, spot=0.0, spot_xy=(0.0, 0.0), spot_sigma=1.0):
    """Multiplicative light map, mean ~1 over the dish.

    ramp: total edge-to-edge change across the dish (0.24 = the old lamp's fall-off), direction `angle`.
    spot: extra brightness of a Gaussian hotspot centred at spot_xy (in dish radii from the centre).
    """
    h, w = shape[:2]
    y, x = np.mgrid[0:h, 0:w].astype(np.float32)
    x = (x - w / 2) / radius
    y = (y - h / 2) / radius
    field = 1.0 + 0.5 * ramp * (np.cos(angle) * x + np.sin(angle) * y)
    if spot:
        d2 = (x - spot_xy[0]) ** 2 + (y - spot_xy[1]) ** 2
        field = field * (1.0 + spot * np.exp(-d2 / (2 * spot_sigma ** 2)))
    return np.clip(field, 0.3, 3.0)


def relight(rgb, gains=(1.0, 1.0, 1.0), exposure=1.0, field=None):
    linear = to_linear(rgb) * (np.asarray(gains, np.float32) * exposure)
    if field is not None:
        linear = linear * field[..., None]
    return to_srgb(linear)


def vary_lighting(rgb, rng, radius=RADIUS):
    """One random lamp: colour temperature, tint, exposure, ramp and hotspot, on the raw photo."""
    u = rng.uniform(np.log(0.75), np.log(1.33))  # colour temperature: red and blue move opposite ways
    jitter_red, jitter_blue = rng.normal(0, 0.03, 2)
    tint = rng.normal(0, 0.025)  # green/magenta
    gains = [float(np.exp(u + jitter_red)), float(np.exp(tint)), float(np.exp(-u + jitter_blue))]
    exposure = float(np.exp(rng.uniform(np.log(0.75), np.log(1.25)))) if rng.random() < 0.8 else 1.0

    field = None
    ramp = rng.uniform(0.0, 0.35) if rng.random() < 0.7 else 0.0
    spot = rng.uniform(0.0, 0.2) if rng.random() < 0.3 else 0.0
    if ramp or spot:
        r, a = np.sqrt(rng.random()), rng.uniform(0, 2 * np.pi)
        field = light_field(rgb.shape, radius, ramp=ramp, angle=rng.uniform(0, 2 * np.pi), spot=spot,
                            spot_xy=(r * np.cos(a), r * np.sin(a)), spot_sigma=rng.uniform(0.4, 1.2))

    out = relight(rgb, gains, exposure, field)
    if rng.random() < 0.5:
        out = AUGMENTS[int(rng.integers(len(AUGMENTS)))](out, rng)
    return out


# Fixed lamps for the lamp check at the end of training (train.py). warm2/cool2 are the hard ones:
# the old recipe broke on them, the current one should stay close to its normal-light error.
LAMP_TESTS = {
    "normal": lambda rgb: rgb,
    "warm": lambda rgb: relight(rgb, gains=(1.10, 1.0, 0.90)),
    "cool": lambda rgb: relight(rgb, gains=(0.90, 1.0, 1.10)),
    "warm2": lambda rgb: relight(rgb, gains=(1.25, 1.0, 0.80)),
    "cool2": lambda rgb: relight(rgb, gains=(0.80, 1.0, 1.25)),
    "dim": lambda rgb: relight(rgb, exposure=0.75),
    "bright": lambda rgb: relight(rgb, exposure=1.25),
}


# ---------------------------------------------------------------- copy names (shared with dataset.py)
def training_copy_names(stem):
    """Names of every augmented copy of one training photo, in the order prepare_dataset.py makes them."""
    return [f"{stem}_{augment.__name__}" for augment in AUGMENTS] + [
        f"{stem}_lighting{k}" for k in range(LIGHTING_COPIES)
    ]
