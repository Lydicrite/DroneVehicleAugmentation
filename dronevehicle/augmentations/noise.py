import numpy as np


def gaussian(image, rng, sigma):
    return image + rng.normal(0, sigma, size=image.shape).astype(np.float32)


def rayleigh(image, rng, scale):
    u = rng.random(image.shape, dtype=np.float32)
    return image + scale * np.sqrt(-2 * np.log1p(-u))


def exponential(image, rng, scale):
    u = rng.random(image.shape, dtype=np.float32)
    return image - scale * np.log1p(-u)
