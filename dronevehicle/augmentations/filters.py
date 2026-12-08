import numpy as np
from numpy.lib.stride_tricks import sliding_window_view


def window_filter(image, size, reduce):
    radius = size // 2
    pads = ((radius, radius), (radius, radius)) + ((0, 0),) * (image.ndim - 2)
    padded = np.pad(image, pads, mode="reflect")
    output = np.empty_like(image, dtype=np.float32)
    for start in range(0, image.shape[0], 64):
        end = min(start + 64, image.shape[0])
        windows = sliding_window_view(padded[start:end + 2 * radius], (size, size), axis=(0, 1))
        output[start:end] = reduce(windows)
    return output


def mean(image, size):
    return window_filter(image, size, lambda windows: windows.mean(axis=(-2, -1)))


def median(image):
    return window_filter(image, 3, lambda windows: np.median(windows, axis=(-2, -1)))


def gaussian(image, sigma):
    radius = int(np.ceil(3 * sigma))
    offsets = np.arange(-radius, radius + 1, dtype=np.float32)
    kernel = np.exp(-0.5 * (offsets / sigma) ** 2)
    kernel /= kernel.sum()
    result = image
    for axis in (0, 1):
        pads = [(0, 0)] * image.ndim
        pads[axis] = (radius, radius)
        padded = np.pad(result, pads, mode="reflect")
        windows = sliding_window_view(padded, kernel.size, axis=axis)
        result = np.einsum("...k,k->...", windows, kernel)
    return result


def gradient(image, mode):
    middle = 2 if mode == "sobel" else 1
    kernel_x = np.array(((-1, 0, 1), (-middle, 0, middle), (-1, 0, 1)), dtype=np.float32)
    kernel_y = kernel_x.T
    windows = sliding_window_view(np.pad(image, 1, mode="reflect"), (3, 3))
    gx = np.einsum("...ij,ij->...", windows, kernel_x)
    gy = np.einsum("...ij,ij->...", windows, kernel_y)
    return gx, gy, np.hypot(gx, gy)


def sharpen(image, mode, k):
    _, _, magnitude = gradient(image, mode)
    peak = magnitude.max()
    if peak == 0:
        return image.copy()
    return image + k * (magnitude / peak) * (image - gaussian(image, 1.0))
