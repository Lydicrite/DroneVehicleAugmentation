import numpy as np

from . import filters


RGB_TO_YIQ = np.array(((0.299, 0.587, 0.114),
                      (0.595716, -0.274453, -0.321263),
                      (0.211456, -0.522591, 0.311135)), dtype=np.float32)
YIQ_TO_RGB = np.linalg.inv(RGB_TO_YIQ)


def to_yiq(rgb):
    return rgb @ RGB_TO_YIQ.T


def to_rgb(yiq):
    return yiq @ YIQ_TO_RGB.T


def indices(image, bins):
    return np.minimum((np.clip(image, 0, 1) * bins).astype(np.int32), bins - 1)


def equalize(image, bins=256):
    codes = indices(image, bins)
    hist = np.bincount(codes.ravel(), minlength=bins)
    cdf = np.cumsum(hist)
    first = cdf[hist > 0][0]
    if first == cdf[-1]:
        return image.copy()
    lut = (cdf - first).astype(np.float32) / float(cdf[-1] - first)
    return lut[codes]


def luminance_filter(rgb, operation):
    yiq = to_yiq(rgb)
    yiq[..., 0] = operation(yiq[..., 0])
    return to_rgb(yiq)


def transfer(rgb, reference_mean, reference_std, blend):
    mean = rgb.mean(axis=(0, 1), dtype=np.float64)
    std = rgb.std(axis=(0, 1), dtype=np.float64)
    standardized = np.divide(rgb - mean, std, out=np.zeros_like(rgb), where=std > 1e-6)
    target = standardized * reference_std + reference_mean
    return (1 - blend) * rgb + blend * np.clip(target, 0, 1)


def augment(rgb, y_shift, y_scale, i_scale, q_scale):
    yiq = to_yiq(rgb)
    yiq *= (y_scale, i_scale, q_scale)
    yiq[..., 0] += y_shift
    return to_rgb(yiq)


def otsu(image):
    codes = indices(image, 256)
    hist = np.bincount(codes.ravel(), minlength=256)
    left = np.cumsum(hist)
    right = left[-1] - left
    moment = np.cumsum(hist * np.arange(256), dtype=np.float64)
    numerator = (moment[-1] * left - moment * left[-1]) ** 2
    valid = (left > 0) & (right > 0)
    if not valid.any():
        return np.zeros_like(image)
    scores = np.divide(numerator, left.astype(np.float64) * right,
                       out=np.zeros(256), where=valid)
    return (codes > np.argmax(scores)).astype(np.float32)


def reduce_color(rgb, mode):
    y = to_yiq(rgb)[..., 0]
    if mode == "binary":
        y = otsu(y)
    return np.repeat(y[..., None], 3, axis=2)


def local_histograms(y):
    codes = np.pad(indices(y, 16), 4, mode="reflect")
    features = np.empty((*y.shape, 16), dtype=np.float32)
    for index in range(16):
        integral = np.pad((codes == index).cumsum(axis=0, dtype=np.int32)
                          .cumsum(axis=1, dtype=np.int32), ((1, 0), (1, 0)))
        counts = integral[9:, 9:] - integral[:-9, 9:] - integral[9:, :-9] + integral[:-9, :-9]
        features[..., index] = counts / 81.0
    return features.reshape(-1, 16)


def restoration_index(references, representatives=64):
    feature_rows = [[] for _ in range(256)]
    chroma_rows = [[] for _ in range(256)]
    for rgb in references:
        yiq = to_yiq(rgb)
        y = yiq[..., 0]
        features = local_histograms(y)
        chroma = yiq.reshape(-1, 3)[:, 1:]
        codes = indices(y, 256).ravel()
        groups = np.argsort(codes, kind="stable")
        ends = np.cumsum(np.bincount(codes, minlength=256))
        for code, (start, end) in enumerate(zip(np.r_[0, ends[:-1]], ends)):
            count = min(representatives, end - start)
            if count:
                rows = groups[start + np.arange(count) * (end - start) // count]
                feature_rows[code].append(features[rows])
                chroma_rows[code].append(chroma[rows])
    table = {}
    for code, rows in enumerate(feature_rows):
        if rows:
            samples = np.concatenate(rows)
            colors = np.concatenate(chroma_rows[code])
            count = min(representatives, len(samples))
            choice = np.arange(count) * len(samples) // count
            table[code] = (samples[choice], colors[choice])
    if not table:
        raise ValueError("Для восстановления цветности нужен хотя бы один RGB-эталон.")
    return table


def restore(rgb, table, smoothing):
    yiq = to_yiq(rgb)
    y = yiq[..., 0]
    features = local_histograms(y)
    codes = indices(y, 256).ravel()
    chroma = np.empty((len(codes), 2), dtype=np.float32)
    available = sorted(table)
    groups = np.argsort(codes, kind="stable")
    ends = np.cumsum(np.bincount(codes, minlength=256))
    for code, (start, end) in enumerate(zip(np.r_[0, ends[:-1]], ends)):
        if start == end:
            continue
        nearest = code if code in table else min(available, key=lambda value: abs(value - code))
        templates, colors = table[nearest]
        for offset in range(start, end, 256):
            rows = groups[offset:min(offset + 256, end)]
            difference = features[rows, None, :] - templates[None, :, :]
            distances = np.einsum("ijk,ijk->ij", difference, difference)
            chroma[rows] = colors[distances.argmin(axis=1)]
    yiq[..., 1:] = filters.gaussian(chroma.reshape(*y.shape, 2), smoothing)
    return to_rgb(yiq)
