from collections import Counter
from dataclasses import replace

import numpy as np

from .domain import MODALITIES


def polygon_area(polygon):
    if len(polygon) < 3:
        return 0.0
    x, y = polygon.T
    return float(abs(x @ np.roll(y, -1) - y @ np.roll(x, -1)) / 2)


def clip_polygon(polygon, bounds):
    """Отсекает выпуклый многоугольник по четырём сторонам прямоугольника."""
    for axis, edge, side in ((0, bounds[0], 1), (1, bounds[1], 1),
                             (0, bounds[2], -1), (1, bounds[3], -1)):
        if not len(polygon):
            break
        clipped = []
        previous = polygon[-1]
        was_inside = side * (previous[axis] - edge) >= 0
        for current in polygon:
            inside = side * (current[axis] - edge) >= 0
            if inside != was_inside:
                ratio = (edge - previous[axis]) / (current[axis] - previous[axis])
                crossing = previous + ratio * (current - previous)
                crossing[axis] = edge
                clipped.append(crossing)
            if inside:
                clipped.append(current)
            previous, was_inside = current, inside
        polygon = np.asarray(clipped, dtype=np.float64).reshape(-1, 2)
    return polygon


def transform_labels(labels, matrix, bounds, visibility=0.30, min_side=2.0):
    output = []
    dropped = Counter()
    for label in labels:
        points = label.polygon @ matrix[:2, :2].T + matrix[:2, 2]
        if not np.isfinite(points).all():
            dropped["nonfinite"] += 1
            continue
        if len(points) < 3 or np.any(np.ptp(points, axis=0) <= 0):
            dropped["degenerate"] += 1
            continue
        low, high = points.min(axis=0), points.max(axis=0)
        inside = (low >= bounds[:2]).all() and (high <= bounds[2:]).all()
        area = polygon_area(points)
        if area <= 0:
            dropped["degenerate"] += 1
            continue
        visible = points if inside else clip_polygon(points, bounds)
        visible_area = area if inside else polygon_area(visible)
        if visible_area <= 0:
            dropped["outside"] += 1
        elif visible_area < visibility * area:
            dropped["visibility"] += 1
        elif (np.ptp(visible, axis=0) < min_side).any():
            dropped["min_side"] += 1
        else:
            output.append(replace(label, polygon=visible,
                                  truncated=True if not inside else label.truncated))
    return tuple(output), dict(dropped)


def shift(x, y):
    return np.array(((1, 0, x), (0, 1, y), (0, 0, 1)), dtype=np.float64)


def scale(x, y):
    return np.diag((x, y, 1.0))


def warp(image, matrix, size):
    """Применяет обратное отображение с билинейной интерполяцией в координатах центров пикселей."""
    inverse = np.linalg.inv(matrix)
    width, height = size
    src_h, src_w = image.shape[:2]
    x = np.arange(width, dtype=np.float64)[None, :] + 0.5
    y = np.arange(height, dtype=np.float64)[:, None] + 0.5
    sx = inverse[0, 0] * x + inverse[0, 1] * y + inverse[0, 2] - 0.5
    sy = inverse[1, 0] * x + inverse[1, 1] * y + inverse[1, 2] - 0.5
    valid = (sx >= -0.5) & (sx < src_w - 0.5) & (sy >= -0.5) & (sy < src_h - 0.5)
    sx, sy = np.clip(sx, 0, src_w - 1), np.clip(sy, 0, src_h - 1)
    ix, iy = sx.astype(np.intp), sy.astype(np.intp)
    jx, jy = np.minimum(ix + 1, src_w - 1), np.minimum(iy + 1, src_h - 1)
    dx, dy = (sx - ix).astype(np.float32), (sy - iy).astype(np.float32)
    if image.ndim == 3:
        dx, dy, valid = dx[..., None], dy[..., None], valid[..., None]
    top = image[iy, ix] * (1 - dx) + image[iy, jx] * dx
    bottom = image[jy, ix] * (1 - dx) + image[jy, jx] * dx
    return np.where(valid, top * (1 - dy) + bottom * dy, 0).astype(np.float32)


def transform_pair(pair, matrix, size, *, pixels=None, visibility=0.30, min_side=2.0):
    width, height = size
    images, labels, dropped = {}, {}, {}
    for mode in MODALITIES:
        image = pair.images[mode]
        images[mode] = warp(image, matrix, size) if pixels is None else pixels(image)
        labels[mode], dropped[mode] = transform_labels(
            pair.labels[mode], matrix, (0, 0, width, height), visibility, min_side
        )
    return replace(pair, images=images, labels=labels), dropped
