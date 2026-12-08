from collections import Counter
from dataclasses import replace

import numpy as np

from ..domain import MODALITIES
from ..geometry import scale, shift, transform_labels, transform_pair, warp


def mosaic(pairs, rng, width, height, zoom_min, zoom_max, **validation):
    base = pairs[0]
    images = {mode: np.empty((height, width, *base.images[mode].shape[2:]), dtype=np.float32)
              for mode in MODALITIES}
    labels = {mode: [] for mode in MODALITIES}
    dropped = {mode: Counter() for mode in MODALITIES}
    middle_x = int(rng.integers(max(1, width * 2 // 5), max(2, width * 3 // 5 + 1)))
    middle_y = int(rng.integers(max(1, height * 2 // 5), max(2, height * 3 // 5 + 1)))
    tiles = ((0, 0, middle_x, middle_y), (middle_x, 0, width, middle_y),
             (0, middle_y, middle_x, height), (middle_x, middle_y, width, height))
    records = []
    for pair, bounds in zip(pairs, tiles, strict=True):
        x1, y1, x2, y2 = bounds
        tile_w, tile_h = x2 - x1, y2 - y1
        src_w, src_h = pair.size
        factor = max(tile_w / src_w, tile_h / src_h) * rng.uniform(zoom_min, zoom_max)
        dx = rng.uniform(0, max(0, src_w * factor - tile_w))
        dy = rng.uniform(0, max(0, src_h * factor - tile_h))
        tile_transform = shift(-dx, -dy) @ scale(factor, factor)
        matrix = shift(x1, y1) @ tile_transform
        for mode in MODALITIES:
            tile = warp(pair.images[mode], tile_transform, (tile_w, tile_h))
            images[mode][y1:y2, x1:x2] = tile * (base.limits[mode] / pair.limits[mode])
            objects, rejected = transform_labels(pair.labels[mode], matrix, bounds, **validation)
            labels[mode].extend(objects)
            dropped[mode].update(rejected)
        records.append({"source": pair.pair_id, "tile": list(bounds), "scale": factor,
                        "crop": [dx, dy, tile_w, tile_h], "matrix": matrix.tolist()})
    sources = tuple(pair.pair_id for pair in pairs)
    return replace(base, images=images, labels={mode: tuple(rows) for mode, rows in labels.items()},
                   sources=sources), {"tiles": records, "dropped": dropped}


def box_relation(boxes, x1, y1, x2, y2, border):
    left, top, right, bottom = boxes.T
    overlaps = (right > x1) & (bottom > y1) & (left < x2) & (top < y2)
    inside = ((left >= x1 + border) & (top >= y1 + border)
              & (right <= x2 - border) & (bottom <= y2 - border))
    return overlaps, inside


def patch_mix(base, donor, rng, mode, width, height, border, count, **validation):
    canvas_w, canvas_h = base.size
    donor_w, donor_h = donor.size
    matrix = scale(canvas_w / donor_w, canvas_h / donor_h)
    donor, dropped = transform_pair(donor, matrix, base.size, **validation)
    width, height = min(width, canvas_w), min(height, canvas_h)
    if 2 * border >= min(width, height):
        return base, {"status": "skipped", "reason": "patch has no opaque center",
                      "donor": donor.pair_id, "dropped": dropped}
    if mode == "checkerboard":
        candidates = ((x, y) for row, y in enumerate(range(0, canvas_h - height + 1, height))
                      for column, x in enumerate(range(0, canvas_w - width + 1, width))
                      if (row + column) % 2 == 0)
    else:
        candidates = ((int(rng.integers(canvas_w - width + 1)),
                       int(rng.integers(canvas_h - height + 1))) for _ in range(count * 30))
    x_distance = np.minimum(np.arange(width), np.arange(width - 1, -1, -1))
    y_distance = np.minimum(np.arange(height), np.arange(height - 1, -1, -1))
    distance = np.minimum(y_distance[:, None], x_distance[None, :])
    mask = np.minimum(distance / border, 1).astype(np.float32)
    base_boxes = {key: np.array([label.box for label in base.labels[key]]).reshape(-1, 4)
                  for key in MODALITIES}
    donor_boxes = {key: np.array([label.box for label in donor.labels[key]]).reshape(-1, 4)
                   for key in MODALITIES}
    keep_base = {key: np.ones(len(base_boxes[key]), dtype=bool) for key in MODALITIES}
    take_donor = {key: np.zeros(len(donor_boxes[key]), dtype=bool) for key in MODALITIES}
    images = {key: value.copy() for key, value in base.images.items()}
    patches = []
    rejected = 0
    for x, y in candidates:
        bounds = (x, y, x + width, y + height)
        if any(x < b[2] and y < b[3] and x + width > b[0] and y + height > b[1] for b in patches):
            continue
        relations = [(box_relation(boxes[key], *bounds, border))
                     for key in MODALITIES for boxes in (base_boxes, donor_boxes)]
        if any(np.any(overlaps & ~inside) for overlaps, inside in relations):
            rejected += 1
            continue
        patches.append(bounds)
        for index, key in enumerate(MODALITIES):
            keep_base[key] &= ~relations[index * 2][1]
            take_donor[key] |= relations[index * 2 + 1][1]
            alpha = mask[..., None] if key == "rgb" else mask
            region = np.s_[y:y + height, x:x + width]
            donor_region = donor.images[key][region] * (base.limits[key] / donor.limits[key])
            images[key][region] = alpha * donor_region + (1 - alpha) * base.images[key][region]
        if mode == "random" and len(patches) == count:
            break
    record = {"donor": donor.pair_id, "matrix": matrix.tolist(), "patches": patches,
              "border": border, "rejected_patches": rejected, "dropped": dropped}
    if not patches:
        return base, record | {"status": "skipped", "reason": "no patch avoids partial objects"}
    labels = {}
    for key in MODALITIES:
        labels[key] = tuple(label for label, keep in zip(base.labels[key], keep_base[key]) if keep)
        labels[key] += tuple(label for label, take in zip(donor.labels[key], take_donor[key]) if take)
        dropped[key]["occluded_by_patch"] = int((~keep_base[key]).sum())
    return replace(base, images=images, labels=labels, sources=(base.pair_id, donor.pair_id)), record
