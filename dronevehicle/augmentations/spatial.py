import numpy as np

from ..geometry import scale, shift, transform_pair


def spatial(pair, operation, parameters, **validation):
    width, height = size = pair.size
    center = shift(width / 2, height / 2)
    origin = shift(-width / 2, -height / 2)
    pixels = None
    if operation == "Rotate":
        angle = parameters["angle"]
        turn = angle % 360
        quarter_turns = {
            0: (np.eye(3), size, 0),
            90: (np.array(((0, -1, height), (1, 0, 0), (0, 0, 1))), (height, width), -1),
            180: (np.array(((-1, 0, width), (0, -1, height), (0, 0, 1))), size, 2),
            270: (np.array(((0, 1, 0), (-1, 0, width), (0, 0, 1))), (height, width), 1),
        }
        if turn in quarter_turns:
            matrix, size, turns = quarter_turns[turn]
            pixels = lambda image: np.rot90(image, turns, axes=(0, 1))
        else:
            radians = np.deg2rad(angle)
            c, s = np.cos(radians), np.sin(radians)
            matrix = center @ np.array(((c, -s, 0), (s, c, 0), (0, 0, 1))) @ origin
    elif operation == "Scale":
        factor = parameters["factor"]
        matrix = center @ scale(factor, factor) @ origin
    elif operation == "Translate":
        matrix = shift(parameters["x"] * width, parameters["y"] * height)
    elif operation == "FlipHorizontal":
        matrix = np.array(((-1, 0, width), (0, 1, 0), (0, 0, 1)))
        pixels = lambda image: image[:, ::-1]
    elif operation == "FlipVertical":
        matrix = np.array(((1, 0, 0), (0, -1, height), (0, 0, 1)))
        pixels = lambda image: image[::-1, :]
    elif operation == "Shear":
        x, y = np.tan(np.deg2rad([parameters["x"], parameters["y"]]))
        matrix = center @ np.array(((1, x, 0), (y, 1, 0), (0, 0, 1))) @ origin
    elif operation == "CropResize":
        crop_w = parameters["width"] * width
        crop_h = parameters["height"] * height
        x = (width - crop_w) * parameters["x"]
        y = (height - crop_h) * parameters["y"]
        matrix = scale(width / crop_w, height / crop_h) @ shift(-x, -y)
    else:
        raise ValueError(f"Неизвестное геометрическое преобразование «{operation}».")
    output, dropped = transform_pair(pair, matrix, size, pixels=pixels, **validation)
    return output, {"matrix": matrix.tolist(), "dropped": dropped,
                    "interpolation": "pixel permutation" if pixels else "bilinear",
                    "fill": 0}
