"""Sections and scenes of Inscapes, in seconds from the start of the original film file."""

# Main segments: Martin's natural cuts, checked against the video.
SECTIONS = [
    (0, 43, "white dot, smooth object"),
    (43, 122, "spiky balls and shards"),
    (122, 237, "disintegrating into particles"),
    (237, 296.5, "tubes forming"),
    (296.5, 378, "underwater, white objects"),
    (378, 420, "red and purple"),
]

# Finer scenes, marked by eye from stills every 3 s. Used as a secondary analysis.
SCENES = [
    (0, 26, "cross and white dot"),
    (26, 43, "smooth pale object"),
    (43, 50, "small spiky ball"),
    (50, 68, "red spiky ball"),
    (68, 93, "red ball bursting"),
    (93, 110, "flying sticks"),
    (110, 127, "blue spiky ball"),
    (127, 150, "black fragments on green"),
    (150, 181, "blue particle cloud"),
    (181, 218, "swirling blue swarm"),
    (218, 236, "black splinters"),
    (236, 263, "thin tendrils"),
    (263, 278, "dense tendrils"),
    (278, 296, "hanging stalk, water"),
    (296, 351, "underwater sails"),
    (351, 374, "glowing white ball"),
    (374, 384, "red glow"),
    (384, 408, "violet ball"),
]


def until(segments, stop, minimum=6):
    """Segments that start at least `minimum` seconds before `stop`, trimmed to it."""
    return [(a, min(b, stop), name) for a, b, name in segments if min(b, stop) - a >= minimum]
