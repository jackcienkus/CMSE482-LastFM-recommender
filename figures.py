"""Draw the report's two figures as high-resolution JPEG images."""
from PIL import Image, ImageDraw, ImageFont


WIDTH = 620
HEIGHT = 270
SCALE = 3

INK = "#172C39"
MUTED = "#495E69"
TEAL = "#006D70"
RUST = "#A54826"
GRID = "#DDE7E7"
PALE = "#F0F5F5"


def _font(size, bold=False):
    candidates = (
        ("timesbd.ttf", "Times New Roman Bold.ttf", "LiberationSerif-Bold.ttf", "DejaVuSerif-Bold.ttf")
        if bold
        else ("times.ttf", "Times New Roman.ttf", "LiberationSerif-Regular.ttf", "DejaVuSerif.ttf")
    )
    scaled = round(size * SCALE)
    for name in candidates:
        try:
            return ImageFont.truetype(name, scaled)
        except OSError:
            continue
    return ImageFont.load_default(size=scaled)


def _xy(x, y):
    return round(x * SCALE), round((HEIGHT - y) * SCALE)


def _chart_page(title, subtitle):
    image = Image.new("RGB", (WIDTH * SCALE, HEIGHT * SCALE), "white")
    draw = ImageDraw.Draw(image)
    draw.text(_xy(24, 239), title, fill=INK, font=_font(15, bold=True), anchor="ls")
    draw.text(_xy(24, 221), subtitle, fill=MUTED, font=_font(10), anchor="ls")
    return image, draw


def write_figures(result, output):
    info = result["info"]
    count = info["songs"]

    image, draw = _chart_page(
        "Five most frequent Last.fm tags",
        f"Number and share of the {count:,} songs carrying each tag",
    )
    x, width = 118, 359
    label_font = _font(11)
    value_font = _font(11, bold=True)
    for i, (tag, n) in enumerate(info["catalog_tag_counts"][:5]):
        y = 184 - i * 31
        draw.text(_xy(x - 12, y), tag.capitalize(), fill=INK, font=label_font, anchor="rs")
        draw.rectangle([_xy(x, y + 10), _xy(x + width, y - 2)], fill=PALE)
        draw.rectangle([_xy(x, y + 10), _xy(x + width * n / count, y - 2)], fill=TEAL)
        draw.text(_xy(x + width + 13, y), f"{n} ({n / count:.0%})", fill=INK, font=value_font, anchor="ls")
    note_font = _font(9)
    draw.text(_xy(x, 38), "0", fill=MUTED, font=note_font, anchor="ls")
    draw.text(_xy(x + width, 38), f"{count:,} songs", fill=MUTED, font=note_font, anchor="rs")
    draw.text(_xy(24, 15), "Songs may carry more than one tag.", fill=MUTED, font=note_font, anchor="ls")
    image.save(output / "figure_1_tags.jpg", format="JPEG", quality=95, subsampling=0)

    image, draw = _chart_page(
        "Paired differences in Recall@10",
        "Mean difference and 95% percentile interval across 2,000 paired bootstrap resamples",
    )
    x, width = 224, 360

    def axis(value):
        return x + (value + 2) * width / 8

    axis_font = _font(10)
    for tick in [-2, 0, 2, 4, 6]:
        draw.line(
            [_xy(axis(tick), 62), _xy(axis(tick), 197)],
            fill=MUTED if tick == 0 else GRID,
            width=round((1 if tick == 0 else 0.7) * SCALE),
        )
        draw.text(_xy(axis(tick), 43), f"{tick}", fill=MUTED, font=axis_font, anchor="ms")
    for i, (pair, values) in enumerate(result["diffs"].items()):
        mean, low, high = [100 * v for v in values]
        y = 180 - i * 32
        draw.text(_xy(x - 9, y - 3), pair.replace(" vs ", " minus "), fill=INK, font=axis_font, anchor="rs")
        color = RUST if low <= 0 <= high else TEAL
        draw.line([_xy(axis(low), y), _xy(axis(high), y)], fill=color, width=2 * SCALE)
        for end in (low, high):
            draw.line([_xy(axis(end), y - 4), _xy(axis(end), y + 4)], fill=color, width=2 * SCALE)
        cx, cy = _xy(axis(mean), y)
        radius = 4 * SCALE
        draw.ellipse([(cx - radius, cy - radius), (cx + radius, cy + radius)], fill=color)
    draw.text(
        _xy(x + width / 2, 18),
        "Difference in mean Recall@10 (percentage points)",
        fill=MUTED,
        font=axis_font,
        anchor="ms",
    )
    image.save(output / "figure_2_paired_recall.jpg", format="JPEG", quality=95, subsampling=0)
