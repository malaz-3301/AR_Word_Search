"""Render and store the four-font bank used by T3 template matching."""

import argparse
from pathlib import Path
from string import ascii_uppercase

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont


FONT_FILES = {
    "Liberation Sans Bold": "LiberationSans-Bold.ttf",
    "Lato Regular": "Lato-Regular.ttf",
    "DejaVu Sans Mono": "DejaVuSansMono.ttf",
    "Noto Serif Regular": "NotoSerif-Regular.ttf",
}
TEMPLATE_SIZE = 32
GLYPH_MARGIN = 3
BANK_FILENAME = "letter_templates.npz"


def normalize_glyph(foreground: np.ndarray) -> np.ndarray:
    """Center a light-on-dark glyph and resize it without stretching it."""
    x, y, width, height = cv2.boundingRect(foreground)
    if width == 0 or height == 0:
        raise ValueError("Cannot normalize an empty glyph")

    inner_size = TEMPLATE_SIZE - 2 * GLYPH_MARGIN
    scale = inner_size / max(width, height)
    resized_width = max(1, round(width * scale))
    resized_height = max(1, round(height * scale))
    crop = foreground[y:y + height, x:x + width]
    method = cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR
    glyph = cv2.resize(crop, (resized_width, resized_height), interpolation=method)

    canvas = np.zeros((TEMPLATE_SIZE, TEMPLATE_SIZE), dtype=np.uint8)
    left = (TEMPLATE_SIZE - resized_width) // 2
    top = (TEMPLATE_SIZE - resized_height) // 2
    canvas[top:top + resized_height, left:left + resized_width] = glyph
    return canvas


def render_letter(font: ImageFont.FreeTypeFont, letter: str) -> np.ndarray:
    left, top, right, bottom = font.getbbox(letter)
    canvas = Image.new("L", (right - left + 4, bottom - top + 4))
    ImageDraw.Draw(canvas).text((2 - left, 2 - top), letter, font=font, fill=255)
    _, foreground = cv2.threshold(np.asarray(canvas), 0, 255, cv2.THRESH_BINARY | cv2.THRESH_OTSU)
    return normalize_glyph(foreground)


def build_template_bank(font_dir: Path) -> np.ndarray:
    bank = []
    for filename in FONT_FILES.values():
        font = ImageFont.truetype(str(font_dir / filename), size=128)
        bank.append([render_letter(font, letter) for letter in ascii_uppercase])
    return np.asarray(bank, dtype=np.uint8)


def load_template_bank(path: str | Path) -> np.ndarray:
    with np.load(path, allow_pickle=False) as archive:
        letters = archive["letters"].tolist()
        font_names = archive["font_names"].tolist()
        images = archive["images"]
    expected_shape = (len(FONT_FILES), len(ascii_uppercase), TEMPLATE_SIZE, TEMPLATE_SIZE)
    if letters != list(ascii_uppercase) or font_names != list(FONT_FILES):
        raise ValueError("Template bank labels or font names do not match the T3 configuration")
    if images.shape != expected_shape or images.dtype != np.uint8:
        raise ValueError(f"Expected a uint8 bank with shape {expected_shape}")
    return images


def save_contact_sheet(bank: np.ndarray, output: Path, font_dir: Path) -> None:
    tile = 43
    label_width = 182
    header = 62
    width = label_width + len(ascii_uppercase) * tile + 12
    height = header + len(FONT_FILES) * tile + 12
    sheet = Image.new("L", (width, height), 255)
    draw = ImageDraw.Draw(sheet)
    font = ImageFont.truetype(str(font_dir / FONT_FILES["Liberation Sans Bold"]), size=14)
    title = ImageFont.truetype(str(font_dir / FONT_FILES["Liberation Sans Bold"]), size=21)
    draw.text((10, 7), "T3 letter templates", fill=0, font=title)
    for col, letter in enumerate(ascii_uppercase):
        left = label_width + col * tile
        draw.text((left + 17, 38), letter, fill=0, font=font)
    for row, family in enumerate(FONT_FILES):
        top = header + row * tile
        draw.text((10, top + 12), family, fill=0, font=font)
        for col, glyph in enumerate(bank[row]):
            left = label_width + col * tile + 5
            draw.rectangle((left - 1, top - 1, left + TEMPLATE_SIZE, top + TEMPLATE_SIZE), outline=217)
            sheet.paste(Image.fromarray(255 - glyph), (left, top))
    sheet.save(output)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--font-dir", type=Path, default=Path("data/T3/fonts"))
    parser.add_argument("--output-dir", type=Path, default=Path("data/T3/templates"))
    args = parser.parse_args()
    bank = build_template_bank(args.font_dir)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        args.output_dir / BANK_FILENAME,
        images=bank,
        letters=np.asarray(list(ascii_uppercase)),
        font_names=np.asarray(list(FONT_FILES)),
    )
    save_contact_sheet(bank, args.output_dir / "contact_sheet.png", args.font_dir)


if __name__ == "__main__":
    main()
