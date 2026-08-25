"""
Generador de patentes argentinas sintéticas para entrenar el modelo CRNN.

Formatos soportados:
  - Viejo: 3 letras + 3 números (ej. ABC123)
  - Mercosur: 2 letras + 3 números + 2 letras (ej. AB123CD)

Uso:
    python generate_synthetic_plates.py --count 20000 --out ./dataset

Salida:
    ./dataset/images/*.png
    ./dataset/labels.csv   (columnas: filename,label)
"""

import argparse
import csv
import os
import random
import string

from PIL import Image, ImageDraw, ImageFont, ImageFilter

# Se incluyen O e I: las patentes argentinas reales pueden llevarlas, y el CRNN
# debe aprender a distinguirlas de 0 y 1 (ver ocr_model.py y la auditoría).
LETTERS = string.ascii_uppercase
DIGITS = string.digits

FONT_CANDIDATES = [
    "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
    "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
]


def pick_font(size):
    for path in FONT_CANDIDATES:
        if os.path.exists(path):
            return ImageFont.truetype(path, size)
    return ImageFont.load_default()


def random_plate_text(fmt=None):
    fmt = fmt or random.choice(["old", "mercosur"])
    if fmt == "old":
        text = "".join(random.choices(LETTERS, k=3)) + "".join(random.choices(DIGITS, k=3))
    else:
        text = (
            "".join(random.choices(LETTERS, k=2))
            + "".join(random.choices(DIGITS, k=3))
            + "".join(random.choices(LETTERS, k=2))
        )
    return text


def render_plate(text, width=300, height=100):
    bg = random.choice([(255, 255, 255), (245, 245, 235)])
    img = Image.new("RGB", (width, height), color=bg)
    draw = ImageDraw.Draw(img)

    font = pick_font(size=random.randint(46, 58))
    bbox = draw.textbbox((0, 0), text, font=font)
    text_w, text_h = bbox[2] - bbox[0], bbox[3] - bbox[1]
    x = (width - text_w) / 2
    y = (height - text_h) / 2 - bbox[1]

    fg = random.choice([(10, 10, 10), (20, 20, 60)])
    draw.text((x, y), text, font=font, fill=fg)

    # Ruido / degradación realista
    if random.random() < 0.5:
        img = img.rotate(random.uniform(-4, 4), expand=False, fillcolor=bg)
    if random.random() < 0.4:
        img = img.filter(ImageFilter.GaussianBlur(radius=random.uniform(0.3, 1.2)))
    if random.random() < 0.3:
        # bajar brillo simulando poca luz
        img = Image.eval(img, lambda p: max(0, p - random.randint(10, 40)))

    return img


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--count", type=int, default=20000)
    parser.add_argument("--out", type=str, default="./dataset")
    args = parser.parse_args()

    images_dir = os.path.join(args.out, "images")
    os.makedirs(images_dir, exist_ok=True)

    labels_path = os.path.join(args.out, "labels.csv")
    with open(labels_path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["filename", "label"])
        for i in range(args.count):
            text = random_plate_text()
            img = render_plate(text)
            filename = f"plate_{i:06d}.png"
            img.save(os.path.join(images_dir, filename))
            writer.writerow([filename, text])

    print(f"Generadas {args.count} patentes sintéticas en {args.out}")


if __name__ == "__main__":
    main()
