#!/usr/bin/env python3
"""
OCR subtitle images from a folder.

Input:  directory of cropped RGBA subtitle images (PNG)
Output: extracted text printed to stdout, one subtitle per line
"""

import argparse
import os
import re
import sys
from pathlib import Path

import cv2
import numpy as np
import pytesseract
from PIL import Image


def clean_subtitle_text(text: str) -> str:
    if not text:
        return ""

    text = text.strip()

    # Fix common | vs I errors at start of lines
    text = re.sub(r'^\|', 'I', text)
    text = re.sub(r'(?<=\n)\|', 'I', text)

    # Fix common "l" vs "I" errors
    text = text.replace("l'm", "I'm").replace("l'll", "I'll")

    # Remove SDH tags like (Music), [Screams]
    text = re.sub(r'[\(\[].*?[\)\]]', '', text)

    # Remove musical notes
    text = text.replace('♪', '')

    # Collapse multiple spaces
    text = re.sub(r'\s+', ' ', text).strip()

    return text


def ocr_vobsub_image(pil_img: Image.Image, debug_dir: str = None, image_name: str = "") -> str:
    """
    OCR a VobSub bitmap.

    Expects RGBA images where text alpha=255 and background alpha=0.

    Pipeline:
    1. Extract alpha channel (text mask) or fall back to grayscale
    2. Upscale 3x
    3. Threshold to binary
    4. Morphological close + open
    5. Invert and pad
    6. OCR with Tesseract (oem 3, psm 6)
    """

    def alpha_is_mask(alpha: np.ndarray) -> bool:
        return (alpha.min() <= 5) and (alpha.max() >= 250) and (alpha.min() != alpha.max())

    if debug_dir:
        os.makedirs(debug_dir, exist_ok=True)
        pil_img.save(os.path.join(debug_dir, f"{image_name}_raw.png"))

    img_array = np.array(pil_img)

    if len(img_array.shape) == 3 and img_array.shape[2] == 4:
        alpha = img_array[:, :, 3]
        if np.max(alpha) == 0:
            return ""
        gray = alpha if alpha_is_mask(alpha) else cv2.cvtColor(img_array, cv2.COLOR_RGB2GRAY)
    elif len(img_array.shape) == 3:
        gray = cv2.cvtColor(img_array, cv2.COLOR_RGB2GRAY)
    else:
        gray = img_array

    upscaled = cv2.resize(gray, None, fx=3, fy=3, interpolation=cv2.INTER_CUBIC)

    _, binary = cv2.threshold(upscaled, 127, 255, cv2.THRESH_BINARY)

    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (2, 2))
    binary = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, kernel, iterations=1)
    binary = cv2.morphologyEx(binary, cv2.MORPH_OPEN, kernel, iterations=1)

    inverted = cv2.bitwise_not(binary)

    padded = cv2.copyMakeBorder(inverted, 20, 20, 20, 20, cv2.BORDER_CONSTANT, value=255)
    padded = cv2.bitwise_not(padded)

    if debug_dir:
        cv2.imwrite(os.path.join(debug_dir, f"{image_name}_processed.png"), padded)

    text = pytesseract.image_to_string(padded, config='--oem 3 --psm 6')

    return clean_subtitle_text(text)


def main():
    parser = argparse.ArgumentParser(description='OCR subtitle images from a folder.')
    parser.add_argument('input_dir', help='Folder containing cropped subtitle images')
    parser.add_argument('--debug-dir', default=None, help='Save intermediate images here')
    parser.add_argument('--output', default=None, help='Write results to this file instead of stdout')
    args = parser.parse_args()

    input_path = Path(args.input_dir)
    if not input_path.is_dir():
        print(f"Error: {args.input_dir} is not a directory", file=sys.stderr)
        sys.exit(1)

    image_files = sorted(
        f for f in input_path.iterdir()
        if f.suffix.lower() in ('.png', '.jpg', '.jpeg', '.bmp', '.tiff', '.tif')
    )

    if not image_files:
        print("No image files found.", file=sys.stderr)
        sys.exit(1)

    results = []
    for img_path in image_files:
        try:
            pil_img = Image.open(img_path).convert('RGBA')
            text = ocr_vobsub_image(pil_img, debug_dir=args.debug_dir, image_name=img_path.stem)
            if text:
                results.append(text)
        except Exception as e:
            print(f"Warning: failed to process {img_path.name}: {e}", file=sys.stderr)

    output = '\n'.join(results)

    if args.output:
        Path(args.output).write_text(output + '\n', encoding='utf-8')
    else:
        print(output)


if __name__ == '__main__':
    main()
