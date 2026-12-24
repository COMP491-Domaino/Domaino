#!/usr/bin/env python
"""QR code for the Domaino web tool, for the project poster.

    python scripts/poster/make_qr.py --out reports/poster

Writes an SVG (vector, so it is sharp at whatever size the poster prints) and a
PNG beside it. Both encode the Space's own address rather than the
huggingface.co wrapper page: the wrapper loads the app in an iframe behind
several seconds of its own telemetry, while this address is the app itself.
"""

from __future__ import annotations

import argparse
import os

# The app's own address. The wrapper page (huggingface.co/spaces/...) works too
# but is slower and adds a frame the visitor does not need.
DEFAULT_URL = "https://erkmenerken-domaino.hf.space"

# Black on white, not the deck's ink-on-paper pair. A scanner thresholds the
# image, and a poster is read at an angle under hall lighting by a phone that
# may be held by someone a metre away: maximum contrast is worth more here than
# matching the palette.
DARK = "#000000"
LIGHT = "#FFFFFF"


def build(url: str, out_dir: str, box: int) -> None:
    import qrcode
    from qrcode.image.svg import SvgPathImage

    os.makedirs(out_dir, exist_ok=True)

    # ERROR_CORRECT_Q recovers from 25% damage. On a printed poster that covers
    # a scuff, a thumb over one corner, or glare across part of the code, and
    # this URL is short enough that the extra redundancy costs no module size.
    code = qrcode.QRCode(
        version=None,
        error_correction=qrcode.constants.ERROR_CORRECT_Q,
        box_size=box,
        border=4,          # the quiet zone: 4 modules is the spec's minimum
    )
    code.add_data(url)
    code.make(fit=True)

    svg_path = os.path.join(out_dir, "qr-domaino.svg")
    img = code.make_image(image_factory=SvgPathImage)
    img.save(svg_path)

    png_path = os.path.join(out_dir, "qr-domaino.png")
    code.make_image(fill_color=DARK, back_color=LIGHT).save(png_path)

    modules = code.modules_count
    print(f"url      : {url}")
    print(f"version  : {code.version}  ({modules}x{modules} modules)")
    print(f"svg      : {svg_path}")
    print(f"png      : {png_path} ({os.path.getsize(png_path)/1024:.0f} KB)")
    # A QR is reliably read at about ten times its own width in distance, so a
    # 4 cm code is comfortable for someone standing at the poster.
    print(f"print at : 4 cm wide or larger (readable from ~40 cm and beyond)")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default=DEFAULT_URL)
    parser.add_argument("--out", default="reports/poster")
    parser.add_argument("--box", type=int, default=40, help="pixels per module in the PNG")
    args = parser.parse_args()
    build(args.url, args.out, args.box)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
