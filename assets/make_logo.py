"""Draws the ZIA logo, app icons and README banner (requires Pillow).

    python assets/make_logo.py
"""
from pathlib import Path

from PIL import Image, ImageChops, ImageDraw, ImageFilter, ImageFont

ROOT = Path(__file__).resolve().parent
PKG_ASSETS = ROOT.parent / "zia" / "assets"
S = 1024  # master size
VIOLET, CYAN = (168, 85, 247), (34, 211, 238)
NAVY_TOP, NAVY_BOT = (22, 30, 62), (8, 12, 26)


def gradient(size, c1, c2, diagonal=True):
    w, h = size
    g = Image.new("RGB", (256, 1))
    for i in range(256):
        t = i / 255
        g.putpixel((i, 0), tuple(round(a + (b - a) * t) for a, b in zip(c1, c2)))
    if diagonal:
        big = g.resize((w + h, 1)).resize((w + h, w + h))
        return big.rotate(-45, resample=Image.BICUBIC, center=((w + h) / 2, (w + h) / 2)).crop(
            ((w + h - w) // 2, (w + h - h) // 2, (w + h + w) // 2, (w + h + h) // 2))
    return g.resize((h, 1)).rotate(-90, expand=True).resize((w, h))


def icon_master() -> Image.Image:
    img = Image.new("RGBA", (S, S), (0, 0, 0, 0))
    # background: rounded square, dark navy vertical gradient, thin gradient border
    mask = Image.new("L", (S, S), 0)
    ImageDraw.Draw(mask).rounded_rectangle((24, 24, S - 24, S - 24), radius=220, fill=255)
    img.paste(gradient((S, S), NAVY_TOP, NAVY_BOT, diagonal=False), (0, 0), mask)
    ring = Image.new("L", (S, S), 0)
    ImageDraw.Draw(ring).rounded_rectangle((24, 24, S - 24, S - 24), radius=220, outline=255, width=10)
    img.paste(gradient((S, S), VIOLET, CYAN), (0, 0), ring)

    # the Z: three strokes joining four "neurons"
    tl, tr, bl, br = (300, 300), (724, 300), (300, 724), (724, 724)
    zmask = Image.new("L", (S, S), 0)
    d = ImageDraw.Draw(zmask)
    for a, b in ((tl, tr), (tr, bl), (bl, br)):
        d.line((a, b), fill=255, width=96)
    for p in (tl, tr, bl, br):
        d.ellipse((p[0] - 48, p[1] - 48, p[0] + 48, p[1] + 48), fill=255)
    # soft glow under the Z
    glow = Image.new("RGBA", (S, S), (0, 0, 0, 0))
    glow.paste(gradient((S, S), VIOLET, CYAN), (0, 0), zmask.filter(ImageFilter.GaussianBlur(28)))
    glow.putalpha(ImageChops.multiply(glow.getchannel("A"), Image.new("L", (S, S), 150)))
    img = Image.alpha_composite(img, glow)
    img.paste(gradient((S, S), VIOLET, CYAN), (0, 0), zmask)

    # compressed "data" ticks across the diagonal
    d = ImageDraw.Draw(img)
    for t in (0.36, 0.5, 0.64):
        x = tr[0] + (bl[0] - tr[0]) * t
        y = tr[1] + (bl[1] - tr[1]) * t
        d.line(((x - 30, y - 30), (x + 30, y + 30)), fill=(8, 12, 26, 255), width=16)

    # neurons: dark core with bright dot
    for p in (tl, tr, bl, br):
        d.ellipse((p[0] - 70, p[1] - 70, p[0] + 70, p[1] + 70), fill=(8, 12, 26, 255))
        rmask = Image.new("L", (S, S), 0)
        ImageDraw.Draw(rmask).ellipse((p[0] - 70, p[1] - 70, p[0] + 70, p[1] + 70), outline=255, width=24)
        img.paste(gradient((S, S), VIOLET, CYAN), (0, 0), rmask)
        d = ImageDraw.Draw(img)
        d.ellipse((p[0] - 22, p[1] - 22, p[0] + 22, p[1] + 22), fill=(240, 249, 255, 255))

    # compression chevrons squeezing from both sides
    for side in (-1, 1):
        cx = 512 + side * 360
        pts = [(cx + side * 38, 452), (cx - side * 22, 512), (cx + side * 38, 572)]
        d.line(pts, fill=(34, 211, 238, 230) if side > 0 else (168, 85, 247, 230), width=30, joint="curve")
    return img


def banner(icon: Image.Image) -> Image.Image:
    W, H = 1600, 480
    img = gradient((W, H), (12, 17, 36), (6, 9, 20)).convert("RGBA")
    # faint grid of "weights"
    d = ImageDraw.Draw(img)
    for x in range(0, W, 40):
        for y in range(0, H, 40):
            if 470 < x < 1340 and 50 < y < 430:
                continue  # keep the text area clean
            a = int(18 + 30 * ((x * 7 + y * 13) % 97) / 97)
            d.ellipse((x - 2, y - 2, x + 2, y + 2), fill=(90, 110, 170, a))
    ic = icon.resize((340, 340), Image.LANCZOS)
    img.alpha_composite(ic, (90, 70))
    bold = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 150)
    reg = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", 50)
    small = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", 30)
    tmask = Image.new("L", (W, H), 0)
    ImageDraw.Draw(tmask).text((500, 70), "ZIA", font=bold, fill=255)
    img.paste(gradient((W, H), VIOLET, CYAN), (0, 0), tmask)
    d = ImageDraw.Draw(img)
    d.text((506, 250), "Universal AI Compression", font=reg, fill=(230, 233, 242, 255))
    d.text((508, 335), "Lossless and lossy compression for AI model weights", font=small, fill=(139, 147, 167, 255))
    d.text((508, 378), ".safetensors  ·  .gguf  ·  Windows  ·  Ubuntu", font=small, fill=(34, 211, 238, 255))
    return img


def main():
    PKG_ASSETS.mkdir(parents=True, exist_ok=True)
    master = icon_master()
    master.save(ROOT / "logo.png")
    for s in (256, 64):
        master.resize((s, s), Image.LANCZOS).save(PKG_ASSETS / f"icon-{s}.png")
    master.resize((512, 512), Image.LANCZOS).save(ROOT / "icon-512.png")
    master.save(ROOT / "icon.ico", sizes=[(16, 16), (24, 24), (32, 32), (48, 48), (64, 64), (128, 128), (256, 256)])
    banner(master).convert("RGB").save(ROOT / "banner.png", optimize=True)
    print("ok")


if __name__ == "__main__":
    main()
