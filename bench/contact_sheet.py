#!/usr/bin/env python3
"""把 bench 目录里的 mp4 各抽第 1 秒一帧，拼成 3 列对比图（需 av + Pillow）。

用法: python contact_sheet.py <片源目录> <输出png>
"""
from PIL import Image, ImageDraw
import av
import os
import sys

DIR = sys.argv[1] if len(sys.argv) > 1 else "/media/winly/ComfyUI/output/bench"
OUT = sys.argv[2] if len(sys.argv) > 2 else "/tmp/bench_grid.png"

files = ["buqi_124_simple", "buqi_175_simple", "raylight_124", "raylight_175",
         "xdit_124", "xdit_175", "multigpu_124_simple", "multigpu_175_simple"]
W, H = 416, 240
canvas = Image.new("RGB", (W * 3, H * 3), (25, 25, 25))

for i, n in enumerate(files):
    p = os.path.join(DIR, n + "_00001_.mp4")
    got = None
    fr = None
    try:
        c = av.open(p)
        for fr in c.decode(video=0):
            if fr.time and fr.time >= 1.0:
                got = fr.to_image().convert("RGB").resize((W, H))
                break
        if got is None and fr is not None:
            got = fr.to_image().convert("RGB").resize((W, H))
        c.close()
    except Exception as e:
        got = Image.new("RGB", (W, H), (60, 0, 0))
        print(n, "ERR", e)
    d = ImageDraw.Draw(got)
    d.rectangle([0, 0, 190, 18], fill=(0, 0, 0))
    d.text((4, 3), n, fill=(255, 255, 0))
    canvas.paste(got, ((i % 3) * W, (i // 3) * H))

canvas.save(OUT)
print("saved", OUT)
