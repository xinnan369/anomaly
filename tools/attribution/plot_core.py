"""Draw the ten-class P-A comparison from audited CSVs. No image data or network."""

import argparse
import csv
from pathlib import Path
from statistics import mean

from PIL import Image, ImageDraw, ImageFont

ROOT = Path("results/core_validation")
INK, GRAY, RULE = "#152d40", "#4c6476", "#d6e1e6"
BLUE, GREEN = "#2559a2", "#007564"


def rows():
    with (ROOT / "ap-percent.csv").open(encoding="utf-8") as f:
        ap = {r["category"]: float(r["P"]) - float(r["A"]) for r in csv.DictReader(f)}
    with (ROOT / "objects.csv").open(encoding="utf-8") as f:
        obj = {r["category"]: r for r in csv.DictReader(f)}
    with (ROOT / "operating-effects.csv").open(encoding="utf-8") as f:
        ref = next(
            r
            for r in csv.DictReader(f)
            if (r["contrast"], r["metric"]) == ("P-A", "recall")
        )
    classes = sorted(set(ap) - {"macro"})
    if len(classes) != 10 or set(classes) != set(obj) - {"all"}:
        raise ValueError("coverage")
    values = []
    for c in classes:
        z = obj[c]
        d = int(z["P_TP"]) - int(z["A_TP"])
        if z["P_K"] != z["A_K"] or d != int(z["gained"]) - int(z["lost"]):
            raise ValueError(c)
        values.append((c, ap[c], 100 * d / int(z["positive"]), d))
    total = [mean(v[j] for v in values) for j in [1, 2]]
    if (
        abs(total[0] - ap["macro"]) > 1e-8
        or abs(total[1] - float(ref["delta_pp"])) > 1e-8
    ):
        raise ValueError("inconsistent macro")
    net = sum(r[-1] for r in values)
    if net != int(obj["all"]["P_TP"]) - int(obj["all"]["A_TP"]):
        raise ValueError("inconsistent count")
    return [*values, ("十类汇总", *total, net)]


def draw(font, bold, output):
    # Two panels share the same units and zero. Do not silently clip changed results.
    image = Image.new("RGB", (1760, 1190), "white")
    d = ImageDraw.Draw(image)

    def label(x, y, text, size=28, color=INK, heavy=False, align="lm"):
        face = ImageFont.truetype(str(bold if heavy else font), size)
        d.text((x, y), str(text), fill=color, font=face, anchor=align)

    label(66, 66, "固定每件产品的报警面积后，缺陷定位改善了多少？", 47, heavy=True)
    label(
        68,
        137,
        "P 减 A  ·  699 件产品，8,388 个视角  ·  两栏使用相同尺度，单位为百分点",
        28,
        GRAY,
    )
    label(68, 231, "类别", 29, heavy=True)
    label(300, 204, "Pixel AP 变化", 31, BLUE, True)
    label(915, 204, "固定阈值召回率变化", 31, GREEN, True)
    label(1694, 212, "命中像素", 29, heavy=True, align="rm")
    label(1694, 258, "净变化（个）", 23, GRAY, align="rm")
    for row, (c, ap, rec, net) in enumerate(rows()):
        y = 321 + row * 68
        end = row == 10
        if end:
            d.rectangle((43, y - 34, 1715, y + 35), fill="#eaf1f6")
        elif row % 2:
            d.rectangle((43, y - 34, 1715, y + 34), fill="#f7f9fb")
        label(69, y, c, 30, INK, end)
        for origin, value, color in [(300, ap, BLUE), (915, rec, GREEN)]:
            if not 0 <= value <= 6.5:
                raise ValueError("check axis bounds")
            for tick in (0, 2, 4, 6):
                x = origin + tick * 72
                if row == 0:
                    label(x, 258, tick, 23, GRAY, align="mm")
                d.line((x, y - 34, x, y + 33), fill=RULE, width=2)
            x = origin + round(72 * value)
            if value:
                d.rounded_rectangle((origin, y - 9, x, y + 9), radius=4, fill=color)
            else:
                d.ellipse(
                    (x - 6, y - 6, x + 6, y + 6), fill="white", outline=color, width=3
                )
            label(x + 18, y, f"{value:.2f}", 27, color, True)
        label(1684, y, f"{net:+,}" if net else "0", 29, INK, end, "rm")
    label(
        68,
        1083,
        "两项指标按类别等权平均，净命中数按像素合计。Holder 和 Teapot 原先已覆盖全部标注正像素。",
        26,
        INK,
    )
    label(
        68,
        1136,
        "A 为十灯局部近邻基准，P 用移位观测重排 A 的分数。结果来自已见十类，供机制分析。",
        24,
        GRAY,
    )
    with output.open("xb") as f:
        image.save(f, format="PNG", optimize=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--font", default="msyh.ttc", help="Installed CJK font")
    cli.add_argument("--bold", default="msyhbd.ttc")
    cli.add_argument("--output", type=Path, required=True, help="New PNG path")
    args = cli.parse_args()
    draw(args.font, args.bold, args.output)
