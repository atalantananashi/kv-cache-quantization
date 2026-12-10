"""Render publication figures from the CSV outputs using Pillow."""
import csv
import sys
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

REPORTS = Path(__file__).resolve().parents[1] / "reports"
COLORS = ("#1e70d1", "#bd492f", "#008171", "#7448a9", "#536171")


def load(name):
    with (REPORTS / name).open(encoding="utf-8") as file:
        return list(csv.DictReader(file))


def plot(file, title, caption, xlabels, ticks, series, y_label, whiskers=None):
    image = Image.new("RGB", (1100, 660), "#f8fafc")
    draw = ImageDraw.Draw(image)

    def label(point, string, size=20, color="#16253c", anchor=None):
        draw.text(point, string, font=ImageFont.truetype(("arial.ttf" if sys.platform == "win32" else "DejaVuSans.ttf"), size),
                  fill=color, anchor=anchor)

    label((55, 39), title, 30)
    label((55, 83), caption, 18)
    label((98, 133), y_label, 17)
    x0, x1, y0, y1 = 98, 1030, 515, 162
    xs = [x0 + 40 + i * (x1 - x0 - 80) / (len(xlabels) - 1) for i in range(len(xlabels))]

    def y(value):
        return y0 - (value - ticks[0]) * (y0 - y1) / (ticks[-1] - ticks[0])

    for tick in ticks:
        yy = y(tick)
        draw.line((x0, yy, x1, yy), fill="#d5dde7", width=1)
        label((x0 - 11, yy), str(tick), 17, anchor="rm")
    for x, name in zip(xs, xlabels):
        label((x, y0 + 15), name, 18, anchor="mt")
    legend_x = 64
    for index, (name, numbers) in enumerate(series):
        color = COLORS[index]
        points = list(zip(xs, map(y, numbers)))
        draw.line(points, fill=color, width=4)
        for x, yy in points:
            draw.ellipse((x - 5, yy - 5, x + 5, yy + 5), fill=color)
        if whiskers and name in whiskers:
            for x, (low, high) in zip(xs, whiskers[name]):
                offset = (index - .5) * 13
                low_y, high_y = y(low), y(high)
                draw.line((x + offset, low_y, x + offset, high_y), fill=color, width=2)
                for yy in (low_y, high_y):
                    draw.line((x + offset - 4, yy, x + offset + 4, yy), fill=color, width=2)
        draw.line((legend_x, 607, legend_x + 23, 607), fill=color, width=4)
        label((legend_x + 31, 607), name, 17, anchor="lm")
        legend_x += 190
    image.save(REPORTS / file)


def select(rows, **filters):
    return [row for row in rows if all(row[k] == str(v) for k, v in filters.items())]


def main():
    baseline = load("summary.csv")
    blocks = load("block_summary.csv")
    modes = ("FP32", "INT8 token", "INT8 mixed", "INT4 token", "INT4 mixed")
    plot("01_context.png", "Точность при росте контекста",
         "Выбросы ×12 в четырёх каналах ключей", ("128", "512", "2048"),
         range(40, 101, 10),
         [(mode, [float(r["value_accuracy_pct"]) for r in select(baseline, mode=mode, amplitude=12)])
          for mode in modes], "Точность, %")
    plot("02_amplitude.png", "Чувствительность к выбросам", "2048 позиций",
         ("×1", "×4", "×12"), range(-40, 11, 10),
         [(mode, [float(r["delta_vs_fp32_pp"]) for r in select(baseline, mode=mode, length=2048)])
          for mode in modes[1:]], "Разница с FP32, п. п.")
    names = (("Систематические", "systematic"), ("С редкими пиками", "sparse_spikes"))
    groups = {name: select(blocks, scenario=scenario, recent=0) for name, scenario in names}
    plot("03_blocks.png", "INT4 при разных размерах блока",
         "Без остатка FP32. Вертикальные линии показывают парные 95% интервалы.",
         ("32", "128", "512", "2048"), range(-4, 2),
         [(name, [float(r["delta_pp"]) for r in rows]) for name, rows in groups.items()],
         "Разница с FP32, п. п.",
         {name: [(float(r["ci_low_pp"]), float(r["ci_high_pp"])) for r in rows]
          for name, rows in groups.items()})
    residual = select(blocks, scenario="sparse_spikes", block=2048)
    plot("04_residual.png", "FP32-остаток и возраст ключей",
         "Блок 2048, редкие пики. По 64 запроса на каждую группу в одном сиде.",
         ("0 позиций", "32 позиции", "128 позиций"), range(64, 71),
         [("Старые ключи", [float(r["old_pct"]) for r in residual]),
          ("Последние 128", [float(r["recent_pct"]) for r in residual])], "Точность, %")
    plot("05_memory.png", "Сколько памяти занимает FP32-остаток",
         "2048 позиций. Учтены упакованные коды, масштабы и ключи FP32.",
         ("0 позиций", "32 позиции", "128 позиций"), range(100, 161, 10),
         [(f"Блок {size}", [int(r["cache_bytes"]) / 1024
                            for r in select(blocks, scenario="systematic", block=size)])
          for size in (32, 128, 512, 2048)], "Объём KV, КиБ")


if __name__ == "__main__":
    main()
