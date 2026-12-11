"""Render figure bundles' plot.py to PNG for visual checks: python scratch/render_png.py <bundle> <outname>."""
import runpy
import sys

import silico_figures

bundle, out = sys.argv[1], sys.argv[2]
cap = {}


def fake_save(fig, *a, **k):
    cap["fig"] = fig


silico_figures.save_figure_bundle = fake_save
try:
    runpy.run_path(f"figures/{bundle}/plot.py", run_name="__main__")
except SystemExit:
    pass
fig = cap["fig"]
fig.write_image(f"scratch/png/{out}.png", width=1100, height=int(fig.layout.height or 560), scale=1.4)
print("ok", out)
