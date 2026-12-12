"""Scratch: run a figure bundle's plot.py and also write a PNG to scratch/png/<bundle>.png for visual inspection."""
import os, runpy, sys
import silico_figures
b = sys.argv[1]
root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
orig = silico_figures.save_figure_bundle
def patched(fig, name, *a, **k):
    os.makedirs(os.path.join(root, "scratch", "png"), exist_ok=True)
    fig.write_image(os.path.join(root, "scratch", "png", f"{name}.png"), scale=1.5)
    return orig(fig, name, *a, **k)
silico_figures.save_figure_bundle = patched
os.chdir(os.path.join(root, "figures", b))
runpy.run_path("plot.py", run_name="__main__")
