"""Render each figure bundle's plot.py to /tmp/fig_<name>.png for visual inspection (scratch)."""
import runpy, sys, os
import silico_figures
orig = silico_figures.save_figure_bundle
def patched(fig, name, *a, **k):
    fig.write_image(f"/tmp/fig_{name}.png", width=1100, height=fig.layout.height or 560, scale=1)
    return None
silico_figures.save_figure_bundle = patched
for n in sys.argv[1:]:
    runpy.run_path(os.path.join("figures", n, "plot.py"), run_name="__main__")
    print("rendered", n)
