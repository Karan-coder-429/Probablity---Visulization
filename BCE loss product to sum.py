import os
import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import imageio.v2 as imageio

MAKE_VIDEO = False
AUTO_OPEN = True
OUT_DIR = "outputs/05_log_product_to_sum"
os.makedirs(OUT_DIR, exist_ok=True)

p = np.linspace(0.05, 0.99, 60)
P1, P2 = np.meshgrid(p, p)

fig = make_subplots(
    rows=1, cols=2,
    specs=[[{"type": "surface"}, {"type": "surface"}]],
    subplot_titles=["Product: p1 * p2", "Sum: log(p1) + log(p2)"],
)
fig.add_trace(go.Surface(x=P1, y=P2, z=P1 * P2, colorscale="Cividis", showscale=False), row=1, col=1)
fig.add_trace(go.Surface(x=P1, y=P2, z=np.log(P1) + np.log(P2), colorscale="Magma", showscale=False), row=1, col=2)
fig.update_layout(template="plotly_dark", title="Log Converts Product into Sum")
fig.write_html(f"{OUT_DIR}/log_product_to_sum_3d.html", auto_open=AUTO_OPEN)

if MAKE_VIDEO:
    frames = []
    for k in range(60):
        ang = 2 * np.pi * k / 60
        fig.update_layout(scene_camera=dict(eye=dict(x=2.2 * np.cos(ang), y=2.2 * np.sin(ang), z=1.15)))
        frames.append(imageio.imread(fig.to_image(format="png", width=960, height=640, scale=1)))
    imageio.mimsave(f"{OUT_DIR}/log_product_to_sum_3d_orbit.mp4", frames, fps=20, codec="libx264", quality=8)