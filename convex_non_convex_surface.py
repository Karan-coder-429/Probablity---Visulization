import os
import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import imageio.v2 as imageio

MAKE_VIDEO = False
AUTO_OPEN = True
OUT_DIR = "outputs/04c_convex_vs_nonconvex"
os.makedirs(OUT_DIR, exist_ok=True)

w = np.linspace(-3, 3, 70)
W1, W2 = np.meshgrid(w, w)
convex_z = 0.6 * (W1 - 0.5) ** 2 + 0.8 * (W2 + 0.4) ** 2
nonconvex_z = (W1**2 - W2**2) * 0.25 + 0.6 * np.sin(2.5 * W1) * np.cos(2.5 * W2) + 2.5

fig = make_subplots(
    rows=1, cols=2,
    specs=[[{"type": "surface"}, {"type": "surface"}]],
    subplot_titles=["Convex Bowl (BCE)", "Non-Convex Waves & Saddle"],
)
fig.add_trace(go.Surface(x=W1, y=W2, z=convex_z, colorscale="Teal", showscale=False), row=1, col=1)
fig.add_trace(go.Surface(x=W1, y=W2, z=nonconvex_z, colorscale="Inferno", showscale=False), row=1, col=2)
fig.update_layout(template="plotly_dark", title="Convex vs Non-Convex Loss Surface")
fig.write_html(f"{OUT_DIR}/convex_vs_nonconvex_3d.html", auto_open=AUTO_OPEN)

if MAKE_VIDEO:
    frames = []
    for k in range(60):
        ang = 2 * np.pi * k / 60
        fig.update_layout(scene_camera=dict(eye=dict(x=2.2 * np.cos(ang), y=2.2 * np.sin(ang), z=1.15)))
        frames.append(imageio.imread(fig.to_image(format="png", width=960, height=640, scale=1)))
    imageio.mimsave(f"{OUT_DIR}/convex_vs_nonconvex_3d_orbit.mp4", frames, fps=20, codec="libx264", quality=8)