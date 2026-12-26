import os
import numpy as np
import plotly.graph_objects as go
import imageio.v2 as imageio

MAKE_VIDEO = False
AUTO_OPEN = True
OUT_DIR = "outputs/07_mle_peak"
os.makedirs(OUT_DIR, exist_ok=True)

p = np.linspace(0.01, 0.99, 200)
L = (p ** 4) * (1.0 - p)
l = 4.0 * np.log(p) + np.log(1.0 - p)
p_hat = 0.8

fig = go.Figure()
fig.add_trace(go.Scatter3d(x=p, y=np.zeros_like(p), z=L / np.max(L), mode="lines", line=dict(color="cyan", width=6), name="L(p)=p^4(1-p)"))
fig.add_trace(go.Scatter3d(x=p, y=np.ones_like(p), z=(l - np.min(l)) / (np.max(l) - np.min(l)), mode="lines", line=dict(color="lime", width=6), name="l(p) scaled"))
fig.add_trace(go.Scatter3d(x=[p_hat, p_hat], y=[0, 1], z=[1.0, 1.0], mode="markers", marker=dict(size=8, color="red"), name="Peak p=0.8"))

fig.update_layout(
    template="plotly_dark",
    title="MLE Peak at p = 0.8 (4 Heads, 1 Tail)",
    scene=dict(xaxis_title="p", yaxis_title="0=L(p), 1=l(p)", zaxis_title="Scaled"),
)
fig.write_html(f"{OUT_DIR}/mle_peak_3d.html", auto_open=AUTO_OPEN)

if MAKE_VIDEO:
    frames = []
    for k in range(60):
        ang = 2 * np.pi * k / 60
        fig.update_layout(scene_camera=dict(eye=dict(x=2.2 * np.cos(ang), y=2.2 * np.sin(ang), z=1.15)))
        frames.append(imageio.imread(fig.to_image(format="png", width=960, height=640, scale=1)))
    imageio.mimsave(f"{OUT_DIR}/mle_peak_3d_orbit.mp4", frames, fps=20, codec="libx264", quality=8)