import os
import numpy as np
import plotly.graph_objects as go
import imageio.v2 as imageio

MAKE_VIDEO = False
AUTO_OPEN = True
OUT_DIR = "outputs/04b_ridge_lasso"
os.makedirs(OUT_DIR, exist_ok=True)

w = np.linspace(-2.5, 2.5, 90)
W1, W2 = np.meshgrid(w, w)
loss = (W1 - 1.5) ** 2 + 2.0 * (W2 - 1.2) ** 2

t = np.linspace(0, 2 * np.pi, 200)
s = np.linspace(-1, 1, 50)
l1_x = np.concatenate([s, s[::-1], -s, -s[::-1]])
l1_y = np.concatenate([1 - np.abs(s), -(1 - np.abs(s)), -(1 - np.abs(s)), 1 - np.abs(s)])

fig = go.Figure()
fig.add_trace(go.Surface(x=W1, y=W2, z=loss, opacity=0.65, colorscale="Viridis", name="Loss"))
fig.add_trace(go.Scatter3d(x=np.cos(t), y=np.sin(t), z=np.zeros_like(t), mode="lines", line=dict(color="cyan", width=6), name="Ridge L2"))
fig.add_trace(go.Scatter3d(x=l1_x, y=l1_y, z=np.full_like(l1_x, 0.2), mode="lines", line=dict(color="orange", width=6), name="Lasso L1"))

fig.update_layout(
    template="plotly_dark",
    title="Ridge (L2 Circle) vs Lasso (L1 Diamond)",
    scene=dict(xaxis_title="w1", yaxis_title="w2", zaxis_title="Loss"),
)
fig.write_html(f"{OUT_DIR}/ridge_lasso_3d.html", auto_open=AUTO_OPEN)

if MAKE_VIDEO:
    frames = []
    for k in range(60):
        ang = 2 * np.pi * k / 60
        fig.update_layout(scene_camera=dict(eye=dict(x=2.2 * np.cos(ang), y=2.2 * np.sin(ang), z=1.15)))
        frames.append(imageio.imread(fig.to_image(format="png", width=960, height=640, scale=1)))
    imageio.mimsave(f"{OUT_DIR}/ridge_lasso_3d_orbit.mp4", frames, fps=20, codec="libx264", quality=8)