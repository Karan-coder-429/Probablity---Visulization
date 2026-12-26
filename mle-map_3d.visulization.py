import os
import numpy as np
import plotly.graph_objects as go
import imageio.v2 as imageio

MAKE_VIDEO = False
AUTO_OPEN = True
OUT_DIR = "outputs/03_mle_map"
os.makedirs(OUT_DIR, exist_ok=True)

p = np.linspace(0.01, 0.99, 80)
lam = np.linspace(0.0, 20.0, 60)
P, L = np.meshgrid(p, lam)

post = (P ** (4 + L - 1)) * ((1 - P) ** (1 + L - 1))
post /= np.max(post, axis=1, keepdims=True)

fig = go.Figure(data=[go.Surface(x=P, y=L, z=post, colorscale="Plasma")])
fig.update_layout(
    template="plotly_dark",
    title="MLE (lambda=0 -> 0.8) vs MAP (lambda>0 -> pulled to 0.5)",
    scene=dict(xaxis_title="p", yaxis_title="Prior lambda", zaxis_title="Norm Posterior"),
)
fig.write_html(f"{OUT_DIR}/mle_map_3d.html", auto_open=AUTO_OPEN)

if MAKE_VIDEO:
    frames = []
    for k in range(60):
        ang = 2 * np.pi * k / 60
        fig.update_layout(scene_camera=dict(eye=dict(x=2.2 * np.cos(ang), y=2.2 * np.sin(ang), z=1.15)))
        frames.append(imageio.imread(fig.to_image(format="png", width=960, height=640, scale=1)))
    imageio.mimsave(f"{OUT_DIR}/mle_map_3d_orbit.mp4", frames, fps=20, codec="libx264", quality=8)