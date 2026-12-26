import os
import numpy as np
import plotly.graph_objects as go
import imageio.v2 as imageio

MAKE_VIDEO = False
AUTO_OPEN = True
OUT_DIR = "outputs/06_sigmoid_control"
os.makedirs(OUT_DIR, exist_ok=True)

x = np.linspace(-6, 6, 120)
configs = [
    ("theta0=-2 (shift right)", -2.0, 1.5, 0.0),
    ("theta0=+2 (shift left)", 2.0, 1.5, 1.0),
    ("theta1=6 (steep step)", 0.0, 6.0, 2.0),
    ("theta1=-3 (flipped)", 0.0, -3.0, 3.0),
]

fig = go.Figure()
for label, t0, t1, lane in configs:
    y = 1.0 / (1.0 + np.exp(-(t0 + t1 * x)))
    fig.add_trace(go.Scatter3d(x=x, y=np.full_like(x, lane), z=y, mode="lines", line=dict(width=6), name=label))

fig.update_layout(
    template="plotly_dark",
    title="Sigmoid Control: Shift, Steepness, Flip",
    scene=dict(xaxis_title="x", yaxis_title="Config Lane", zaxis_title="sigma"),
)
fig.write_html(f"{OUT_DIR}/sigmoid_control_3d.html", auto_open=AUTO_OPEN)

if MAKE_VIDEO:
    frames = []
    for k in range(60):
        ang = 2 * np.pi * k / 60
        fig.update_layout(scene_camera=dict(eye=dict(x=2.2 * np.cos(ang), y=2.2 * np.sin(ang), z=1.15)))
        frames.append(imageio.imread(fig.to_image(format="png", width=960, height=640, scale=1)))
    imageio.mimsave(f"{OUT_DIR}/sigmoid_control_3d_orbit.mp4", frames, fps=20, codec="libx264", quality=8)