import os
import numpy as np
import plotly.graph_objects as go
import imageio.v2 as imageio

MAKE_VIDEO = False
AUTO_OPEN = True
OUT_DIR = "outputs/01_pmf"
os.makedirs(OUT_DIR, exist_ok=True)

x, y = np.arange(0, 6), np.arange(0, 6)
X, Y = np.meshgrid(x, y)
W = np.exp(-0.5 * ((X - 2.5) ** 2 + (Y - 2.0) ** 2) / 1.8) * (1.0 + 0.35 * np.sin(X + Y))
P = W / np.sum(W)

fig = go.Figure()
d = 0.35
for i in range(X.shape[0]):
    for j in range(X.shape[1]):
        px, py, pz = X[i, j], Y[i, j], P[i, j]
        fig.add_trace(go.Mesh3d(
            x=[px - d, px + d, px + d, px - d, px - d, px + d, px + d, px - d],
            y=[py - d, py - d, py + d, py + d, py - d, py - d, py + d, py + d],
            z=[0, 0, 0, 0, pz, pz, pz, pz],
            i=[0, 0, 4, 4, 0, 1, 1, 2, 2, 3, 3, 0],
            j=[1, 2, 5, 6, 1, 5, 2, 6, 3, 7, 0, 4],
            k=[2, 3, 6, 7, 5, 6, 6, 7, 7, 4, 4, 7],
            color="cyan", opacity=0.88, showscale=False,
            name=f"P({int(px)},{int(py)})={pz:.3f}",
        ))

fig.update_layout(
    template="plotly_dark",
    title=f"PMF 3D | Sum = {P.sum():.4f}",
    scene=dict(xaxis_title="X", yaxis_title="Y", zaxis_title="P(X=x, Y=y)"),
)
fig.write_html(f"{OUT_DIR}/pmf_3d.html", auto_open=AUTO_OPEN)

if MAKE_VIDEO:
    frames = []
    for k in range(60):
        ang = 2 * np.pi * k / 60
        fig.update_layout(scene_camera=dict(eye=dict(x=2.2 * np.cos(ang), y=2.2 * np.sin(ang), z=1.15)))
        frames.append(imageio.imread(fig.to_image(format="png", width=960, height=640, scale=1)))
    imageio.mimsave(f"{OUT_DIR}/pmf_3d_orbit.mp4", frames, fps=20, codec="libx264", quality=8)