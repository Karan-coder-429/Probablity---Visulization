import os
import numpy as np
import plotly.graph_objects as go
import imageio.v2 as imageio

MAKE_VIDEO = False
AUTO_OPEN = True
OUT_DIR = "outputs/02_poly_overfit"
os.makedirs(OUT_DIR, exist_ok=True)

rng = np.random.default_rng(42)
x_train = np.linspace(0, 1, 12)
y_train = np.sin(2 * np.pi * x_train) + rng.normal(0, 0.22, size=x_train.shape)
x_dense = np.linspace(0, 1, 200)
y_true = np.sin(2 * np.pi * x_dense)

fig = go.Figure()
fig.add_trace(go.Scatter3d(x=x_dense, y=np.zeros_like(x_dense), z=y_true, mode="lines", name="True sin(2*pi*x)"))
fig.add_trace(go.Scatter3d(x=x_train, y=np.zeros_like(x_train), z=y_train, mode="markers", name="Samples"))

norms = {}
for deg, lane, col in [(1, 1.0, "yellow"), (3, 2.0, "lime"), (9, 3.0, "crimson")]:
    w = np.polyfit(x_train, y_train, deg)
    y_pred = np.clip(np.polyval(w, x_dense), -4, 4)
    norms[deg] = np.linalg.norm(w)
    fig.add_trace(go.Scatter3d(
        x=x_dense, y=np.full_like(x_dense, lane), z=y_pred,
        mode="lines", line=dict(color=col, width=5),
        name=f"m={deg} (||w||={norms[deg]:.1f})",
    ))

fig.update_layout(
    template="plotly_dark",
    title=f"Poly Overfit | ||w|| m=1:{norms[1]:.1f}, m=3:{norms[3]:.1f}, m=9:{norms[9]:.1f}",
    scene=dict(xaxis_title="x", yaxis_title="Degree Lane", zaxis_title="y"),
)
fig.write_html(f"{OUT_DIR}/poly_overfit_3d.html", auto_open=AUTO_OPEN)

if MAKE_VIDEO:
    frames = []
    for k in range(60):
        ang = 2 * np.pi * k / 60
        fig.update_layout(scene_camera=dict(eye=dict(x=2.2 * np.cos(ang), y=2.2 * np.sin(ang), z=1.15)))
        frames.append(imageio.imread(fig.to_image(format="png", width=960, height=640, scale=1)))
    imageio.mimsave(f"{OUT_DIR}/poly_overfit_3d_orbit.mp4", frames, fps=20, codec="libx264", quality=8)