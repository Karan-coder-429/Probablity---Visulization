import os
import numpy as np
import plotly.graph_objects as go
import imageio.v2 as imageio

MAKE_VIDEO = False
AUTO_OPEN = True
OUT_DIR = "outputs/04a_feature_mapping"
os.makedirs(OUT_DIR, exist_ok=True)

theta = np.linspace(0, 2 * np.pi, 200)
x1, x2 = 4.0 * np.cos(theta), 4.0 * np.sin(theta)
g = np.linspace(-5, 5, 60)
X1, X2 = np.meshgrid(g, g)

fig = go.Figure()
fig.add_trace(go.Surface(x=X1, y=X2, z=X1**2 + X2**2, opacity=0.45, colorscale="Blues", name="z = x1^2 + x2^2"))
fig.add_trace(go.Scatter3d(x=x1, y=x2, z=np.zeros_like(x1), mode="lines", line=dict(color="cyan", width=6), name="Circle z=0"))
fig.add_trace(go.Scatter3d(x=x1, y=x2, z=np.full_like(x1, 16.0), mode="lines", line=dict(color="gold", width=7), name="Lifted z=16"))

fig.update_layout(
    template="plotly_dark",
    title="Feature Mapping: x1^2 + x2^2 = 16 -> Plane z = 16",
    scene=dict(xaxis_title="x1", yaxis_title="x2", zaxis_title="x1^2 + x2^2"),
)
fig.write_html(f"{OUT_DIR}/feature_mapping_3d.html", auto_open=AUTO_OPEN)

if MAKE_VIDEO:
    frames = []
    for k in range(60):
        ang = 2 * np.pi * k / 60
        fig.update_layout(scene_camera=dict(eye=dict(x=2.2 * np.cos(ang), y=2.2 * np.sin(ang), z=1.15)))
        frames.append(imageio.imread(fig.to_image(format="png", width=960, height=640, scale=1)))
    imageio.mimsave(f"{OUT_DIR}/feature_mapping_3d_orbit.mp4", frames, fps=20, codec="libx264", quality=8)