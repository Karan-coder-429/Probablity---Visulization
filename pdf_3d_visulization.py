import os
import numpy as np
import plotly.graph_objects as go
import imageio.v2 as imageio

# ==========================================
# 1. Mathematical Setup: 2D Joint Gaussian PDF
# ==========================================
mu_x, mu_y = 0.0, 0.0
sigma_x, sigma_y = 1.0, 1.0
rho = 0.5  # Correlation between X and Y

N = 90
x = np.linspace(-3.5, 3.5, N)
y = np.linspace(-3.5, 3.5, N)
X, Y = np.meshgrid(x, y)

# Bivariate Normal PDF formula:
# f(x, y) = 1 / (2 * pi * sigma_x * sigma_y * sqrt(1 - rho^2)) * exp(-z / (2 * (1 - rho^2)))
z_term = (
    ((X - mu_x) / sigma_x) ** 2
    - 2 * rho * ((X - mu_x) / sigma_x) * ((Y - mu_y) / sigma_y)
    + ((Y - mu_y) / sigma_y) ** 2
)
norm_const = 1.0 / (2.0 * np.pi * sigma_x * sigma_y * np.sqrt(1.0 - rho**2))
Z = norm_const * np.exp(-z_term / (2.0 * (1.0 - rho**2)))

# ==========================================
# 2. Highlighted Probability Region: P(-1 <= X <= 1, -1 <= Y <= 1)
# ==========================================
mask = (X >= -1.0) & (X <= 1.0) & (Y >= -1.0) & (Y <= 1.0)
Z_region = np.where(mask, Z, np.nan)

# Numerical integration (Riemann sum) to verify Volume = Probability
dx = x[1] - x[0]
dy = y[1] - y[0]
total_volume = np.sum(Z) * dx * dy
region_prob = np.nansum(Z_region) * dx * dy

print(f"Total Volume under PDF surface = {total_volume:.4f} (Must be ~1.0)")
print(f"Probability P(-1 <= X <= 1, -1 <= Y <= 1) = {region_prob:.4f}")

# ==========================================
# 3. Marginal PDFs projected on walls
# ==========================================
# Marginal f_X(x) = integral f(x,y) dy
f_X = np.sum(Z, axis=0) * dy
# Marginal f_Y(y) = integral f(x,y) dx
f_Y = np.sum(Z, axis=1) * dx

# ==========================================
# 4. Build Interactive 3D Plotly Figure
# ==========================================
fig = go.Figure()

# Main Joint PDF Surface
fig.add_trace(
    go.Surface(
        x=X,
        y=Y,
        z=Z,
        colorscale="Viridis",
        opacity=0.82,
        name="Joint PDF f(x,y)",
        colorbar=dict(title="Density f(x,y)", x=0.92),
        hovertemplate="X: %{x:.2f}<br>Y: %{y:.2f}<br>f(x,y): %{z:.4f}<extra></extra>",
    )
)

# Highlighted Volume Slice for Probability Region
fig.add_trace(
    go.Surface(
        x=X,
        y=Y,
        z=Z_region,
        colorscale=[[0, "crimson"], [1, "crimson"]],
        showscale=False,
        opacity=0.95,
        name=f"P(-1<=X,Y<=1) = {region_prob:.3f}",
        hovertemplate="Region X: %{x:.2f}<br>Y: %{y:.2f}<br>Density: %{z:.4f}<extra></extra>",
    )
)

# Marginal f_X(x) plotted on back wall (y = 3.5)
fig.add_trace(
    go.Scatter3d(
        x=x,
        y=np.full_like(x, 3.5),
        z=f_X * 0.4,  # Scaled slightly to fit cleanly on wall
        mode="lines",
        line=dict(color="cyan", width=5),
        name="Marginal f_X(x)",
    )
)

# Marginal f_Y(y) plotted on side wall (x = -3.5)
fig.add_trace(
    go.Scatter3d(
        x=np.full_like(y, -3.5),
        y=y,
        z=f_Y * 0.4,
        mode="lines",
        line=dict(color="orange", width=5),
        name="Marginal f_Y(y)",
    )
)

fig.update_layout(
    title=dict(
        text=(
            f"3D Probability Density Function (PDF) | Total Volume = {total_volume:.3f} | "
            f"Red Region Volume = P(-1≤X,Y≤1) = {region_prob:.3f}"
        ),
        font=dict(size=16, color="white"),
    ),
    template="plotly_dark",
    scene=dict(
        xaxis_title="Random Variable X",
        yaxis_title="Random Variable Y",
        zaxis_title="Density f(x, y)",
        xaxis=dict(range=[-3.5, 3.5], backgroundcolor="rgb(20, 20, 25)"),
        yaxis=dict(range=[-3.5, 3.5], backgroundcolor="rgb(20, 20, 25)"),
        zaxis=dict(range=[0, Z.max() * 1.15], backgroundcolor="rgb(20, 20, 25)"),
        camera=dict(eye=dict(x=1.6, y=-1.6, z=1.1)),
    ),
    margin=dict(l=0, r=0, b=0, t=50),
)

# ==========================================
# 5. Open Interactive 3D in Browser
# ==========================================
html_file = "pdf_3d_interactive.html"
fig.write_html(html_file, auto_open=True)
print(f"Browser interactive view opened: {os.path.abspath(html_file)}")

# ==========================================
# 6. Render Smooth 360-Degree Orbit Video (MP4)
# ==========================================
def render_orbit_video(fig_obj, output_mp4="pdf_3d_orbit.mp4", n_frames=90, fps=24):
    print("Rendering 360-degree 3D orbit video... (takes ~15-25 seconds)")
    frames = []
    radius = 2.25
    z_height = 1.05

    for i in range(n_frames):
        angle = 2.0 * np.pi * (i / n_frames)
        cam_x = radius * np.cos(angle)
        cam_y = radius * np.sin(angle)

        fig_obj.update_layout(
            scene_camera=dict(eye=dict(x=cam_x, y=cam_y, z=z_height))
        )
        # Render frame to PNG bytes in memory using kaleido
        img_bytes = fig_obj.to_image(format="png", width=1080, height=720, scale=1)
        frames.append(imageio.imread(img_bytes))

    imageio.mimsave(output_mp4, frames, fps=fps, codec="libx264", quality=8)
    print(f"3D Video saved successfully: {os.path.abspath(output_mp4)}")

render_orbit_video(fig, output_mp4="pdf_3d_orbit.mp4", n_frames=90, fps=24)