import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation, FFMpegWriter
import h5py
import glob
import os

# Configuration
output_dir = "./"  # Current directory where .h5 files are
image_dir = "frames"
video_filename = "simulation.mp4"

# Create directory for frames
os.makedirs(image_dir, exist_ok=True)

# Read simulation data files
data_files = sorted(glob.glob(f"{output_dir}/output_step_*.h5"))

print(f"Found {len(data_files)} HDF5 data files")

if len(data_files) == 0:
    print("No output_step_*.h5 files found!")
    exit(1)

# Inspect first file to understand structure
with h5py.File(data_files[0], "r") as f:
    print(f"\nDatasets in first file: {list(f.keys())}")
    for key in f.keys():
        print(f"  {key}: shape = {f[key].shape}, dtype = {f[key].dtype}")

# Choose which dataset to visualize (adjust this based on your data)
# Common names: 'density', 'pressure', 'velocity', 'temperature', 'data', etc.
dataset_name = list(h5py.File(data_files[0], "r").keys())[1]  # Use first dataset
print(f"\nVisualizing dataset: '{dataset_name}'")

# Plot and save individual frames
for i, file in enumerate(data_files):
    with h5py.File(file, "r") as f:
        data = f[dataset_name][...]  # Read the data

    plt.figure(figsize=(10, 8))

    # Handle 1D and 2D data differently
    if data.ndim == 1:
        plt.plot(data)
        plt.ylabel("Value")
        plt.xlabel("Index")
    elif data.ndim == 2:
        plt.imshow(data, cmap="viridis", origin="lower", aspect="auto")
        plt.colorbar(label=dataset_name)
        plt.xlabel("X")
        plt.ylabel("Y")
    else:
        # For 3D data, plot a slice
        plt.imshow(data[data.shape[0] // 2, :, :], cmap="viridis", origin="lower", aspect="auto")
        plt.colorbar(label=dataset_name)
        plt.xlabel("Y")
        plt.ylabel("Z")

    plt.title(f"Simulation Step {i} - {os.path.basename(file)}")

    # Save frame
    plt.savefig(f"{image_dir}/frame_{i:04d}.png", dpi=150, bbox_inches="tight")
    plt.close()

    if (i + 1) % 10 == 0:
        print(f"Processed {i + 1}/{len(data_files)} frames")

print("All frames saved. Creating video...")

# Create MP4 video using FFMpegWriter
fig, ax = plt.subplots(figsize=(10, 8))


def animate(frame_idx):
    ax.clear()
    with h5py.File(data_files[frame_idx], "r") as f:
        data = f[dataset_name][...]

    if data.ndim == 1:
        ax.plot(data)
        ax.set_ylabel("Value")
        ax.set_xlabel("Index")
    elif data.ndim == 2:
        im = ax.imshow(data, cmap="viridis", origin="lower", aspect="auto")
        if frame_idx == 0:
            plt.colorbar(im, ax=ax, label=dataset_name)
        ax.set_xlabel("X")
        ax.set_ylabel("Y")
    else:
        im = ax.imshow(data[data.shape[0] // 2, :, :], cmap="viridis", origin="lower", aspect="auto")
        if frame_idx == 0:
            plt.colorbar(im, ax=ax, label=dataset_name)
        ax.set_xlabel("Y")
        ax.set_ylabel("Z")

    ax.set_title(f"Simulation Step {frame_idx}")
    return []


anim = FuncAnimation(fig, animate, frames=len(data_files), interval=50, blit=False)

# Save as MP4
writer = FFMpegWriter(fps=20, bitrate=1800)
anim.save(video_filename, writer=writer)
plt.close()

print(f"Video saved as {video_filename}")
