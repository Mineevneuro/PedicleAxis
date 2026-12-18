import argparse
from itertools import product

import numpy as np
import matplotlib.pyplot as plt
from skimage.measure import find_contours, marching_cubes

from core.segmentation import read_mask, extract_vertebra
from core.anatomy import VertebraAnalysis
from core.anatomical_frame import AnatomicalFrame


def sample_coronal_slice(volume, frame, y0, x_values, z_values):
    section = np.zeros((len(z_values), len(x_values)), dtype=bool)

    nz, ny, nx = volume.data.shape

    for row, z in enumerate(z_values):
        for col, x in enumerate(x_values):
            point_lps = frame.local_to_physical((x, y0, z))
            index_zyx = volume.physical_to_zyx(point_lps)
            iz, iy, ix = np.rint(index_zyx).astype(int)

            if 0 <= iz < nz and 0 <= iy < ny and 0 <= ix < nx:
                section[row, col] = volume.data[iz, iy, ix]

    return section


def plot_pedicle_cross_sections(vertebra, frame, x_values, z_values, *, y_values, title):
    vertices_zyx, faces, _, _ = marching_cubes(
        vertebra.data.astype(np.float32), level=0.5, step_size=2
    )
    vertices_lps = np.array([
        vertebra.zyx_to_physical(vertex) for vertex in vertices_zyx
    ])
    vertices_local = frame.physical_to_local(vertices_lps)

    fig = plt.figure(figsize=(9, 8))
    ax = fig.add_subplot(projection="3d", computed_zorder=False)
    ax.plot_trisurf(
        vertices_local[:, 0], vertices_local[:, 1], vertices_local[:, 2],
        triangles=faces, color="lightgray", alpha=0.2, linewidth=0,
    )

    cols = np.arange(len(x_values))
    rows = np.arange(len(z_values))

    for y0, color in zip(y_values, ("tab:orange", "tab:blue"), strict=True):
        section = sample_coronal_slice(vertebra, frame, y0, x_values, z_values)
        for index, contour in enumerate(find_contours(section, 0.5)):
            # Contour coordinates are fractional (row, column) indices in the slice.
            x = np.interp(contour[:, 1], cols, x_values)
            z = np.interp(contour[:, 0], rows, z_values)
            ax.plot(
                x, np.full_like(x, y0), z, color=color, linewidth=2.5,
                label=f"Y = {y0:g} мм" if index == 0 else None,
            )

    ax.set_box_aspect(np.ptp(vertices_local, axis=0))
    ax.set_xlabel("X local (мм)")
    ax.set_ylabel("Y local (мм)")
    ax.set_zlabel("Z local (мм)")
    ax.set_title(title)
    ax.view_init(elev=25, azim=-125)
    if ax.lines:
        ax.legend(loc="upper right")
    return ax


def full_slice_grid(vertebra, frame):
    # Include the voxel edges so the grid covers the entire ROI after rotation.
    corners_zyx = product(*[(-0.5, size - 0.5) for size in vertebra.data.shape])
    corners_lps = np.array([
        vertebra.zyx_to_physical(corner) for corner in corners_zyx
    ])
    corners_local = frame.physical_to_local(corners_lps)
    x_min, _, z_min = np.floor(corners_local.min(axis=0))
    x_max, _, z_max = np.ceil(corners_local.max(axis=0))
    return np.arange(x_min - 1, x_max + 2), np.arange(z_min - 1, z_max + 2)


def build_body_frame(vertebra):
    analysis = VertebraAnalysis(vertebra)
    body_core = analysis.compute_edt() >= 7.0
    core_points = np.array([
        vertebra.zyx_to_physical(index) for index in np.argwhere(body_core)
    ])
    return AnatomicalFrame.from_body_core(core_points)


def plot_coronal_sweep(mask, x_values, z_values):
    labels = range(20, 25)
    y_values = range(10, 31, 2)
    fig, axes = plt.subplots(
        len(labels), len(y_values), figsize=(20, 7), sharex=True, sharey=True
    )
    fig.suptitle("Корональные сечения L1–L5 · локальный Y в мм")
    axes[0, 0].set_xticks([])
    axes[0, 0].set_yticks([])

    for row, label in zip(axes, labels):
        vertebra = extract_vertebra(mask, label)
        frame = build_body_frame(vertebra)
        row[0].set_ylabel(f"L{label - 19}", rotation=0, labelpad=14)
        for ax, y0 in zip(row, y_values):
            section = sample_coronal_slice(vertebra, frame, y0, x_values, z_values)
            ax.imshow(section, cmap="gray", origin="lower", interpolation="nearest",
                      vmin=0, vmax=1)

    for ax, y0 in zip(axes[0], y_values):
        ax.set_title(f"{y0}")

    fig.tight_layout(pad=0.8, w_pad=0.25, h_pad=0.25)


def plot_l4_diagnostics(vertebra, frame, x_values, z_values):
    section = sample_coronal_slice(vertebra, frame, 0.0, x_values, z_values)
    print("Bone pixels:", np.count_nonzero(section))

    fig, axes = plt.subplots(2, 3, figsize=(12, 7), sharex=True, sharey=True)

    for ax, y0 in zip(axes.flat, range(17, 23)):
        section = sample_coronal_slice(vertebra, frame, y0, x_values, z_values)
        ax.imshow(section, cmap="gray", origin="lower", interpolation="nearest",
                  vmin=0, vmax=1)
        ax.set_title(f"Y = {y0} мм")

    fig.tight_layout()

    # Берём аксиальный слой около центра интересующего сечения.
    point_lps = frame.local_to_physical((0, 20, 0))
    iz = int(np.rint(vertebra.physical_to_zyx(point_lps)[0]))
    axial = vertebra.data[iz]
    ny, nx = axial.shape

    points_local = np.empty((ny, nx, 3))
    for iy in range(ny):
        for ix in range(nx):
            point_lps = vertebra.zyx_to_physical((iz, iy, ix))
            points_local[iy, ix] = frame.physical_to_local(point_lps)

    _, ax = plt.subplots()
    ax.imshow(axial, cmap="gray", origin="lower", interpolation="nearest")

    cols = np.arange(nx)
    rows = np.arange(ny)
    ax.contour(cols, rows, points_local[:, :, 0], levels=[0], colors="cyan")
    ax.contour(cols, rows, points_local[:, :, 1], levels=[20], colors="orange")
    ax.set_title(f"L4, слой {iz} | голубая X = 0, оранжевая Y = 20 мм")

    plot_pedicle_cross_sections(
        vertebra, frame, x_values[x_values < 0], z_values,
        y_values=(20, 22), title="L4 — корональные контуры на стороне X < 0",
    )


def plot_l5_diagnostics(vertebra, frame, y_values, entries_ras):
    x_values, z_values = full_slice_grid(vertebra, frame)
    ax = plot_pedicle_cross_sections(
        vertebra, frame, x_values, z_values,
        y_values=y_values, title="L5 — корональные контуры с обеих сторон",
    )
    ax.set_proj_type("ortho")
    ax.view_init(elev=0, azim=-90)

    if entries_ras:
        entries_lps = np.asarray(entries_ras) * [-1, -1, 1]
        entries_local = frame.physical_to_local(entries_lps)
        ax.scatter(*entries_local.T, color="magenta", s=48, depthshade=False, zorder=4)
        for index, (lps, local) in enumerate(zip(entries_lps, entries_local), start=1):
            name = f"E{index}"
            ax.text(*local, f"  {name}", color="magenta", zorder=5)
            coords = ", ".join(f"{value:.3f}" for value in lps)
            offsets = ", ".join(f"Y={y0:g}: {y0 - local[1]:+.2f}" for y0 in y_values)
            print(f"{name}: LPS XYZ ({coords}) mm | local Y={local[1]:.2f} mm | ΔY ({offsets}) mm")


def main():
    parser = argparse.ArgumentParser()
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--sweep", action="store_true", help="Сетка сечений L1–L5")
    mode.add_argument("--l5-3d", action="store_true", help="Двусторонние 3D-контуры L5")
    parser.add_argument(
        "--entry-ras", action="append", type=float, nargs=3, metavar=("R", "A", "S"),
        default=[], help="Ручная точка входа в World RAS, мм. Можно повторить.",
    )
    parser.add_argument(
        "--y-planes", type=float, nargs=2, metavar=("Y1", "Y2"),
        help="Два значения локального Y для L5, мм. По умолчанию 22 и 24.",
    )
    args = parser.parse_args()
    if (args.entry_ras or args.y_planes) and not args.l5_3d:
        parser.error("--entry-ras и --y-planes требуют --l5-3d")
    y_values = args.y_planes or (22, 24)
    if not np.isfinite(y_values).all() or not np.isfinite(args.entry_ras).all():
        parser.error("Координаты и положения сечений должны быть конечными числами")

    mask = read_mask(
        "data/dataset-verse19validation/derivatives/"
        "sub-verse010/sub-verse010_seg-vert_msk.nii.gz"
    )
    x_values = np.arange(-45, 46, 1.0)
    z_values = np.arange(-25, 26, 1.0)

    if args.sweep:
        plot_coronal_sweep(mask, x_values, z_values)
    else:
        label = 24 if args.l5_3d else 23
        vertebra = extract_vertebra(mask, label)
        frame = build_body_frame(vertebra)
        if args.l5_3d:
            plot_l5_diagnostics(vertebra, frame, y_values, args.entry_ras)
        else:
            plot_l4_diagnostics(vertebra, frame, x_values, z_values)

    plt.show()


if __name__ == "__main__":
    main()
