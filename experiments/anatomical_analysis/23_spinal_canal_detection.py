import argparse
from dataclasses import dataclass
from itertools import product

import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
import numpy as np
from scipy import ndimage

from core.anatomical_frame import AnatomicalFrame
from core.anatomy import VertebraAnalysis
from core.segmentation import extract_vertebra, read_mask
from core.volume import Volume


@dataclass
class AxialStack:
    images: np.ndarray
    centers: list[np.ndarray]
    z_values: np.ndarray
    extent: tuple[float, float, float, float]


def sample_axial_stack(volume: Volume, frame: AnatomicalFrame, step_mm):
    # The full ROI and one extra sample on each side keep the exterior visible.
    corners_zyx = product(*[(-0.5, size - 0.5) for size in volume.data.shape])
    corners_lps = np.array([volume.zyx_to_physical(corner) for corner in corners_zyx])
    corners_local = frame.physical_to_local(corners_lps)
    first = np.floor(corners_local.min(axis=0) / step_mm).astype(int) - 1
    last = np.ceil(corners_local.max(axis=0) / step_mm).astype(int) + 1
    x_values, y_values, z_values = [
        np.arange(start, stop + 1) * step_mm for start, stop in zip(first, last)
    ]

    # Output indices are ZYX in the local grid. Map its origin and three unit
    # steps through the existing local -> LPS -> source ZYX transforms.
    origin_local = np.array([x_values[0], y_values[0], z_values[0]])
    neighbors_local = origin_local + step_mm * np.eye(3)[::-1]
    offset = volume.physical_to_zyx(frame.local_to_physical(origin_local))
    neighbors_zyx = np.array([
        volume.physical_to_zyx(point) for point in frame.local_to_physical(neighbors_local)
    ])
    matrix = (neighbors_zyx - offset).T
    sections = ndimage.affine_transform(
        volume.data, matrix, offset,
        output_shape=(len(z_values), len(y_values), len(x_values)),
        order=0, mode="grid-constant", cval=0, prefilter=False,
    )
    return sections, x_values, y_values, z_values


def measure_holes(section, x_start, y_start, step_mm, closing_structure=None):
    connectivity = ndimage.generate_binary_structure(2, 1)
    filled = ndimage.binary_fill_holes(section, structure=connectivity)
    holes = filled & ~section
    if closing_structure is not None:
        # Bridge gaps on a copy and retain cavities already closed in the original.
        bridged = section | ndimage.binary_closing(section, structure=closing_structure)
        filled_bridged = ndimage.binary_fill_holes(bridged, structure=connectivity)
        holes |= filled_bridged & ~bridged
    labels, count = ndimage.label(holes, structure=connectivity)

    areas = np.bincount(labels.ravel())[1:] * step_mm**2
    centers_yx = np.asarray(
        ndimage.center_of_mass(holes, labels, np.arange(1, count + 1))
    ).reshape(-1, 2)
    centers_xy = centers_yx[:, ::-1] * step_mm + [x_start, y_start]
    return labels, areas, centers_xy


def plot_axial_stacks(stacks):
    level = next(iter(stacks))
    stack = stacks[level]
    index = int(np.argmin(np.abs(stack.z_values)))
    level_keys = {str(level): level for level in stacks}
    fig, ax = plt.subplots(figsize=(8, 7), layout="constrained")
    image = ax.imshow(
        stack.images[index], origin="lower", extent=stack.extent, interpolation="nearest",
        cmap=ListedColormap(["#171b23", "#a3a3a3", "#69ccf4"]), vmin=0, vmax=2,
    )
    markers = ax.scatter(*stack.centers[index].T, color="red", s=25)
    x_label = "Локальный X (мм)"
    if len(stacks) > 1:
        x_label += "\nКолесо — срез · клавиши 1–5 — позвонок"
    ax.set_xlabel(x_label)
    ax.set_ylabel("Локальный Y (мм)")
    ax.set_aspect("equal")
    title = ax.set_title("")

    def update_slice():
        image.set_data(stack.images[index])
        markers.set_offsets(stack.centers[index])
        title.set_text(
            f"L{level} · Z = {stack.z_values[index]:+.2f} мм"
            f" · полостей: {len(stack.centers[index])}"
            f" · срез {index + 1}/{len(stack.z_values)}"
        )
        fig.canvas.draw_idle()

    def scroll(event):
        nonlocal index
        if event.inaxes is not ax:
            return
        next_index = int(np.clip(index + np.sign(event.step), 0, len(stack.z_values) - 1))
        if next_index == index:
            return
        index = next_index
        update_slice()

    def change_level(event):
        nonlocal level, stack, index
        next_level = level_keys.get(event.key)
        if next_level is None or next_level == level:
            return
        z = stack.z_values[index]
        level = next_level
        stack = stacks[level]
        index = int(np.argmin(np.abs(stack.z_values - z)))
        image.set_extent(stack.extent)
        ax.set(xlim=stack.extent[:2], ylim=stack.extent[2:])
        update_slice()

    update_slice()
    fig.canvas.mpl_connect("scroll_event", scroll)
    if len(stacks) > 1:
        fig.canvas.mpl_connect("key_press_event", change_level)
    return fig


def analyze_level(vertebra, level, *, raw, gap_radius_mm):
    body_core = VertebraAnalysis(vertebra).compute_edt() >= 7.0
    body_points = np.array([
        vertebra.zyx_to_physical(index) for index in np.argwhere(body_core)
    ])
    frame = AnatomicalFrame.from_body_core(body_points)
    step_mm = float(vertebra.spacing.min())
    posterior_core_y = frame.physical_to_local(body_points)[:, 1].max()
    sections, x_values, y_values, z_values = sample_axial_stack(vertebra, frame, step_mm)

    print(f"L{level} | шаг локальной сетки: {step_mm:.4f} мм | срезов: {len(z_values)}")
    closing_structure = None
    if raw:
        print("Сырые полости | замыкание выключено")
    else:
        if gap_radius_mm > 0:
            radius_in_pixels = gap_radius_mm / step_mm
            limit = int(np.ceil(radius_in_pixels))
            dy, dx = np.ogrid[-limit:limit + 1, -limit:limit + 1]
            closing_structure = dx**2 + dy**2 <= radius_in_pixels**2
        print(f"Радиус замыкания: {gap_radius_mm:g} мм | отбор: Y > {posterior_core_y:.2f} мм")

    images = sections.astype(np.uint8)
    centers = []
    total_found = 0
    total_shown = 0
    for section, image, z in zip(sections, images, z_values):
        labels, areas, centers_xy = measure_holes(
            section, x_values[0], y_values[0], step_mm, closing_structure
        )
        keep = np.ones(len(areas), dtype=bool) if raw else centers_xy[:, 1] > posterior_core_y
        # Label zero is the exterior. Select whole cavity labels by centroid.
        image[np.concatenate(([False], keep))[labels]] = 2
        kept_areas = areas[keep]
        kept_centers = centers_xy[keep]
        centers.append(kept_centers)
        total_found += len(areas)
        total_shown += len(kept_areas)
        print(f"Z={z:+.2f} мм | найдено → показано: {len(areas)} → {len(kept_areas)}")
        for number, (area, (x, y)) in enumerate(zip(kept_areas, kept_centers), start=1):
            print(f"  #{number}: {area:.2f} мм² | локальный XYZ=({x:+.2f}, {y:+.2f}, {z:+.2f}) мм")
    print(f"L{level} | всего по срезам, найдено → показано: {total_found} → {total_shown}")

    half_step = step_mm / 2
    extent = (
        x_values[0] - half_step, x_values[-1] + half_step,
        y_values[0] - half_step, y_values[-1] + half_step,
    )
    return AxialStack(images, centers, z_values, extent)


def main():
    parser = argparse.ArgumentParser(description="Замкнутые полости на локальных аксиальных срезах")
    parser.add_argument("--all-levels", action="store_true", help="Прогнать L1–L5 вместо одного L4")
    parser.add_argument("--raw", action="store_true", help="Показать все полости исходной маски")
    parser.add_argument(
        "--gap-radius-mm", type=float, default=3.0,
        help="Радиус диска замыкания в мм, 0 выключает замыкание (по умолчанию 3)",
    )
    parser.add_argument("--no-gui", action="store_true", help="Только вывести измерения в терминал")
    args = parser.parse_args()
    if not np.isfinite(args.gap_radius_mm) or args.gap_radius_mm < 0:
        parser.error("--gap-radius-mm требует конечное неотрицательное число")

    mask = read_mask(
        "data/dataset-verse19validation/derivatives/"
        "sub-verse010/sub-verse010_seg-vert_msk.nii.gz"
    )
    levels = range(1, 6) if args.all_levels else (4,)
    stacks = {
        level: analyze_level(
            extract_vertebra(mask, level + 19), level, raw=args.raw,
            gap_radius_mm=args.gap_radius_mm,
        )
        for level in levels
    }
    if not args.no_gui:
        plot_axial_stacks(stacks)
        plt.show()


if __name__ == "__main__":
    main()
