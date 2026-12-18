"""Research experiment on one local axial slice of L4."""

import argparse
from importlib import import_module

import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
from matplotlib.colors import ListedColormap
import numpy as np

from core.anatomical_frame import AnatomicalFrame
from core.anatomy import VertebraAnalysis
from core.segmentation import extract_vertebra, read_mask
from core.volume import Volume


def find_gates(bone, canal, x_values, y_values, center_xy):
    row = int(np.argmin(np.abs(y_values - center_xy[1])))
    cols = np.flatnonzero(canal[row])
    if not len(cols):
        raise ValueError("Строка центроида не пересекает полость канала")

    gates = {}
    for side, edge in ((-1, cols[0]), (1, cols[-1])):
        col = edge + side
        points = []
        while 0 <= col < len(x_values) and bone[row, col]:
            points.append((x_values[col], y_values[row]))
            col += side
        gates[side] = np.asarray(points, dtype=float).reshape(-1, 2)
    return gates


def trace_ray(start, gate, bone, edt, x_values, y_values, step):
    direction = gate - start
    gate_distance = np.linalg.norm(direction)
    direction /= gate_distance

    # Between successive grid-edge crossings the ray is in one pixel.
    distances = [np.array([0.0])]
    for axis, values in enumerate((x_values, y_values)):
        if abs(direction[axis]) > 1e-12:
            edges = values[0] + (np.arange(len(values) + 1) - 0.5) * step
            distances.append((edges - start[axis]) / direction[axis])
    cuts = np.unique(np.concatenate(distances))
    cuts = cuts[np.r_[True, np.diff(cuts) > 1e-9]]
    midpoints = start + ((cuts[:-1] + cuts[1:]) / 2)[:, None] * direction
    indices = np.floor((midpoints - [x_values[0], y_values[0]]) / step + 0.5).astype(int)
    cols, rows = indices.T
    valid = (cols >= 0) & (cols < len(x_values)) & (rows >= 0) & (rows < len(y_values))
    inside = np.zeros(len(midpoints), dtype=bool)
    inside[valid] = bone[rows[valid], cols[valid]]
    anterior_background = np.flatnonzero(~inside & (cuts[1:] <= 0))
    posterior_background = np.flatnonzero(~inside & (cuts[:-1] >= 0))
    if not anterior_background.size or not posterior_background.size:
        return None

    first_inside = anterior_background[-1] + 1
    end_index = posterior_background[0]
    anterior_distance = cuts[first_inside]
    exit_distance = cuts[end_index]
    if exit_distance <= gate_distance:
        return None

    # The cross-section only locates P. Score a fixed 6 mm window along the ray.
    lower, upper = gate_distance - 3.0, gate_distance + 3.0
    score = None
    if lower >= anterior_distance and upper <= exit_distance:
        window = slice(first_inside, end_index)
        intersects_window = (cuts[:-1][window] < upper) & (cuts[1:][window] > lower)
        score = float(edt[rows[window][intersects_window], cols[window][intersects_window]].min())
    return start + anterior_distance * direction, start + exit_distance * direction, score


def find_candidates(bone, edt, x_values, y_values, gates, step):
    core_rows, core_cols = np.where(edt >= 7.0)
    starts = np.column_stack((x_values[core_cols], y_values[core_rows]))
    all_segments = []
    candidates = {-1: [], 1: []}
    rejected = {"выход до P или нет границы": 0, "пересечение или касание X=0": 0}
    for side, points in gates.items():
        for gate in points:
            for start in starts[starts[:, 1] < gate[1]]:
                all_segments.append((start, gate))
                result = trace_ray(start, gate, bone, edt, x_values, y_values, step)
                if result is None:
                    rejected["выход до P или нет границы"] += 1
                    continue
                anterior, entry, score = result
                # X varies linearly along the segment, so the ends bound it.
                if min(anterior[0] * side, entry[0] * side) <= 1e-9:
                    rejected["пересечение или касание X=0"] += 1
                    continue
                candidates[side].append((anterior, entry, score))
    return all_segments, candidates, rejected


def plot_experiment(bone, edt, canal, center, gates, segments, candidates, xs, ys, step):
    fig, axes = plt.subplots(1, 2, figsize=(13, 7), sharex=True, sharey=True, layout="constrained")
    base = bone.astype(np.uint8)
    base[canal] = 2
    base[edt >= 7] = 3
    extent = (xs[0] - step / 2, xs[-1] + step / 2, ys[0] - step / 2, ys[-1] + step / 2)
    palette = ListedColormap(["#171b23", "#a3a3a3", "#69ccf4", "#f3df91"])
    for ax in axes:
        ax.imshow(base, origin="lower", extent=extent, interpolation="nearest", cmap=palette, vmin=0, vmax=3)
        ax.axvline(0, color="white", linestyle="--", linewidth=0.8, alpha=0.7)
        ax.scatter(*center, s=18, color="white")
        for points in gates.values():
            ax.scatter(*points.T, s=18, color="magenta", zorder=4)
        ax.set(xlabel="Локальный X (мм)", ylabel="Локальный Y (мм)", aspect="equal")
    axes[0].add_collection(LineCollection(segments, colors="white", linewidths=0.5, alpha=0.08))
    axes[0].set_title(f"Все направления body core → P ({len(segments)})")
    total = sum(map(len, candidates.values()))
    axes[1].set_title(f"Кандидаты до передней границы маски ({total})")
    for side, paths in candidates.items():
        color = "#ffa84c" if side < 0 else "#59edac"
        axes[1].add_collection(LineCollection([(anterior, entry) for anterior, entry, _ in paths],
                                               colors=color, linewidths=0.7, alpha=0.16))
        if paths:
            exits = np.array([entry for _, entry, _ in paths])
            axes[1].scatter(*exits.T, s=8, color="red", zorder=5)
        scored = [path for path in paths if path[2] is not None]
        if scored:
            anterior, entry, _ = max(scored, key=lambda path: path[2])
            axes[1].plot([anterior[0], entry[0]], [anterior[1], entry[1]], color=color, linewidth=2)
    fig.suptitle("L4 · локальный Z = −2 мм | голубой — канал, жёлтый — body core, пурпурный — P")
    return fig


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--no-gui", action="store_true", help="Вывести только численные результаты")
    args = parser.parse_args()
    canal_experiment = import_module("experiments.anatomical_analysis.23_spinal_canal_detection")
    mask = read_mask("data/dataset-verse19validation/derivatives/sub-verse010/sub-verse010_seg-vert_msk.nii.gz")
    vertebra = extract_vertebra(mask, 23)
    distance = VertebraAnalysis(vertebra).compute_edt()
    core_points = np.array([vertebra.zyx_to_physical(i) for i in np.argwhere(distance >= 7)])
    frame = AnatomicalFrame.from_body_core(core_points)
    step = float(vertebra.spacing.min())
    distance_volume = Volume(distance, vertebra.spacing, vertebra.origin, vertebra.direction)
    stack, xs, ys, zs = canal_experiment.sample_axial_stack(distance_volume, frame, step)
    slice_index = int(np.argmin(np.abs(zs + 2)))
    edt = stack[slice_index]
    bone = edt > 0  # Nearest-neighbor sampling of the source EDT preserves its binary support.

    labels, areas, centers = canal_experiment.measure_holes(bone, xs[0], ys[0], step)
    posterior = frame.physical_to_local(core_points)[:, 1].max()
    midline = int(np.argmin(np.abs(xs)))
    eligible = np.intersect1d(np.flatnonzero(centers[:, 1] > posterior), np.unique(labels[:, midline]) - 1)
    if not len(eligible):
        raise ValueError("На выбранном срезе нет замкнутой центральной полости позади body core")
    canal_index = eligible[np.argmax(areas[eligible])]
    canal = labels == canal_index + 1
    center = centers[canal_index]
    gates = find_gates(bone, canal, xs, ys, center)
    segments, candidates, rejected = find_candidates(bone, edt, xs, ys, gates, step)

    print(f"L4 | Z={zs[slice_index]:+.2f} мм | канал {areas[canal_index]:.0f} мм² | центроид XY={center}")
    print(f"Направлений: {len(segments)} | отсеяно: {rejected}")
    for side, name in ((-1, "правая"), (1, "левая")):
        paths = candidates[side]
        scored = [path for path in paths if path[2] is not None]
        print(f"{name}: P={len(gates[side])} точек, выходов={len(paths)}, полное окно EDT={len(scored)}")
        if scored:
            anterior, entry, score = max(scored, key=lambda path: path[2])
            length = np.linalg.norm(entry - anterior)
            print(f"  max(min EDT)={score:.2f} мм | длина отрезка={length:.2f} мм")
            print(f"  E local XY={entry.round(2)} | передняя граница local XY={anterior.round(2)}")

    if not args.no_gui:
        plot_experiment(bone, edt, canal, center, gates, segments, candidates, xs, ys, step)
        plt.show()


if __name__ == "__main__":
    main()
