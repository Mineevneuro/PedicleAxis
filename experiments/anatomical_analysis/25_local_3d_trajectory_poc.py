"""Lift one right-sided L4 candidate from experiment 24 into the local 3D grid."""

import argparse
from importlib import import_module

import matplotlib.pyplot as plt
import numpy as np
from skimage.measure import marching_cubes

from core.anatomical_frame import AnatomicalFrame
from core.anatomy import VertebraAnalysis
from core.segmentation import extract_vertebra, read_mask
from core.volume import Volume


def trace_volume(start, gate, edt, axes, step):
    direction = gate - start
    at_gate = np.linalg.norm(direction)
    direction /= at_gate
    crossings = [np.array([0.0])]
    for axis, values in enumerate(axes):
        if abs(direction[axis]) > 1e-12:
            edges = values[0] + (np.arange(len(values) + 1) - 0.5) * step
            crossings.append((edges - start[axis]) / direction[axis])
    cuts = np.unique(np.concatenate(crossings))
    cuts = cuts[np.r_[True, np.diff(cuts) > 1e-9]]
    middle = start + ((cuts[:-1] + cuts[1:]) / 2)[:, None] * direction
    origin = np.array([axis[0] for axis in axes])
    indices = np.floor((middle - origin) / step + 0.5).astype(int)[:, ::-1]
    valid = np.all((indices >= 0) & (indices < edt.shape), axis=1)
    distances = np.zeros(len(middle))
    distances[valid] = edt[tuple(indices[valid].T)]

    anterior_background = np.flatnonzero((distances <= 0) & (cuts[1:] <= 0))
    posterior_background = np.flatnonzero((distances <= 0) & (cuts[:-1] >= 0))
    if not anterior_background.size or not posterior_background.size:
        return None
    first = anterior_background[-1] + 1
    last = posterior_background[0]
    if cuts[last] <= at_gate:
        return None
    lower, upper = at_gate - 3.0, at_gate + 3.0
    score = None
    if cuts[first] <= lower and cuts[last] >= upper:
        on_window = (cuts[first:last] < upper) & (cuts[first + 1:last + 1] > lower)
        score = float(distances[first:last][on_window].min())
    return start + cuts[first] * direction, start + cuts[last] * direction, score


def prepare_control(edt, axes, step, posterior, axial, canal_experiment):
    xs, ys, zs = axes
    plane = int(np.argmin(np.abs(zs + 2)))
    section = edt[plane]
    bone = section > 0
    labels, areas, centers = canal_experiment.measure_holes(bone, xs[0], ys[0], step)
    midline = int(np.argmin(np.abs(xs)))
    eligible = np.intersect1d(np.flatnonzero(centers[:, 1] > posterior), np.unique(labels[:, midline]) - 1)
    if not eligible.size:
        raise RuntimeError("На контрольном срезе не найден канал")
    canal = eligible[np.argmax(areas[eligible])]
    gates = axial.find_gates(bone, labels == canal + 1, xs, ys, centers[canal])
    _, candidates, _ = axial.find_candidates(bone, section, xs, ys, {-1: gates[-1]}, step)
    scored = [path for path in candidates[-1] if path[2] is not None]
    if not scored:
        raise RuntimeError("На контрольном срезе нет правого кандидата с EDT")
    anterior, entry, score = max(scored, key=lambda path: path[2])

    # Recover P at its axial transect and find a body-core anchor on the same line.
    slope = (entry[0] - anterior[0]) / (entry[1] - anterior[1])
    gate_y = gates[-1][0, 1]
    gate_x = anterior[0] + (gate_y - anterior[1]) * slope
    anchor_rows = np.flatnonzero((ys > anterior[1]) & (ys < gate_y))
    anchor_xs = anterior[0] + (ys[anchor_rows] - anterior[1]) * slope
    anchor_cols = np.floor((anchor_xs - xs[0]) / step + 0.5).astype(int)
    core = np.flatnonzero(section[anchor_rows, anchor_cols] >= 7)
    if not core.size:
        raise RuntimeError("Контрольная прямая не пересекает body core в проверенных рядах")
    index = core[np.argmin(np.abs(ys[anchor_rows[core]]))]
    anchor = np.array([anchor_xs[index], ys[anchor_rows[index]], zs[plane]])
    gate = np.array([gate_x, gate_y, zs[plane]])
    return anchor, gate, (np.r_[anterior, zs[plane]], np.r_[entry, zs[plane]], score)


def plot_paths(edt, axes, step, gate, paths):
    vertices, faces, _, _ = marching_cubes((edt > 0).astype(np.float32), level=0.5, step_size=2)
    vertices = vertices[:, ::-1] * step + [axis[0] for axis in axes]
    fig = plt.figure(figsize=(10, 8), layout="constrained")
    ax = fig.add_subplot(projection="3d", computed_zorder=False)
    ax.plot_trisurf(*vertices.T, triangles=faces, color="lightgray", alpha=0.18, linewidth=0)
    for offset, path in paths.items():
        anterior, entry, _ = path
        ax.plot(*np.stack((anterior, entry)).T, linewidth=2, label=f"Сдвиг Z {offset:+g} мм")
    ax.scatter(*gate, color="magenta", s=35, label="P", depthshade=False)
    ax.set(xlabel="Локальный X (мм)", ylabel="Локальный Y (мм)", zlabel="Локальный Z (мм)",
           title="L4 · одна точка P · правый отрезок")
    ax.set_box_aspect(np.ptp(vertices, axis=0))
    ax.view_init(elev=24, azim=-26)
    ax.legend(loc="upper right")
    return fig


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--no-gui", action="store_true", help="Вывести результаты в терминал")
    args = parser.parse_args()
    axial = import_module("experiments.anatomical_analysis.24_axial_trajectory_poc")
    canal = import_module("experiments.anatomical_analysis.23_spinal_canal_detection")
    mask = read_mask("data/dataset-verse19validation/derivatives/sub-verse010/sub-verse010_seg-vert_msk.nii.gz")
    vertebra = extract_vertebra(mask, 23)
    distance = VertebraAnalysis(vertebra).compute_edt()
    points = np.array([vertebra.zyx_to_physical(i) for i in np.argwhere(distance >= 7)])
    frame = AnatomicalFrame.from_body_core(points)
    step = float(vertebra.spacing.min())
    volume = Volume(distance, vertebra.spacing, vertebra.origin, vertebra.direction)
    edt, xs, ys, zs = canal.sample_axial_stack(volume, frame, step)
    axes = (xs, ys, zs)
    origin = np.array([axis[0] for axis in axes])
    anchor, gate, control = prepare_control(edt, axes, step, frame.physical_to_local(points)[:, 1].max(), axial, canal)
    print(f"P local XYZ={gate.round(2)} мм | body core local XYZ={anchor.round(2)} мм")

    paths = {}
    for offset in (0, -1, 1, -2, 2):
        start = anchor + [0, 0, offset]
        col, row, plane = np.floor((start - origin) / step + 0.5).astype(int)
        result = None
        reason = "точка вышла из body core"
        if 0 <= plane < len(zs) and edt[plane, row, col] >= 7:
            result = trace_volume(start, gate, edt, axes, step)
            reason = "нет непрерывного костного отрезка через P"
        if offset == 0:
            if result is None or not all(np.allclose(a, b) for a, b in zip(result, control)):
                raise RuntimeError("Нулевой сдвиг не воспроизвёл контроль №24")
            print("Контроль 0 мм: границы и минимальный EDT совпали с №24")
        if result is None:
            print(f"Сдвиг {offset:+g} мм: {reason}")
            continue
        anterior, entry, score = result
        if max(anterior[0], entry[0]) >= -1e-9:
            print(f"Сдвиг {offset:+g} мм: пересечение или касание X=0")
            continue
        paths[offset] = result
        value = f"{score:.2f} мм" if score is not None else "окно ±3 мм не поместилось"
        print(f"Сдвиг {offset:+g} мм: A={anterior.round(2)}, E={entry.round(2)} мм | min EDT={value}")

    if not args.no_gui:
        plot_paths(edt, axes, step, gate, paths)
        plt.show()


if __name__ == "__main__":
    main()
