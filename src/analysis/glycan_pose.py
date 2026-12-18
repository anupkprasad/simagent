"""Whole-protein to glycan pose along a trajectory.

The distance is the mass-weighted center-of-mass separation. The dihedral is
the signed twist of the two first principal axes about that COM–COM vector,
kept continuous from one frame to the next so the trace does not jump by
180 degrees. This is the pose used for a bound glycan such as xylan, not the
undirected 0–90 degree pocket axis angle.
"""

from __future__ import annotations

import csv
import logging
import os
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
from langchain.tools import tool

from .summary_logger import append_analysis_summary

logger = logging.getLogger(__name__)

# Residue names written by common glycan parameterizations (GAFF, GLYCAM, CCD).
GLYCAN_RESNAMES = frozenset({
    "XYL", "XYP", "XYS", "BGC", "BMA", "GLC", "GAL", "MAN", "FUC",
    "NAG", "NDG", "RIB", "ARA", "FUL", "A2G", "4YB", "RAM",
})

_SKIP_GRO = ("solvated", "boxed", "water", "ions", "tip3")
_COLORS = (
    "#1b9e77", "#d95f02", "#7570b3", "#e7298a", "#66a61e", "#e6ab02",
    "#a6761d", "#666666",
)


def _candidate_roots(sim_dir: Path) -> List[Path]:
    roots = [sim_dir]
    if sim_dir.name == "analysis":
        roots.append(sim_dir.parent)
        roots.append(sim_dir.parent / "hpc")
        roots.append(sim_dir.parent / "simsetup")
    else:
        roots.extend([sim_dir / "hpc", sim_dir / "analysis", sim_dir / "simsetup"])
    return [root for root in roots if root.is_dir()]


def _gro_resnames(path: Path, limit: int = 8000) -> List[str]:
    names: List[str] = []
    seen = set()
    try:
        lines = path.read_text(encoding="utf-8", errors="ignore").splitlines()
    except OSError:
        return []
    body = lines[2:] if len(lines) > 2 else lines
    for line in body[:limit]:
        if len(line) < 10:
            continue
        name = line[5:10].strip()
        if name and name not in seen:
            seen.add(name)
            names.append(name)
    return names


def _pdb_resnames(path: Path, limit: int = 8000) -> List[str]:
    names: List[str] = []
    seen = set()
    try:
        handle = path.open(encoding="utf-8", errors="ignore")
    except OSError:
        return []
    with handle:
        for i, line in enumerate(handle):
            if i > limit:
                break
            if not line.startswith(("ATOM", "HETATM")) or len(line) < 20:
                continue
            name = line[17:21].strip()
            if name and name not in seen:
                seen.add(name)
                names.append(name)
    return names


def find_glycan_resname(sim_dir: Optional[str]) -> Optional[str]:
    """Return the glycan residue name written in this simulation, if one is bound.

    Folder names are ignored. A campaign directory that merely contains the
    word "holo" does not count, and a protein-only run stays protein-only.
    """
    if not sim_dir:
        return None
    root = Path(str(sim_dir))
    if not root.is_dir():
        return None
    preferred: List[Path] = []
    other: List[Path] = []
    for base in _candidate_roots(root):
        for path in sorted(base.glob("*.gro")) + sorted(base.glob("*.pdb")):
            low = path.name.lower()
            if any(token in low for token in _SKIP_GRO):
                continue
            if any(token in low for token in ("ligand", "xyl", "glycan", "complex")):
                preferred.append(path)
            else:
                other.append(path)
    for path in preferred + other:
        names = _gro_resnames(path) if path.suffix.lower() == ".gro" else _pdb_resnames(path)
        for name in names:
            if name.upper() in GLYCAN_RESNAMES:
                return name
    return None


def _unit(vector: np.ndarray) -> np.ndarray:
    norm = float(np.linalg.norm(vector))
    if norm < 1e-8:
        raise ValueError("principal axis is undefined")
    return np.asarray(vector, dtype=float) / norm


def _continuous_axis(axis: np.ndarray, previous: Optional[np.ndarray]) -> np.ndarray:
    if previous is not None and float(np.dot(axis, previous)) < 0.0:
        return -axis
    return axis


def _axis_dihedral(axis1, axis2, com1, com2) -> float:
    hinge = np.asarray(com2, dtype=float) - np.asarray(com1, dtype=float)
    h2 = float(np.dot(hinge, hinge))
    if h2 < 1e-8:
        return float("nan")
    proj1 = axis1 - hinge * (float(np.dot(axis1, hinge)) / h2)
    proj2 = axis2 - hinge * (float(np.dot(axis2, hinge)) / h2)
    n1sq = float(np.dot(proj1, proj1))
    n2sq = float(np.dot(proj2, proj2))
    if n1sq < 1e-10 or n2sq < 1e-10:
        return float("nan")
    n1 = proj1 / np.sqrt(n1sq)
    n2 = proj2 / np.sqrt(n2sq)
    sign = 1.0 if float(np.dot(np.cross(n1, n2), hinge)) >= 0.0 else -1.0
    cosine = float(np.clip(np.dot(n1, n2), -1.0, 1.0))
    return float(sign * np.degrees(np.arccos(cosine)))


def _resolve_pair(
    topology_file: str,
    trajectory_file: str,
    working_dir: Optional[str],
) -> Tuple[Path, Path]:
    topo = Path(topology_file)
    traj = Path(trajectory_file)
    if traj.name == "md.xtc":
        wrapped = traj.with_name("mdWrap.xtc")
        if wrapped.is_file() and wrapped.stat().st_size > 0:
            traj = wrapped
    if topo.is_file() and traj.is_file():
        return topo, traj
    search: List[Path] = []
    if working_dir:
        here = Path(working_dir)
        search.append(here)
        if here.name == "analysis":
            search.append(here.parent)
            search.append(here.parent / "hpc")
        else:
            search.append(here / "hpc")
            search.append(here / "analysis")
    for base in search:
        if not base.is_dir():
            continue
        from .replicate_paths import (
            resolve_production_topology,
            resolve_production_trajectory,
        )

        hpc = base if (base / "md.xtc").is_file() or (base / "md.tpr").is_file() else base / "hpc"
        if not hpc.is_dir():
            hpc = base
        found_traj = resolve_production_trajectory(hpc) if not traj.is_file() else traj
        found_top = resolve_production_topology(hpc) if not topo.is_file() else topo
        if found_top and found_traj and found_top.is_file() and found_traj.is_file():
            return found_top, found_traj
    missing = topology_file if not topo.is_file() else trajectory_file
    raise FileNotFoundError(f"trajectory files not found: {missing}")


def _glycan_atoms(universe, resname: Optional[str]):
    if resname:
        atoms = universe.select_atoms(f"resname {resname}")
        if atoms.n_atoms >= 3:
            return atoms
    for selection in ("resname Xyl", "resname XYP", "resname XYL", "resname LIG"):
        atoms = universe.select_atoms(selection)
        if atoms.n_atoms >= 10:
            return atoms
    raise ValueError(f"glycan selection matched no atoms (resname {resname or 'auto'})")


def measure_glycan_pose(
    topology: Path,
    trajectory: Path,
    resname: Optional[str] = None,
    max_frames: int = 4000,
) -> List[Tuple[int, float, float, float]]:
    import MDAnalysis as mda

    universe = mda.Universe(str(topology), str(trajectory))
    protein = universe.select_atoms("protein")
    glycan = _glycan_atoms(universe, resname)
    if protein.n_atoms < 3 or glycan.n_atoms < 3:
        raise ValueError(
            f"selection too small: protein {protein.n_atoms}, glycan {glycan.n_atoms}"
        )
    # Heavy and light chains are separate bonded fragments. A wrapped
    # trajectory can leave them, and the glycan, in different box images.
    fragments = [universe.atoms[frag.indices] for frag in protein.fragments] or [protein]
    reference = max(range(len(fragments)), key=lambda i: len(fragments[i]))
    stride = max(1, len(universe.trajectory) // max_frames)
    rows: List[Tuple[int, float, float, float]] = []
    prev1 = prev2 = None
    for frame in universe.trajectory[::stride]:
        dimensions = getattr(frame, "dimensions", None)
        _assemble_fragments(fragments, reference, dimensions)
        com1 = np.asarray(protein.center_of_mass(), dtype=float)
        _shift_to_nearest(glycan, com1, dimensions)
        com2 = np.asarray(glycan.center_of_mass(), dtype=float)
        axis1 = _continuous_axis(_unit(protein.principal_axes()[0]), prev1)
        axis2 = _continuous_axis(_unit(glycan.principal_axes()[0]), prev2)
        prev1, prev2 = axis1, axis2
        rows.append((
            int(frame.frame),
            float(frame.time) / 1000.0,
            float(np.linalg.norm(com2 - com1)),
            _axis_dihedral(axis1, axis2, com1, com2),
        ))
    return rows


def _image_delta(delta: np.ndarray, dimensions) -> np.ndarray:
    delta = np.asarray(delta, dtype=float).reshape(3)
    if dimensions is None:
        return delta
    try:
        from MDAnalysis.lib.distances import minimize_vectors

        return np.asarray(minimize_vectors(delta.reshape(1, 3), dimensions), dtype=float).reshape(3)
    except Exception:
        box = np.asarray(dimensions[:3], dtype=float)
        if np.any(box <= 0):
            return delta
        return delta - box * np.round(delta / box)


def _shift_to_nearest(group, origin: np.ndarray, dimensions) -> None:
    try:
        group.unwrap()
    except Exception:
        pass
    com = np.asarray(group.center_of_mass(), dtype=float)
    delta = com - np.asarray(origin, dtype=float)
    shift = _image_delta(delta, dimensions) - delta
    if float(np.linalg.norm(shift)) > 1e-6:
        group.positions = group.positions + shift


def _assemble_fragments(fragments: Sequence, reference: int, dimensions) -> None:
    for group in fragments:
        try:
            group.unwrap()
        except Exception:
            pass
    origin = np.asarray(fragments[reference].center_of_mass(), dtype=float)
    for index, group in enumerate(fragments):
        if index == reference:
            continue
        _shift_to_nearest(group, origin, dimensions)


def write_pose_csv(path: Path, rows: Sequence[Tuple[int, float, float, float]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["frame", "time_ns", "distance_A", "dihedral_deg"])
        for frame, time_ns, distance, dihedral in rows:
            writer.writerow([frame, f"{time_ns:.4f}", f"{distance:.4f}", f"{dihedral:.4f}"])


def _campaign_root(working_dir: Path) -> Path:
    if working_dir.name == "analysis":
        parent = working_dir.parent
        if (parent / "hpc").is_dir() or (parent / "goal.txt").is_file():
            return parent if (parent / "goal.txt").is_file() else parent.parent
        return parent.parent if parent.parent.is_dir() else parent
    if (working_dir / "goal.txt").is_file() or any(working_dir.glob("*/hpc")):
        return working_dir
    if (working_dir.parent / "goal.txt").is_file():
        return working_dir.parent
    return working_dir


def _read_pose_csv(path: Path) -> Tuple[np.ndarray, np.ndarray]:
    distance: List[float] = []
    dihedral: List[float] = []
    with path.open(newline="") as handle:
        for row in csv.DictReader(handle):
            try:
                distance.append(float(row["distance_A"]))
                dihedral.append(float(row["dihedral_deg"]))
            except (KeyError, TypeError, ValueError):
                continue
    return np.asarray(distance), np.asarray(dihedral)


def _draw_pose_scatter(series: Sequence[Tuple[str, np.ndarray, np.ndarray, str]], output: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    output.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(8.2, 5.2))
    for label, distance, dihedral, color in series:
        if len(distance) == 0:
            continue
        ax.scatter(distance, dihedral, s=8, alpha=0.45, c=color, linewidths=0, label=label)
        ax.scatter(distance[:1], dihedral[:1], s=36, c=color, marker="*", zorder=3)
    ax.set_xlabel("Protein–glycan COM distance (Å)")
    ax.set_ylabel("Signed axis dihedral (degrees)")
    ax.set_ylim(-180, 180)
    ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(output, dpi=200)
    plt.close(fig)


def refresh_pose_comparison(campaign_dir: Path, output_file: Optional[str] = None) -> Optional[Path]:
    """Overlay every simulation's pose CSV into one campaign scatter plot."""
    csvs = sorted(campaign_dir.glob("*/analysis/com_dihedral.csv"))
    if not csvs:
        return None
    series = []
    for index, path in enumerate(csvs):
        distance, dihedral = _read_pose_csv(path)
        label = path.parent.parent.name
        series.append((label, distance, dihedral, _COLORS[index % len(_COLORS)]))
    output = campaign_dir / "analysis" / (output_file or "com_vs_dihedral.png")
    _draw_pose_scatter(series, output)
    return output


def _stats(rows: Sequence[Tuple[int, float, float, float]]) -> Dict[str, Any]:
    distance = np.asarray([row[2] for row in rows], dtype=float)
    dihedral = np.asarray([row[3] for row in rows], dtype=float)
    return {
        "n_frames": int(len(rows)),
        "distance_mean_A": float(np.nanmean(distance)),
        "distance_std_A": float(np.nanstd(distance)),
        "distance_start_A": float(distance[0]),
        "distance_end_A": float(distance[-1]),
        "dihedral_mean_deg": float(np.nanmean(dihedral)),
        "dihedral_std_deg": float(np.nanstd(dihedral)),
        "dihedral_start_deg": float(dihedral[0]),
        "dihedral_end_deg": float(dihedral[-1]),
    }


@tool
def calculate_glycan_pose(
    topology_file: str,
    trajectory_file: str,
    ligand_resname: Optional[str] = None,
    output_file: str = "com_dihedral.csv",
    working_dir: Optional[str] = None,
) -> Dict[str, Any]:
    """
    Measure the bound glycan pose on one trajectory.

    Writes the whole-protein to glycan COM distance and the signed twist of
    their first principal axes about the COM–COM vector. Use this for a
    carbohydrate ligand such as xylan (residue name Xyl). Do not use the
    undirected 0–90 degree pocket axis angle for this measurement.

    Args:
        topology_file: Production topology (.tpr or .gro).
        trajectory_file: Production trajectory (.xtc or .trr).
        ligand_resname: Glycan residue name. Read from the structure when omitted.
        output_file: CSV name inside the analysis directory.
        working_dir: Analysis directory for this simulation.

    Returns:
        Dict with success, mean distance, and the CSV path.
    """
    original = os.getcwd()
    try:
        out_dir = Path(working_dir) if working_dir else Path(original)
        out_dir.mkdir(parents=True, exist_ok=True)
        resname = ligand_resname or find_glycan_resname(str(out_dir))
        if not resname:
            parent = out_dir.parent if out_dir.name == "analysis" else out_dir
            resname = find_glycan_resname(str(parent))
        topology, trajectory = _resolve_pair(topology_file, trajectory_file, str(out_dir))
        rows = measure_glycan_pose(topology, trajectory, resname)
        if not rows:
            return {"success": False, "error": "trajectory produced no pose frames"}
        csv_path = out_dir / Path(output_file).name
        write_pose_csv(csv_path, rows)
        distance = np.asarray([row[2] for row in rows])
        dihedral = np.asarray([row[3] for row in rows])
        _draw_pose_scatter(
            [(resname or "glycan", distance, dihedral, _COLORS[0])],
            out_dir / "com_dihedral.png",
        )
        stats = _stats(rows)
        comparison = refresh_pose_comparison(_campaign_root(out_dir))
        append_analysis_summary(
            str(out_dir),
            "glycan_pose",
            stats,
            files={
                "com_dihedral_csv": str(csv_path),
                "com_dihedral_png": str(out_dir / "com_dihedral.png"),
                "comparison_png": str(comparison or ""),
            },
            metadata={"ligand_resname": resname or "", "topology": str(topology)},
        )
        return {
            "success": True,
            "ligand_resname": resname,
            "output_file": str(csv_path),
            "comparison_plot": str(comparison or ""),
            "message": (
                f"Glycan pose ({resname}): distance "
                f"{stats['distance_mean_A']:.2f} ± {stats['distance_std_A']:.2f} Å, "
                f"dihedral {stats['dihedral_mean_deg']:.1f} ± {stats['dihedral_std_deg']:.1f}°"
            ),
            **stats,
        }
    except Exception as exc:
        logger.exception("glycan pose failed: %s", exc)
        return {"success": False, "error": str(exc)}
    finally:
        os.chdir(original)


@tool
def plot_glycan_pose_comparison(
    working_dir: str,
    output_file: str = "com_vs_dihedral.png",
) -> Dict[str, Any]:
    """
    Overlay every simulation's glycan pose on one COM-versus-dihedral scatter.

    Reads ``{label}/analysis/com_dihedral.csv`` under *working_dir* and writes
    ``analysis/com_vs_dihedral.png``. Run this after each simulation has
    ``calculate_glycan_pose`` output. The plot is the combined comparison of
    binding pose, not a free-energy estimate.

    Args:
        working_dir: Campaign directory that contains one folder per simulation.
        output_file: PNG name written under ``working_dir/analysis``.

    Returns:
        Dict with success and the plot path.
    """
    try:
        root = Path(working_dir or ".")
        if root.name == "analysis":
            root = root.parent
        output = refresh_pose_comparison(root, output_file or "com_vs_dihedral.png")
        if output is None:
            return {
                "success": False,
                "error": "no com_dihedral.csv files found under the campaign",
            }
        n = len(list(root.glob("*/analysis/com_dihedral.csv")))
        return {
            "success": True,
            "output_path": str(output),
            "n_simulations": n,
            "message": f"Wrote glycan pose comparison for {n} simulation(s) to {output}",
        }
    except Exception as exc:
        logger.exception("glycan pose comparison failed: %s", exc)
        return {"success": False, "error": str(exc)}
