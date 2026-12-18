"""Write residue-window RMSF and DSSP outputs requested by a study goal."""

from __future__ import annotations

import logging
import re
from pathlib import Path
from typing import Iterable, List, Optional, Tuple

logger = logging.getLogger(__name__)

_WINDOW = re.compile(
    r"residues?\s+(\d+)\s*(?:[\u2013\u2014\-]|to)\s*(\d+)",
    re.IGNORECASE,
)


def residue_windows_from_goal(goal: str) -> List[Tuple[int, int]]:
    """Return unique residue windows named in *goal*, such as 150-200."""
    windows: List[Tuple[int, int]] = []
    seen = set()
    for match in _WINDOW.finditer(goal or ""):
        start, end = int(match.group(1)), int(match.group(2))
        if start > end:
            start, end = end, start
        if end - start < 1 or (start, end) in seen:
            continue
        seen.add((start, end))
        windows.append((start, end))
    return windows


def window_output_names(start: int, end: int) -> Tuple[Tuple[str, ...], Tuple[str, ...]]:
    """Accepted RMSF and DSSP filenames for one residue window."""
    rmsf = (
        f"rmsf_{start}-{end}.png",
        f"rmsf_{start}to{end}.png",
    )
    dssp = (
        f"dssp_{start}-{end}_heatmap.png",
        f"dssp_{start}to{end}_heatmap.png",
    )
    return rmsf, dssp


def _has_any(directory: Path, names: Iterable[str]) -> bool:
    return any((directory / name).is_file() and (directory / name).stat().st_size > 0 for name in names)


def missing_window_outputs(analysis_dir: str | Path, goal: str) -> List[str]:
    """Return missing window plot names for a goal that asks for residue windows."""
    directory = Path(analysis_dir)
    missing: List[str] = []
    text = (goal or "").lower()
    wants_rmsf = "rmsf" in text
    wants_dssp = "dssp" in text
    if not wants_rmsf and not wants_dssp:
        return missing
    for start, end in residue_windows_from_goal(goal):
        rmsf_names, dssp_names = window_output_names(start, end)
        if wants_rmsf and not _has_any(directory, rmsf_names):
            missing.append(rmsf_names[0])
        if wants_dssp and not _has_any(directory, dssp_names):
            missing.append(dssp_names[0])
    return missing


def _read_rmsf(path: Path) -> Tuple[List[int], List[float]]:
    residues: List[int] = []
    values: List[float] = []
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        if not line.strip() or line.lstrip().startswith("#"):
            continue
        parts = line.split()
        if len(parts) < 2:
            continue
        residues.append(int(float(parts[0])))
        values.append(float(parts[1]))
    return residues, values


def write_rmsf_window(analysis_dir: str | Path, start: int, end: int) -> Optional[str]:
    """Write the residue-window RMSF table and bar plot from ``rmsf.dat``."""
    directory = Path(analysis_dir)
    source = directory / "rmsf.dat"
    if not source.is_file():
        return None
    residues, values = _read_rmsf(source)
    picked = [(res, val) for res, val in zip(residues, values) if start <= res <= end]
    if len(picked) < 2:
        logger.info("RMSF window %s-%s is outside %s", start, end, source)
        return None
    dat_path = directory / f"rmsf_{start}-{end}.dat"
    png_path = directory / f"rmsf_{start}-{end}.png"
    with dat_path.open("w", encoding="utf-8") as handle:
        handle.write("# Residue RMSF(Angstrom)\n")
        for res, val in picked:
            handle.write(f"{res}\t{val:.4f}\n")
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        fig, ax = plt.subplots(figsize=(10, 4.2))
        ax.bar([res for res, _ in picked], [val for _, val in picked], color="#3b6ea5", width=0.8)
        ax.set_xlabel("Residue")
        ax.set_ylabel("RMSF (Å)")
        ax.set_title(f"RMSF residues {start}–{end}")
        ax.set_xlim(start - 1, end + 1)
        fig.tight_layout()
        fig.savefig(png_path, dpi=160)
        plt.close(fig)
    except Exception as exc:
        logger.warning("RMSF window plot failed for %s: %s", directory, exc)
        return None
    return str(png_path)


def _find_topology_and_trajectory(sim_dir: Path) -> Tuple[Optional[str], Optional[str]]:
    hpc = sim_dir / "hpc"
    topology = None
    trajectory = None
    for name in ("md.tpr", "topol.tpr"):
        candidate = hpc / name
        if candidate.is_file():
            topology = str(candidate)
            break
    for name in ("mdWrap.xtc", "md.xtc", "md_wrap.xtc"):
        candidate = hpc / name
        if candidate.is_file():
            trajectory = str(candidate)
            break
    return topology, trajectory


def ensure_window_outputs(sim_dir: str | Path, goal: str) -> List[str]:
    """Create missing residue-window RMSF and DSSP files for one simulation."""
    root = Path(sim_dir)
    analysis_dir = root / "analysis" if (root / "analysis").is_dir() or root.name != "analysis" else root
    if root.name == "analysis":
        analysis_dir = root
        root = root.parent
    analysis_dir.mkdir(parents=True, exist_ok=True)
    written: List[str] = []
    text = (goal or "").lower()
    windows = residue_windows_from_goal(goal)
    if not windows:
        return written

    if "rmsf" in text:
        for start, end in windows:
            rmsf_names, _ = window_output_names(start, end)
            if _has_any(analysis_dir, rmsf_names):
                continue
            path = write_rmsf_window(analysis_dir, start, end)
            if path:
                written.append(path)

    if "dssp" in text:
        topology, trajectory = _find_topology_and_trajectory(root)
        for start, end in windows:
            _, dssp_names = window_output_names(start, end)
            if _has_any(analysis_dir, dssp_names):
                continue
            if not topology or not trajectory:
                logger.warning("DSSP window %s-%s skipped; topology or trajectory missing in %s", start, end, root)
                continue
            try:
                from src.analysis.dssp_analyzer import analyze_secondary_structure

                result = analyze_secondary_structure.func(
                    topology_file=topology,
                    trajectory_file=trajectory,
                    selection=f"protein and resid {start}:{end}",
                    output_prefix=f"dssp_{start}to{end}",
                    create_heatmap=True,
                    working_dir=str(analysis_dir),
                )
                if result.get("success"):
                    written.append(str(analysis_dir / f"dssp_{start}to{end}_heatmap.png"))
                else:
                    logger.warning(
                        "DSSP window %s-%s failed for %s: %s",
                        start,
                        end,
                        root.name,
                        result.get("error") or result.get("message"),
                    )
            except Exception as exc:
                logger.warning("DSSP window %s-%s failed for %s: %s", start, end, root.name, exc)
    return written
