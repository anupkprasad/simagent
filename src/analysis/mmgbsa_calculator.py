"""MM-GBSA binding free energy calculation via gmx_MMPBSA.

Supports protein–glycan, protein–small-molecule, and multi-chain protein–protein
complexes from GROMACS trajectories (`.tpr` + `.xtc` + `.top`). Selections use
MDAnalysis syntax and automatically benefit from ``chain_residue_map.json``
translation when ``chainID`` is specified.
"""

from __future__ import annotations

import csv
import logging
import os
import re
import shutil
import subprocess
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
from langchain.tools import tool

from .glycan_pose import find_glycan_resname
from .summary_logger import append_analysis_summary

logger = logging.getLogger(__name__)

_SOLVENT_AND_ION_RESNAMES = frozenset({
    "SOL", "HOH", "WAT", "TIP3", "TIP3P", "TIP", "SPC", "SPCE", "OPC",
    "NA", "CL", "K", "MG", "CA", "ZN", "NA+", "CL-", "K+", "MG2", "CA2",
})

_PROTEIN_RESNAMES = frozenset({
    "ALA", "ARG", "ASN", "ASP", "CYS", "GLN", "GLU", "GLY", "HIS", "ILE",
    "LEU", "LYS", "MET", "PHE", "PRO", "SER", "THR", "TRP", "TYR", "VAL",
    "HID", "HIE", "HIP", "HSD", "HSE", "HSP", "CYX", "CYM", "ASH", "GLH",
    "LYN", "SEP", "TPO", "PTR", "ACE", "NME",
})


def _resolve_sim_file(
    working_dir: Path,
    explicit: Optional[str],
    patterns: Sequence[str],
) -> Optional[Path]:
    """Find a trajectory/topology file relative to ``working_dir`` or sibling dirs."""
    if explicit:
        p = Path(explicit)
        if p.is_file():
            return p.resolve()
        for base in (working_dir, working_dir.parent):
            cand = base / explicit
            if cand.is_file():
                return cand.resolve()

    search_roots = [working_dir]
    if working_dir.name == "analysis":
        search_roots.extend([
            working_dir.parent / "hpc",
            working_dir.parent / "simsetup",
            working_dir.parent,
        ])
    else:
        search_roots.extend([
            working_dir / "hpc",
            working_dir / "simsetup",
            working_dir / "analysis",
        ])

    for root in search_roots:
        if not root.is_dir():
            continue
        for pat in patterns:
            matches = sorted(root.glob(pat))
            if matches:
                return matches[0].resolve()
    return None


def _auto_detect_ligand_selection(universe: Any, working_dir: Path) -> Optional[str]:
    """Detect a bound glycan or non-protein/non-solvent ligand selection."""
    glycan = find_glycan_resname(str(working_dir))
    if glycan:
        sel = f"resname {glycan}"
        if universe.select_atoms(sel).n_atoms > 0:
            return sel

    non_prot = universe.select_atoms("not protein")
    for res in non_prot.residues:
        rn = str(res.resname).strip().upper()
        if rn not in _SOLVENT_AND_ION_RESNAMES and rn not in _PROTEIN_RESNAMES:
            return f"resname {res.resname.strip()}"
    return None


def _write_ndx_file(
    ndx_path: Path,
    receptor_indices_1based: Sequence[int],
    ligand_indices_1based: Sequence[int],
) -> None:
    """Write a GROMACS ``.ndx`` file with ``[ Receptor ]`` (0) and ``[ Ligand ]`` (1)."""
    def _format_group(name: str, indices: Sequence[int]) -> str:
        lines = [f"[ {name} ]"]
        row: List[str] = []
        for idx in indices:
            row.append(f"{idx:6d}")
            if len(row) == 15:
                lines.append(" ".join(row))
                row = []
        if row:
            lines.append(" ".join(row))
        return "\n".join(lines)

    text = (
        _format_group("Receptor", receptor_indices_1based)
        + "\n\n"
        + _format_group("Ligand", ligand_indices_1based)
        + "\n"
    )
    ndx_path.write_text(text, encoding="utf-8")


def _write_mmpbsa_input(
    in_path: Path,
    *,
    igb: int = 5,
    saltcon: float = 0.15,
    startframe: int = 1,
    endframe: int = -1,
    interval: int = 1,
    decompose: bool = False,
) -> None:
    """Write a ``gmx_MMPBSA`` input file for MM-GBSA."""
    end_line = f"  endframe={endframe},\n" if endframe and endframe > 0 else ""
    lines = [
        "&general",
        "  sys_name=\"MMGBSA\",",
        f"  startframe={startframe},",
    ]
    if end_line:
        lines.append(end_line.rstrip("\n"))
    lines.extend([
        f"  interval={interval},",
        "  forcefields=\"oldff/leaprc.ff99SB,leaprc.gaff2\",",
        "/",
        "&gb",
        f"  igb={igb},",
        f"  saltcon={saltcon},",
        "/",
    ])
    if decompose:
        lines.extend([
            "&decomp",
            "  idecomp=2,",
            "  dec_verbose=3,",
            "  print_res=\"within 4\",",
            "/",
        ])
    in_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _parse_final_results_dat(dat_path: Path) -> Dict[str, Dict[str, float]]:
    """Parse ``FINAL_RESULTS_MMPBSA.dat`` Delta (Complex - Receptor - Ligand) table.

    Supports both ``gmx_MMPBSA 1.7+`` (Unicode ``ΔVDWAALS``, ``ΔGGAS``, ``ΔTOTAL``
    with 7 numeric columns: Average, SD(Prop.), SD, SEM(Prop.), SEM, Block SD, Block SEM)
    and classic ``MMPBSA.py`` (``VDWAALS``, ``DELTA G gas``, ``DELTA TOTAL`` with 3 columns).
    """
    if not dat_path.is_file():
        return {}
    text = dat_path.read_text(encoding="utf-8", errors="ignore")
    in_delta = False
    metrics: Dict[str, Dict[str, float]] = {}
    key_map = {
        "VDWAALS": "VDWAALS",
        "ΔVDWAALS": "VDWAALS",
        "EEL": "EEL",
        "ΔEEL": "EEL",
        "EGB": "EGB",
        "ΔEGB": "EGB",
        "ESURF": "ESURF",
        "ΔESURF": "ESURF",
        "DELTA G GAS": "DELTA G gas",
        "GGAS": "DELTA G gas",
        "ΔGGAS": "DELTA G gas",
        "DELTA G SOLV": "DELTA G solv",
        "GSOLV": "DELTA G solv",
        "ΔGSOLV": "DELTA G solv",
        "DELTA TOTAL": "DELTA TOTAL",
        "TOTAL": "DELTA TOTAL",
        "ΔTOTAL": "DELTA TOTAL",
    }
    row_re = re.compile(
        r"^\s*(Δ?VDWAALS|Δ?EEL|Δ?EGB|Δ?ESURF|DELTA G gas|Δ?GGAS|DELTA G solv|Δ?GSOLV|DELTA TOTAL|Δ?TOTAL)\s+"
        r"((?:[-+]?\d+(?:\.\d+)?\s*)+)$",
        re.IGNORECASE,
    )
    for line in text.splitlines():
        if re.search(r"Delta\s*\(Complex\s*-\s*Receptor\s*-\s*Ligand\)", line, re.IGNORECASE):
            in_delta = True
            continue
        if in_delta:
            m = row_re.match(line)
            if m:
                raw_key = m.group(1).strip().upper()
                norm_key = key_map.get(raw_key, raw_key)
                nums = [float(x) for x in m.group(2).split()]
                if len(nums) >= 5:
                    # Average, SD(Prop.), SD, SEM(Prop.), SEM, ...
                    mean_val, sd_val, sem_val = nums[0], nums[2], nums[4]
                elif len(nums) >= 3:
                    mean_val, sd_val, sem_val = nums[0], nums[1], nums[2]
                else:
                    continue
                metrics[norm_key] = {
                    "mean": mean_val,
                    "sd": sd_val,
                    "sem": sem_val,
                }
            elif "DELTA TOTAL" in metrics and line.strip().startswith("---"):
                break
    return metrics


def _plot_mmgbsa_components(
    metrics: Dict[str, Dict[str, float]],
    output_png: Path,
    title: str = "MM-GBSA Binding Free Energy Components",
) -> None:
    """Plot MM-GBSA energy decomposition bar chart with error bars."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    order = ["VDWAALS", "EEL", "EGB", "ESURF", "DELTA G gas", "DELTA G solv", "DELTA TOTAL"]
    labels = [k for k in order if k in metrics]
    if not labels:
        return
    means = [metrics[k]["mean"] for k in labels]
    sds = [metrics[k]["sd"] for k in labels]
    colors = ["#4c78a8" if k != "DELTA TOTAL" else "#e45756" for k in labels]

    fig, ax = plt.subplots(figsize=(8.0, 4.6), dpi=150)
    x = np.arange(len(labels))
    ax.bar(x, means, yerr=sds, capsize=4, color=colors, edgecolor="#222222", linewidth=0.7)
    ax.axhline(0.0, color="#333333", linewidth=0.8)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=20, ha="right", fontsize=9)
    ax.set_ylabel("Energy (kcal/mol)", fontsize=10)
    ax.set_title(title, fontsize=11)
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    fig.tight_layout()
    output_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_png, dpi=150)
    plt.close(fig)


def parse_delta_frames(csv_path: Path) -> np.ndarray:
    """Per-frame Delta TOTAL (kcal/mol) from gmx_MMPBSA ``FINAL_RESULTS_MMPBSA.csv``.

    Reads the ``Delta Energy Terms`` block (``Frame #,...,TOTAL``) written by
    gmx_MMPBSA. Returns one value per frame in trajectory order.
    """
    lines = csv_path.read_text(encoding="utf-8", errors="ignore").splitlines()
    start = next(
        (i for i, ln in enumerate(lines) if ln.strip().lower() == "delta energy terms"),
        None,
    )
    if start is None or start + 2 >= len(lines):
        raise ValueError(f"No 'Delta Energy Terms' block in {csv_path}")
    header = [h.strip() for h in lines[start + 1].split(",")]
    col = header.index("TOTAL")
    values: List[float] = []
    for ln in lines[start + 2:]:
        if not ln.strip() or "," not in ln:
            break
        parts = ln.split(",")
        try:
            values.append(float(parts[col]))
        except (ValueError, IndexError):
            break
    return np.asarray(values, dtype=float)


def _smooth_centered(y: np.ndarray, window: int) -> np.ndarray:
    """Centered moving average with edge padding (same length as ``y``)."""
    if window <= 1 or len(y) < 2:
        return y.copy()
    if window % 2 == 0:
        window += 1  # odd window keeps output length equal to input length
    half = window // 2
    padded = np.pad(y, (half, half), mode="edge")
    return np.convolve(padded, np.ones(window) / window, mode="valid")


def plot_mmgbsa_trajectories(
    series: Sequence[Dict[str, Any]],
    output_png: Path,
    *,
    smooth_ns: float = 1.0,
    title: str = "MM-GBSA binding energy over trajectory",
    reference_label: Optional[str] = None,
) -> None:
    """Line plot of per-frame MM-GBSA ΔG vs time for many simulations.

    Each item in ``series`` is a dict with keys ``label``, ``time_ns`` (array),
    and ``dg`` (per-frame ΔG, kcal/mol). Each system is drawn as a faint raw
    trace plus a bold smoothed line (``smooth_ns`` centered moving average).
    The legend shows the trajectory mean, sorted from most to least favorable.
    """
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    if not series:
        raise ValueError("No MM-GBSA series to plot")

    dt_ns = float(np.median(np.diff(series[0]["time_ns"]))) if len(series[0]["time_ns"]) > 1 else 0.1
    window = max(1, int(round(smooth_ns / dt_ns)))

    ordered = sorted(series, key=lambda s: float(np.mean(s["dg"])))
    cmap = plt.get_cmap("tab20")
    colors = [cmap(i % 20) for i in range(len(ordered))]

    fig, ax = plt.subplots(figsize=(11.5, 6.0), dpi=200)
    for color, item in zip(colors, ordered):
        t = np.asarray(item["time_ns"], dtype=float)
        y = np.asarray(item["dg"], dtype=float)
        mean = float(np.mean(y))
        is_ref = reference_label is not None and item["label"] == reference_label
        lw = 2.8 if is_ref else 1.4
        line_color = "#1d3557" if is_ref else color
        ax.plot(t, y, color=line_color, lw=0.5, alpha=0.22, zorder=1)
        ax.plot(
            t, _smooth_centered(y, window),
            color=line_color, lw=lw, zorder=3,
            label=f"{item['label']}  {mean:.1f}",
        )
    ax.axhline(0, color="#bbbbbb", lw=0.8, zorder=0)
    ax.set_xlabel("Time (ns)")
    ax.set_ylabel("MM-GBSA binding energy (kcal/mol)")
    ax.set_title(title)
    ax.grid(axis="y", linestyle="--", alpha=0.3)
    handles, labels = ax.get_legend_handles_labels()
    ax.legend(
        handles, labels, title="Simulation   20 ns mean",
        loc="upper left", bbox_to_anchor=(1.01, 1.0),
        fontsize=7, title_fontsize=8, frameon=False,
    )
    fig.tight_layout()
    output_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_png, dpi=200)
    plt.close(fig)


def _resolve_gmx_mmpbsa_cmd(n_procs: int) -> Tuple[List[str], Optional[str]]:
    """Return command prefix for ``gmx_MMPBSA`` (with ``mpirun`` when ``n_procs > 1``)."""
    gmx_mmpbsa = shutil.which("gmx_MMPBSA")
    if not gmx_mmpbsa:
        env_bin = Path(os.sys.executable).resolve().parent / "gmx_MMPBSA"
        if env_bin.is_file():
            gmx_mmpbsa = str(env_bin)
    if not gmx_mmpbsa:
        return [], "gmx_MMPBSA executable not found on PATH or in current Python environment."

    if n_procs and int(n_procs) > 1:
        mpirun = shutil.which("mpirun")
        if not mpirun:
            env_mpi = Path(os.sys.executable).resolve().parent / "mpirun"
            if env_mpi.is_file():
                mpirun = str(env_mpi)
        if mpirun:
            return [mpirun, "-np", str(int(n_procs)), "--oversubscribe", gmx_mmpbsa], None
        logger.warning("mpirun not found; falling back to serial gmx_MMPBSA.")

    return [gmx_mmpbsa], None


@tool
def calculate_mmgbsa(
    working_dir: str,
    topology_file: Optional[str] = None,
    trajectory_file: Optional[str] = None,
    topol_file: Optional[str] = None,
    receptor_selection: str = "protein",
    ligand_selection: Optional[str] = None,
    igb: int = 5,
    saltcon: float = 0.15,
    startframe: int = 1,
    endframe: int = -1,
    interval: int = 1,
    n_procs: int = 1,
    decompose: bool = False,
) -> Dict[str, Any]:
    """Calculate MM-GBSA binding free energy (Delta G) using ``gmx_MMPBSA``.

    Builds a GROMACS ``index.ndx`` from MDAnalysis selections (supporting
    ``chainID`` + ``resid`` via ``chain_residue_map.json``), runs ``gmx_MMPBSA``
    (serially or with ``mpirun -np n_procs``), writes
    ``analysis/mmgbsa_summary.csv`` and ``analysis/mmgbsa_energy.png``, and
    logs the result to ``analysis_summary.txt``.

    Args:
        working_dir: Simulation or analysis directory.
        topology_file: Path to ``.tpr`` file (auto-detected if omitted).
        trajectory_file: Path to ``.xtc``/``.trr`` file (auto-detected if omitted).
        topol_file: Path to GROMACS ``.top`` file (auto-detected if omitted).
        receptor_selection: MDAnalysis selection for receptor (default ``"protein"``).
        ligand_selection: MDAnalysis selection for ligand/glycan (auto-detected if omitted).
        igb: Generalized Born model (1, 2, 5, 7, or 8; default 5 = GB-OBC2).
        saltcon: Salt concentration in M (default 0.15).
        startframe: First frame (1-based, default 1).
        endframe: Last frame (-1 for all frames).
        interval: Frame stride (default 1).
        n_procs: Number of MPI ranks (>1 uses ``mpirun`` if available).
        decompose: Whether to run per-residue energy decomposition (``&decomp``).
    """
    wd = Path(working_dir).resolve()
    analysis_dir = wd if wd.name == "analysis" else wd / "analysis"
    mmgbsa_dir = analysis_dir / "mmgbsa"
    mmgbsa_dir.mkdir(parents=True, exist_ok=True)

    tpr = _resolve_sim_file(wd, topology_file, ("md.tpr", "prod*.tpr", "*.tpr"))
    xtc = _resolve_sim_file(wd, trajectory_file, ("md_noPBC.xtc", "md_center.xtc", "md.xtc", "*.xtc"))
    top = _resolve_sim_file(wd, topol_file, ("topol.top", "*.top"))

    if not tpr:
        return {"success": False, "error": f"No .tpr topology file found under {wd}"}
    if not xtc:
        return {"success": False, "error": f"No .xtc trajectory file found under {wd}"}
    if not top:
        return {"success": False, "error": f"No .top topology file found under {wd}"}

    cmd_prefix, err = _resolve_gmx_mmpbsa_cmd(n_procs)
    if err:
        return {"success": False, "error": err}

    try:
        import MDAnalysis as mda

        u = mda.Universe(str(tpr), str(xtc))
        rec_atoms = u.select_atoms(receptor_selection)
        if rec_atoms.n_atoms == 0:
            return {"success": False, "error": f"Receptor selection matched 0 atoms: {receptor_selection}"}

        lig_sel = ligand_selection or _auto_detect_ligand_selection(u, wd)
        if not lig_sel:
            return {"success": False, "error": "Could not auto-detect ligand/glycan selection; pass ligand_selection."}
        lig_atoms = u.select_atoms(lig_sel)
        if lig_atoms.n_atoms == 0:
            return {"success": False, "error": f"Ligand selection matched 0 atoms: {lig_sel}"}

        rec_idx = [int(i) + 1 for i in rec_atoms.indices]
        lig_idx = [int(i) + 1 for i in lig_atoms.indices]
    except Exception as exc:
        return {"success": False, "error": f"Failed to build receptor/ligand index groups: {exc}"}

    ndx_path = mmgbsa_dir / "index.ndx"
    in_path = mmgbsa_dir / "mmpbsa.in"
    dat_path = mmgbsa_dir / "FINAL_RESULTS_MMPBSA.dat"
    csv_raw_path = mmgbsa_dir / "FINAL_RESULTS_MMPBSA.csv"

    _write_ndx_file(ndx_path, rec_idx, lig_idx)
    _write_mmpbsa_input(
        in_path,
        igb=igb,
        saltcon=saltcon,
        startframe=startframe,
        endframe=endframe,
        interval=interval,
        decompose=decompose,
    )

    cmd = [
        *cmd_prefix,
        "-O",
        "-i", str(in_path),
        "-cs", str(tpr),
        "-ci", str(ndx_path),
        "-cg", "0", "1",
        "-ct", str(xtc),
        "-cp", str(top),
        "-o", str(dat_path),
        "-eo", str(csv_raw_path),
        "-nogui",
    ]
    logger.info("Running MM-GBSA: %s", " ".join(cmd))

    env = os.environ.copy()
    env_bin = str(Path(os.sys.executable).resolve().parent)
    if env_bin not in env.get("PATH", ""):
        env["PATH"] = f"{env_bin}:{env.get('PATH', '')}"

    try:
        proc = subprocess.run(
            cmd,
            cwd=str(mmgbsa_dir),
            env=env,
            capture_output=True,
            text=True,
            check=False,
        )
    except Exception as exc:
        return {"success": False, "error": f"Failed to launch gmx_MMPBSA: {exc}"}

    if proc.returncode != 0 or not dat_path.is_file():
        tail = (proc.stderr or proc.stdout or "")[-1200:]
        return {
            "success": False,
            "error": f"gmx_MMPBSA failed (exit {proc.returncode}): {tail}",
            "command": " ".join(cmd),
        }

    metrics = _parse_final_results_dat(dat_path)
    if not metrics or "DELTA TOTAL" not in metrics:
        return {
            "success": False,
            "error": f"Could not parse DELTA TOTAL from {dat_path}",
            "dat_file": str(dat_path),
        }

    summary_csv = analysis_dir / "mmgbsa_summary.csv"
    with summary_csv.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh)
        writer.writerow(["component", "mean_kcal_mol", "sd_kcal_mol", "sem_kcal_mol"])
        for comp, vals in metrics.items():
            writer.writerow([comp, f"{vals['mean']:.4f}", f"{vals['sd']:.4f}", f"{vals['sem']:.4f}"])

    plot_png = analysis_dir / "mmgbsa_energy.png"
    _plot_mmgbsa_components(metrics, plot_png)

    dt = metrics["DELTA TOTAL"]
    summary_text = (
        f"MM-GBSA (igb={igb}, saltcon={saltcon} M): "
        f"DELTA TOTAL = {dt['mean']:.2f} +/- {dt['sd']:.2f} kcal/mol "
        f"(SEM {dt['sem']:.2f}; receptor='{receptor_selection}', ligand='{lig_sel}')"
    )
    try:
        append_analysis_summary(str(analysis_dir), "MM-GBSA Binding Free Energy", summary_text)
    except Exception:
        pass

    return {
        "success": True,
        "delta_g_mean_kcal_mol": dt["mean"],
        "delta_g_sd_kcal_mol": dt["sd"],
        "delta_g_sem_kcal_mol": dt["sem"],
        "components": metrics,
        "summary_csv": str(summary_csv),
        "plot_file": str(plot_png),
        "dat_file": str(dat_path),
        "receptor_selection": receptor_selection,
        "ligand_selection": lig_sel,
    }


@tool
def plot_mmgbsa_comparison(
    working_dir: str,
    sim_dirs: Optional[List[str]] = None,
    output_file: str = "analysis/mmgbsa_comparison.png",
) -> Dict[str, Any]:
    """Compare MM-GBSA binding free energies (DELTA TOTAL) across campaign simulations.

    Reads ``analysis/mmgbsa_summary.csv`` (or ``analysis/mmgbsa/FINAL_RESULTS_MMPBSA.dat``)
    from each simulation directory and writes ``analysis/mmgbsa_comparison.csv``
    and ``analysis/mmgbsa_comparison.png``.
    """
    wd = Path(working_dir).resolve()
    candidates: List[Path] = []
    if sim_dirs:
        candidates = [Path(d).resolve() for d in sim_dirs if Path(d).is_dir()]
    else:
        for child in sorted(wd.iterdir()):
            if child.is_dir() and (
                (child / "analysis" / "mmgbsa_summary.csv").is_file()
                or (child / "analysis" / "mmgbsa" / "FINAL_RESULTS_MMPBSA.dat").is_file()
            ):
                candidates.append(child)

    rows: List[Tuple[str, float, float, float]] = []
    for sim_dir in candidates:
        csv_path = sim_dir / "analysis" / "mmgbsa_summary.csv"
        dat_path = sim_dir / "analysis" / "mmgbsa" / "FINAL_RESULTS_MMPBSA.dat"
        dt: Optional[Dict[str, float]] = None
        if csv_path.is_file():
            with csv_path.open(encoding="utf-8") as fh:
                for row in csv.DictReader(fh):
                    if row.get("component", "").strip() == "DELTA TOTAL":
                        dt = {
                            "mean": float(row["mean_kcal_mol"]),
                            "sd": float(row["sd_kcal_mol"]),
                            "sem": float(row["sem_kcal_mol"]),
                        }
                        break
        elif dat_path.is_file():
            parsed = _parse_final_results_dat(dat_path)
            dt = parsed.get("DELTA TOTAL")
        if dt is not None:
            rows.append((sim_dir.name, dt["mean"], dt["sd"], dt["sem"]))

    if not rows:
        return {"success": False, "error": f"No MM-GBSA results found under {wd}"}

    rows.sort(key=lambda r: r[1])  # Most favorable (most negative) first
    out_png = wd / output_file
    out_png.parent.mkdir(parents=True, exist_ok=True)
    out_csv = out_png.with_suffix(".csv")

    with out_csv.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh)
        writer.writerow(["simulation", "delta_g_mean_kcal_mol", "delta_g_sd_kcal_mol", "delta_g_sem_kcal_mol"])
        for name, mean, sd, sem in rows:
            writer.writerow([name, f"{mean:.4f}", f"{sd:.4f}", f"{sem:.4f}"])

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    labels = [r[0] for r in rows]
    means = [r[1] for r in rows]
    sds = [r[2] for r in rows]

    fig, ax = plt.subplots(figsize=(max(6.5, 1.1 * len(rows) + 2.0), 4.6), dpi=150)
    x = np.arange(len(rows))
    ax.bar(x, means, yerr=sds, capsize=4, color="#2b8cbe", edgecolor="#222222", linewidth=0.7)
    ax.axhline(0.0, color="#333333", linewidth=0.8)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=25, ha="right", fontsize=9)
    ax.set_ylabel("MM-GBSA ΔG_bind (kcal/mol)", fontsize=10)
    ax.set_title("Cross-Simulation MM-GBSA Binding Free Energy Comparison", fontsize=11)
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    fig.tight_layout()
    fig.savefig(out_png, dpi=150)
    plt.close(fig)

    return {
        "success": True,
        "n_simulations": len(rows),
        "comparison_csv": str(out_csv),
        "plot_file": str(out_png),
        "ranking": [
            {"simulation": n, "mean_kcal_mol": m, "sd_kcal_mol": s, "sem_kcal_mol": e}
            for n, m, s, e in rows
        ],
    }
