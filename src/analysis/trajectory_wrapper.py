"""
Trajectory PBC Wrapper - Correct periodic boundary condition artefacts

Uses GROMACS ``trjconv`` to center the **protein+ligand complex** (not protein
alone) in the box and apply ``-pbc mol``.  Centering on protein only leaves
ligands (e.g. ATP) split across periodic images — the same failure mode that
``tmp/conv_sim.sh`` fixes.

If ``mdWrap.xtc`` already exists and is non-empty, wrapping is skipped unless
``force=True``.
"""
from __future__ import annotations

import logging
import re
import subprocess
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

from langchain.tools import tool

from .summary_logger import append_analysis_summary

logger = logging.getLogger(__name__)

# Production TPR first. Equilibration TPRs share a folder with md.xtc and must
# not be picked by a bare ``*.tpr`` glob (that is what sent wrap to nvt.tpr).
_PREFERRED_TPR_NAMES: Tuple[str, ...] = (
    "md.tpr",
    "prod.tpr",
    "production.tpr",
)
_EQUILIBRATION_TPR_NAMES = frozenset(
    {"minim.tpr", "em.tpr", "ions.tpr", "nvt.tpr", "npt.tpr"}
)


def find_production_tpr(directory: Optional[str]) -> Optional[str]:
    """Return ``md.tpr`` (or similar) under *directory*, not nvt/npt/minim."""
    if not directory:
        return None
    root = Path(directory)
    if not root.is_dir():
        return None
    for name in _PREFERRED_TPR_NAMES:
        direct = root / name
        if direct.is_file():
            return str(direct.resolve())
        matches = sorted(p for p in root.rglob(name) if p.is_file())
        if matches:
            return str(matches[0].resolve())
    others = sorted(
        p
        for p in root.rglob("*.tpr")
        if p.is_file() and p.name.lower() not in _EQUILIBRATION_TPR_NAMES
    )
    if others:
        return str(others[0].resolve())
    any_tpr = sorted(p for p in root.rglob("*.tpr") if p.is_file())
    if any_tpr:
        logger.warning(
            "find_production_tpr: no md.tpr under %s — using %s",
            root,
            any_tpr[0].name,
        )
        return str(any_tpr[0].resolve())
    return None


# Tried in order when ligand is omitted / not found (kinase–ATP campaigns first).
_COMMON_LIGAND_NAMES: Tuple[str, ...] = (
    "ATP",
    "ADP",
    "GTP",
    "GDP",
    "AMP",
    "ANP",
    "CNP",
    "LIG",
    "Xyl",
    "XYP",
    "XYL",
)


def _run_gmx(args: list, stdin: str = "", cwd: Optional[str] = None) -> tuple:
    """Run a GROMACS command, return (returncode, stdout, stderr)."""
    result = subprocess.run(
        args,
        input=stdin,
        capture_output=True,
        text=True,
        cwd=cwd,
    )
    return result.returncode, result.stdout, result.stderr


def _parse_group_id(text: str, group_name: str) -> Optional[str]:
    """
    Extract the integer group ID for *group_name* from ``gmx make_ndx`` output.

    Matches lines like: ``  5 Protein   ( 1234 atoms)`` — exact word-boundary
    match, case-insensitive (same as ``conv_sim.sh``).
    """
    pattern = re.compile(
        r"^\s*(\d+)\s+" + re.escape(group_name) + r"\b",
        re.IGNORECASE | re.MULTILINE,
    )
    m = pattern.search(text)
    return m.group(1) if m else None


def _list_make_ndx_groups(
    tpr_path: Path,
    work: Path,
    index_path: Optional[Path] = None,
) -> str:
    """Return combined stdout+stderr group listing from ``gmx make_ndx``."""
    cmd = ["gmx", "make_ndx", "-f", str(tpr_path)]
    if index_path and index_path.is_file():
        cmd += ["-n", str(index_path)]
    cmd += ["-o", "/dev/null"]
    _rc, stdout, stderr = _run_gmx(cmd, stdin="q\n", cwd=str(work))
    return stdout + stderr


def _resolve_ligand_group(
    ndx_output: str,
    ligand: Optional[str],
) -> Tuple[Optional[str], Optional[str]]:
    """
    Resolve ligand group id + canonical name from make_ndx listing.

    Tries the caller-provided name first, then common nucleotide / LIG names.
    """
    candidates: List[str] = []
    if ligand and str(ligand).strip() and str(ligand).strip().lower() not in (
        "auto",
        "none",
        "null",
    ):
        candidates.append(str(ligand).strip())
    candidates.extend(_COMMON_LIGAND_NAMES)

    seen = set()
    for name in candidates:
        key = name.upper()
        if key in seen:
            continue
        seen.add(key)
        lig_id = _parse_group_id(ndx_output, name)
        if lig_id is not None:
            return lig_id, name
    return None, None


def _build_protein_ligand_index(
    tpr_path: Path,
    work: Path,
    prot_id: str,
    lig_id: str,
    ligand_name: str,
    ndx_output: str,
) -> Tuple[Path, str, str]:
    """
    Create ``index_wrap.ndx`` with a named ``Protein_<LIG>`` group.

    Mirrors ``tmp/conv_sim.sh``:
      ``$PROT_ID | $LIGAND_ID`` then ``name <new> Protein_$LIGAND``.
    """
    index_path = work / "index_wrap.ndx"
    merged_name = f"Protein_{ligand_name}"

    existing_ids = [int(x) for x in re.findall(r"^\s*(\d+)\s+\S+", ndx_output, re.MULTILINE)]
    new_id = (max(existing_ids) + 1) if existing_ids else 0

    ndx_stdin = f"{prot_id} | {lig_id}\nname {new_id} {merged_name}\nq\n"
    rc, out, err = _run_gmx(
        ["gmx", "make_ndx", "-f", str(tpr_path), "-o", str(index_path)],
        stdin=ndx_stdin,
        cwd=str(work),
    )
    if rc != 0 and not index_path.exists():
        raise RuntimeError(f"gmx make_ndx merge failed (rc={rc}): {err[:500]}")

    listed = _list_make_ndx_groups(tpr_path, work, index_path=index_path)
    center_id = _parse_group_id(listed, merged_name)
    if center_id is None:
        # Fallback: last numeric group (newly appended merge).
        group_ids = re.findall(r"^\s*(\d+)\s+\S+", listed, re.MULTILINE)
        center_id = group_ids[-1] if group_ids else prot_id
        logger.warning(
            "wrap_trajectory: could not find named group %s — using id=%s",
            merged_name,
            center_id,
        )
    return index_path, center_id, merged_name


def _wrap_trajectory_impl(
    tpr_file: str,
    trajectory_file: str,
    output_file: Optional[str] = None,
    ligand: Optional[str] = "auto",
    dt: int = 100,
    working_dir: Optional[str] = None,
    skip: bool = False,
    force: bool = False,
) -> Dict[str, Any]:
    """
    Wrap a GROMACS trajectory to fix periodic boundary conditions (PBC).

    Centers the **protein+ligand complex** (auto-detected ligand by default) with
    ``gmx trjconv -pbc mol -center``, matching ``tmp/conv_sim.sh``.  Protein-only
    centering is used only when no ligand group can be found.

    If the output ``mdWrap.xtc`` already exists and is non-empty, wrapping is
    **skipped** unless ``force=True`` (or ``skip=True`` which always skips).

    Args:
        tpr_file:         GROMACS run-input file (.tpr).
        trajectory_file:  Input trajectory (.xtc / .trr), typically ``md.xtc``.
        output_file:      Output name (default ``mdWrap.xtc``) inside *working_dir*.
        ligand:           Ligand index-group / residue name (default ``\"auto\"``).
                          Pass a residue name explicitly, or ``None`` /
                          ``\"\"`` for protein-only centering.
        dt:               Output frame interval in ps (default 100).
        working_dir:      Where index + wrapped traj are written (default: traj dir).
        skip:             If True, return *trajectory_file* unchanged (no I/O).
        force:            If True, rebuild wrap even when ``mdWrap.xtc`` exists.

    Returns:
        Dict with ``success``, ``wrapped_trajectory``, ``centering_group``,
        ``skipped`` (bool), ``message``, and ``error`` on failure.
    """
    if skip:
        logger.info("wrap_trajectory: skip=True — returning original trajectory")
        return {
            "success": True,
            "wrapped_trajectory": str(Path(trajectory_file).resolve()),
            "centering_group": "skipped",
            "output_group": "skipped",
            "skipped": True,
            "message": "Wrapping skipped by caller (skip=True).",
        }

    tpr_path = Path(tpr_file).resolve()
    traj_path = Path(trajectory_file).resolve()

    if not tpr_path.exists():
        return {"success": False, "error": f"TPR file not found: {tpr_path}"}
    if not traj_path.exists():
        return {"success": False, "error": f"Trajectory not found: {traj_path}"}

    work = Path(working_dir).resolve() if working_dir else traj_path.parent
    work.mkdir(parents=True, exist_ok=True)

    if not output_file:
        output_file = "mdWrap.xtc"
    out_path = (work / output_file).resolve()

    # Already pointing at a wrapped traj — do not re-wrap into itself.
    if not force and traj_path.name == Path(output_file).name and traj_path.stat().st_size > 0:
        logger.info(
            "wrap_trajectory: input is already %s — reusing, not recreating",
            traj_path.name,
        )
        return {
            "success": True,
            "wrapped_trajectory": str(traj_path),
            "centering_group": "existing",
            "output_group": "System",
            "skipped": True,
            "message": f"Input trajectory is already wrapped ({traj_path.name}).",
        }

    # Existing mdWrap.xtc in working_dir — reuse (idempotent).
    if not force and out_path.is_file() and out_path.stat().st_size > 0:
        # If source is newer than wrap, rebuild (raw traj was replaced).
        try:
            src_mtime = traj_path.stat().st_mtime
            out_mtime = out_path.stat().st_mtime
        except OSError:
            src_mtime, out_mtime = 0.0, 1.0
        if out_mtime + 1.0 >= src_mtime:
            logger.info(
                "wrap_trajectory: %s already exists — reusing (force=False)",
                out_path.name,
            )
            return {
                "success": True,
                "wrapped_trajectory": str(out_path),
                "centering_group": "existing",
                "output_group": "System",
                "skipped": True,
                "message": (
                    f"Wrapped trajectory already exists ({out_path.name}); "
                    "skipped recreation. Pass force=True to rebuild."
                ),
            }
        logger.info(
            "wrap_trajectory: existing %s is older than source — rebuilding",
            out_path.name,
        )

    # ── Discover Protein + ligand groups (conv_sim.sh steps 1–3) ───────────
    logger.info("wrap_trajectory: listing index groups via gmx make_ndx …")
    ndx_output = _list_make_ndx_groups(tpr_path, work)

    prot_id = _parse_group_id(ndx_output, "Protein")
    if prot_id is None:
        return {
            "success": False,
            "error": "Could not detect 'Protein' group in make_ndx output",
        }

    lig_id: Optional[str] = None
    ligand_name: Optional[str] = None
    if ligand is None or str(ligand).strip() == "":
        lig_id, ligand_name = None, None
    else:
        lig_id, ligand_name = _resolve_ligand_group(ndx_output, ligand)
        if lig_id is None:
            logger.warning(
                "wrap_trajectory: ligand group %r not found — centering on Protein only",
                ligand,
            )

    index_path: Optional[Path] = None
    if lig_id is not None and ligand_name is not None:
        try:
            index_path, center_id, center_label = _build_protein_ligand_index(
                tpr_path, work, prot_id, lig_id, ligand_name, ndx_output
            )
        except RuntimeError as exc:
            return {"success": False, "error": str(exc)}
    else:
        center_id = prot_id
        center_label = "Protein"

    # ── trjconv: center on complex, write System (conv_sim.sh step 6) ─────
    trjconv_cmd = [
        "gmx",
        "trjconv",
        "-s",
        str(tpr_path),
        "-f",
        str(traj_path),
        "-o",
        str(out_path),
        "-dt",
        str(dt),
        "-pbc",
        "mol",
        "-center",
    ]
    if index_path and index_path.exists():
        trjconv_cmd += ["-n", str(index_path)]

    trjconv_stdin = f"{center_id}\n0\n"
    logger.info(
        "wrap_trajectory: gmx trjconv -center %s(id=%s) -dt %s → %s",
        center_label,
        center_id,
        dt,
        out_path.name,
    )
    rc4, _out4, err4 = _run_gmx(trjconv_cmd, stdin=trjconv_stdin, cwd=str(work))

    if not out_path.exists() or out_path.stat().st_size == 0:
        return {
            "success": False,
            "error": f"gmx trjconv failed (rc={rc4}): {err4[:500]}",
        }
    if rc4 != 0:
        # Truncated production XTCs (mdrun XTC error / disk full) make
        # trjconv exit non-zero after writing every readable frame. Keep
        # that output — discarding it forces analysis onto the corrupt md.xtc
        # whose MDAnalysis n_frames is a filesize guess (e.g. 15935 vs 773).
        logger.warning(
            "wrap_trajectory: gmx trjconv rc=%s but %s is non-empty "
            "(%s bytes) — using wrapped frames. stderr: %s",
            rc4,
            out_path.name,
            out_path.stat().st_size,
            err4[-400:] if err4 else "",
        )

    # Multi-chain complexes (e.g., antibody H+L) and protein+ligand complexes
    # can still have chains/ligands split across periodic images after single-pass
    # ``trjconv -pbc mol -center``. Re-image protein fragments and ligand onto
    # the primary protein fragment in-place while keeping all System atoms.
    try:
        _reimage_complex_in_place(tpr_path, out_path, ligand_name=ligand_name)
    except Exception as exc:
        logger.warning("wrap_trajectory: complex re-imaging post-pass skipped: %s", exc)

    wrapped_pdb: Optional[Path] = None
    try:
        wrapped_pdb = _write_mapped_pdb_for_trajectory(
            tpr_path, out_path, work=work, ligand_name=ligand_name
        )
    except Exception as exc:
        logger.warning("wrap_trajectory: mapped PDB export skipped: %s", exc)

    logger.info("wrap_trajectory: done → %s", out_path)
    result: Dict[str, Any] = {
        "success": True,
        "wrapped_trajectory": str(out_path),
        "wrapped_pdb": str(wrapped_pdb) if wrapped_pdb else None,
        "centering_group": center_label,
        "output_group": "System",
        "skipped": False,
        "ligand_group": ligand_name,
        "message": (
            f"Trajectory wrapped with PBC correction. "
            f"Centering group: {center_label}. Output: {out_path.name}"
        ),
    }

    try:
        append_analysis_summary(
            working_dir=str(work),
            analysis_type="trajectory_wrapping",
            result=result,
            stats={
                "centering_group": center_label,
                "ligand_group": ligand_name,
                "dt_ps": dt,
                "output_file": str(out_path),
            },
        )
    except Exception:
        pass

    return result


def _reimage_complex_in_place(
    tpr_path: Path,
    xtc_path: Path,
    ligand_name: Optional[str] = None,
) -> None:
    """Keep multi-chain protein fragments and bound ligand in one periodic image.

    Single-pass ``gmx trjconv -pbc mol -center`` can place separate protein
    chains (e.g., antibody H and L) or a bound ligand/glycan in adjacent
    periodic images. This post-pass unwraps each protein fragment, shifts
    secondary protein fragments to the minimum-image position nearest the
    largest fragment, and shifts any bound ligand onto the assembled protein's
    center of mass while preserving all System atoms in ``xtc_path``.
    """
    import numpy as np
    import MDAnalysis as mda
    from MDAnalysis.lib.distances import minimize_vectors

    u = mda.Universe(str(tpr_path), str(xtc_path))
    protein = u.select_atoms("protein")
    if protein.n_atoms == 0:
        return

    fragments = [u.atoms[frag.indices] for frag in protein.fragments]
    ligand = None
    if ligand_name:
        cand = u.select_atoms(f"resname {ligand_name}")
        if cand.n_atoms > 0:
            ligand = cand

    # Nothing to re-image if single-chain apo protein
    if len(fragments) <= 1 and ligand is None:
        return

    ref_idx = max(range(len(fragments)), key=lambda i: len(fragments[i]))
    tmp_path = xtc_path.with_suffix(".reimage_tmp.xtc")

    def _shift_group(group, origin: np.ndarray, box: np.ndarray) -> None:
        try:
            group.unwrap()
        except Exception:
            pass
        delta = group.center_of_mass() - origin
        imaged = np.asarray(minimize_vectors(np.asarray(delta, dtype=np.float32).reshape(1, 3), box)).reshape(3)
        shift = imaged - delta
        if float(np.linalg.norm(shift)) > 1e-5:
            group.positions = group.positions + shift

    with mda.Writer(str(tmp_path), u.atoms.n_atoms) as writer:
        for ts in u.trajectory:
            box = ts.dimensions
            if box is not None and np.all(box[:3] > 0):
                for grp in fragments:
                    try:
                        grp.unwrap()
                    except Exception:
                        pass
                origin = fragments[ref_idx].center_of_mass()
                for idx, grp in enumerate(fragments):
                    if idx != ref_idx:
                        _shift_group(grp, origin, box)
                if ligand is not None:
                    _shift_group(ligand, protein.center_of_mass(), box)
            writer.write(u.atoms)

    if tmp_path.is_file() and tmp_path.stat().st_size > 0:
        tmp_path.replace(xtc_path)
    elif tmp_path.is_file():
        tmp_path.unlink(missing_ok=True)


def _find_chain_residue_map(work: Path) -> Optional[Path]:
    """Locate ``chain_residue_map.json`` in *work* or sibling ``simsetup/``."""
    for cand in (
        work / "chain_residue_map.json",
        work / "simsetup" / "chain_residue_map.json",
        work.parent / "simsetup" / "chain_residue_map.json",
        work.parent / "chain_residue_map.json",
    ):
        if cand.is_file():
            return cand
    return None


def _write_mapped_pdb_for_trajectory(
    topology_path: Path,
    xtc_path: Path,
    *,
    work: Optional[Path] = None,
    ligand_name: Optional[str] = None,
    chain_map_path: Optional[Path] = None,
) -> Path:
    """Write ``<xtc_stem>.pdb`` preserving exact GROMACS atom order and restoring chain IDs + PDB resids.

    Uses ``chain_residue_map.json`` (when available) to restore original protein
    chain IDs (e.g., ``H``, ``L``, ``A``, ``B``) and PDB residue numbers onto
    frame 0 of *xtc_path*, and assigns any non-solvent ligand/glycan residue
    (e.g., ``Xyl``) to chain ``X``. Atom order is never changed, so loading
    ``vmd <stem>.pdb <stem>.xtc`` has zero stretched bonds.
    """
    import json
    import MDAnalysis as mda

    base_dir = work or xtc_path.parent
    cmap_file = chain_map_path or _find_chain_residue_map(base_dir)

    u = mda.Universe(str(topology_path), str(xtc_path))
    u.trajectory[0]

    # Initialize chainIDs blank (so solvent/ions don't falsely take a protein chain)
    if not hasattr(u.atoms, "chainIDs"):
        u.add_TopologyAttr("chainID", [""] * u.atoms.n_atoms)
    else:
        u.atoms.chainIDs = [""] * u.atoms.n_atoms

    if cmap_file and cmap_file.is_file():
        cmap = json.loads(cmap_file.read_text(encoding="utf-8"))
        for ch, info in cmap.get("chains", {}).items():
            for ri, pid in zip(
                info.get("traj_resindices", []),
                info.get("pdb_resids", []),
            ):
                if 0 <= int(ri) < len(u.residues):
                    res = u.residues[int(ri)]
                    res.atoms.chainIDs = str(ch)
                    res.resid = int(pid)

    # Assign bound ligand/glycan to chain X
    solvent_ions = {"SOL", "HOH", "WAT", "TIP3", "SPC", "NA", "CL", "K", "MG", "CA", "ZN"}
    if ligand_name:
        lig = u.select_atoms(f"resname {ligand_name}")
        if lig.n_atoms > 0:
            lig.chainIDs = "X"
    else:
        for res in u.residues:
            rn = str(res.resname).strip().upper()
            if not res.atoms.chainIDs[0] and rn not in solvent_ions:
                res.atoms.chainIDs = "X"

    out_pdb = xtc_path.with_suffix(".pdb")
    u.atoms.write(str(out_pdb))
    return out_pdb


@tool
def wrap_trajectory(
    tpr_file: str,
    trajectory_file: str,
    output_file: Optional[str] = None,
    ligand: Optional[str] = "auto",
    dt: int = 100,
    working_dir: Optional[str] = None,
    skip: bool = False,
    force: bool = False,
) -> Dict[str, Any]:
    """
    PBC-wrap a trajectory by centering the protein+ligand complex.

    Use before RMSD/RMSF/PCA/FEL so the ligand is not split across box edges.
    If ``mdWrap.xtc`` already exists, recreation is skipped unless ``force=True``.

    Args:
        tpr_file: Topology / run-input (.tpr).
        trajectory_file: Raw trajectory (usually ``hpc/md.xtc``).
        output_file: Wrapped name (default ``mdWrap.xtc``).
        ligand: Ligand index name (default ``auto`` — detect common ligands).
        dt: Output spacing in ps (default 100).
        working_dir: Output directory (default: trajectory directory / ``hpc/``).
        skip: Skip wrapping entirely.
        force: Rebuild even if ``mdWrap.xtc`` already exists.
    """
    return _wrap_trajectory_impl(
        tpr_file=tpr_file,
        trajectory_file=trajectory_file,
        output_file=output_file,
        ligand=ligand,
        dt=dt,
        working_dir=working_dir,
        skip=skip,
        force=force,
    )
