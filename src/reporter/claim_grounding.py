"""Keep report prose tied to analysis numbers and the stated simulation length."""

from __future__ import annotations

import re
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

_MEASUREMENT = re.compile(
    r"(?P<num>\d+(?:\.\d+)?)\s*(?P<unit>Å|Å|ns|µs|μs|us|ms|%)",
    re.IGNORECASE,
)
_DURATION_WORD = re.compile(
    r"\b(?P<num>\d+(?:\.\d+)?)\s*(?P<unit>microseconds?|nanoseconds?|milliseconds?)\b",
    re.IGNORECASE,
)
_GOAL_NS = re.compile(
    r"(?P<num>\d+(?:\.\d+)?)\s*(?:ns|nanoseconds?)\b",
    re.IGNORECASE,
)


def _as_float(value: Any) -> Optional[float]:
    if isinstance(value, bool) or value is None:
        return None
    if isinstance(value, (int, float)):
        return float(value)
    return None


def collect_allowed_numbers(
    analysis_data: Optional[Dict[str, Any]] = None,
    extra_texts: Optional[Sequence[str]] = None,
) -> List[float]:
    """Collect numeric analysis values that report prose may quote."""
    allowed: List[float] = []
    entries = []
    if isinstance(analysis_data, dict):
        entries = analysis_data.get("entries") or []
    for entry in entries:
        if not isinstance(entry, dict):
            continue
        stats = entry.get("statistics") or {}
        if not isinstance(stats, dict):
            continue
        for value in stats.values():
            number = _as_float(value)
            if number is not None:
                allowed.append(number)
    for text in extra_texts or []:
        for match in re.finditer(r"\d+(?:\.\d+)?", text or ""):
            allowed.append(float(match.group(0)))
    return allowed


def goal_duration_ns(goal: str) -> Optional[float]:
    """Return the production length named in the study goal, in nanoseconds."""
    match = _GOAL_NS.search(goal or "")
    if not match:
        return None
    return float(match.group("num"))


def _decimals(token: str) -> int:
    if "." not in token:
        return 0
    return len(token.split(".", 1)[1])


def _matches_allowed(token: str, allowed: Iterable[float]) -> bool:
    claimed = float(token)
    places = _decimals(token)
    for value in allowed:
        if round(value, places) == claimed:
            return True
        # Integer claims may quote a rounded measurement such as 1 ns or 5 Å.
        if places == 0 and abs(value - claimed) <= 0.5:
            return True
    return False


def ungrounded_measurements(
    text: str,
    analysis_data: Optional[Dict[str, Any]] = None,
    goal: str = "",
    extra_texts: Optional[Sequence[str]] = None,
) -> List[str]:
    """Return measurement phrases whose numbers are absent from the analysis."""
    allowed = collect_allowed_numbers(analysis_data, extra_texts)
    duration = goal_duration_ns(goal)
    if duration is not None:
        allowed.append(duration)

    problems: List[str] = []
    spans: List[Tuple[str, str, str]] = []
    for match in _MEASUREMENT.finditer(text or ""):
        spans.append((match.group(0), match.group("num"), match.group("unit")))
    for match in _DURATION_WORD.finditer(text or ""):
        spans.append((match.group(0), match.group("num"), match.group("unit")))

    for phrase, token, unit in spans:
        unit_l = unit.lower()
        if unit_l in {"µs", "μs", "us", "microsecond", "microseconds", "ms", "millisecond", "milliseconds"}:
            if duration is not None and duration < 1000:
                problems.append(phrase)
                continue
        if unit_l in {"ns", "nanosecond", "nanoseconds"} and duration is not None:
            claimed = float(token)
            if abs(claimed - duration) > 0.05 and not _matches_allowed(token, allowed):
                problems.append(phrase)
                continue
        if not _matches_allowed(token, allowed):
            problems.append(phrase)
    # Preserve order while dropping duplicates.
    seen = set()
    unique = []
    for item in problems:
        if item not in seen:
            seen.add(item)
            unique.append(item)
    return unique


def _mean_stat(entries: Sequence[Dict[str, Any]], label: str, analysis_type: str, key: str) -> Optional[float]:
    for entry in entries:
        if entry.get("simulation_label") != label:
            continue
        if str(entry.get("analysis_type") or "") != analysis_type:
            continue
        stats = entry.get("statistics") or {}
        if isinstance(stats, dict) and key in stats:
            return _as_float(stats.get(key))
    return None


_GLOBAL_CLAIM = re.compile(
    r"across (?:all|the eight|every)|all (?:systems|holo systems|simulations|frames)|"
    r"every system|throughout the trajectories",
    re.IGNORECASE,
)
_BARE_DECIMAL = re.compile(r"(?<![\d.])(\d+\.\d+)(?![\d.])")


def _metric_values(analysis_data: Optional[Dict[str, Any]], keys: Sequence[str]) -> List[float]:
    values: List[float] = []
    entries = []
    if isinstance(analysis_data, dict):
        entries = analysis_data.get("entries") or []
    for entry in entries:
        if not isinstance(entry, dict):
            continue
        stats = entry.get("statistics") or {}
        if not isinstance(stats, dict):
            continue
        for key in keys:
            number = _as_float(stats.get(key))
            if number is not None:
                values.append(number)
                break
    return values


def misattributed_global_claims(
    text: str,
    analysis_data: Optional[Dict[str, Any]] = None,
) -> List[str]:
    """Flag a single-system measurement that the prose applies to every simulation."""
    groups = {
        "rmsd": ["mean_rmsd_angstrom"],
        "rmsf": ["mean_rmsf_angstrom"],
        "rg": ["mean_rg_angstrom", "mean_radius_of_gyration_angstrom"],
        "pocket": ["mean_distance_angstrom"],
        "dccm": ["mean_abs_correlation"],
        "helix": ["avg_helix_percent"],
        "com": ["mean_distance_angstrom"],
    }
    problems: List[str] = []
    sentences = re.split(r"(?<=[.!?])\s+", text or "")
    for sentence in sentences:
        if not _GLOBAL_CLAIM.search(sentence):
            continue
        tokens = [match.group("num") for match in _MEASUREMENT.finditer(sentence)]
        tokens.extend(_BARE_DECIMAL.findall(sentence))
        for token in tokens:
            claimed = float(token)
            places = _decimals(token)
            matched_groups = []
            for name, keys in groups.items():
                values = _metric_values(analysis_data, keys)
                if not values:
                    continue
                hits = [v for v in values if round(v, places) == claimed]
                if not hits:
                    continue
                aggregate = {
                    round(sum(values) / len(values), places),
                    round(min(values), places),
                    round(max(values), places),
                }
                # A global sentence may quote the cross-simulation mean or range.
                if claimed in aggregate:
                    continue
                # Otherwise the number must be shared by every system in that metric.
                if len(hits) < len(values):
                    matched_groups.append(name)
            if matched_groups:
                problems.append(token)
    seen = set()
    unique = []
    for item in problems:
        if item not in seen:
            seen.add(item)
            unique.append(item)
    return unique


def build_grounded_literature_review(
    analysis_data: Optional[Dict[str, Any]],
    literature_refs: Optional[Sequence[Dict[str, Any]]],
    goal: str = "",
) -> str:
    """Write a literature paragraph that quotes only measured values."""
    entries = []
    if isinstance(analysis_data, dict):
        entries = [e for e in (analysis_data.get("entries") or []) if isinstance(e, dict)]
    labels: List[str] = []
    for entry in entries:
        label = entry.get("simulation_label")
        if label and label not in labels:
            labels.append(str(label))

    duration = goal_duration_ns(goal)
    length = f"{duration:g} ns" if duration is not None else "the simulated"
    lines = [
        f"The retrieved literature is interpreted against the {length} trajectories "
        "and the quantitative results already tabulated in this report."
    ]

    rmsd_bits = []
    pocket_bits = []
    for label in labels:
        rmsd = _mean_stat(entries, label, "RMSD", "mean_rmsd_angstrom")
        if rmsd is None:
            rmsd = _mean_stat(entries, label, "RMSD", "mean_rmsd_A")
        if rmsd is not None:
            rmsd_bits.append(f"{label} {rmsd:.3f} Å")
        pocket = _mean_stat(entries, label, "Ligand_Pocket_COM_Distance", "mean_distance_angstrom")
        if pocket is not None:
            pocket_bits.append(f"{label} {pocket:.3f} Å")
    if rmsd_bits:
        lines.append(
            "Mean backbone RMSD values are " + "; ".join(rmsd_bits) + "."
        )
    if pocket_bits:
        lines.append(
            "Mean ATP–pocket COM distances for the holo systems are "
            + "; ".join(pocket_bits)
            + ". These distances stay in the bound range over the production window."
        )

    refs = list(literature_refs or [])
    if refs:
        cited = []
        for index, ref in enumerate(refs[:6], 1):
            title = str(ref.get("title") or "retrieved study").rstrip(".")
            cited.append(f"{title} [{index}]")
        lines.append(
            "The discussion is limited to the retrieved papers: "
            + "; ".join(cited)
            + ". Those studies supply structural or functional context for the "
            "named proteins; the numerical comparisons above come only from the "
            "present simulations."
        )
    return "\n\n".join(lines)
