# Synced copy of OpenReco-repo/openrecon/stream_audit.py (openrecon/sync_to_server.py).
# Edit it there and sync; changes made here are lost on the next sync.
# IQ-BRAIN is funded by the European Union (MSCA Doctoral Network,
# December 2024-November 2028, Grant Agreement No. 101169519).
"""Expected vs received: what an OpenRecon container should get from a Pulseq .seq, and what it got.

On the scanner the container never sees the .dat. The scanner turns the MDH of every readout
into an MRD acquisition (flags, loop counters, samples) and the protocol into the MRD XML
header, and streams both to the container. This module predicts that stream from the .seq
and compares it with what arrived, readout by readout.

Expected, from the .seq (labels and trajectory):
    per readout: kind (noise, nav, acs, imaging), LIN, SLC, ECO, REP, REV, the samples and dwell;
    per scan: counts per kind, LIN at ky = 0 per echo, matrix, FOV, TE, R, slice positions, duration.
Received, from the MRD stream:
    per readout: all flags, every idx counter, samples, channels, centre sample, discards, dwell,
    position, time stamp, energy and peak sample; the XML header fields that a recon uses.

MDH to MRD mapping assumed (siemens_to_ismrmrd; the scanner's own converter is not documented
to us, which is why everything is logged):
    NOISEADJSCAN -> ACQ_IS_NOISE_MEASUREMENT    PHASCOR    -> ACQ_IS_PHASECORR_DATA
    PATREFSCAN   -> ACQ_IS_PARALLEL_CALIBRATION REFLECT    -> ACQ_IS_REVERSE
    Lin -> kspace_encode_step_1, Sli -> slice, Eco -> contrast, Rep -> repetition,
    Seg -> segment, Ave -> average, Set -> set, Phs -> phase, Par -> kspace_encode_step_2.

Nothing here stops a reconstruction: every difference is logged as a WARNING and written to
the report; the caller decides what to do. The .seq is not in the stream (its hash does not
reach the MRD header), so the caller picks it by the MRD protocol name (`find_seq`).

Use, in a server module (see python-ismrmrd-server/pulseq_session.py):

    seq_path = find_seq(protocol_name(mrd_header), seq_dir, accepted_stems)
    rows, expected, received = run_audit(acquisitions, mrd_header, seq_path, log)
    save_audit(out_dir, rows, expected, received, acquisitions, mrd_header)

Only numpy, pypulseq and ismrmrd are needed (no torch), so it runs in any container.
"""

from __future__ import annotations

import csv
import json
import logging
import re
import time
import warnings
from pathlib import Path

import ismrmrd
import numpy as np
import pypulseq as pp

logger = logging.getLogger(__name__)

KINDS = ("noise", "nav", "acs", "imaging")
# MRD flag that marks each kind of readout (imaging: none of these)
KIND_FLAG = {
    "noise": ismrmrd.ACQ_IS_NOISE_MEASUREMENT,
    "nav": ismrmrd.ACQ_IS_PHASECORR_DATA,
    "acs": ismrmrd.ACQ_IS_PARALLEL_CALIBRATION,
}
# Bit number -> name of every MRD acquisition flag this ismrmrd version knows
FLAG_NAMES = {
    getattr(ismrmrd, name): name
    for name in dir(ismrmrd)
    if name.startswith("ACQ_") and isinstance(getattr(ismrmrd, name), int) and 0 < getattr(ismrmrd, name) <= 64
}
LABELS_FROM_SEQ = ("LIN", "SLC", "ECO", "REP", "REV")  # compared readout by readout
COUNTERS_NOT_LABELLED = ("SEG", "AVE", "SET", "PHS", "PAR")  # not set by these .seq files: expected 0
STATUS_LEVEL = {"ok": logging.INFO, "info": logging.INFO, "differs": logging.WARNING, "missing": logging.WARNING}
SIEMENS_TICK_S = 2.5e-3  # acquisition_time_stamp unit on Siemens


# ============================================================================
# Choosing the .seq
# ============================================================================
def protocol_name(mrd_header) -> str | None:
    """measurementInformation.protocolName of the MRD header (tProtocolName on the scanner), None if absent."""
    try:
        name = mrd_header.measurementInformation.protocolName
    except AttributeError:
        return None
    return str(name).strip() if name else None


def find_seq(protocol: str | None, seq_dir: Path, accepted: tuple[str, ...], override: str | None = None,
             log: logging.Logger = logger) -> Path:
    """The .seq to audit against: `override` if given, else the one named like the protocol, else accepted[0].

    Args:
        protocol: MRD protocol name (should equal a .seq stem, e.g. "1_Baseline").
        seq_dir: Folder with the bundled .seq files.
        accepted: .seq stems the calling server module handles; the first is the fallback.
        override: A .seq path or stem from the config (wins over the protocol name).
        log: Logger for the choice.

    Raises:
        FileNotFoundError: If the chosen .seq does not exist.
    """
    seq_dir = Path(seq_dir)
    if override:
        path = Path(override)
        path = path if path.suffix == ".seq" else seq_dir / f"{override}.seq"
        log.info("seq chosen by config: %s", path.name)
    elif protocol in accepted:
        path = seq_dir / f"{protocol}.seq"
        log.info("seq chosen by protocol name %r: %s", protocol, path.name)
    else:
        path = seq_dir / f"{accepted[0]}.seq"
        log.warning("protocol name %r is not one of %s: auditing against %s. Name the scanner protocol "
                    "exactly like the .seq stem.", protocol, list(accepted), path.name)
    if not path.is_file():
        raise FileNotFoundError(f"{path} not found (available: {sorted(p.stem for p in seq_dir.glob('*.seq'))})")
    return path


# ============================================================================
# Expected: from the .seq
# ============================================================================
def _numbers(raw) -> np.ndarray:
    """All numbers in one [DEFINITIONS] entry, whatever pypulseq parsed it to."""
    text = raw if isinstance(raw, str) else " ".join(map(str, np.ravel(raw)))
    return np.array([float(x) for x in re.findall(r"[-+]?\d*\.?\d+(?:[eE][-+]?\d+)?", text)])


def expected_from_seq(seq_path: Path) -> dict:
    """What the MRD stream of this .seq should hold.

    Returns:
        Scalars ("name", "stem", "hash", "nx", "ny", "n_slices", "n_samples", "dwell_us", "fov_mm",
        "slice_thickness_mm", "te_ms", "tr_ms", "R", "acs_lines", "pff", "centre_line", "duration_s",
        "lin_at_ky0" per echo, "slice_z_mm" per SLC, "ice_definitions") and "lines": per ADC in play
        order "kind", "LIN", "SLC", "ECO", "REP", "REV", "ky" (cycles per FOV).
    """
    seq_path = Path(seq_path)
    seq = pp.Sequence()
    seq.read(str(seq_path))
    d = {key: _numbers(value) for key, value in seq.definitions.items()}

    def get(key: str, default=None):
        return float(d[key][0]) if key in d and d[key].size else default

    labels = seq.evaluate_labels(evolution="adc")
    n_adc = len(labels["ECO"])
    lines = {k: np.asarray(labels.get(k, np.zeros(n_adc)), dtype=int)
             for k in ("LIN", "SLC", "ECO", "REP", "REV", "NAV", "REF", "NOISE")}
    kind = np.full(n_adc, "imaging", dtype="<U7")
    kind[lines.pop("REF") == 1] = "acs"
    kind[lines.pop("NAV") == 1] = "nav"
    kind[lines.pop("NOISE") == 1] = "noise"
    lines["kind"] = kind

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # pypulseq 1.5 announces a dict return value
        k_adc = seq.calculate_kspace()[0]
    n_samples = k_adc.shape[1] // n_adc
    fov_m = d["FOV"]
    kx = (k_adc[0] * fov_m[0]).reshape(n_adc, n_samples)
    lines["ky"] = (k_adc[1] * fov_m[1]).reshape(n_adc, n_samples).mean(axis=1)
    if not np.array_equal(kx[:, -1] < kx[:, 0], lines["REV"] == 1):
        logger.warning("%s: REV label disagrees with the readout direction of the trajectory", seq_path.name)

    # Slice positions: RF frequency offset / slice-select amplitude of the first slice-selective RF per SLC
    n_slices = int(lines["SLC"].max()) + 1
    slice_z_m = np.full(n_slices, np.nan)
    block_slc = np.asarray(seq.evaluate_labels(evolution="blocks")["SLC"], dtype=int)
    for position, block_id in enumerate(seq.block_events):
        s = block_slc[position]
        if seq.block_events[block_id][1] == 0 or not np.isnan(slice_z_m[s]):
            continue
        block = seq.get_block(block_id)
        if block.gz is not None and block.gz.amplitude != 0:
            slice_z_m[s] = block.rf.freq_offset / block.gz.amplitude

    imaging = kind == "imaging"
    lin_at_ky0 = {}
    for e in np.unique(lines["ECO"][imaging]):
        rows = np.flatnonzero(imaging & (lines["ECO"] == e))
        lin_at_ky0[int(e)] = int(lines["LIN"][rows[np.argmin(np.abs(lines["ky"][rows]))]])
    tail = seq_path.read_bytes()[-400:].decode("utf-8", "replace")
    found = re.search(r"Hash\s+([0-9a-fA-F]+)", tail)
    te = d.get("TE", np.array([]))[:3]
    expected = {
        "name": seq_path.name, "stem": seq_path.stem, "hash": found.group(1).lower() if found else None,
        "nx": int(get("Nx", n_samples)), "ny": int(get("Ny", 0)), "n_slices": n_slices, "n_samples": n_samples,
        "dwell_us": 1e6 * get("AdcDwellTime", np.nan), "fov_mm": 1e3 * fov_m,
        "slice_thickness_mm": 1e3 * get("SliceThickness", np.nan), "te_ms": 1e3 * te,
        "tr_ms": None if get("TR") is None else 1e3 * get("TR"), "R": int(get("AccelerationFactor", 1)),
        "acs_lines": int(get("AcsLines", 0)), "pff": get("PartialFourierFactor", 1.0),
        "centre_line": lin_at_ky0.get(0), "lin_at_ky0": lin_at_ky0, "slice_z_mm": 1e3 * slice_z_m,
        "duration_s": float(seq.duration()[0]),
        "ice_definitions": {k: d[k].tolist() for k in ("kSpaceCenterLine", "PhaseResolution", "TargetGriddedSamples",
                                                       "TrapezoidGriddingParameters") if k in d},
        "lines": lines,
    }
    counts = {k: int(np.sum(kind == k)) for k in KINDS if np.any(kind == k)}
    logger.info("expected from %s: %d readouts %s, %d samples at %.3f us, %d slice(s), TE %s ms, R %d",
                seq_path.name, n_adc, counts, n_samples, expected["dwell_us"], n_slices,
                np.round(expected["te_ms"], 1).tolist(), expected["R"])
    return expected


# ============================================================================
# Received: from the MRD stream
# ============================================================================
def flag_names(flags: int) -> list[str]:
    """Names of the MRD flags set in one acquisition's flags word."""
    return [name for bit, name in sorted(FLAG_NAMES.items()) if flags & (1 << (bit - 1))]


def classify(acq: ismrmrd.Acquisition) -> str:
    """Kind of one received readout from its flags: noise, nav, acs, dummy or imaging."""
    if acq.is_flag_set(ismrmrd.ACQ_IS_NOISE_MEASUREMENT):
        return "noise"
    if acq.is_flag_set(ismrmrd.ACQ_IS_PHASECORR_DATA):
        return "nav"
    if acq.is_flag_set(ismrmrd.ACQ_IS_PARALLEL_CALIBRATION):
        return "acs"
    if acq.is_flag_set(ismrmrd.ACQ_IS_DUMMYSCAN_DATA):
        return "dummy"
    return "imaging"  # including ACQ_IS_PARALLEL_CALIBRATION_AND_IMAGING (counted among the flags)


def _get(obj, *path, default=None):
    """Nested attribute or None (MRD header fields are optional)."""
    for name in path:
        obj = getattr(obj, name, None)
        if obj is None:
            return default
    return getattr(obj, "value", obj)  # enums (trajectory, calibrationMode) as their text


def header_fields(mrd_header) -> dict:
    """The MRD XML header fields a reconstruction relies on (None where absent)."""
    enc = mrd_header.encoding[0] if getattr(mrd_header, "encoding", None) else None
    limits = {}
    for name in ("kspace_encoding_step_1", "slice", "contrast", "repetition", "segment", "average", "set"):
        limit = _get(enc, "encodingLimits", name)
        limits[name] = None if limit is None else {"min": limit.minimum, "max": limit.maximum, "centre": limit.center}
    user = {}
    for group in ("userParameterLong", "userParameterDouble", "userParameterString"):
        for param in _get(mrd_header, "userParameters", group) or []:
            user[param.name] = param.value
    seq_params = getattr(mrd_header, "sequenceParameters", None)
    return {
        "protocolName": protocol_name(mrd_header),
        "n_encodings": len(getattr(mrd_header, "encoding", []) or []),
        "systemModel": _get(mrd_header, "acquisitionSystemInformation", "systemModel"),
        "systemFieldStrength_T": _get(mrd_header, "acquisitionSystemInformation", "systemFieldStrength_T"),
        "receiverChannels": _get(mrd_header, "acquisitionSystemInformation", "receiverChannels"),
        "trajectory": None if enc is None else str(_get(enc, "trajectory")),
        "encoded_matrix": [_get(enc, "encodedSpace", "matrixSize", a) for a in ("x", "y", "z")],
        "encoded_fov_mm": [_get(enc, "encodedSpace", "fieldOfView_mm", a) for a in ("x", "y", "z")],
        "recon_matrix": [_get(enc, "reconSpace", "matrixSize", a) for a in ("x", "y", "z")],
        "recon_fov_mm": [_get(enc, "reconSpace", "fieldOfView_mm", a) for a in ("x", "y", "z")],
        "limits": limits,
        "acceleration_pe": _get(enc, "parallelImaging", "accelerationFactor", "kspace_encoding_step_1"),
        "calibrationMode": None if _get(enc, "parallelImaging", "calibrationMode") is None
        else str(_get(enc, "parallelImaging", "calibrationMode")),
        "TE_ms": None if seq_params is None else list(seq_params.TE or []),
        "TR_ms": None if seq_params is None else list(seq_params.TR or []),
        "user_parameters": user,
    }


def received_from_stream(acquisitions: list[ismrmrd.Acquisition], mrd_header) -> dict:
    """Per-readout table of the received stream plus the header fields.

    Returns:
        "header" (header_fields), "flag_counts" {flag name: readouts}, and "lines": per readout in
        stream order "kind", "flags", "LIN", "SLC", "ECO", "REP", "REV", "SEG", "AVE", "SET", "PHS",
        "PAR", "n_samples", "channels", "centre_sample", "discard_pre", "discard_post", "dwell_us",
        "position_mm" (n, 3), "slice_dir" (n, 3), "scan_counter", "time_stamp", "energy" (sum |s|^2
        over coils and samples), "peak_sample" (sample of the largest coil-summed |s|^2).
    """
    n = len(acquisitions)
    lines = {"kind": np.array([classify(a) for a in acquisitions], dtype="<U7"),
             "flags": np.array([int(a.flags) for a in acquisitions], dtype=np.uint64)}
    counters = {"LIN": "kspace_encode_step_1", "SLC": "slice", "ECO": "contrast", "REP": "repetition",
                "SEG": "segment", "AVE": "average", "SET": "set", "PHS": "phase", "PAR": "kspace_encode_step_2"}
    for name, field in counters.items():
        lines[name] = np.array([getattr(a.idx, field) for a in acquisitions], dtype=int)
    lines["REV"] = np.array([int(a.is_flag_set(ismrmrd.ACQ_IS_REVERSE)) for a in acquisitions], dtype=int)
    for name, field in (("n_samples", "number_of_samples"), ("channels", "active_channels"),
                        ("centre_sample", "center_sample"), ("discard_pre", "discard_pre"),
                        ("discard_post", "discard_post"), ("scan_counter", "scan_counter"),
                        ("time_stamp", "acquisition_time_stamp")):
        lines[name] = np.array([getattr(a, field) for a in acquisitions], dtype=np.int64)
    lines["dwell_us"] = np.array([a.sample_time_us for a in acquisitions], dtype=float)
    lines["position_mm"] = np.array([list(a.position) for a in acquisitions], dtype=float).reshape(n, 3)
    lines["slice_dir"] = np.array([list(a.slice_dir) for a in acquisitions], dtype=float).reshape(n, 3)
    energy = np.zeros(n)
    peak = np.zeros(n, dtype=int)
    for i, a in enumerate(acquisitions):
        power = np.sum(np.abs(a.data) ** 2, axis=0)  # (samples,)
        energy[i] = power.sum()
        peak[i] = int(np.argmax(power)) if power.size else -1
    lines["energy"], lines["peak_sample"] = energy, peak

    flag_counts = {}
    for bit, name in FLAG_NAMES.items():
        count = int(np.sum((lines["flags"] >> np.uint64(bit - 1)) & np.uint64(1))) if n else 0
        if count:
            flag_counts[name] = count
    return {"header": header_fields(mrd_header), "flag_counts": flag_counts, "lines": lines}


# ============================================================================
# Comparison
# ============================================================================
def _clean(value):
    """JSON-friendly value."""
    if isinstance(value, (np.integer, np.floating)):
        return value.item()
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, dict):
        return {str(k): _clean(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_clean(v) for v in value]
    return value


def _row(item: str, expected, received, status: str, note: str = "") -> dict:
    """One comparison row."""
    return {"item": item, "expected": _clean(expected), "received": _clean(received), "status": status, "note": note}


def _equal(expected, received, tol: float = 1e-6) -> bool:
    """Numbers equal within tol, anything else by text (case-insensitive)."""
    try:
        return abs(float(received) - float(expected)) <= tol
    except (TypeError, ValueError):
        return str(received).strip().lower() == str(expected).strip().lower()


def _compare(rows: list, item: str, expected, received, note: str = "", tol: float = 1e-6) -> None:
    """Append an ok / differs / missing row."""
    if received is None:
        rows.append(_row(item, expected, None, "missing", note))
    else:
        rows.append(_row(item, expected, received, "ok" if _equal(expected, received, tol) else "differs", note))


def _unique(values: np.ndarray) -> list:
    """Sorted unique values as a plain list."""
    return np.unique(values).tolist()


def _compact(values: np.ndarray, limit: int = 12):
    """Sorted unique values; a long list as "min..max (n values)"."""
    u = np.unique(values)
    return u.tolist() if u.size <= limit else f"{u.min()}..{u.max()} ({u.size} values)"


def compare_header(expected: dict, received: dict) -> list[dict]:
    """XML header against the .seq: protocol name, matrix, FOV, limits, R, TE."""
    h = received["header"]
    rows: list[dict] = []
    _compare(rows, "header: protocolName (= .seq stem)", expected["stem"], h["protocolName"],
             "the only link from the stream to the .seq")
    _compare(rows, "header: number of encodings", 1, h["n_encodings"])
    rows.append(_row("header: system", None, f"{h['systemModel']} {h['systemFieldStrength_T']} T", "info"))
    _compare(rows, "header: encodedSpace matrix x (= ADC samples)", expected["n_samples"], h["encoded_matrix"][0],
             "2 x samples would mean readout oversampling assumed by the scanner")
    _compare(rows, "header: encodedSpace matrix y", expected["ny"], h["encoded_matrix"][1],
             "October: lPhaseEncodingLines = max LIN + 1 = 95, not Ny")
    _compare(rows, "header: reconSpace matrix x", expected["nx"], h["recon_matrix"][0])
    _compare(rows, "header: reconSpace matrix y", expected["ny"], h["recon_matrix"][1])
    for axis, i in (("x", 0), ("y", 1)):
        _compare(rows, f"header: encoded FOV {axis} (mm)", expected["fov_mm"][i], h["encoded_fov_mm"][i], tol=0.5)
    _compare(rows, "header: encoded FOV z (mm, slice thickness)", expected["slice_thickness_mm"],
             h["encoded_fov_mm"][2], tol=0.05)
    rows.append(_row("header: trajectory", "cartesian (epi if ramp regridding is set up)", h["trajectory"], "info"))

    lim = h["limits"]
    encoded = np.isin(expected["lines"]["kind"], ("imaging", "acs"))
    max_lin = int(expected["lines"]["LIN"][encoded].max())
    k1 = lim["kspace_encoding_step_1"]
    _compare(rows, "header: limit LIN maximum", max_lin, None if k1 is None else k1["max"])
    _compare(rows, "header: limit LIN centre (LIN at ky = 0)", expected["centre_line"],
             None if k1 is None else k1["centre"], "October: 47 instead of 48")
    for name, label in (("slice", "SLC"), ("contrast", "ECO"), ("repetition", "REP")):
        limit = lim[name]
        exp_max = int(expected["lines"][label].max())
        if limit is None and exp_max == 0:
            rows.append(_row(f"header: limit {label} maximum", 0, None, "info", "absent, fine for a single value"))
        else:
            _compare(rows, f"header: limit {label} maximum", exp_max, None if limit is None else limit["max"])
    _compare(rows, "header: acceleration factor PE", expected["R"], h["acceleration_pe"])
    rows.append(_row("header: calibrationMode", "embedded or separate" if expected["R"] > 1 else None,
                     h["calibrationMode"], "info"))
    te = h["TE_ms"] or []
    for e, te_ms in enumerate(expected["te_ms"]):
        _compare(rows, f"header: TE echo {e + 1} (ms)", round(float(te_ms), 3), te[e] if e < len(te) else None,
                 "from the protocol, not the .seq", tol=0.5)
    if expected["tr_ms"] is not None:
        tr = h["TR_ms"] or []
        _compare(rows, "header: TR (ms)", expected["tr_ms"], tr[0] if tr else None, "from the protocol", tol=0.5)
    signature = [v for v in h["user_parameters"].values() if re.fullmatch(r"[0-9a-f]{32}", str(v).strip().lower())]
    rows.append(_row("header: .seq signature among user parameters", expected["hash"], signature or None,
                     "ok" if expected["hash"] in [str(s).lower() for s in signature] else "info",
                     "siemens_to_ismrmrd does not pass it; the scanner's converter may"))
    rows.append(_row("header: user parameters", None, sorted(h["user_parameters"]), "info"))
    for key, value in expected["ice_definitions"].items():
        rows.append(_row(f".seq ICE definition {key}", value, None, "info", "what the interpreter was told"))
    return rows


def compare_lines(expected: dict, received: dict) -> list[dict]:
    """Readouts against the .seq: counts and flags per kind, counters line by line, samples and timing."""
    exp, rec = expected["lines"], received["lines"]
    rows: list[dict] = []
    rows.append(_row("stream: readouts", int(exp["kind"].size), int(rec["kind"].size),
                     "ok" if exp["kind"].size == rec["kind"].size else "differs"))
    rows.append(_row("stream: flags set (readouts per flag)", None, received["flag_counts"], "info"))
    last = received["flag_counts"].get("ACQ_LAST_IN_MEASUREMENT", 0)
    rows.append(_row("stream: ACQ_LAST_IN_MEASUREMENT", 1, last, "ok" if last == 1 else "differs",
                     "the server reconstructs when it sees this flag"))
    if np.any(rec["kind"] == "dummy"):
        rows.append(_row("stream: dummy-scan readouts", 0, int(np.sum(rec["kind"] == "dummy")), "differs"))

    n = min(exp["kind"].size, rec["kind"].size)
    order = np.flatnonzero(exp["kind"][:n] != rec["kind"][:n])
    if order.size:
        i = int(order[0])
        text, status = f"first difference at readout {i}: .seq {exp['kind'][i]}, stream {rec['kind'][i]}", "differs"
    elif exp["kind"].size != rec["kind"].size:
        text, status = "same up to the shorter length", "differs"
    else:
        text, status = "as played", "ok"
    rows.append(_row("stream: order of kinds", "as played", text, status))

    for kind in KINDS:
        e_rows = np.flatnonzero(exp["kind"] == kind)
        r_rows = np.flatnonzero(rec["kind"] == kind)
        if e_rows.size == 0 and r_rows.size == 0:
            continue
        flag = KIND_FLAG.get(kind)
        flag_text = FLAG_NAMES[flag] if flag else "none of NOISE / PHASECORR / PARALLEL_CALIBRATION"
        rows.append(_row(f"{kind}: readouts ({flag_text})", e_rows.size, r_rows.size,
                         "ok" if e_rows.size == r_rows.size else ("missing" if r_rows.size == 0 else "differs")))
        if r_rows.size == 0:
            continue
        m = min(e_rows.size, r_rows.size)
        partial = "" if e_rows.size == r_rows.size else f" (first {m} of each compared, in stream order)"
        for label in LABELS_FROM_SEQ + COUNTERS_NOT_LABELLED:
            got = rec[label][r_rows[:m]]
            want = exp[label][e_rows[:m]] if label in LABELS_FROM_SEQ else np.zeros(m, dtype=int)
            bad = np.flatnonzero(got != want)
            name = "REV (ACQ_IS_REVERSE)" if label == "REV" else label
            if bad.size == 0:
                rows.append(_row(f"{kind}: {name}", f"as .seq, {_compact(want)}", f"equal on {m} readouts", "ok",
                                 partial.strip()))
            else:
                i = int(bad[0])
                rows.append(_row(f"{kind}: {name}", _compact(want), _compact(got), "differs",
                                 f"{bad.size} of {m} readouts differ, first at {kind} readout {i} (stream index "
                                 f"{int(r_rows[i])}): .seq {int(want[i])}, stream {int(got[i])}{partial}"))
        if kind in ("imaging", "acs"):
            for e in np.unique(exp["ECO"][e_rows]):
                want = exp["LIN"][e_rows][exp["ECO"][e_rows] == e]
                got = rec["LIN"][r_rows][rec["ECO"][r_rows] == e]
                rows.append(_row(f"{kind}: echo {int(e) + 1} LIN range and count",
                                 f"{want.min()}..{want.max()} ({want.size})",
                                 f"{got.min()}..{got.max()} ({got.size})" if got.size else None,
                                 "ok" if got.size == want.size and got.size and got.min() == want.min()
                                 and got.max() == want.max() else ("missing" if got.size == 0 else "differs")))
        _compare(rows, f"{kind}: samples per readout", expected["n_samples"], _single(rec["n_samples"][r_rows]),
                 "half: oversampling removed by the scanner; double: oversampling assumed")
        rows.append(_row(f"{kind}: channels", received["header"]["receiverChannels"],
                         _unique(rec["channels"][r_rows]),
                         "ok" if _unique(rec["channels"][r_rows]) == [received["header"]["receiverChannels"]]
                         else "info"))
        _compare(rows, f"{kind}: centre_sample", _single(rec["n_samples"][r_rows]) // 2 if
                 _single(rec["n_samples"][r_rows]) is not None else None, _single(rec["centre_sample"][r_rows]),
                 "kx = 0 lies half a sample before it (Pulseq mid-dwell sampling)")
        _compare(rows, f"{kind}: discard_pre", 0, _single(rec["discard_pre"][r_rows]))
        _compare(rows, f"{kind}: discard_post", 0, _single(rec["discard_post"][r_rows]))
        _compare(rows, f"{kind}: dwell (us)", round(expected["dwell_us"], 4), _single(rec["dwell_us"][r_rows]),
                 tol=1e-3)
    return rows


def _single(values: np.ndarray):
    """The value if all entries are equal, else the sorted unique list (so it compares as differs)."""
    u = np.unique(values)
    if u.size == 0:
        return None
    return u[0].item() if u.size == 1 else u.tolist()


def compare_signal(expected: dict, received: dict) -> list[dict]:
    """Checks on the samples and geometry: echo centre line, peak sample, noise level, slices, duration."""
    rec = received["lines"]
    rows: list[dict] = []
    imaging = rec["kind"] == "imaging"
    for e, lin0 in expected["lin_at_ky0"].items():
        r = np.flatnonzero(imaging & (rec["ECO"] == e))
        if r.size == 0:
            continue
        found = int(rec["LIN"][r[np.argmax(rec["energy"][r])]])
        rows.append(_row(f"signal: echo {e + 1} LIN of the strongest imaging readout", lin0, found,
                         "ok" if abs(found - lin0) <= 1 else "differs",
                         "should be the LIN at ky = 0; another LIN means a LIN mapping or orientation problem"))
    for rev, text in ((0, "forward"), (1, "reversed")):
        r = np.flatnonzero(imaging & (rec["REV"] == rev))
        if r.size:
            rows.append(_row(f"signal: median peak sample, {text} imaging readouts",
                             f"near {expected['n_samples'] // 2}", int(np.median(rec["peak_sample"][r])), "info",
                             "a forward/reversed split shows the echo shift behind the Nyquist ghost"))
    noise = rec["kind"] == "noise"
    if noise.any() and imaging.any():
        per_sample = lambda m: float(np.median(rec["energy"][m] / np.maximum(rec["n_samples"][m], 1)))  # noqa: E731
        ratio = per_sample(imaging) / max(per_sample(noise), 1e-30)
        rows.append(_row("signal: imaging / noise power per sample (median)", "> 1", round(ratio, 2),
                         "ok" if ratio > 1 else "differs", "noise readouts must carry no signal"))
    for s in range(expected["n_slices"]):
        r = np.flatnonzero((rec["SLC"] == s) & ~noise)
        if r.size == 0:
            continue
        along = np.einsum("ij,ij->i", rec["position_mm"][r], rec["slice_dir"][r])
        rows.append(_row(f"geometry: SLC {s} position along slice_dir (mm)",
                         round(float(expected["slice_z_mm"][s]), 3), [round(v, 3) for v in _unique(along)], "info",
                         "stream: from the protocol's slice; .seq: RF frequency offset (they need not agree)"))
    stamps = rec["time_stamp"]
    if stamps.size > 1:
        rows.append(_row("timing: first to last readout (s)", f"< {expected['duration_s']:.3f} (.seq total)",
                         round(float(stamps.max() - stamps.min()) * SIEMENS_TICK_S, 3), "info",
                         f".seq: total duration; stream: time stamps x {SIEMENS_TICK_S * 1e3} ms"))
    return rows


def run_audit(acquisitions: list[ismrmrd.Acquisition], mrd_header, seq_path: Path,
              log: logging.Logger = logger) -> tuple[list[dict], dict, dict]:
    """Expected from the .seq, received from the stream, all comparisons, logged. Never raises on a difference.

    Returns:
        rows, expected, received.
    """
    tic = time.perf_counter()
    expected = expected_from_seq(seq_path)
    received = received_from_stream(acquisitions, mrd_header)
    rows = compare_header(expected, received) + compare_lines(expected, received) + compare_signal(expected, received)
    log_rows(rows, log, title=f"audit of the stream against {Path(seq_path).name}")
    log.info("audit took %.2f s", time.perf_counter() - tic)
    return rows, expected, received


def summary_text(rows: list[dict]) -> str:
    """One line: counts per status."""
    counts = {s: sum(r["status"] == s for r in rows) for s in ("ok", "differs", "missing", "info")}
    return ", ".join(f"{v} {k}" for k, v in counts.items())


def log_rows(rows: list[dict], log: logging.Logger = logger, title: str = "audit") -> None:
    """Log every row; differs and missing as WARNING."""
    log.info("%s: %s", title, summary_text(rows))
    for r in rows:
        log.log(STATUS_LEVEL[r["status"]], "  [%-7s] %s | expected %s | received %s%s", r["status"], r["item"],
                r["expected"], r["received"], f" | {r['note']}" if r["note"] else "")


def problems(rows: list[dict]) -> list[dict]:
    """Rows that differ or are missing."""
    return [r for r in rows if r["status"] in ("differs", "missing")]


# ============================================================================
# Saving
# ============================================================================
def new_folder(parent: Path, name: str) -> Path:
    """A new folder parent/name_<timestamp>[_n]; never reuses an existing one."""
    stamp = time.strftime("%Y%m%d_%H%M%S")
    path = Path(parent) / f"{name}_{stamp}"
    n = 1
    while path.exists():
        path = Path(parent) / f"{name}_{stamp}_{n}"
        n += 1
    path.mkdir(parents=True)
    return path


def paired_expected_index(expected: dict, received: dict) -> np.ndarray:
    """For every received readout, the .seq ADC it pairs with (n-th of a kind with n-th of a kind), -1 if none."""
    index = np.full(received["lines"]["kind"].size, -1)
    for kind in KINDS:
        e_rows = np.flatnonzero(expected["lines"]["kind"] == kind)
        r_rows = np.flatnonzero(received["lines"]["kind"] == kind)
        m = min(e_rows.size, r_rows.size)
        index[r_rows[:m]] = e_rows[:m]
    return index


def save_audit(out_dir: Path, rows: list[dict], expected: dict, received: dict,
               acquisitions: list[ismrmrd.Acquisition] | None = None, mrd_header=None) -> dict:
    """Write audit.json, readouts.csv, header.xml and (optionally) stream.h5 into out_dir (must be new or empty).

    readouts.csv has one row per received readout with the received counters next to the
    expected ones of the .seq ADC it pairs with. stream.h5 is the stream as received (MRD), so
    the offline recon can be run on exactly what the container got.
    """
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    if any(out_dir.iterdir()):
        raise FileExistsError(f"{out_dir} is not empty; audit outputs are never overwritten")
    paths = {}
    summary = {k: v for k, v in expected.items() if k != "lines"}
    report = {"summary": summary_text(rows), "seq": summary, "received_header": received["header"],
              "flag_counts": received["flag_counts"], "rows": rows}
    paths["audit"] = out_dir / "audit.json"
    paths["audit"].write_text(json.dumps(_clean(report), indent=1, default=str))

    rec, exp = received["lines"], expected["lines"]
    pair = paired_expected_index(expected, received)
    paths["readouts"] = out_dir / "readouts.csv"
    with open(paths["readouts"], "w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["stream_index", "kind", "seq_adc", "seq_kind", "LIN", "seq_LIN", "SLC", "seq_SLC", "ECO",
                         "seq_ECO", "REP", "seq_REP", "REV", "seq_REV", "SEG", "AVE", "SET", "PHS", "PAR",
                         "n_samples", "channels", "centre_sample", "dwell_us", "pos_x_mm", "pos_y_mm", "pos_z_mm",
                         "time_stamp", "energy", "peak_sample", "flags"])
        for i in range(rec["kind"].size):
            j = pair[i]
            seq_values = ([exp["kind"][j]] + [exp[k][j] for k in LABELS_FROM_SEQ]) if j >= 0 else [""] * 6
            writer.writerow([i, rec["kind"][i], j if j >= 0 else "", seq_values[0],
                             rec["LIN"][i], seq_values[1], rec["SLC"][i], seq_values[2], rec["ECO"][i], seq_values[3],
                             rec["REP"][i], seq_values[4], rec["REV"][i], seq_values[5], rec["SEG"][i], rec["AVE"][i],
                             rec["SET"][i], rec["PHS"][i], rec["PAR"][i], rec["n_samples"][i], rec["channels"][i],
                             rec["centre_sample"][i], f"{rec['dwell_us'][i]:.4f}",
                             *[f"{v:.3f}" for v in rec["position_mm"][i]], rec["time_stamp"][i],
                             f"{rec['energy'][i]:.6g}", rec["peak_sample"][i], " ".join(flag_names(int(rec["flags"][i])))])
    if mrd_header is not None:
        paths["header"] = out_dir / "header.xml"
        paths["header"].write_text(ismrmrd.xsd.ToXML(mrd_header))
        if acquisitions:
            paths["stream"] = out_dir / "stream.h5"
            dataset = ismrmrd.Dataset(str(paths["stream"]), "dataset", create_if_needed=True)
            try:
                dataset.write_xml_header(ismrmrd.xsd.ToXML(mrd_header))
                for acq in acquisitions:
                    dataset.append_acquisition(acq)
            finally:
                dataset.close()
    return paths
