"""MRD server module: online reconstruction of the MESE-dEPI triple spin-echo EPI scan.

Scan: 12_2-t2-2mm-gap-R1-te94-bd-v2.seq, b = 0, R = 1, blip-down, three echoes at
TE 94 / 155 / 216 ms, 21 slices, 96 x 96 at 2 mm. The first TR plays 3 navigator
lines per slice (ACQ_IS_PHASECORR_DATA) for Nyquist ghost correction.

This is a port of the offline reference data/scanner_data/recon_12_t2_R1_te94_bd.py
to the MRD stream. The coil combination and partial Fourier handling are chosen in the
JSON config, as the reference's COIL_COMBINATION and PARTIAL_FOURIER settings, e.g.
"rss" + "after" (offline variant "rss_homodyne", the default here) or "roemer" + "after"
("roemer_homodyne"). Steps:

1. read the .seq: ADC table (kind, labels, ramp-sampled kx per sample, ky per line),
   slice positions and echo times (reference cells 3 to 5, signature of cell 7);
2. pair the streamed acquisitions with the ADC table and check every loop counter
   and reflect flag (cell 8);
3. least-squares readout regridding of every line to hybrid space (ky, x) (cell 9);
4. Nyquist ghost phase per slice from the navigator lines (cell 10);
5. per slice and echo: ghost-correct the reversed lines, place them on the ky grid,
   inverse DFT and coil combination (cell 11): RSS, or Roemer (prewhitened matched filter)
   with coil maps per slice and echo from the central 32 ky lines of the ghost-corrected
   train; homodyne only where the grid is partial Fourier (this scan is fully sampled in
   ky, so "after" / "before" fall back to zero filling, as in the reference);
6. per-echo ghost ratio check (cell 12), npz dump to the debug folder, and two MRD
   image series: float32 magnitude and 12-bit scaled int16.

Roemer needs the coil noise covariance: it is computed from the ACQ_IS_NOISE_MEASUREMENT
readouts in the stream (the scan's own, or the noise scan of the AdjCoilSens measurement
put in front of the scan by the client side). Without noise readouts, Roemer stops.

Not done here: distortion correction, fitting.

The .seq is read from the server side because the ramp-sampled trajectory, the ky of
each line and the slice positions are not in the MRD stream.

Config ("parameters" of the JSON config, all optional):
    seqfile          path of the .seq (default: data/scanner_data/in/12_2-t2-2mm-gap-R1-te94-bd-v2.seq
                     next to this module)
    coilCombination  "rss" (default) | "roemer"
    partialFourier   "after" (default) | "before" | "none": homodyne after / before the coil combination,
                     only where the ky grid is partial Fourier; "after" with rss homodynes the magnitude
                     image (as data/scanner_data/__utils.py does); "none" = zero-filled
    dumpArrays       "true" / "false": save the image stacks as npz to the debug folder (default true)
"""

from __future__ import annotations

import ctypes
import json
import logging
import re
import time
import traceback
import warnings
from dataclasses import dataclass
from pathlib import Path

import ismrmrd
import numpy as np
import pypulseq as pp
from scipy.ndimage import gaussian_filter

import constants
import mrdhelper

log = logging.getLogger(__name__)

DEBUG_FOLDER = Path("/tmp/share/debug")
DEFAULT_SEQ = Path(__file__).resolve().parent / "data" / "scanner_data" / "in" / "12_2-t2-2mm-gap-R1-te94-bd-v2.seq"

N_ECHOES = 3
MASK_FRACTION = 0.25  # object mask = pixels above this fraction of the 99th percentile (ghost check)
PINV_RCOND = 1e-6  # cut-off of the least-squares readout regridding
SERIES_FLOAT = 1  # image_series_index of the float32 magnitude images
SERIES_INT16 = 2  # image_series_index of the scaled int16 images
BITS_STORED_DEFAULT = 12
LABEL_NAMES = ("LIN", "SLC", "ECO", "REP", "REV", "NAV", "REF")
COUNTER_NAMES = ("LIN", "SLC", "ECO", "REP", "REV")  # compared line by line with the MRD headers

COIL_COMBINATIONS = ("rss", "roemer")
PARTIAL_FOURIER_MODES = ("none", "after", "before")

# Coil maps and homodyne, values of data/scanner_data/__utils.py (copy of 2026-12-04)
SUPPORT_FRACTION = 0.10  # map support: low-res RSS above this x its 99th percentile
MAP_WIDTH = 32  # Hann window width (ky rows and kx points) of the low-res map image
EXTENSION_SIGMAS = (4.0, 16.0)  # px, normalised-convolution passes outside the support
MIN_SYMMETRIC_ROWS = 8  # homodyne needs at least this many rows on each side of ky = 0
PF_MAX_FRACTION = 0.90  # a grid counts as partial Fourier if its contiguous rows cover <= this x NY

# Readouts that never enter the image recon: dummy scans (noise readouts are kept apart for the covariance).
# Other flags do not drop a readout here: the Pulseq interpreter sets MDH bits that siemens_to_ismrmrd turns into
# ACQ_IS_SURFACECOILCORRECTIONSCAN_DATA (RAWDATACORRECTION, on every line) and ACQ_IS_NAVIGATION_DATA /
# ACQ_IS_RTFEEDBACK_DATA (RTFEEDBACK, on the navigators). Which line is what is settled by the pairing with the .seq.
SKIPPED_FLAGS = {
    "dummyscan": ismrmrd.ACQ_IS_DUMMYSCAN_DATA,
}
# Flags only counted and logged, as a record of what the converter set
LOGGED_FLAGS = {
    "navigation": ismrmrd.ACQ_IS_NAVIGATION_DATA,
    "rtfeedback": ismrmrd.ACQ_IS_RTFEEDBACK_DATA,
    "surfacecoilcorrection": ismrmrd.ACQ_IS_SURFACECOILCORRECTIONSCAN_DATA,
    "parallel_calibration": ismrmrd.ACQ_IS_PARALLEL_CALIBRATION,
    "hpfeedback": ismrmrd.ACQ_IS_HPFEEDBACK_DATA,
}


# ============================================================================
# MRD message loop
# ============================================================================
def process(connection, config, mrdHeader) -> None:
    """Collect all raw readouts of the measurement, reconstruct them and send the images back."""
    log.info("Config: %s", config)
    try:
        enc = mrdHeader.encoding[0]
        log.info("Incoming dataset: %d encoding(s), trajectory '%s', encoded matrix %s x %s x %s",
                 len(mrdHeader.encoding), enc.trajectory, enc.encodedSpace.matrixSize.x,
                 enc.encodedSpace.matrixSize.y, enc.encodedSpace.matrixSize.z)
    except Exception:
        log.info("Improperly formatted MRD header: \n%s", mrdHeader)

    acq_group: list[ismrmrd.Acquisition] = []
    try:
        for item in connection:
            if isinstance(item, ismrmrd.Acquisition):
                acq_group.append(item)  # navigators included: they carry the ghost phase
                if item.is_flag_set(ismrmrd.ACQ_LAST_IN_MEASUREMENT):
                    log.info("ACQ_LAST_IN_MEASUREMENT received, reconstructing %d readouts", len(acq_group))
                    connection.send_image(process_raw(acq_group, connection, config, mrdHeader))
                    acq_group = []
            elif isinstance(item, ismrmrd.Image):
                log.warning("recon_dat reconstructs raw data only; incoming image ignored")
            elif isinstance(item, ismrmrd.Waveform):
                continue
            elif item is None:
                break
            else:
                log.error("Unsupported data type %s", type(item).__name__)

        if acq_group:
            log.info("End of stream, reconstructing %d readouts", len(acq_group))
            connection.send_image(process_raw(acq_group, connection, config, mrdHeader))

    except Exception:
        log.error(traceback.format_exc())
        connection.send_logging(constants.MRD_LOGGING_ERROR, traceback.format_exc())

    finally:
        connection.send_close()


# ============================================================================
# 1. The .seq: header numbers, ADC table, slices, TE, signature
# ============================================================================
@dataclass
class SeqTable:
    """Everything the recon takes from the .seq file."""

    path: Path
    seq_hash: str
    nx: int
    ny: int
    n_slices: int
    n_samples: int
    fov_m: np.ndarray  # (3,) m
    slice_thickness_m: float
    te_s: np.ndarray  # (3,) s, header TEs
    te_error_us: np.ndarray  # (3,) timeline TE minus header TE
    kind: np.ndarray  # (n_adc,) "nav" | "acs" | "imaging"
    labels: dict[str, np.ndarray]  # each (n_adc,)
    kx: np.ndarray  # (n_adc, n_samples) cycles/FOV
    ky_line: np.ndarray  # (n_adc,) cycles/FOV
    reversed_readout: np.ndarray  # (n_adc,) bool
    slice_z_m: np.ndarray  # (n_slices,) m, in SLC order
    z_order: np.ndarray  # (n_slices,) SLC indices from lowest to highest z
    isocentre: int


def read_seq(seq_path: Path) -> SeqTable:
    """Read the .seq and build the ADC table, slice positions and echo times (reference cells 3 to 5)."""
    seq = pp.Sequence()
    seq.read(str(seq_path))

    def header_numbers(key: str) -> np.ndarray:
        """All numbers of one [DEFINITIONS] entry, whatever type pypulseq parsed it to."""
        raw = seq.definitions[key]
        text = raw if isinstance(raw, str) else " ".join(map(str, np.ravel(raw)))
        return np.array([float(x) for x in re.findall(r"[-+]?\d*\.?\d+(?:[eE][-+]?\d+)?", text)])

    acceleration = int(header_numbers("AccelerationFactor")[0])
    nx, ny = int(header_numbers("Nx")[0]), int(header_numbers("Ny")[0])
    n_slices = int(header_numbers("NSlices")[0])
    fov_m = header_numbers("FOV")
    te_s = header_numbers("TE")[:N_ECHOES]
    lines_per_echo = [int(header_numbers(f"EPI{e}NyEff")[0]) for e in (1, 2, 3)]
    n_nav = int(header_numbers("NNavigatorLines")[0])
    slice_thickness_m = float(header_numbers("SliceThickness")[0])

    assert acceleration == 1, f"recon_dat is written for R = 1, the .seq says {acceleration}"
    assert header_numbers("bValue")[0] == 0, "recon_dat is for b = 0 files"
    assert lines_per_echo == [ny] * N_ECHOES, f"expected {ny} lines per echo, header has {lines_per_echo}"

    # ADC table (cell 4)
    adc_labels = seq.evaluate_labels(evolution="adc")
    n_adc = len(adc_labels["ECO"])
    labels = {
        name: np.asarray(adc_labels[name], dtype=int) if name in adc_labels else np.zeros(n_adc, dtype=int)
        for name in LABEL_NAMES
    }
    kind = np.full(n_adc, "imaging", dtype="<U7")
    kind[labels["REF"] == 1] = "acs"
    kind[labels["NAV"] == 1] = "nav"

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # pypulseq 1.5 announces a dict return value
        k_adc, _, t_excitation, _, t_adc = seq.calculate_kspace()
    n_samples = k_adc.shape[1] // n_adc
    kx = (k_adc[0] * fov_m[0]).reshape(n_adc, n_samples)
    ky_line = (k_adc[1] * fov_m[1]).reshape(n_adc, n_samples).mean(axis=1)
    t_sample_s = np.asarray(t_adc).reshape(n_adc, n_samples)
    t_excitation = np.asarray(t_excitation)
    reversed_readout = kx[:, -1] < kx[:, 0]

    assert np.array_equal(reversed_readout, labels["REV"] == 1), "REV label disagrees with the trajectory direction"
    counts = {k: int(np.sum(kind == k)) for k in ("nav", "acs", "imaging")}
    assert counts["nav"] == n_slices * n_nav, counts
    assert counts["imaging"] == n_slices * sum(lines_per_echo), counts

    # Slice positions (cell 5): RF frequency offset / slice-select amplitude
    block_slc = np.asarray(seq.evaluate_labels(evolution="blocks")["SLC"], dtype=int)
    slice_z_m = np.full(n_slices, np.nan)
    for position, block_id in enumerate(seq.block_events):
        s = block_slc[position]
        if seq.block_events[block_id][1] == 0 or not np.isnan(slice_z_m[s]):
            continue
        block = seq.get_block(block_id)
        if block.gz is not None:
            slice_z_m[s] = block.rf.freq_offset / block.gz.amplitude
    assert not np.any(np.isnan(slice_z_m)), "slice position not found for every slice"
    z_order = np.argsort(slice_z_m)
    isocentre = int(np.argmin(np.abs(slice_z_m)))

    # TE on the timeline: sample nearest k = 0 minus the excitation before it
    te_timeline_s = np.zeros(N_ECHOES)
    for e in range(N_ECHOES):
        rows = np.flatnonzero((kind == "imaging") & (labels["SLC"] == isocentre) & (labels["ECO"] == e))
        radius = np.hypot(kx[rows], ky_line[rows][:, None])
        line, sample = np.unravel_index(np.argmin(radius), radius.shape)
        t_centre = t_sample_s[rows[line], sample]
        te_timeline_s[e] = t_centre - t_excitation[t_excitation < t_centre].max()
    te_error_us = 1e6 * (te_timeline_s - te_s)
    assert np.all(np.abs(te_error_us) < 1.6), f"timeline TE minus header TE = {te_error_us} us"

    # Signature (cell 7): md5 hash written by Pulseq at the end of the file
    with open(seq_path, "rb") as handle:
        handle.seek(-400, 2)
        seq_hash = re.search(r"Hash\s+([0-9a-fA-F]+)", handle.read().decode("utf-8", "replace")).group(1).lower()

    log.info("seq %s: %d x %d, %d slices, TE %s ms, ADC table %s, %d samples per line, isocentre SLC %d",
             seq_path.name, nx, ny, n_slices, np.round(1e3 * te_s, 3), counts, n_samples, isocentre)
    return SeqTable(seq_path, seq_hash, nx, ny, n_slices, n_samples, fov_m, slice_thickness_m, te_s, te_error_us,
                    kind, labels, kx, ky_line, reversed_readout, slice_z_m, z_order, isocentre)


def header_signature(mrdHeader) -> str | None:
    """md5-like hash found among the MRD header's string user parameters, None if there is none."""
    user = getattr(mrdHeader, "userParameters", None)
    for param in getattr(user, "userParameterString", None) or []:
        value = str(param.value).strip().lower()
        if re.fullmatch(r"[0-9a-f]{32}", value):
            return value
    return None


# ============================================================================
# 2. Pair the streamed readouts with the ADC table
# ============================================================================
def split_acquisitions(
    acqs: list[ismrmrd.Acquisition],
) -> tuple[dict[str, list[ismrmrd.Acquisition]], dict[str, int], dict[str, int]]:
    """Sort readouts into "noise" (ACQ_IS_NOISE_MEASUREMENT), "nav" (ACQ_IS_PHASECORR_DATA) and "imaging".

    Stream order is kept within each group. Returns the groups, the counts of skipped readouts
    (dummy scans) and the counts of the other flags that were set (logged only, they do not
    change the sorting).
    """
    groups: dict[str, list[ismrmrd.Acquisition]] = {"noise": [], "nav": [], "imaging": []}
    skipped = {name: 0 for name in SKIPPED_FLAGS}
    flagged = {name: 0 for name in LOGGED_FLAGS}
    for acq in acqs:
        for name, bit in LOGGED_FLAGS.items():
            flagged[name] += acq.is_flag_set(bit)
        if acq.is_flag_set(ismrmrd.ACQ_IS_NOISE_MEASUREMENT):
            groups["noise"].append(acq)
            continue
        if acq.is_flag_set(ismrmrd.ACQ_IS_PHASECORR_DATA):
            groups["nav"].append(acq)
            continue
        flag = next((name for name, bit in SKIPPED_FLAGS.items() if acq.is_flag_set(bit)), None)
        if flag is not None:
            skipped[flag] += 1
        else:
            groups["imaging"].append(acq)
    return groups, skipped, flagged


def pair_with_table(groups: dict[str, list[ismrmrd.Acquisition]], table: SeqTable) -> tuple[np.ndarray, list]:
    """Readouts -> (n_adc, n_coils, n_samples) array in ADC-table order and the per-row acquisition headers.

    The n-th readout of a kind belongs to the n-th ADC of that kind. Every loop counter
    (LIN, SLC, ECO, REP) and the reflect flag must equal the .seq labels, else ValueError.
    """
    n_adc = table.kind.size
    n_coils = groups["imaging"][0].active_channels
    data = np.zeros((n_adc, n_coils, table.n_samples), dtype=np.complex64)
    heads: list = [None] * n_adc
    for adc_kind in ("nav", "imaging"):
        acqs = groups[adc_kind]
        rows = np.flatnonzero(table.kind == adc_kind)
        if len(acqs) != rows.size:
            raise ValueError(f"{adc_kind}: {len(acqs)} readouts in the stream, the .seq has {rows.size}")
        counters = {
            "LIN": np.array([a.idx.kspace_encode_step_1 for a in acqs]),
            "SLC": np.array([a.idx.slice for a in acqs]),
            "ECO": np.array([a.idx.contrast for a in acqs]),
            "REP": np.array([a.idx.repetition for a in acqs]),
            "REV": np.array([int(a.is_flag_set(ismrmrd.ACQ_IS_REVERSE)) for a in acqs]),
        }
        for name in COUNTER_NAMES:
            bad = np.flatnonzero(counters[name] != table.labels[name][rows])
            if bad.size:
                raise ValueError(f"{adc_kind}: {name} differs in {bad.size} of {rows.size} lines, first at line "
                                 f"{bad[0]}: stream {counters[name][bad[0]]}, .seq {table.labels[name][rows][bad[0]]}")
        for row, acq in zip(rows, acqs):
            if acq.data.shape != (n_coils, table.n_samples):
                raise ValueError(f"{adc_kind}: readout of shape {acq.data.shape}, expected {(n_coils, table.n_samples)}")
            data[row] = acq.data
            heads[row] = acq.getHead()
        log.info("%s: %d lines paired, counters and reflect flags match the .seq", adc_kind, rows.size)
    return data, heads


# ============================================================================
# Noise model, coil maps, coil combination, homodyne
# Ported from data/scanner_data/__utils.py (its 2026-12-04 copy of simulation/utils_coils.py),
# limited to rss and roemer. A k grid is (n_coils, NY + 1, NX), row r = ky + NY / 2.
# ============================================================================
def noise_covariance(noise_samples: np.ndarray) -> np.ndarray:
    """(n_coils, ...) noise-only samples -> (n_coils, n_coils) complex128 covariance (mean removed per coil)."""
    x = noise_samples.reshape(noise_samples.shape[0], -1).astype(np.complex128)
    x = x - x.mean(axis=1, keepdims=True)
    return x @ x.conj().T / x.shape[1]


def whitening_matrix(covariance: np.ndarray) -> np.ndarray:
    """Prewhitening matrix W = L^-1 with covariance = L L^H; W @ data has identity noise covariance."""
    return np.linalg.inv(np.linalg.cholesky(covariance))


def whiten(whitening: np.ndarray, coil_data: np.ndarray) -> np.ndarray:
    """Apply W over the coil axis (axis 0) of (n_coils, ...) data."""
    out = np.einsum("jk,k...->j...", whitening, coil_data)
    return out.astype(np.result_type(coil_data.dtype, np.complex64), copy=False)


def coil_images(grid: np.ndarray, idft_y: np.ndarray, idft_x: np.ndarray) -> np.ndarray:
    """(n_coils, NY + 1, NX) k grid -> (n_coils, NY, NX) complex images."""
    return idft_y @ grid @ idft_x


def grid_from_image(image: np.ndarray, idft_y: np.ndarray, idft_x: np.ndarray, acquired: np.ndarray) -> np.ndarray:
    """(..., NY, NX) complex image(s) -> (..., NY + 1, NX) complex64 k grid on the acquired rows."""
    ny, nx = idft_y.shape[0], idft_x.shape[0]
    forward_y = idft_y.conj().T / ny
    forward_x = idft_x.conj().T / nx
    grid = forward_y @ image.astype(np.complex128) @ forward_x
    return (grid * acquired[:, None]).astype(np.complex64)


def hann(n: int, centre: int, width: int) -> np.ndarray:
    """(n,) Hann window of full width `width` centred on index `centre`, zero outside."""
    idx = np.arange(n) - centre
    w = 0.5 * (1 + np.cos(2 * np.pi * idx / width))
    return np.where(np.abs(idx) <= width / 2, w, 0.0)


def extend_maps(maps: np.ndarray, rss_low: np.ndarray, support: np.ndarray) -> np.ndarray:
    """Extend RSS-normalised maps from the support into the background (normalised convolution), RSS 1 everywhere."""
    weight = support * rss_low
    out = maps.astype(np.complex128).copy()
    filled = support.copy()
    for sigma in EXTENSION_SIGMAS:
        den = gaussian_filter(weight, sigma, mode="wrap")
        new = (den > 1e-3 * den.max()) & ~filled
        for j in range(maps.shape[0]):
            weighted = weight * maps[j]
            num = gaussian_filter(weighted.real, sigma, mode="wrap") + 1j * (
                gaussian_filter(weighted.imag, sigma, mode="wrap")
            )
            out[j][new] = num[new] / den[new]
        filled |= new
    if not filled.all():
        raise ValueError("sensitivity extension left holes")
    rss = np.sqrt(np.sum(np.abs(out) ** 2, axis=0))
    return (out / rss[None]).astype(np.complex64)


def sensitivity_maps(grid: np.ndarray, centre_row: int, idft_y: np.ndarray, idft_x: np.ndarray,
                     width: int = MAP_WIDTH) -> np.ndarray:
    """(n_coils, NY + 1, NX) ghost-corrected grid -> (n_coils, NY, NX) complex64 coil maps with RSS 1."""
    acquired = np.any(np.abs(grid) > 0, axis=(0, 2))
    lo, hi = centre_row - width // 2 + 1, centre_row + width // 2 - 1
    if not acquired[lo : hi + 1].all():
        raise ValueError(f"grid does not cover ky rows {lo}..{hi} needed for the maps")
    nx = grid.shape[2]
    window = hann(grid.shape[1], centre_row, width)[:, None] * hann(nx, nx // 2, width)
    low = coil_images(grid * window, idft_y, idft_x)
    rss_low = np.sqrt(np.sum(np.abs(low) ** 2, axis=0))
    maps = low / np.maximum(rss_low, 1e-12 * rss_low.max())
    support = rss_low > SUPPORT_FRACTION * np.percentile(rss_low, 99)
    return extend_maps(maps, rss_low, support).astype(np.complex64)


def roemer_weights(maps: np.ndarray, whitening: np.ndarray) -> np.ndarray:
    """Matched-filter weights u = W S / ||W S||^2 in the whitened coil domain."""
    whitened = whiten(whitening, maps)
    return whitened / np.sum(np.abs(whitened) ** 2, axis=0)[None]


def combine(images: np.ndarray, method: str, whitening: np.ndarray | None, maps: np.ndarray | None) -> np.ndarray:
    """(n_coils, NY, NX) coil images -> (NY, NX): magnitude for rss, complex for roemer."""
    if method == "rss":
        return np.sqrt(np.sum(np.abs(images) ** 2, axis=0))
    if whitening is None or maps is None:
        raise ValueError("roemer needs the noise whitening matrix and sensitivity maps")
    return np.sum(roemer_weights(maps, whitening).conj() * whiten(whitening, images), axis=0)


def homodyne_real_images(grid: np.ndarray, centre_row: int, idft_y: np.ndarray, idft_x: np.ndarray) -> np.ndarray:
    """Homodyne per channel (Noll 1991): (n_channels, NY + 1, NX) contiguous PF grid -> (n_channels, NY, NX) real."""
    acquired = np.any(np.abs(grid) > 0, axis=(0, 2))
    rows = np.flatnonzero(acquired)
    if not np.all(np.diff(rows) == 1):
        raise ValueError("homodyne needs contiguous acquired ky rows")
    lo, hi = int(rows[0]), int(rows[-1])
    n_sym = min(centre_row - lo, hi - centre_row)
    if n_sym < MIN_SYMMETRIC_ROWS:
        raise ValueError(f"symmetric band too small for homodyne: {n_sym} rows")
    side = 1 if (hi - centre_row) > (centre_row - lo) else -1
    k = side * (np.arange(grid.shape[1]) - centre_row)
    weight = np.clip(1.0 + k / n_sym, 0.0, 2.0) * acquired
    low_pass = hann(grid.shape[1], centre_row, 2 * n_sym)[None, :, None]
    low = coil_images(grid * low_pass, idft_y, idft_x)
    full = coil_images(grid * weight[None, :, None], idft_y, idft_x)
    return np.real(full * np.exp(-1j * np.angle(low)))


def is_partial_fourier(acquired: np.ndarray, ny: int) -> bool:
    """True if the acquired rows form one contiguous block covering at most PF_MAX_FRACTION of NY."""
    rows = np.flatnonzero(acquired)
    if rows.size == 0 or not np.all(np.diff(rows) == 1):
        return False
    return rows.size <= PF_MAX_FRACTION * ny


def homodyne_before(grid: np.ndarray, method: str, idft_y: np.ndarray, idft_x: np.ndarray,
                    whitening: np.ndarray | None, maps: np.ndarray | None, centre_row: int) -> np.ndarray:
    """Homodyne per (prewhitened) coil, then combine the real images -> (NY, NX) float32."""
    source = grid if method == "rss" else whiten(whitening, grid)
    real = homodyne_real_images(source, centre_row, idft_y, idft_x)
    if method == "rss":
        return np.sqrt(np.sum(real**2, axis=0)).astype(np.float32)
    magnitude = np.abs(whiten(whitening, maps))
    rho = np.sum(magnitude * real, axis=0) / np.sum(magnitude**2, axis=0)
    return np.abs(rho).astype(np.float32)


def combine_grid(grid: np.ndarray, method: str, idft_y: np.ndarray, idft_x: np.ndarray,
                 whitening: np.ndarray | None = None, maps: np.ndarray | None = None,
                 partial_fourier: str | None = None, centre_row: int | None = None) -> np.ndarray:
    """(n_coils, NY + 1, NX) k grid -> (NY, NX) float32 combined image (magnitude; with homodyne, the real part)."""
    if partial_fourier not in (None, "after", "before"):
        raise ValueError(f"unknown partial_fourier {partial_fourier!r}")
    # "after" with rss homodynes the (real, phase-free) magnitude image projected back onto the acquired
    # rows: a comparison path, since the coil phases are already gone (as in data/scanner_data/__utils.py)
    if centre_row is None:
        centre_row = (grid.shape[1] - 1) // 2  # row of ky = 0 on the NY + 1 grid
    images = coil_images(grid, idft_y, idft_x)
    acquired = np.any(np.abs(grid) > 0, axis=(0, 2))
    if partial_fourier is not None and not is_partial_fourier(acquired, idft_y.shape[0]):
        partial_fourier = None  # full or comb-sampled grid: homodyne does not apply
    if partial_fourier is None:
        return np.abs(combine(images, method, whitening, maps)).astype(np.float32)
    if partial_fourier == "after":
        combined = combine(images, method, whitening, maps)
        single = grid_from_image(combined[None], idft_y, idft_x, acquired)
        real = homodyne_real_images(single, centre_row, idft_y, idft_x)[0]
        return np.abs(real).astype(np.float32)
    return homodyne_before(grid, method, idft_y, idft_x, whitening, maps, centre_row)


def variant_name(method: str, partial_fourier: str | None) -> str:
    """Name of what a pair of settings produces, as in the reference, e.g. "roemer_homodyne"."""
    return f"{method}_{'zerofilled' if partial_fourier is None else 'homodyne'}"


# ============================================================================
# 3. to 5. Regridding, ghost phase, reconstruction
# ============================================================================
class ReadoutRegridder:
    """Least-squares regridding of ramp-sampled lines to image x (hybrid space), one pseudo-inverse per kx pattern."""

    def __init__(self, nx: int, rcond: float = PINV_RCOND) -> None:
        self.nx = nx
        self.x_pixels = np.arange(nx) - nx // 2
        self.rcond = rcond
        self._pinv: dict[bytes, np.ndarray] = {}

    def __call__(self, lines: np.ndarray, kx_lines: np.ndarray) -> np.ndarray:
        """(n_lines, n_coils, n_samples) lines with (n_lines, n_samples) kx -> (n_lines, n_coils, nx) hybrid lines."""
        hybrid = np.empty((lines.shape[0], lines.shape[1], self.nx), dtype=np.complex64)
        keys = [np.round(k, 4).tobytes() for k in kx_lines]
        for key in set(keys):
            idx = [i for i, k in enumerate(keys) if k == key]
            if key not in self._pinv:
                encoding = np.exp(-2j * np.pi * np.outer(kx_lines[idx[0]], self.x_pixels) / self.nx)
                self._pinv[key] = np.linalg.pinv(encoding, rcond=self.rcond).T.astype(np.complex64)
            hybrid[idx] = lines[idx] @ self._pinv[key]
        return hybrid

    @property
    def n_patterns(self) -> int:
        """Number of distinct kx patterns seen so far."""
        return len(self._pinv)


def fit_linear_phase(difference: np.ndarray, x_pixels: np.ndarray) -> tuple[float, float]:
    """(nx,) complex phase difference -> (constant rad, slope rad per pixel), |signal|^2 weighted."""
    slope = float(np.angle(np.sum(difference[1:] * np.conj(difference[:-1]))))
    constant = float(np.angle(np.sum(difference * np.exp(-1j * slope * x_pixels))))
    return constant, slope


def ghost_ratio(image: np.ndarray, mask: np.ndarray) -> float:
    """Mean of the N/2-shifted mask (outside the object) over the object mean, one 2D image."""
    ghost_region = np.roll(mask, image.shape[0] // 2, axis=0) & ~mask
    return float(image[ghost_region].mean() / image[mask].mean()) if ghost_region.any() else float("nan")


def reconstruct(data: np.ndarray, table: SeqTable, method: str = "rss", partial_fourier: str | None = None,
                whitening: np.ndarray | None = None) -> dict[str, np.ndarray]:
    """Paired raw lines (n_adc, n_coils, n_samples) -> ghost phases and combined images (echo, SLC, y, x).

    method "rss" or "roemer" (needs `whitening`); partial_fourier None, "after" or "before".
    Roemer maps: per slice and echo, from the ghost-corrected train (reference MAPS_PER_ECHO = True),
    used for both the corrected and the uncorrected image.
    """
    nx, ny, n_slices = table.nx, table.ny, table.n_slices
    n_coils = data.shape[1]
    regrid = ReadoutRegridder(nx)
    x_pixels = regrid.x_pixels

    # Navigator ghost phase per slice (cell 10): mean of the two forward lines vs the reversed one
    ghost_constant = np.zeros(n_slices)
    ghost_slope = np.zeros(n_slices)
    nav_difference = np.zeros((n_slices, nx), dtype=np.complex64)
    for s in range(n_slices):
        rows = np.flatnonzero((table.kind == "nav") & (table.labels["SLC"] == s))
        assert np.all(np.abs(table.ky_line[rows]) < 0.5), f"slice {s}: navigator is not at ky = 0"
        nav = regrid(data[rows], table.kx[rows])
        forward = nav[~table.reversed_readout[rows]].mean(axis=0)
        backward = nav[table.reversed_readout[rows]].mean(axis=0)
        nav_difference[s] = np.sum(np.conj(forward) * backward, axis=0)
        ghost_constant[s], ghost_slope[s] = fit_linear_phase(nav_difference[s], x_pixels)
    log.info("navigator ghost phase, isocentre: %.3f rad + %.4f rad/pixel; constant over slices %.3f to %.3f rad",
             ghost_constant[table.isocentre], ghost_slope[table.isocentre], ghost_constant.min(), ghost_constant.max())

    # Fourier matrices (cell 11); grid of ny + 1 ky rows, -ny/2 ... ny/2
    dft_x = np.exp(-2j * np.pi * np.outer(x_pixels, x_pixels) / nx).astype(np.complex64)
    ky_rows = np.arange(ny + 1) - ny // 2
    idft_y = np.exp(2j * np.pi * np.outer(np.arange(ny) - ny // 2, ky_rows) / ny).astype(np.complex64)
    idft_x = np.exp(2j * np.pi * np.outer(x_pixels, x_pixels) / nx).astype(np.complex64)

    def train_to_grid(hybrid: np.ndarray, rows: np.ndarray, s: int, correct: bool) -> np.ndarray:
        """Hybrid lines of one train -> (n_coils, ny + 1, nx) Cartesian k grid."""
        if correct:
            hybrid = hybrid.copy()
            correction = np.exp(-1j * (ghost_constant[s] + ghost_slope[s] * x_pixels)).astype(np.complex64)
            hybrid[table.reversed_readout[rows]] *= correction
        cartesian = hybrid @ dft_x
        grid_rows = np.round(table.ky_line[rows]).astype(int) + ny // 2
        assert np.unique(grid_rows).size == rows.size, "two lines of one train on the same ky row"
        grid = np.zeros((n_coils, ny + 1, nx), dtype=np.complex64)
        grid[:, grid_rows, :] = cartesian.transpose(1, 0, 2)
        return grid

    image_uncorrected = np.zeros((N_ECHOES, n_slices, ny, nx), dtype=np.float32)
    image_corrected = np.zeros_like(image_uncorrected)
    homodyne_applied = 0
    for s in range(n_slices):
        for e in range(N_ECHOES):
            rows = np.flatnonzero((table.kind == "imaging") & (table.labels["SLC"] == s) & (table.labels["ECO"] == e))
            hybrid = regrid(data[rows], table.kx[rows])
            grid_raw = train_to_grid(hybrid, rows, s, correct=False)
            grid_cor = train_to_grid(hybrid, rows, s, correct=True)
            maps = sensitivity_maps(grid_cor, ny // 2, idft_y, idft_x) if method == "roemer" else None
            image_uncorrected[e, s] = combine_grid(grid_raw, method, idft_y, idft_x, whitening, maps, partial_fourier)
            image_corrected[e, s] = combine_grid(grid_cor, method, idft_y, idft_x, whitening, maps, partial_fourier)
            if partial_fourier is not None and is_partial_fourier(np.any(np.abs(grid_cor) > 0, axis=(0, 2)), ny):
                homodyne_applied += 1
    log.info("%d slices x %d echoes reconstructed (%s), %d distinct kx patterns", n_slices, N_ECHOES,
             variant_name(method, partial_fourier), regrid.n_patterns)
    if partial_fourier is not None:
        log.info("homodyne applied to %d of %d trains (the others are not partial Fourier: zero-filled)",
                 homodyne_applied, n_slices * N_ECHOES)

    return {
        "image_final": image_corrected,
        "image_corrected": image_corrected,
        "image_uncorrected": image_uncorrected,
        "nav_difference": nav_difference,
        "ghost_constant": ghost_constant,
        "ghost_slope": ghost_slope,
        "homodyne_trains": np.array(homodyne_applied),
    }


def ghost_check(result: dict[str, np.ndarray], table: SeqTable) -> list[dict]:
    """Per-echo ghost ratio with and without correction, isocentre slice and median over slices (cell 12)."""
    final = result["image_final"]
    table_rows = []
    for e in range(N_ECHOES):
        masks = [final[e, s] > MASK_FRACTION * np.percentile(final[e, s], 99) for s in range(table.n_slices)]
        with_corr = np.array([ghost_ratio(result["image_corrected"][e, s], m) for s, m in enumerate(masks)])
        without_corr = np.array([ghost_ratio(result["image_uncorrected"][e, s], m) for s, m in enumerate(masks)])
        table_rows.append({
            "echo": e + 1, "TE_ms": round(1e3 * float(table.te_s[e]), 3),
            "ghost_ratio_isocentre_corrected": round(float(with_corr[table.isocentre]), 4),
            "ghost_ratio_isocentre_uncorrected": round(float(without_corr[table.isocentre]), 4),
            "ghost_ratio_median_corrected": round(float(np.nanmedian(with_corr)), 4),
            "ghost_ratio_median_uncorrected": round(float(np.nanmedian(without_corr)), 4),
        })
        log.info("echo %d ghost ratio, isocentre: %.3f corrected vs %.3f uncorrected; median %.3f vs %.3f",
                 e + 1, with_corr[table.isocentre], without_corr[table.isocentre],
                 np.nanmedian(with_corr), np.nanmedian(without_corr))
    return table_rows


# ============================================================================
# 6. Outputs: npz dump and MRD images
# ============================================================================
def dump_arrays(result: dict[str, np.ndarray], table: SeqTable, summary: dict, variant: str) -> Path:
    """Save the image stacks and the run summary to a new npz in the debug folder (never overwrites)."""
    DEBUG_FOLDER.mkdir(parents=True, exist_ok=True)
    stamp = time.strftime("%Y%m%d_%H%M%S")
    path = DEBUG_FOLDER / f"recon_dat_{variant}_{stamp}.npz"
    n = 1
    while path.exists():
        path = DEBUG_FOLDER / f"recon_dat_{variant}_{stamp}_{n}.npz"
        n += 1
    np.savez_compressed(path, **result, slice_z_m=table.slice_z_m, z_order=table.z_order, te_s=table.te_s,
                        summary=json.dumps(summary))
    return path


def representative_head(heads: list, table: SeqTable, s: int, e: int):
    """Acquisition header of the imaging line nearest ky = 0 of slice s, echo e."""
    rows = np.flatnonzero((table.kind == "imaging") & (table.labels["SLC"] == s) & (table.labels["ECO"] == e))
    return heads[rows[np.argmin(np.abs(table.ky_line[rows]))]]


def make_image(pixels: np.ndarray, head, table: SeqTable, series: int, index: int, meta_extra: dict) -> ismrmrd.Image:
    """One (ny, nx) array -> MRD image with header from the acquisition and meta attributes."""
    image = ismrmrd.Image.from_array(pixels, transpose=False)
    image.setHead(mrdhelper.update_img_header_from_raw(image.getHead(), head))
    image.field_of_view = (ctypes.c_float(1e3 * table.fov_m[0]), ctypes.c_float(1e3 * table.fov_m[1]),
                           ctypes.c_float(1e3 * table.slice_thickness_m))
    image.image_type = ismrmrd.IMTYPE_MAGNITUDE
    image.image_series_index = series
    image.image_index = index

    meta = ismrmrd.Meta()
    meta["DataRole"] = "Image"
    meta["ImageProcessingHistory"] = ["PYTHON", "RECON_DAT"]
    meta["Keep_image_geometry"] = 1
    meta["ImageRowDir"] = ["{:.18f}".format(v) for v in image.getHead().read_dir]
    meta["ImageColumnDir"] = ["{:.18f}".format(v) for v in image.getHead().phase_dir]
    for key, value in meta_extra.items():
        meta[key] = value
    image.attribute_string = meta.serialize()
    return image


def build_images(final: np.ndarray, heads: list, table: SeqTable, mrdHeader, variant: str) -> list[ismrmrd.Image]:
    """Float32 series and 12-bit int16 series, ordered by echo then slice position (z)."""
    bits = BITS_STORED_DEFAULT
    try:
        bits = mrdhelper.get_userParameterLong_value(mrdHeader, "BitsStored") or bits
    except Exception:
        pass
    max_val = 2**bits - 1
    float_per_count = float(final.max()) / max_val  # one scale for all echoes and slices: decay is kept
    scaled = np.around(final / float_per_count).astype(np.int16)

    images_float, images_int16 = [], []
    index = 0
    for e in range(N_ECHOES):
        te_ms = 1e3 * float(table.te_s[e])
        for s in table.z_order:
            head = representative_head(heads, table, s, e)
            common = {"ImageComments": f"TE {te_ms:.0f} ms, SLC {s}, {variant}", "TE_ms": f"{te_ms:.3f}",
                      "ReconVariant": variant,
                      "SliceZ_mm": f"{1e3 * table.slice_z_m[s]:.3f}"}
            images_float.append(make_image(final[e, s], head, table, SERIES_FLOAT, index, {
                **common, "SequenceDescriptionAdditional": "RECON_DAT_FLOAT"}))
            images_int16.append(make_image(scaled[e, s], head, table, SERIES_INT16, index, {
                **common, "SequenceDescriptionAdditional": "RECON_DAT_INT16",
                "WindowCenter": str((max_val + 1) / 2), "WindowWidth": str(max_val + 1),
                "FloatPerCount": f"{float_per_count:.9g}"}))
            index += 1
    return images_float + images_int16


# ============================================================================
# Raw processing entry point
# ============================================================================
def process_raw(acq_group: list[ismrmrd.Acquisition], connection, config, mrdHeader) -> list[ismrmrd.Image]:
    """All readouts of the measurement -> float32 and int16 MRD images of 3 echoes x all slices."""
    if not acq_group:
        return []
    tic = time.perf_counter()

    seq_path = Path(mrdhelper.get_json_config_param(config, "seqfile", default=str(DEFAULT_SEQ)))
    dump = mrdhelper.get_json_config_param(config, "dumpArrays", default=True, type="bool")
    method = str(mrdhelper.get_json_config_param(config, "coilCombination", default="rss")).lower()
    pf_mode = str(mrdhelper.get_json_config_param(config, "partialFourier", default="after")).lower()
    if method not in COIL_COMBINATIONS:
        raise ValueError(f"coilCombination {method!r}, expected one of {COIL_COMBINATIONS}")
    if pf_mode not in PARTIAL_FOURIER_MODES:
        raise ValueError(f"partialFourier {pf_mode!r}, expected one of {PARTIAL_FOURIER_MODES}")
    partial_fourier = None if pf_mode == "none" else pf_mode
    variant = variant_name(method, partial_fourier)
    log.info("settings: coil combination %s, partial Fourier %s -> variant %s", method, pf_mode, variant)
    table = read_seq(seq_path)

    signature = header_signature(mrdHeader)
    if signature is None:
        log.warning("no sequence signature in the MRD header, .seq signature %s not checked "
                    "(the counter check below still applies)", table.seq_hash)
    elif signature != table.seq_hash:
        raise ValueError(f"signature mismatch: .seq {table.seq_hash}, MRD header {signature}")
    else:
        log.info("signature %s matches", signature)

    groups, skipped, flagged = split_acquisitions(acq_group)
    log.info("stream: %d readouts, %d noise, %d navigator, %d imaging, skipped %s, other flags set %s",
             len(acq_group), len(groups["noise"]), len(groups["nav"]), len(groups["imaging"]),
             {k: v for k, v in skipped.items() if v}, {k: v for k, v in flagged.items() if v})
    if not groups["imaging"]:
        raise ValueError("no imaging readouts left after sorting; see the flag counts above")
    data, heads = pair_with_table(groups, table)

    noise_info: dict = {"noise_readouts": len(groups["noise"])}
    whitening = None
    if method == "roemer":
        if not groups["noise"]:
            raise ValueError("roemer needs coil noise: no ACQ_IS_NOISE_MEASUREMENT readouts in the stream "
                             "(put the AdjCoilSens noise readouts in front of the scan)")
        channels = {a.active_channels for a in groups["noise"]}
        if channels != {data.shape[1]}:
            raise ValueError(f"noise readouts have {sorted(channels)} channels, the scan has {data.shape[1]}")
        covariance = noise_covariance(np.concatenate([a.data for a in groups["noise"]], axis=1))
        whitening = whitening_matrix(covariance)
        noise_info.update({"noise_samples_per_coil": int(sum(a.number_of_samples for a in groups["noise"])),
                           "noise_covariance_condition_number": round(float(np.linalg.cond(covariance)), 2)})
        log.info("noise covariance from %d readouts (%d samples per coil): condition number %.1f",
                 len(groups["noise"]), noise_info["noise_samples_per_coil"],
                 noise_info["noise_covariance_condition_number"])
    t_paired = time.perf_counter()

    result = reconstruct(data, table, method, partial_fourier, whitening)
    ghost_table = ghost_check(result, table)
    t_recon = time.perf_counter()

    images = build_images(result["image_final"], heads, table, mrdHeader, variant)
    summary = {
        "seq": table.path.name, "signature_seq": table.seq_hash, "signature_header": signature,
        "n_coils": int(data.shape[1]), "skipped_readouts": skipped, "other_flags_set": flagged,
        "variant": variant, "coil_combination": method, "partial_fourier": partial_fourier,
        "coil_maps": "per slice and echo, from the ghost-corrected train" if method == "roemer" else None,
        "homodyne_trains": int(result["homodyne_trains"]), **noise_info,
        "TE_header_ms": np.round(1e3 * table.te_s, 3).tolist(),
        "TE_timeline_minus_header_us": np.round(table.te_error_us, 2).tolist(),
        "isocentre_slice_SLC": table.isocentre,
        "ghost_check": ghost_table,
        "seconds_pairing": round(t_paired - tic, 2),
        "seconds_recon": round(t_recon - t_paired, 2),
        "seconds_total": round(time.perf_counter() - tic, 2),
    }
    if dump:
        path = dump_arrays(result, table, summary, variant)
        log.info("arrays saved to %s", path)
        connection.send_logging(constants.MRD_LOGGING_INFO, f"recon_dat arrays saved to {path}")

    message = (f"recon_dat ({variant}): {len(images)} images, pairing {summary['seconds_pairing']:.2f} s, "
               f"recon {summary['seconds_recon']:.2f} s, total {summary['seconds_total']:.2f} s")
    log.info(message)
    connection.send_logging(constants.MRD_LOGGING_INFO, message)
    return images
