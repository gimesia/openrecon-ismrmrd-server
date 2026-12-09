"""Shared message loop of the Pulseq session modules (recon_1_Baseline.py ... recon_4_PI.py).

What it does with one measurement:
1. collects every readout until ACQ_LAST_IN_MEASUREMENT (or the end of the stream);
2. picks the .seq by the MRD protocol name (must equal a .seq stem the calling module accepts);
3. audits the stream against the .seq (stream_audit.run_audit): every expected and received
   value is logged, differences as WARNING, nothing stops the run;
4. sends the audit summary and the problem rows back to the scanner as MRD log messages;
5. saves audit.json, readouts.csv, header.xml and the received stream (stream.h5) to a new
   folder <debugFolder>/stream_audit/<seq stem>_<time>/ (never overwrites);
6. sends a preview series: per slice and echo, imaging lines placed by LIN, reversed lines
   flipped, 2-D inverse FFT, root sum of squares. No ghost correction, no regridding, no
   GRAPPA, no homodyne, so it only shows that data arrived; in LIN order the image is
   mirrored along PE (LIN = (Ny/2 - ky) mod Ny).
The reconstruction proper is not ported yet: each module says which offline script it will follow.

Config ("parameters" of the JSON config, all optional):
    seqDir       folder of the bundled .seq files (default seq/26-12-10 next to this module)
    seqfile      .seq path or stem to audit against, overriding the protocol name
    debugFolder  where the audit folders go (default /tmp/share/debug)
    saveStream   "true" / "false": also save the received stream as MRD (default true)
    sendPreview  "true" / "false": send the preview series (default true)
"""

from __future__ import annotations

import ctypes
import logging
import time
import traceback
from pathlib import Path

import ismrmrd
import ismrmrd.xsd
import numpy as np

import constants
from connection import Connection
import mrdhelper
import stream_audit as A

log = logging.getLogger(__name__)

HERE = Path(__file__).resolve().parent
DEFAULT_SEQ_DIR = HERE / "seq" / "26-12-10"
DEFAULT_DEBUG = Path("/tmp/share/debug")
PREVIEW_SERIES = 99  # image_series_index of the preview
PREVIEW_BITS = 12
MAX_LOG_MESSAGES = 30  # problem rows sent back to the scanner (all of them are in the container log and audit.json)


def process(connection: Connection, config: dict | str, mrdHeader: ismrmrd.xsd.ismrmrdHeader,
            accepted: tuple[str, ...], offline_reference: str) -> None:
    """Message loop: collect a measurement, audit it, send the preview.

    Args:
        connection: open MRD connection; iterated for incoming items, used to send logs, images and close.
        config: JSON config as a dict (its "parameters" are read), or the config name as a plain string.
        mrdHeader: parsed MRD XML header of the stream.
        accepted: .seq stems the calling module handles.
        offline_reference: offline script the reconstruction will follow (only logged).

    Returns:
        None. Closes the connection when the stream ends or an error occurs.
    """
    log.info("Config: %s", config)
    log.info("module for .seq %s; reconstruction not ported yet (offline reference: %s)", list(accepted),
             offline_reference)
    acquisitions: list[ismrmrd.Acquisition] = []
    try:
        for item in connection:
            if isinstance(item, ismrmrd.Acquisition):
                acquisitions.append(item)
                if item.is_flag_set(ismrmrd.ACQ_LAST_IN_MEASUREMENT):
                    log.info("ACQ_LAST_IN_MEASUREMENT after %d readouts", len(acquisitions))
                    handle_measurement(acquisitions, connection, config, mrdHeader, accepted)
                    acquisitions = []
            elif isinstance(item, ismrmrd.Image):
                log.warning("raw data expected; incoming image ignored")
            elif isinstance(item, ismrmrd.Waveform):
                continue
            elif item is None:
                break
            else:
                log.error("unsupported data type %s", type(item).__name__)
        if acquisitions:
            log.warning("stream ended without ACQ_LAST_IN_MEASUREMENT: handling %d readouts", len(acquisitions))
            handle_measurement(acquisitions, connection, config, mrdHeader, accepted)
    except Exception:
        log.error(traceback.format_exc())
        connection.send_logging(constants.MRD_LOGGING_ERROR, traceback.format_exc())
    finally:
        connection.send_close()


def handle_measurement(acquisitions: list[ismrmrd.Acquisition], connection: Connection, config: dict | str,
                       mrdHeader: ismrmrd.xsd.ismrmrdHeader, accepted: tuple[str, ...]) -> None:
    """Audit, save and preview one measurement. An audit failure is logged and does not stop the preview.

    Args:
        acquisitions: every readout of the measurement, in arrival order.
        connection: MRD connection the logs and preview images are sent on.
        config: JSON config (dict) or config name (str); see the module docstring for the parameters.
        mrdHeader: parsed MRD XML header of the stream.
        accepted: .seq stems the calling module handles.

    Returns:
        None. Results go to the scanner (logs, images) and to disk (audit folder).
    """
    tic = time.perf_counter()
    seq_dir = Path(mrdhelper.get_json_config_param(config, "seqDir", default=str(DEFAULT_SEQ_DIR)))
    override = mrdhelper.get_json_config_param(config, "seqfile", default=None)
    debug = Path(mrdhelper.get_json_config_param(config, "debugFolder", default=str(DEFAULT_DEBUG)))
    save_stream = mrdhelper.get_json_config_param(config, "saveStream", default=True, type="bool")
    preview = mrdhelper.get_json_config_param(config, "sendPreview", default=True, type="bool")

    stem = "unknown"
    try:
        seq_path = A.find_seq(A.protocol_name(mrdHeader), seq_dir, accepted, override, log)
        stem = seq_path.stem
        rows, expected, received = A.run_audit(acquisitions, mrdHeader, seq_path, log)
        bad = A.problems(rows)
        level = constants.MRD_LOGGING_WARNING if bad else constants.MRD_LOGGING_INFO
        connection.send_logging(level, f"stream audit vs {seq_path.name}: {A.summary_text(rows)}")
        for r in bad[:MAX_LOG_MESSAGES]:
            connection.send_logging(constants.MRD_LOGGING_WARNING, f"[{r['status']}] {r['item']}: expected "
                                    f"{r['expected']}, received {r['received']} {r['note']}".strip())
        if len(bad) > MAX_LOG_MESSAGES:
            connection.send_logging(constants.MRD_LOGGING_WARNING,
                                    f"{len(bad) - MAX_LOG_MESSAGES} more problem rows in audit.json")
        out_dir = A.new_folder(debug / "stream_audit", stem)
        paths = A.save_audit(out_dir, rows, expected, received, acquisitions if save_stream else None, mrdHeader)
        log.info("audit saved: %s", {k: str(v) for k, v in paths.items()})
        connection.send_logging(constants.MRD_LOGGING_INFO, f"stream audit saved to {out_dir}")
    except Exception:
        log.error("audit failed:\n%s", traceback.format_exc())
        connection.send_logging(constants.MRD_LOGGING_ERROR, f"stream audit failed: {traceback.format_exc()}")
    log.info("audit and saving took %.2f s", time.perf_counter() - tic)

    if preview:
        try:
            images = preview_images(acquisitions, mrdHeader, stem)
            log.info("sending %d preview images (series %d)", len(images), PREVIEW_SERIES)
            connection.send_image(images)
        except Exception:
            log.error("preview failed:\n%s", traceback.format_exc())
            connection.send_logging(constants.MRD_LOGGING_ERROR, f"preview failed: {traceback.format_exc()}")


def preview_images(acquisitions: list[ismrmrd.Acquisition], mrdHeader: ismrmrd.xsd.ismrmrdHeader,
                   stem: str) -> list[ismrmrd.Image]:
    """Per slice and echo: imaging lines by LIN, reversed lines flipped, 2-D inverse FFT, RSS, 12-bit int16.

    Args:
        acquisitions: readouts of one measurement; only those classified "imaging" are used.
        mrdHeader: parsed MRD XML header; supplies the recon field of view.
        stem: .seq stem, written into ImageComments.

    Returns:
        One magnitude image per (slice, contrast), series PREVIEW_SERIES, scaled jointly to
        0..2**PREVIEW_BITS - 1; empty if there are no imaging readouts.
    """
    imaging = [a for a in acquisitions if A.classify(a) == "imaging"]
    if not imaging:
        log.warning("no imaging readouts: no preview")
        return []
    n_samples = max(a.number_of_samples for a in imaging)
    n_rows = max(a.idx.kspace_encode_step_1 for a in imaging) + 1
    n_coils = imaging[0].active_channels
    keys = sorted({(a.idx.slice, a.idx.contrast) for a in imaging})
    grids = {key: np.zeros((n_coils, n_rows, n_samples), dtype=np.complex64) for key in keys}
    heads = {}
    for a in imaging:
        key = (a.idx.slice, a.idx.contrast)
        line = a.data[:, ::-1] if a.is_flag_set(ismrmrd.ACQ_IS_REVERSE) else a.data
        grids[key][:, a.idx.kspace_encode_step_1, : line.shape[1]] = line
        heads.setdefault(key, a.getHead())
    combined = {}
    for key, grid in grids.items():
        images = np.fft.fftshift(np.fft.ifft2(np.fft.ifftshift(grid, axes=(1, 2)), axes=(1, 2)), axes=(1, 2))
        combined[key] = np.sqrt(np.sum(np.abs(images) ** 2, axis=0)).astype(np.float32)
    top = max(float(c.max()) for c in combined.values()) or 1.0
    max_val = 2**PREVIEW_BITS - 1
    enc = mrdHeader.encoding[0]
    fov = (enc.reconSpace.fieldOfView_mm.x, enc.reconSpace.fieldOfView_mm.y, enc.reconSpace.fieldOfView_mm.z)
    out = []
    for index, key in enumerate(keys):
        pixels = np.around(combined[key] / top * max_val).astype(np.int16)
        image = ismrmrd.Image.from_array(pixels, transpose=False)
        image.setHead(mrdhelper.update_img_header_from_raw(image.getHead(), heads[key]))
        image.field_of_view = tuple(ctypes.c_float(v) for v in fov)
        image.image_type = ismrmrd.IMTYPE_MAGNITUDE
        image.image_series_index = PREVIEW_SERIES
        image.image_index = index
        meta = ismrmrd.Meta()
        meta["DataRole"] = "Image"
        meta["ImageProcessingHistory"] = ["PYTHON", "PULSEQ_PREVIEW"]
        meta["SequenceDescriptionAdditional"] = "PREVIEW"
        meta["ImageComments"] = f"{stem} preview SLC {key[0]} ECO {key[1]}: no ghost corr., LIN order"
        meta["Keep_image_geometry"] = 1
        meta["WindowCenter"] = str((max_val + 1) / 2)
        meta["WindowWidth"] = str(max_val + 1)
        image.attribute_string = meta.serialize()
        out.append(image)
    return out
