"""Build the OpenRecon package (zip) of this server from openrecon/pulseq_json_ui.json.

Steps (following benoitberanger/openrecon-template, build.py):
1. read the label JSON and check it against OpenReconSchema_1.1.0.json (if jsonschema is installed);
2. build the server image from docker/Dockerfile (target python-mrd-runtime, context = repo root,
   files excluded by .dockerignore);
3. build the OpenRecon image on top of it: the label JSON base64-encoded in the Docker label
   "com.siemens-healthineers.magneticresonance.openrecon.metadata:1.1.0", and a start command with
   the label's port, its default config, and the server's own saving of every incoming stream
   (-s, MRD .h5 files named by date and time in /tmp/share/saved_data, before any module runs);
4. docker save -> <name>.tar, a one-page <name>.pdf, both zipped into <name>.zip, with
   <name> = OpenRecon_<vendor>_<id>_V<version>.

Outputs go to openrecon/build/. An existing zip of the same version is never overwritten: raise
"version" in the label JSON (and production_identifier, material_number) for every new package,
also because the scanner does not install a package whose version it already has.

Run it where Docker runs (Windows host or WSL), from any folder:
    python openrecon/build_openrecon.py            # build everything
    python openrecon/build_openrecon.py --dry-run  # checks, Dockerfile and PDF only, no Docker

Only the Python standard library is needed; jsonschema is used if present.
"""

from __future__ import annotations

import argparse
import base64
import json
import logging
import re
import shutil
import subprocess
import zipfile
from pathlib import Path

log = logging.getLogger("build_openrecon")

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
LABEL_FILE = HERE / "pulseq_json_ui.json"
SCHEMA_FILE = HERE / "OpenReconSchema_1.1.0.json"
BUILD_DIR = HERE / "build"
LABEL_KEY = "com.siemens-healthineers.magneticresonance.openrecon.metadata:1.1.0"
BASE_TARGET = "python-mrd-runtime"
MAX_DOCKER_MAJOR = 24  # the template refuses Docker 25 and newer ("Siemens allows maximum version"); unverified


def load_label() -> dict:
    """Read the label JSON and validate it against the schema when jsonschema is available."""
    label = json.loads(LABEL_FILE.read_text(encoding="utf-8"))
    try:
        import jsonschema  # noqa: PLC0415 (optional dependency)
    except ImportError:
        log.warning("jsonschema not installed: label not checked against %s", SCHEMA_FILE.name)
        return label
    schema = json.loads(SCHEMA_FILE.read_text(encoding="utf-8"))
    errors = list(jsonschema.Draft7Validator(schema).iter_errors(label))
    for error in errors:
        log.error("label: %s at %s", error.message, list(error.path))
    if errors:
        raise SystemExit(f"{len(errors)} schema error(s) in {LABEL_FILE.name}")
    log.info("label valid against %s", SCHEMA_FILE.name)
    return label


def check_label(label: dict) -> None:
    """Checks the schema cannot express: names usable in file names, default config listed, version fields agree."""
    general = label["general"]
    for key in ("vendor", "id"):
        if not re.fullmatch(r"[A-Za-z0-9-]+", general[key]):
            raise SystemExit(f"general.{key} {general[key]!r} must be letters, digits or '-' (it goes into file names)")
    version = general["version"]
    regulatory = general["regulatory_information"]
    if regulatory["production_identifier"] != version:
        log.warning("production_identifier %s differs from version %s", regulatory["production_identifier"], version)
    if not regulatory["material_number"].endswith(version):
        log.warning("material_number %s does not end with version %s", regulatory["material_number"], version)
    config = next((p for p in label["parameters"] if p["id"] == "config"), None)
    if config is None:
        raise SystemExit("no 'config' parameter in the label")
    missing = [v["id"] for v in config["values"] if not (REPO / f"{v['id']}.py").is_file()]
    if missing:
        raise SystemExit(f"config values without a module in {REPO.name}: {missing}")
    if config["default"] not in [v["id"] for v in config["values"]]:
        raise SystemExit(f"config default {config['default']!r} is not one of its values")


def check_docker() -> None:
    """Docker must be on PATH; warn if its major version is above what the template allows."""
    if shutil.which("docker") is None:
        raise SystemExit("docker not found on PATH")
    out = subprocess.run(["docker", "--version"], capture_output=True, text=True, check=True).stdout.strip()
    found = re.search(r"version (\d+)\.", out)
    log.info("%s", out)
    if found and int(found.group(1)) > MAX_DOCKER_MAJOR:
        log.warning("Docker %s is newer than %d.x; openrecon-template rejects this for OpenRecon. Ask whether the "
                    "scanner accepts images saved by it.", found.group(1), MAX_DOCKER_MAJOR)


def write_pdf(path: Path, lines: list[str]) -> None:
    """Minimal one-page PDF (Helvetica), as the template does; text limited to plain ASCII."""
    safe = [re.sub(r"[()\\]", "", line.encode("ascii", "replace").decode()) for line in lines]
    content = "BT /F1 12 Tf 60 760 Td " + " ".join(f"({line}) Tj 0 -18 Td" for line in safe) + " ET"
    objects = [
        "<< /Type /Catalog /Pages 2 0 R >>",
        "<< /Type /Pages /Kids [3 0 R] /Count 1 >>",
        "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 4 0 R /Resources << /Font << /F1 5 0 R >> >> >>",
        f"<< /Length {len(content)} >>\nstream\n{content}\nendstream",
        "<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>",
    ]
    out = b"%PDF-1.4\n"
    offsets = []
    for number, body in enumerate(objects, start=1):
        offsets.append(len(out))
        out += f"{number} 0 obj\n{body}\nendobj\n".encode()
    xref = len(out)
    out += f"xref\n0 {len(objects) + 1}\n0000000000 65535 f \n".encode()
    out += "".join(f"{o:010d} 00000 n \n" for o in offsets).encode()
    out += f"trailer\n<< /Size {len(objects) + 1} /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n".encode()
    path.write_bytes(out)


def run(command: list[str]) -> None:
    """Run a command from the repo root, streaming its output; stop on failure."""
    log.info("$ %s", " ".join(command))
    subprocess.run(command, check=True, cwd=REPO)


def main() -> None:
    """Build the zip (or only the checks, Dockerfile and PDF with --dry-run)."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--dry-run", action="store_true", help="no Docker: checks, Dockerfile and PDF only")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")

    label = load_label()
    check_label(label)
    general, recon = label["general"], label["reconstruction"]
    version = general["version"]
    name = f"OpenRecon_{general['vendor']}_{general['id']}_V{version}"
    tag = f"openrecon_{general['vendor']}_{general['id']}:v{version}".lower()
    base_tag = f"{general['id']}-base:v{version}".lower()
    default_config = next(p["default"] for p in label["parameters"] if p["id"] == "config")
    zip_path = BUILD_DIR / f"{name}.zip"
    if zip_path.exists():
        raise SystemExit(f"{zip_path} exists: raise the version in {LABEL_FILE.name} (never overwritten)")
    BUILD_DIR.mkdir(exist_ok=True)
    log.info("package %s: emitter %s, injector %s, port %d, default config %s", name, recon["emitter"],
             recon["injector"], recon["port"], default_config)

    encoded = base64.b64encode(json.dumps(label, indent=2).encode("utf-8")).decode("ascii")
    dockerfile = BUILD_DIR / f"{name}.Dockerfile"
    dockerfile.write_text("\n".join([
        f"FROM {base_tag}",
        f'LABEL "{LABEL_KEY}"="{encoded}"',
        f'CMD [ "python3", "/opt/code/python-ismrmrd-server/main.py", "-v", "-H=0.0.0.0", "-p={recon["port"]}", '
        f'"-l=/tmp/python-ismrmrd-server.log", "-s", "-S=/tmp/share/saved_data", '
        f'"--defaultConfig={default_config}" ]',
        "",
    ]), encoding="utf-8")
    pdf = BUILD_DIR / f"{name}.pdf"
    write_pdf(pdf, [general["name"]["en"], f"version {version}", f"id {general['id']}", f"vendor {general['vendor']}",
                    "Research use only. Not for diagnostic use.",
                    "Choose the config on the Open Recon tab matching the protocol (.seq) name."])
    log.info("wrote %s and %s", dockerfile.name, pdf.name)
    if args.dry_run:
        log.info("dry run: no Docker build, no zip")
        return

    check_docker()
    run(["docker", "build", "--target", BASE_TARGET, "--tag", base_tag, "--file", "docker/Dockerfile", "."])
    # no build context: the label layer copies nothing, so old .tar files in build/ are not sent to Docker
    log.info("$ docker build --tag %s - < %s", tag, dockerfile.name)
    subprocess.run(["docker", "build", "--tag", tag, "-"], input=dockerfile.read_bytes(), check=True, cwd=REPO)
    tar = BUILD_DIR / f"{name}.tar"
    run(["docker", "save", "-o", str(tar), tag])
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED, allowZip64=True) as archive:
        archive.write(tar, tar.name)
        archive.write(pdf, pdf.name)
    log.info("done: %s (%.0f MB); the .tar next to it can be deleted", zip_path, zip_path.stat().st_size / 1e6)


if __name__ == "__main__":
    main()
