"""Data-processing release identity, separate from software and decoder schemas."""

import hashlib
import json
from pathlib import Path
import re

from suncet_processing_pipeline import __version__


DATA_RELEASE_FILE = Path(__file__).parent / "config_files" / "data_release.json"
_VERSION = re.compile(r"(?:0|[1-9][0-9]*)\.(?:0|[1-9][0-9]*)\.(?:0|[1-9][0-9]*)")


def data_release():
    """Read the packaged release manifest; reject ambiguous version strings."""
    payload = json.loads(DATA_RELEASE_FILE.read_text(encoding="utf-8"))
    version = payload.get("data_product_version")
    if not isinstance(version, str) or not _VERSION.fullmatch(version):
        raise ValueError("data_product_version must be an unprefixed MAJOR.MINOR.PATCH")
    if payload.get("status") not in {"PROVISIONAL", "VALIDATED"}:
        raise ValueError("Data release status must be PROVISIONAL or VALIDATED")
    return payload


def data_product_version():
    return data_release()["data_product_version"]


def release_provenance():
    """Record the exact packaged release definition in the run manifest."""
    return {
        "pipeline_software": __version__,
        "release_manifest_sha256": hashlib.sha256(DATA_RELEASE_FILE.read_bytes()).hexdigest(),
    }


def stamp_pipeline_version(header):
    """Write a single software keyword on a newly generated product."""
    for key in ("PIPEVRSN", "PIPEVERS", "SWVERS", "L0SCHEMA", "RELHASH"):
        header.remove(key, ignore_missing=True, remove_all=True)
    header["PIPEVRSN"] = (__version__, "SunCET pipeline software release")


def stamp_data_release(header, *, product_status=None):
    """Consolidate release and stage maturity, retaining provisional restrictions."""
    release = data_release()
    statuses = {release["status"]}
    for value in (product_status, header.get("PROCSTAT"), header.get("RELSTAT")):
        if value is not None:
            statuses.add(str(value).strip().upper())
    if not statuses <= {"PROVISIONAL", "VALIDATED"}:
        raise ValueError("Product status must be PROVISIONAL or VALIDATED")
    stamp_pipeline_version(header)
    for key in ("DATAVERS", "RELSTAT", "PROCSTAT", "L1BYPASS", "PSFAXIS"):
        header.remove(key, ignore_missing=True, remove_all=True)
    header["DATAVERS"] = (release["data_product_version"], "Data-processing release")
    status = "PROVISIONAL" if "PROVISIONAL" in statuses else "VALIDATED"
    header["RELSTAT"] = (status, "Product maturity")
