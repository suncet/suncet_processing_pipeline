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


def stamp_data_release(header, *, pipeline_schema=None):
    """Record distinct version identities without relabeling legacy PIPEVRSN."""
    release = data_release()
    header["DATAVERS"] = (release["data_product_version"], "Data-processing release")
    header["SWVERS"] = (__version__, "Pipeline software package release")
    header["RELSTAT"] = (release["status"], "Data-processing release maturity")
    header["RELHASH"] = (
        hashlib.sha256(DATA_RELEASE_FILE.read_bytes()).hexdigest(),
        "",
    )
    if pipeline_schema is not None:
        header["L0SCHEMA"] = (str(pipeline_schema), "Level 0.5 output/database schema")
    return header
