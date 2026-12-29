import json

from astropy.io import fits
import pytest

from .. import __version__, product_version


def test_product_release_standardizes_legacy_headers():
    header = fits.Header()
    legacy = ("PIPEVERS", "SWVERS", "RELHASH", "L0SCHEMA", "PROCSTAT", "PSFAXIS", "L1BYPASS")
    for name in legacy:
        header[name] = "PROVISIONAL" if name == "PROCSTAT" else "legacy"
    header["PIPEVRSN"] = "v2.0.3"
    header.append(("PIPEVRSN", "duplicate"))
    product_version.stamp_data_release(header)
    assert header.count("PIPEVRSN") == 1
    assert header["PIPEVRSN"] == __version__
    assert header["DATAVERS"] == "0.2.0"
    assert header["RELSTAT"] == "PROVISIONAL"
    assert not any(name in header for name in legacy)
    import hashlib

    expected_hash = hashlib.sha256(product_version.DATA_RELEASE_FILE.read_bytes()).hexdigest()
    assert product_version.release_provenance()["release_manifest_sha256"] == expected_hash


def test_maturity_cannot_upgrade_a_provisional_input(monkeypatch):
    monkeypatch.setattr(product_version, "data_release",
                        lambda: dict(status="VALIDATED", data_product_version="1.0.0"))
    header = fits.Header({"RELSTAT": "PROVISIONAL"})
    product_version.stamp_data_release(header, product_status="VALIDATED")
    assert header["RELSTAT"] == "PROVISIONAL"
    with pytest.raises(ValueError):
        product_version.stamp_data_release(header, product_status="UNKNOWN")


@pytest.mark.parametrize('bad', ['v0.1.0', '01.1.0', '0.1', '../0.1.0', 1])
def test_product_release_rejects_ambiguous_versions(tmp_path, monkeypatch, bad):
    path = tmp_path / 'release.json'
    path.write_text(json.dumps({'data_product_version':bad, 'status':'PROVISIONAL'}))
    monkeypatch.setattr(product_version,'DATA_RELEASE_FILE',path)
    with pytest.raises(ValueError,match='MAJOR.MINOR.PATCH'):
        product_version.data_release()
