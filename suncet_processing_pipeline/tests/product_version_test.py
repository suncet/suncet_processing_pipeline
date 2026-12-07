import json

from astropy.io import fits
import pytest

from .. import __version__, product_version


def test_product_release_is_distinct_from_software_and_pipeline_schema():
    header = fits.Header()
    header['PIPEVRSN'] = 'v2.0.3'
    product_version.stamp_data_release(header, pipeline_schema='2.0.3')
    assert header['DATAVERS'] == '0.1.0'
    assert header['SWVERS'] == __version__
    assert header['L0SCHEMA'] == '2.0.3'
    assert header['PIPEVRSN'] == 'v2.0.3'
    assert header['RELSTAT'] == 'PROVISIONAL'
    assert len(header['RELHASH']) == 64


@pytest.mark.parametrize('bad', ['v0.1.0', '01.1.0', '0.1', '../0.1.0', 1])
def test_product_release_rejects_ambiguous_versions(tmp_path, monkeypatch, bad):
    path = tmp_path / 'release.json'
    path.write_text(json.dumps({'data_product_version':bad, 'status':'PROVISIONAL'}))
    monkeypatch.setattr(product_version,'DATA_RELEASE_FILE',path)
    with pytest.raises(ValueError,match='MAJOR.MINOR.PATCH'):
        product_version.data_release()
