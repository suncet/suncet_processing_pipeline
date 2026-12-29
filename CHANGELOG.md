# SunCET Data Processing Pipeline Code Base Change Log

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](http://keepachangelog.com/) and this project adheres to [Semantic Versioning](http://semver.org/).

## [Unreleased]

## [1.1.0] - 2026-12-29

### Added

* Daily SatNOGS and UHF collection, automated metadata pulls and product
  delivery, and separation of incremental ledgers for custom ingest prefixes.
* Support for the native CSIE grid in provisional Level 2 processing.
  New Level 1–3 test products use data release 0.2.0 to distinguish the
  reviewed metadata contract from 0.1.0. Existing products remain unchanged.

### Fixed

* Count CSIE JPEG-LS chunks from one and order Hydra UHF deliveries
  chronologically.

### Migration and verification

* Install both 1.0.4 metadata exports before starting fresh runs. Preserve
  older metadata and run snapshots. Use separate 2.0.7 telemetry databases.
  The decoder defaults are bus 2.0.7, CSIE 1.1.11 and Dual SPS 6.09.
* Read software identity from PIPEVRSN on new files. See
  [the legacy mapping](docs/DATA_PRODUCT_VERSIONING.md#reading-older-files)
  when processing historical science headers. Provisional fields SWVERS,
  PIPEVERS, L0SCHEMA, RELHASH, PROCSTAT, PSFAXIS and L1BYPASS are retired.
* The three release captures reproduced all seven reference image hashes.
  The candidate and v1.0.0 both recovered 31 X-band images and one UHF
  image with identical pixels. The earlier golden summary lists 30 X-band
  images. Both builds also recover 165 APID 70 packets absent from that
  historical hardline summary. The new Dual SPS checksum path additionally
  accepted 6,650 APID 35 packets. No checksum bypass was used.
* APID 35 engineering interpretation remains provisional. Level 1 detector
  and radiometric calibration and Level 3 geometry await flight data.
  Level 2 calibration is provisional. Level 4 tracking requires a known
  event window.

### Changed

* Write the software release to PIPEVRSN on new images. Retain DATAVERS for
  the science release and use RELSTAT for maturity. Preserve release hashes
  in run provenance and the PSF grid-to-axis mapping in calibration manifests.
  Retain calibration filenames in FITS and retire the separate Level 1
  bypass flag. Existing product headers are unchanged.

* Default to bus FSW/CTDB 2.0.7 with the same packet definitions and decoders
  as 2.0.6. Advance the Level 0.5 database version to 2.0.7 for test-phase
  provenance.
* Enable the DSPS v6.09 APID 35 checksum contract derived from flight source:
  reconstruct native scalar byte order using the selected private decoder,
  preserve the primary header, and compare the little-endian stored checksum.
  Reject missing/unsupported layouts and failed checksums without a generic
  fallback. Level 0.5/database schema 2.0.6 separates newly validated DSPS rows
  from earlier products; published data-release versions are unchanged.
* Select bus 2.0.6 and CSIE 1.1.11 with unchanged packet definitions, retain
  DSPS 6.09 with its replacement decoder, and advance the Level 0.5 database
  schema to 2.0.5. Recognize the corrected DSPS padding/trailer layout without
  treating trailer extraction as checksum validation; preserve the older
  provisional decoder fallback.
* Advance the Level 0.5 schema to `version_pipeline` 2.0.4 for the private bus
  2.0.5 CTDB correction confirmed by FSW on 2026-11-04: APIDs 40, 46, 52, 62,
  and 70 include compiler-added zero padding before their appended Fletcher-32
  checksums. Corrected telemetry is rebuilt into a separate versioned DuckDB.
* The operational default now selects CSIE CTDB v1.1.10 for flight software in
  use from 2026-10-19 onward, and advances the Level 0.5 processing schema to
  `version_pipeline` 2.0.3 so prelaunch DuckDB products remain definition-aware.

## [1.0.0] - 2026-10-16

### Added

* Lossless, APID 46-based Level 1 solar-north orientation planning with
  explicit roll-in-progress and insufficient-attitude-coverage outcomes.
* Portable runtime and development environments for ARM64/x86-64 Linux and
  Apple/Intel macOS, with supported Python 3.11–3.14 validation, Python 3.14 as
  the production baseline, and wheel-based CI installation checks. Python 3.15
  support is deferred until the complete scientific stack resolves there.
* Atomic processing provenance manifests with input/output hashes, environment
  identity, metadata-definition snapshots, and public/private privacy profiles.
* Pipeline-versioned prelaunch test-phase per-APID DuckDB telemetry storage and
  a high-level reader. The database records CTDB versions and rejects mixing a
  changed bus, CSIE, or DSPS definition under an unchanged pipeline version.
* Auditable read-only AWS ingest, version-aware replication monitoring,
  checksum-verified LASP SFTP publication, guarded one-way rclone copies,
  storage preflight, CTDB snapshot verification, and a manual SOC runbook.
* Provisional Level 2 PSF-deconvolution and Level 4 CME-tracking products,
  including inspectable diagnostics and Jetson performance/power benchmarks.
* Public SatNOGS APID 1 schema, specification, synthetic test vector, and
  provisional Kaitai decoder artifacts.
* Incremental Level 0 processing across the standard Leafspace X-band and
  Fairbanks, LASP, and SatNOGS UHF delivery routes, available as both
  `./process_new_data` and the installed `suncet-process-new-data` command.

### Changed

* Level 1 DN/s normalization now applies separate inner/outer integration
  times only when CSIE metadata explicitly identifies a composite image.
* The slowly built Level 0.5 decoder is now the canonical implementation and
  validates Bluefin transfer-frame checksums.
* Public `suncet_data` and private `suncet_ctdb` are mandatory, non-overlapping
  host-managed roots.
* SunCET metadata uses UTC; `CALPSF` identifies a content-addressed Level 2
  calibration-set manifest; and `DATAMIN`/`DATAMAX` accept floating-point data.
* The Python package/release version is independent of the Level 0.5
  output-schema `version_pipeline` value.

### Deprecated

* None.

### Removed

* Obsolete Level 0.5, engineering-debug, quicklook, and simulator-derived
  utilities whose useful behavior is preserved in maintained modules or Git
  history.

### Fixed

* JPEG-LS reconstruction for reordered CSIE packet streams and CCSDS fine-time
  interpretation as integer milliseconds.
* Compatibility decoding for the documented portion of the current APID 35
  DSPS packet, with its unknown tail retained explicitly rather than
  misreported as a checksum field.
* CSIE CTDB v1.1.9 now defines the complete 444-byte APID 537 packet, so the
  obsolete v1.1.8 wire-length workaround has been removed.
