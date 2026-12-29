![Python 3.11–3.14](https://img.shields.io/badge/python-3.11%E2%80%933.14-blue)
[![Tests](https://github.com/suncet/suncet_processing_pipeline/actions/workflows/unit-tests.yml/badge.svg)](https://github.com/suncet/suncet_processing_pipeline/actions/workflows/unit-tests.yml)

# SunCET Data Processing Pipeline

The tracked build and operations roadmap for the Jetson processing node is in
[the SunCET SOC plan](docs/SOC_BUILD_PLAN.md).

Development, validation, and Jetson compute/power characterization of the
automated Level 4 CME catalog are tracked in the
[SunCET Level 4 CME tracking plan](docs/CME_TRACKING_LEVEL4_PLAN.md).

Pre-launch registration, APID 1 beacon decoding, dashboard setup, and
post-launch identification through SatNOGS are tracked in the
[SunCET SatNOGS onboarding plan](docs/SATNOGS_ONBOARDING_PLAN.md).
The repository also hosts the canonical
[SunCET public beacon specification](docs/SUNCET_PUBLIC_BEACON_SPEC.md).
The offline spacecraft/transmitter form entries are maintained in the
[SatNOGS DB submission draft](docs/SATNOGS_DB_SUBMISSION_DRAFT.md).

Mission-owned SatNOGS decoder code, the public schema, and test vectors belong
in `suncet_processing_pipeline/satnogs/`; receiver and upstream integration
validation belongs in `benchmarks/satnogs_*`. Dashboard deployment tooling and
upstream contribution bundles should move mechanically to
`integrations/satnogs/` after the current upstream work settles. A separate
repository is warranted only if that integration becomes an independently
released/deployed service or a maintained upstream fork.

## Release scope and versioning

Release `1.1.0` covers the operational Level 0.5 pipeline: checksum-validated
X-band, UHF/Hydra, and debug-hardline ingest; CTDB telemetry decoding; direct
DuckDB storage; CSIE image reconstruction; incremental X-band operation; and
processing provenance. The software release version comes from the repository
`version` file. It is deliberately independent of `version_pipeline`, currently
`2.0.7`, which identifies the Level 0.5 output/database version. During
prelaunch testing it advances when a selected CTDB or flight-software version
changes so the database records a single version set.

Use the [flight software and decoder history](docs/FLIGHT_SOFTWARE_HISTORY.md)
to choose CTDB versions for historical captures.

For fresh runs install both metadata 1.0.4 CSV exports under
`$suncet_data/metadata/`. Keep older exports and run snapshots for replay.
See the [release notes](CHANGELOG.md) for migration details.

New Level 1–3 test products use a separate data-processing release,
configured centrally in `config_files/data_release.json` (currently `0.2.0`,
provisional). New FITS headers record the software release in `PIPEVRSN`
and the science processing release in `DATAVERS`. The run manifest retains
the database version and release manifest hash. See the
[data-product version policy](docs/DATA_PRODUCT_VERSIONING.md) for release bumps,
publication naming, and the separate metadata, calibration, and CTDB versions.

Later science levels are not part of the production-ready `1.1.0` claim. Level
1 remains incomplete because its detector and radiometric corrections require
the first real solar calibration data. Level 2 deconvolution and Level 4 CME
tracking have tested provisional implementations. Level 3 likewise awaits real
solar images: only then can residual recentering and any fine rotation needed to
put solar north precisely upward be measured, specified, and validated. The
end-to-end benchmark's explicitly labeled Level 3 pass-through is only an
interface and performance fixture.

One Level 1 geometric correction does not require first-light calibration: use
the APID 46 body-to-J2000 attitude quaternion, with spacecraft +Z as the
telescope boresight, to choose a lossless `np.rot90` multiple that places solar
north along the detector's short Y axis. One end of that short image axis will
be provisionally designated +Y and verified on orbit. Exposures spanning the
spacecraft roll must be flagged and left unrotated rather than interpolated or
assigned one of the stable 90-degree orientations.

The Level 1 DN/s normalization component uses the effective stored-DN exposure
derived from CSIE stacking, particle filtering, and right-shift metadata. A 2-D
image receives different inner/outer exposure divisors only when CSIE metadata
explicitly identifies `FPM0_INSIDE_FPM1_OUTSIDE`; unequal exposures with OFF,
missing, or ambiguous composite metadata fail closed. The configurable circle
center and radius-squared come from the APID 537 CSIE HK sample valid at capture
time and are copied into the Level 0.5 FITS/JSON metadata. The circle coordinates
are already in the processed (binned) image coordinate system.

The main Level 1 writer now applies that per-pixel DN/s normalization and the
APID 46 lossless coarse orientation. It reads attitude and any legacy missing
circle geometry from the canonical all-APID
`$suncet_data/test_data/suncet_telemetry_test_phase_v<version_pipeline>.duckdb`;
folder-local
time-corrected analysis databases are never selected automatically. The output
is deliberately marked provisional because dark/flat/bad-pixel and remaining
first-light-dependent calibration are not yet production-ready. Run it with:

```sh
python -m suncet_processing_pipeline.make_level1 \
  /path/to/level0_5/csie_images \
  --output-dir /path/to/level1
```

## Portable data roots

Every processing host must define two absolute paths:

```sh
export suncet_data="/absolute/path/to/public-suncet-data"
export suncet_ctdb="/absolute/path/to/private-suncet-ctdb"
```

`suncet_data` is the root of the standard public/synchronized data tree. All
managed inputs, products, calibration data, trends, manifests, and named
processing runs use the same relative structure below it. `suncet_ctdb` is a
separate, private, host-managed CTDB root. The pipeline rejects configurations
where the two roots overlap so CTDB content cannot accidentally enter the
publicly synchronized data tree.

The checked-in configurations use `${suncet_ctdb}` for `paths.ctdb_base` and
select bus, CSIE, and DSPS versions below that root. A specialized configuration
may provide an explicit absolute CTDB root instead.

The stable top-level convention is:

```text
$suncet_data/                  public or synchronized
├── calibration/
├── level0/
│   ├── leafspace_ground_stations/   incoming X-band deliveries
│   └── …                             UHF/source-specific deliveries
├── metadata/
├── level0_5/ … level4/
├── processing_runs/
├── synthetic/
├── test_data/
├── telemetry/incoming/{uhf,xband}/
├── transfer_logs/lasp_publication/
└── trends/

$suncet_ctdb/                  private and host-managed
├── suncet_v<bus-version>/
├── suncet_csie_v<csie-version>/
└── suncet_dsps_v<dsps-version>/
```

Additional science/reference directories may live below `suncet_data`, but code
must address them relative to that root.

## Instructions
The pipeline supports CPython 3.11 through 3.14, with Python 3.14 as the
production baseline. Although Python 3.15 is now an active stable release, the
required scientific stack does not yet resolve on it; 3.15 support will be
added after those dependencies catch up and the complete pipeline passes there.
Pre-release Python 3.16 and end-of-life Python 3.10 are not supported. The
policy is reviewed against the official
[CPython support schedule](https://devguide.python.org/versions/) whenever a
Python branch changes status, but dependency compatibility is required before a
new branch is claimed as supported. The environment specifications are
architecture-neutral: Conda/Mamba or pip selects native packages for Intel/ARM
macOS and Linux automatically.

The recommended production/SOC environment contains only pipeline runtime dependencies:

To use the `environment.yml` route, run the following line. The `conda` command can be replaced with `mamba` or `micromamba` as needed.

```
mamba env create -f environment.yml
mamba activate suncet
python -m pip install --no-deps -e .
```

For an exactly reproducible install, `conda-lock.yml` freezes the tested package builds for `linux-aarch64`, `linux-64`, `osx-arm64`, and `osx-64`:

```
conda-lock install --name suncet conda-lock.yml
conda activate suncet
python -m pip install --no-deps -e .
```

For development, testing, and notebooks, use the development environment instead:

```
mamba env create -f environment-dev.yml
mamba activate suncet-dev
python -m pip install --no-deps -e .
```

GNU Radio is not imported by the processing pipeline. Its large dependency stack is therefore isolated in `environment-radio.yml` and can be installed only where radio tooling is needed.

To use pip inside an existing Python 3.11–3.14 virtual environment:

```
python -m pip install -r requirements.txt
python -m pip install --no-deps -e .
```

Developers using pip should install `requirements-dev.txt` instead. CUDA and JetPack are system-level Jetson dependencies and are intentionally not included in these portable Python environments.

For a new host, `local_system_setup.py` combines those setup commands into one
repeatable helper: it creates or updates the Mamba environment, installs this
checkout in editable mode, initializes the data tree, and prints the two shell
profile exports. It never edits the shell profile itself and never downloads
the mutable live metadata Google Sheet. By default it requires the code-pinned,
reviewed versioned CSV exports to be present under `$suncet_data/metadata`.

```sh
python local_system_setup.py \
  --data-root /absolute/public/data/path \
  --ctdb-root /absolute/private/ctdb/path
```

On a completely new host, use `--allow-missing-metadata` for the first bootstrap
only. Configure the reviewed Dropbox/rclone `pull-metadata` task, run its
dry-run/execute/check workflow, and then rerun this helper without that option.
Every reviewed Sheet change is exported under a new SemVer-style filename
(`dev` during development; omitted for approved major releases); an existing
published CSV filename is never overwritten.

## Processing provenance

Processing commands automatically write a unique JSON manifest under `<data folder>/processing_manifests/`. A manifest is written atomically when the run starts and finalized whether processing succeeds or raises an exception. Each manifest records:

- UTC start/end times, duration, status, command line, and parsed arguments
- Git commit, branch, dirty-tree state, and changed file names
- configuration contents and SHA-256 checksum, with sensitive-looking values redacted
- resolved data paths, private-root-relative CTDB labels, and pipeline, bus,
  CSIE, and DSPS versions
- hostname, operating system, CPU architecture, Python, Conda, and installed package versions
- input file sizes, timestamps, and SHA-256 checksums
- created, modified, or deleted outputs and SHA-256 checksums
- exception type, message, and traceback for failed runs

The manifests are deliberately stored with the processed data rather than in the Git repository. Re-running the pipeline creates a new manifest instead of overwriting previous provenance.

`make_run.py` also copies the current versioned FITS and NetCDF/Zarr metadata
definitions into the run directory and records their SHA-256 checksums in
`metadata_snapshot.json`. Historical runs therefore retain the definitions used
to create them even after the live development Sheet changes.

## Mission telemetry

Mission-length scalar telemetry is stored in DuckDB, with one table per APID.
This preserves each APID's natural sample times while still allowing SQL and
ASOF joins for cross-system plots. The standard Level 0.5 path writes decoded
rows directly to DuckDB without per-APID CSV intermediates. Existing or
explicitly requested diagnostic CSVs can still be ingested with:

```sh
python -m suncet_processing_pipeline.make_telemetry_file \
  "$suncet_data/level0_5/PASS_OUTPUT/decoded"
```

Images are not stored in this database; they remain separate FITS products.

## Provisional Level 4 CME tracking

The first Level 4 vertical slice tracks one expected CME in a supplied image
window. It remaps images to solar position angle/radius, scores a deterministic
leading-front likelihood, links outward paths in pixels per frame, fits
uncertainty-aware height-time kinematics, and writes readable ECSV tables, JSON
provenance, plots, and a front-overlay mosaic. An opt-in diagnostic MP4 shows
every input image with the exact retained front samples beside synchronized
height, speed, and acceleration plots. Acceleration is written in both a full
uncertainty view and a zero-centered detail view; the detail view clips the
1-sigma ribbon and marks every interval that continues beyond its axis.

Production input is Level 3: Level 2 has already applied PSF deconvolution and
Level 3 has applied fine geometry such as precise solar-north alignment. The
historical synthetic adapter is explicitly labeled as bypassing both stages.

For particle-contaminated known windows, the automatic two-stage association
method first discovers a coherent outward component over the full circle,
infers a padded solar-position-angle sector, and then refines the detailed
front inside that data-derived sector. The timestamp-correct worst-case
particle-snow configuration is
`suncet_processing_pipeline/config_files/cme_tracking_config_default_no_particle_filter_20230114_autonomous_v1.json`.
This removes the former hand-supplied PA prior; continuous event discovery is
still a separate future layer.

An optional centered three-frame temporal median can reject one-frame particle
hits on the polar intensity cube before spatial smoothing. It is disabled by
default (`temporal_median_window_frames: 1`); the validated experiment uses
`cme_tracking_config_default_no_particle_filter_20230114_temporal_median3_v1.json`.
The first and last frames are explicitly unsupported, timestamps are not
shifted, and online use requires one frame of latency. This option remains an
engineering candidate rather than a universal default because a fast, thin
front occupying each polar cell for only one frame is suppressed by the same
operation.

The curated historical smoke test is:

```sh
python -m suncet_processing_pipeline.make_level4 cme-track \
  --manifest benchmarks/cme_tracking/manifests/bright_fast_no_jitter_historical.json \
  --allow-inconsistent-synthetic-geometry \
  --config suncet_processing_pipeline/config_files/cme_tracking_reference_v0.json \
  --event-id bright-fast-no-jitter-event-001 \
  --diagnostic-movie \
  --movie-fps 10
```

The movie requires `ffmpeg`. Playback rate changes only presentation speed;
the scientific time axis continues to use the input timestamps or reviewed
synthetic cadence.

That manifest uses a verified 30-second relative cadence. The source simulation
lasted one hour, its native model step was 10 seconds, and the curated sequence
retains every third source index (`0, 3, ..., 357`). Its 120 sample times span 0
through 3570 seconds; omitted source index 360 is the 3600-second endpoint. The
old FITS timestamps remain frozen, so absolute UTC is still unavailable.
Changing cadence leaves measured heights unchanged, scales speed inversely with
cadence, and scales acceleration with inverse cadence squared. This is
known-window research output, not continuous CME discovery or an accepted
mission product.
Inputs are hash-verified by default, and a complete event is staged before its
directory and `COMPLETE.json` marker are published. The first historical smoke
run tracks a smooth outward feature, but its angular support is too broad for
the current position angle, width, or acceleration to be treated as validated
science output.

## Pulling raw delivery objects

The SOC uses a read-only, host-local AWS profile to pull exact X-band or UHF
delivery objects. Resource names and credentials are not stored in this
repository. The command downloads through a partial file, calculates SHA-256,
atomically finalizes the object below `telemetry/incoming/`, and records a
private mode-`0600` receipt below
`$HOME/.local/state/suncet/aws_ingest/` by default. It never changes or deletes
the source object.

```sh
python -m suncet_processing_pipeline.ingest_s3 list xband
python -m suncet_processing_pipeline.ingest_s3 pull xband OBJECT_KEY
python -m suncet_processing_pipeline.ingest_s3 pull xband OBJECT_KEY --execute
```

See the [AWS delivery ingest procedure](docs/AWS_INGEST.md) for the private INI
template, security boundary, and operator checklist.

## Publishing finalized products

The SOC can publish reviewed public products through a host-local OpenSSH SFTP
alias without storing LASP credentials in this repository. The publisher is a
dry run unless `--execute` is explicitly supplied:

```sh
python -m suncet_processing_pipeline.publish_sftp \
  --local-base "$suncet_data/level1" \
  "$suncet_data/level1/2027"
```

It uploads through a temporary remote name, downloads the staged file for full
SHA-256 verification, atomically finalizes it, and writes a checksum sidecar
and JSON transfer log. It skips matching content idempotently and refuses to
overwrite a differing remote file. See the
[LASP SFTP publication procedure](docs/LASP_SFTP_PUBLICATION.md) before using
`--execute`.

## Running the Code
The code uses a lightweight run management system. First, a new run is created which makes a new directory for the run. Then, the user copies the input data (binary packet telemetary) to the input sub-directory for the run. When that is done, one or more commands are executed to perform the processing, which will leave data in output sub-directories.

The canonical Level 0.5 implementation is
`suncet_processing_pipeline.make_level0_5`. It supports X-band, hardline CCSDS,
UHF/Hydra, and combined-source ingest. Raw concatenation, transport cleanup, and
packet recovery stay in memory; the durable outputs are decoded tables,
image inventories/products, source summaries, provenance, and a pipeline-versioned
prelaunch DuckDB directly under `test_data`. Packet checksums and direct DuckDB
ingest are enabled by default. Per-APID decoded CSVs and the large packet manifest
are opt-in diagnostics (`--write-decoded-csv` and `--write-packet-manifest`).
CSIE FITS and PNG products remain standard; JPEG2000 previews are disabled unless
`--write-csie-jpeg2000` is requested.
Increment `version_pipeline` whenever a bus, CSIE, or DSPS CTDB/flight-software
version changes so unlike telemetry definitions cannot share one database.
Legacy intermediate binaries are ignored. Run `./process_new_data` from the
repository root, or `suncet-process-new-data` after installing the package. With
no folder argument, both commands inspect every standard delivery route under
`$suncet_data/level0`: Leafspace uses X-band framing, while Fairbanks, LASP, and
SatNOGS use UHF framing. Only new or replaced raw files are processed. Pass a
specific delivery or test folder as the first argument, or as `--folder PATH` to
the installed command. A nonstandard folder is inspected for X-band, hardline,
and nested Hydra/UHF inputs; `--input-mode` can provide an explicit override.
Use `--rebuild` for an explicit replay of the selected route history. Remaining
arguments are forwarded to Level 0.5 (for example, `--write-packet-manifest` for
a diagnostic run).

### Temporary telemetry-definition compatibility

The private bus CTDB 2.0.5 includes the compiler tail-padding correction
confirmed by FSW on 2026-11-04. APIDs 40, 46, 52, 62, and 70 contain
respectively 2, 4, 2, 4, and 2 zero padding bytes immediately before the
separately appended Fletcher-32 checksum. The CSV definitions, XTCE entries,
packet-size summary, and generated Python decoder agree with the captured
68-, 88-, 70-, 112-, and 36-byte packets. Existing payload field offsets are
unchanged, and normal packet checksum validation remains required. Processing
schema 2.0.4 separates these corrected decodes from earlier test databases.

DSPS uses a separate checksum byte-layout contract:

- APID 35 (`dsps_data`) is emitted as a 124-byte packet but is absent from the
  bus CTDB packet and telemetry tables. The replacement DSPS v6.09
  `DSPS_PASS` decoder supplied in November 2026 corrects the secondary-time
  layout and accounts for the two padding bytes before the four-byte trailer.
  Level 0.5 derives the scalar widths from that private codegen and reconstructs
  the native instrument bytes in a temporary checksum buffer. The CCSDS primary
  header stays big-endian, multi-byte telemetry scalars return to little-endian
  memory order, and header/padding participate in Fletcher-32 over big-endian
  16-bit words. The stored checksum is read little-endian. The received packet
  and ordinary telemetry fields are not modified. This follows the flight source
  supplied in the November 4 checksum email and was verified against TVAC-2.
  Missing/unsupported private layouts and checksum failures are rejected, with
  no generic-checksum fallback for APID 35. Older prefix codegen remains usable
  only for explicitly unvalidated diagnostics. Engineering-unit conversions
  remain dependent on the supplied private conversion helpers.

CSIE CTDB v1.1.9 introduced the complete 444-byte APID 537 packet, including
its two padding bytes and correctly positioned Fletcher-32 trailer; no CSIE
wire-length compatibility path remains in the pipeline. The current default is
CSIE CTDB v1.1.11, alongside bus v2.0.7 and DSPS v6.09. Bus v2.0.7 uses the
same packet definitions and decoder code as v2.0.6. Level 0.5 database version
2.0.7 records the new bus version separately from the v2.0.6 test products.

For example:

```sh
python -m suncet_processing_pipeline.make_level0_5 \
  --config "$suncet_data/processing_runs/MYRUN/config.ini" \
  --folder "$suncet_data/processing_runs/MYRUN/input" \
  --input-mode combined
```

`suncet_processor.py` delegates Level 0.5 work to this same implementation.

```sh
python make_run.py --run-name MYRUN  # creates $suncet_data/processing_runs/MYRUN

cp TELEMETRY_PATH/*.bin "$suncet_data/processing_runs/MYRUN/input/"

# Set paths.data_to_process_path = processing_runs/MYRUN/input in this config,
# then run it explicitly.
python suncet_processor.py \
  --config "$suncet_data/processing_runs/MYRUN/config.ini"

cp "$suncet_data"/processing_runs/MYRUN/level3/* /ftp/public/level3/
```

To delete a run from disk, all thats needed is to delete its directory:

```sh
rm -r "$suncet_data/processing_runs/MYRUN"
```

## Running the tests
To run the tests, run the following command from the top-level directory:

```
$ pytest -v
```

## Discussion: Input
* To get to Level 0b: Raw binary files downlinked from the spacecraft
* To get to Level 0c, 1, and 2: the output of the preceding level

## Discussion: Output

| Level | Intended product | Current status |
| --- | --- | --- |
| 0.5 | Raw images with metadata in headers; decoded telemetry in DuckDB | Operational `1.1.0` release scope |
| 1 | Images with detector/radiometric corrections such as dark and flat field | Incomplete pending first real solar calibration data |
| 2 | Images with point-spread-function deconvolution | Provisional implementation tested with synthetic/calibration fixtures |
| 3 | Images with fine rotation, solar-north alignment, and sun-centering | Corrections await real solar data needed to measure residual recentering/rotation; benchmark pass-through only |
| 4 | CME catalog, kinematics, plots, and movies | Provisional known-window implementation; continuous event discovery remains future work |

Dual-SPS delivery uses a separate mission-history HDF5 time series per delivered
level and processing version, containing the four SXR and four visible-light
photodiode measurements at nominal 1 Hz plus derived quantities. The public
basename is `suncet_dualsps_levelN_YYYYMMDD_HHMMSSZ_mission_length_vMAJOR.MINOR.PATCH.h5`,
anchored to the fixed mission-start timestamp. The writer and cumulative
publication workflow remain to be implemented; see the
[delivery contract](docs/DATA_PRODUCT_VERSIONING.md#dual-sps-mission-history-delivery-contract).

## SunCET colormap

"Use the SunCET colormap" means **Golden Hour**. The canonical 256-color RGB
table is [suncet_colormap.csv](docs/assets/colormaps/suncet_colormap.csv).
See [loading instructions](docs/assets/colormaps/README.md). Intensity stretching
is a separate choice; the color table does not prescribe it.
