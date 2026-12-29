# Data-product version policy

## One version for a processing release

`suncet_processing_pipeline/config_files/data_release.json` is the authoritative,
packaged declaration of the current data-processing release. Version **0.2.0** remains
**PROVISIONAL**. It distinguishes metadata 1.0.4 and the revised FITS
contract from the original 0.1.0 products. Historical files retain their
original data versions. This release covers preflight Level 1–3
test products; it does not establish production Level 3 calibration or change
the version of existing raw telemetry databases.

A data-processing release identifies a reviewed combination of processing
algorithms, calibration assets, and metadata contract. Use it in published
filenames and `YYYY/MM/vMAJOR.MINOR.PATCH/` directories. Test publications add
`test/` before the otherwise normal hierarchy. Observation identity and level
remain in each filename. Do not assign a new arbitrary version per upload.

Published telescope product names use
`suncet_telescope_levelN_YYYYMMDD_HHMMSSZ_vMAJOR.MINOR.PATCH` with `.fits`,
`.json`, and `.jp2` companions sharing the same stem. Use the UTC observation
timestamp (`DATE-OBS`), truncated to whole seconds in the name, and preserve
its full precision in metadata. Reject same-level observation-second name
collisions rather than overwrite them. Test identifiers belong in the enclosing
`test/` hierarchy, README, and metadata, not in the product basename.
The JSON companion preserves the FITS header and records preview settings;
the JP2 is a display product using the canonical Golden Hour table. Its XML
contains `meta/fits` metadata and `meta/helioviewer/fits_filename` pointing to
the exact FITS companion basename. FITS retains the scientific pixel values.
The TVAC-2 public test directory contains FITS, JP2, JSON, and README only;
supporting definitions and color tables are JSON, while CSV validation inputs,
PNG review images, and separate checksum/transfer records remain internal.

Changes to pixels, scientifically meaningful metadata, applicable calibration,
or the product contract require a new data-processing release before publishing
replacement results. An identical rerun remains the same release and must match
existing content; a conflict stops publication. Never overwrite an earlier
release in place. Do not bump the data version for unrelated dashboard,
collector, deployment, or documentation changes.

- **Major:** incompatible product meaning, interface, or scientific convention.
- **Minor:** a new compatible processing/calibration capability or substantial
  planned reprocessing improvement.
- **Patch:** a correction within the same processing approach, including a
  pixel-affecting bug fix or corrected metadata values.

During `0.x` development, changes can be substantial; release notes must explain
their impact. Move to `1.0.0` only after the applicable science processing and
metadata contract are accepted. A software `1.0.0` release alone does not make
the science products `1.0.0`.

## Distinct identities

| Identity | Authority | Meaning |
| --- | --- | --- |
| Data-processing release | `config_files/data_release.json` | Published product processing/calibration contract; FITS `DATAVERS` |
| Software release | Repository `version` / installed package metadata | Software distribution; FITS `PIPEVRSN` |
| Exact implementation | Git commit, dirty-state indicator, source hashes | Reproducible implementation used for a run |
| Level 0.5/database schema | INI `structure.version_pipeline` | Decoded output compatibility recorded in run provenance |
| Decoder definitions | `version_bus`, `version_csie`, `version_dsps` plus private hashes | Independent spacecraft/subsystem CTDB versions |
| Metadata contract | Versioned FITS/NetCDF definition filenames and hashes | Required fields, types, meanings, and cumulative processing levels |
| Calibration set | Versioned manifest and component hashes | Actual calibration inputs used for a run |

`Config.version_data` reads the packaged release manifest. It is not a copy of
the software version and is not independently overridden in each host INI.
Processing provenance includes it alongside the existing component versions.

The Level 0.5 image writer and subsequent image stages use `PIPEVRSN` for
the package release. Level 1, Level 2 and the benchmark Level 3 writer also
stamp `DATAVERS` and `RELSTAT`. A provisional release, stage or inherited
status keeps the product provisional. The run manifest records the SHA-256
digest of the packaged release definition in `release.release_manifest_sha256`.
Record upstream versions separately when combining previously processed products.

Level 2 output filenames now use the data-processing version. Level 1's intermediate
local basename remains unchanged for compatibility; publication must assign a
filename/directory bearing the data release. The Level 3 benchmark remains
explicitly named and flagged as a pass-through, never a production algorithm.

For the TVAC-2 publication, the standard `level3` filename is used while
`L3PASS`, `L3GEOM`, `BMRKONLY`, the product title, and README explicitly document
the pass-through. On 2026-11-03 the mission PI requested a one-time replacement
of this provisional test package under the same `v0.1.0`: standard names,
FITS/JSON/JP2 companions, and a lossless landscape rotation. `PKGREV` and the
packaging provenance distinguish this revision. This explicit test exception
does not change the immutable-release policy for accepted science releases.

### Reading older files

Existing files retain their original headers. Earlier writers stored the
database compatibility version in `PIPEVERS` or `PIPEVRSN`. For those products
use `SWVERS` when present or consult the original run manifest. Do not infer
the software release from a historical `PIPEVRSN` value alone. New writers
remove duplicate legacy version cards when producing a new output. The
database version stays in the resolved configuration. Reprocessing must
follow the release policy above before public products are replaced.

## Dual-SPS mission-history delivery contract

The mission PI supplied the following NASA delivery commitment on 2026-11-03.
Dual-SPS products are time series in a single mission-history **HDF5** file
for each delivered processing level and data-processing version. They are not
one file per sample, day, or image observation. The source measurements are
four soft-X-ray photodiodes and four visible-light photodiodes at a nominal
one-second cadence. Associated derived quantities include flare occurrence,
flare latitude/longitude, and magnitude. The exact dataset schema, units,
coordinate definitions, quality flags, and level-specific calibrations still
need to be defined and validated.

The filename contract is:

```text
suncet_dualsps_levelN_YYYYMMDD_HHMMSSZ_mission_length_vMAJOR.MINOR.PATCH.h5
```

The date/time is the configured **mission start in UTC**, not the current
sample time, file generation time, or latest ingestion time. `mission_length`
is a literal filename token, not a duration to substitute. The example supplied
with the commitment is:

```text
suncet_dualsps_level1_20251015_142354Z_mission_length_v1.0.0.h5
```

That date and version are illustrative; they do not configure the actual
mission start or promote the current provisional release to `1.0.0`. Test
products retain the applicable provisional data-processing version.

To preserve the year/month/version publication layout, the planned placement
uses the mission-start year and month as the stable directory anchor, with
`test/` prepended for test products. A calendar-month rollover must not split
or relocate the cumulative history. HDF5 is the Dual-SPS product format; the
FITS/JP2/JSON format list for telescope image products does not apply to it.

### Cumulative updates versus processing releases

Appending newly received observations extends coverage within the same
processing release; it does not require a new semantic version each day.
Changes to algorithms, calibration, or the product contract still require a
new data-processing release and reprocessing of the applicable mission history.
This distinction makes the cumulative delivery a separate publication mode
from immutable telescope products.

The proposed update path builds or updates a local HDF5 file, validates its
time ordering, duplicate handling, gap/quality information, and metadata, and
publishes a complete verified replacement. Do not edit a publicly readable
HDF5 file in place while readers may be using it. Publication must preserve
the previous complete file until the replacement is ready; backend replacement
semantics need to be validated. Coverage start/end, generation time, processing
and calibration provenance, and an internal generation identifier/checksum
distinguish successive snapshots with the same public basename. Retain
recoverable internal snapshots according to the eventual retention policy.

### Implementation status and dependencies

- The mission-history HDF5 writer and dataset schema are not implemented.
- Existing APID 35 decoding is provisional: the observed packet has 124 bytes,
  while the available DSPS `DSPS_PASS` definition describes 122. Complete
  packet interpretation and measurement/calibration mappings must be resolved
  before claiming a validated science product. The APID 1 beacon subset does
  not replace the eight-channel one-second history.
- The current SFTP publisher refuses changed content at an existing path.
  Implement and validate a specifically scoped cumulative-product replacement
  workflow before enabling unattended Dual-SPS publication.
- LASP's 10 MB threshold workaround is sufficient for the current telescope
  test files, but not the entire Dual-SPS mission history. For scale, eight
  32-bit channels at 1 Hz alone occupy about 1.01 GB per 365-day year before
  timestamps, derived fields, metadata, or compression. Large-file backend
  support remains a prerequisite for full-mission delivery.

This contract records the commitment and planned lifecycle; it does not
declare the current image-processing release a completed Dual-SPS calibration
release or change the already published release manifest.

### Available ground-test data audit (2026-11-03)

- The 2026-09-17 Dual-SPS light-leak test has 6,657 decoded APID 35 rows,
  with all eight diode fields populated and no duplicate packets marked.
  Seven rows have nonzero unknown-tail flags; five of those also have visible
  channel values above 100 million, versus the much smaller ordinary readings.
- The 2026-05-28 thermal-balance export has 99,077 APID 35 rows, also with all
  eight diode fields populated. Both exports bypassed packet checksum validation.
- These CSVs are not yet suitable for a public science time series. Their
  decoded coarse/fine timestamps violate the currently assumed spacecraft-time
  contract: the September fine field ranges from 13,291 to 48,317, with large
  apparent coarse-time jumps. The first source APID 35 packets reproduce this
  issue, so changing HDF5 formatting alone will not resolve it. Establish the
  authoritative APID 35 time layout and epoch, complete packet/checksum layout,
  and channel interpretation before assigning observation times or calibration.
- Existing TVAC-2 telemetry databases inspected for this audit did not contain
  an APID 35 table, and no APID 35 CSV was found in that test's output folder.
  This does not establish absence from all original TVAC-2 raw recordings.
- A legacy 2025 Dual-SPS HDF5 file also exists, but contains command/log fields
  and legacy timing/schema assumptions. It must not be uploaded as an untouched
  spacecraft telemetry dump. Prepare a science-field allowlist and explicit
  quality/provenance metadata for any public engineering test product.

No Dual-SPS file was uploaded during this audit. The September recording is a
compact candidate for the first provisional HDF5 delivery once decoding and
time association are resolved; calibrated flare magnitude and solar latitude/
longitude must not be inferred from raw fields without established conversions.

## Release checklist

1. Record what changes in pixels, metadata, calibration, or interfaces.
2. Update the central data-release manifest and its maturity status.
3. Freeze and hash the metadata and calibration inputs; record the code revision
   and any local modifications in processing provenance.
4. Run relevant regression tests and validate representative products, including
   metadata, FITS checksums, dimensions, and scientific acceptance checks.
5. Publish under the new data version, retaining earlier released products and
   recording upload checksums. Only finalized public products belong in the
   publication set; private CTDBs and host paths remain private.

The first TVAC-2 upload attempt used an ad hoc `test/.../v1.0.0/` label before
this policy was established. It is an incomplete test attempt, not an accepted
data-processing release. The configured release for the completed test set is
`0.1.0`; software release `1.0.0`, decoder versions, and schema `2.0.3` retain
their separate meanings.
