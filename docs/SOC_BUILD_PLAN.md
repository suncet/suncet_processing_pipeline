# SunCET SOC Jetson Build and Operations Plan

Last updated: 2026-09-29

## Purpose

This document tracks the build of `suncet-soc`, an NVIDIA Jetson AGX Orin used as
the SunCET Science Operations Center processing node. The initial operating model
is manual processing after a satellite pass. Automated ingest and processing will
be added after the pipeline and its data sources are stable.

## Current system

- Hostname: `suncet-soc`
- Administrator account: `james`
- Operating system: Ubuntu 24.04.4 LTS, ARM64
- NVIDIA platform: L4T R39.2.1, Jetson AGX Orin
- Current storage: Ubuntu and the minimal runtime on internal eMMC; SunCET data
  on a Samsung 990 PRO 2 TB NVMe mounted at `/srv/suncet`
- Current network: `JHUAPL-Staff` Wi-Fi using DHCP
- Remote administration: SSH through the APL VPN
- Repository: <https://github.com/suncet/suncet_processing_pipeline>

Remote access was validated on 2026-08-20 from a Mac connected to a phone
hotspot and the APL VPN. `ssh james@suncet-soc` succeeded, and routing to the
Jetson used a VPN `utun` interface. A static IP is therefore not required at
present. The Jetson must remain powered, connected to Staff Wi-Fi, and reachable
under its hostname.

## Cross-plan status snapshot

| Workstream | Latest documented status (SatNOGS updated 2026-10-05; other workstreams 2026-09-25) | Next completion gate |
|---|---|---|
| Jetson platform, SSH, NVMe, and portable environment | Release `3da31c5` deployed in a locked Python 3.14 runtime; 358 Jetson tests pass in stock 30 W mode | Use the release runtime for the next representative manual run while retaining `4fbd7b9` as rollback |
| AWS X-band/UHF custody | Live and tested; AWS CLI and version-aware monitor deployed and healthy | Confirm the first lifecycle expirations and complete an independent archive inventory/restore drill |
| Manual ingest and public-data synchronization | Safe ingest/preflight and the metadata-only Dropbox copy/check are operationally validated | Validate a separately approved, manifest-gated product push |
| Level 0.5 decoding | Mac/Jetson parity validated; active bus, CSIE, and DSPS CTDB versions match across hosts | Refresh the private snapshot to cover the active versions and pass the exact CTDB gate before the next representative decode |
| Level 1 calibration | Config-truth synthetic exposure normalization demonstrated; production writer incomplete | Associate flight APID 537 geometry, finish detector corrections, and approve/version the calibration set |
| Level 2 PSF deconvolution | Strict Level 1 input, active `v1.0.4dev` contract, exact FP64 NumPy/CuPy paths, and a 241-frame Jetson end-to-end batch are validated | Approve the calibration set, replace provisional Level 1/3 fixtures, and measure the full external-input power cycle |
| Level 4 CME tracking | Strong known-window engineering prototype; headless 241-frame Level 0.5–4 throughput/covered-rail baseline complete | Test Meng Jin's additional scenarios, compare binned/unbinned fidelity, then add held-out evaluation and broader event association |
| LASP publication | SFTP transport validated; policy pending | Approve product mapping, naming/versioning, and release authority |
| SatNOGS | Spacecraft accepted; transmitter suggestion 13013 awaits review; decoder MR !542 submitted after review/DCO approval; receiver replay and local upstream decoder/DB-function integration pass; suncet-dev visuals published in Scratchpad | Respond to upstream review, obtain deployment/DB association, and verify hosted ingestion before enabling queries |
| Unattended operations | Deliberately deferred | Close monitoring, recovery, locking, and release-policy gates first |

## Decisions

- Work under the `james` account, using passwordless SSH key authentication.
- Use Git `main` for the small development team; record the Git revision for
  every processing run.
- Use Miniforge/Mamba and the repository environment definitions.
- Support both ARM and Intel hosts. Python 3.11–3.14 are required CI lanes, with
  Python 3.14 as the production baseline. Python 3.15 support is deferred until
  the complete scientific stack resolves there. The environment is not tied to
  the Mac's ARM architecture.
- Keep CUDA and JetPack components at the operating-system level rather than in
  the portable Python environment.
- Use `imagecodecs` for JPEG-LS decompression.
- Store mission-length telemetry in DuckDB, with one table per APID so each
  packet stream retains its own sampling cadence. Images remain separate FITS
  products; use ASOF joins for ad hoc cross-APID trending.
- Write Level 0.5 telemetry directly to DuckDB. Per-APID decoded CSVs and the
  packet-by-packet manifest are now explicit diagnostics rather than routine
  processing outputs.
- Treat versioned CSV exports below `$suncet_data/metadata` as immutable,
  reviewed definition candidates. Code and configuration explicitly pin the
  active version, and each named processing run receives a checksum-guarded
  snapshot. A run never follows later edits to the live Google Sheet.
- Use the live Google Sheet only for metadata review and development. Publish
  each changed FITS and NetCDF/Zarr export to Dropbox under a new SemVer-style
  mission filename; retain the `dev` suffix during development and omit it for
  approved major releases. Never mutate a previously published filename.
- The Jetson pulls only top-level versioned metadata CSVs from Dropbox. It does
  not pull synthetic data, test data, obsolete definitions, example files, or
  workbooks, and the presence of a new CSV does not activate it for processing.
- Keep the operating system, boot support, SSH access, source checkout, and a
  small reproducible production environment on eMMC. Use NVMe for SunCET data,
  products, processing scratch space, large caches, optional development
  environments, and container storage. This is the intended permanent layout,
  not merely a migration stage.
- Preserve the local `suncet_data` directory organization on the Jetson. It is
  rooted at `/srv/suncet/data` on the NVMe so the pipeline does not depend on
  the physical storage location.
- Keep private CTDB content outside `suncet_data`, which is publicly exposed and
  synchronized on development systems. Define the separate host-local
  `suncet_ctdb` root on every system. On the Jetson it will be a local directory,
  not a Box dependency, and must never be nested inside the public data root.
- Use ARM64 `rclone` with explicit one-way `copy` operations for the initial
  Dropbox integration. Dropbox is a replication/publication path, not the
  processing queue, sole backup, or authority for in-progress files. Do not use
  the unsupported native Dropbox Linux client or begin with bidirectional sync.
- Treat the LASP-owned AWS delivery buckets as operational landing areas, not
  long-term archives. Configure AWS-native S3 replication into a LASP-owned raw
  archive bucket using the `DEEP_ARCHIVE` destination storage class, followed
  by lifecycle expiration of the replicated delivery copy after a documented
  retention interval. LASP and the APL SOC independently pull the ordinary
  delivery copy; neither downloader archives or deletes it.
- Use outbound SFTP from the Jetson to the existing LASP public server for
  product publication. The port-22 path, key authentication, read/write/delete
  permissions, and byte-for-byte round trip were validated on 2026-08-25. Keep
  publication manual and checksum-verified until the product policy is mature.
  Do not host a public service on the Jetson.
- Begin with manual data transfer and processing. Do not add unattended jobs
  until the manual workflow is reliable and observable.
  The separately authorized midnight-UTC collectors are now documented in
  [Daily UHF S3 collection](DAILY_UHF_S3_INGEST.md) and
  [SatNOGS collection](SATNOGS_INGEST.md); processing and publication remain
  manual. See those records for deployment and live-transfer validation status.
- Do not expose SSH directly to the public Internet. Use the APL VPN or another
  APL-approved management path.

## Security and APL network disposition

IT advised that this ARM64 Jetson should use an InfoSec policy exception to
"Extend APLNIS Connectivity for EOL / Unsupported / Retired OS" if APLNIS
connectivity is required. The current architecture does not require the Jetson
itself to join APLNIS: it remains on `JHUAPL-Staff`, while administrators reach
it from an APL-managed Mac through the APL VPN. Offsite VPN/SSH access has been
validated.

The selected posture is therefore:

- Proceed with the current NVIDIA Ubuntu/L4T installation on Staff Wi-Fi.
- Do not reimage with the APL Golden Image or install LCMS/BigFix.
- Do not request the APLNIS unsupported-platform exception unless APLNIS
  connectivity later becomes an operational requirement.
- Do not connect the Jetson to APLNIS Ethernet without first obtaining the
  required approval.
- Keep the system manually patched, restrict remote administration to SSH keys
  over APL-approved network paths, and do not expose public inbound services.
- Revisit the network/security design before storing controlled data, adding
  mission credentials, accepting inbound production services, or publishing
  products from the Jetson.

This interpretation is based on IT's response in `INC0541924`: the exception is
for extending APLNIS connectivity to the unsupported platform. A short ticket
reply confirming that no exception is needed while the Jetson stays off APLNIS
would provide a useful written record, but it does not block reversible
user-space environment work.

## Roadmap and status

### 0. Put development under reproducible version control — complete

- Important local pipeline work was committed and pushed to `main`.
- GitHub Actions requires Python 3.11–3.14. Add Python 3.15 only after the
  scientific stack resolves and the full pipeline passes there.
- Release checkpoint `4fbd7b9aeda539ffd7a057d3a49d063a4f503edb` was pushed
  on 2026-08-31; GitHub Actions run 87 completed successfully.
- Portable environment modernization is in commit `95b56bc`.
- Processing-run provenance is in commit `a24cd1d`.

### 1. Record a read-only Jetson baseline — complete

The baseline captured OS, kernel, L4T, storage, memory, CPU, power mode,
temperature, time synchronization, NVIDIA driver/CUDA compatibility, installed
development tools, containers, and LCMS/BigFix status. Important findings:

- The NVIDIA driver reports CUDA 13.2 compatibility, but the complete CUDA
  toolkit and `nvcc` are not installed.
- Docker, containerd, and NVIDIA Container Toolkit are installed.
- At the original baseline capture, Miniforge/Mamba was not installed; Step 2
  records its subsequent installation.
- eMMC has adequate short-term capacity but is not the intended production data
  volume.
- Time synchronization is active through `systemd-timesyncd`.
- The 2026-08-26 maintenance pass installed 34 standard Ubuntu updates,
  including security updates. Seven ordinary packages remained deferred by
  Ubuntu phased updates; `dpkg --audit` was clean and no reboot was required.
  Do not run the currently suggested `apt autoremove`, because its candidate
  list includes Jetson boot-support packages. Three pre-existing DHCP/DNS
  services remain failed and should be reviewed before changing networking;
  they did not affect Staff Wi-Fi, VPN/SSH, SFTP, or AWS connectivity.

### 2. Make the Python environment portable and Jetson-ready — complete

Completed in the repository:

- `environment.yml` defines the production/runtime environment.
- `environment-dev.yml` contains development, test, and notebook tools.
- `environment-radio.yml` isolates optional GNU Radio dependencies.
- `conda-lock.yml` locks tested packages for `linux-aarch64`, `linux-64`,
  `osx-arm64`, and `osx-64`.
- Lock solves succeeded for all four target platforms.
- A release requires the test suite to pass under every supported Python
  3.11–3.14 branch; Python 3.15 is promoted when its dependencies solve.
- Lossless 16-bit JPEG-LS round-trip behavior was validated with `imagecodecs`.
- Managed paths now use one required absolute `suncet_data` root; workstation
  paths and repository-relative processing storage have been removed from code.
- Private CTDBs use the separate required `suncet_ctdb` root. The pipeline
  rejects overlapping public-data and CTDB roots, and provenance manifests hide
  the host-specific private root.
- Regression tests scan Python, configuration, and notebook sources for
  workstation paths or direct legacy environment lookups.
- The staged Level 0.5 implementation is now the canonical
  `suncet_processing_pipeline.make_level0_5` module. The superseded class-based
  implementation and its dead batch helper were removed; their history remains
  available in Git.

Completed on the Jetson and refreshed on 2026-08-26:

- Cloned `main` at commit `f61c75f9ccbccea984765a98ed7db24637e2a2ae`
  into `/home/james/src/suncet_processing_pipeline`; the checkout was clean at
  the validation gate.
- Checksum-verified and installed ARM64 Miniforge 26.3.2-3 under
  `/home/james/miniforge3`. Conda base activation is disabled by default.
- Created the production `suncet` environment from the repository's exact
  `linux-aarch64` lock and installed the checkout in editable mode without
  resolving its dependencies again.
- Verified native ARM64 Python 3.14.7, `imagecodecs` 2026.8.16, the complete
  science-package import set, and `pip check` with no broken requirements.
- Created a cloned `suncet-test` validation environment with only pytest and
  coverage tooling added. After refreshing both environments from the current
  lock, all 116 repository tests passed in 5.80 seconds. The runtime includes
  DuckDB 1.5.5; both environments pass `pip check`.
- Promoted the refreshed Python 3.14.7 environments to the conventional
  `suncet` and `suncet-test` names. The earlier environments remain temporarily
  available under dated `prelock` rollback names; remove them only after a
  reasonable operational soak period.
- Verified lossless 16-bit JPEG-LS encode/decode with representative image data.
  An incompressible random-image encoder stress test also passed when given an
  explicit output buffer. The default encoder buffer can be too small for that
  artificial worst case; operational SunCET code consumes JPEG-LS by decoding,
  so this is recorded as a test-tool behavior rather than a processing blocker.
- Initially created `/home/james/suncet_ctdb` with mode `700` and deliberately
  left `suncet_data` undefined until permanent storage was ready. After the
  verified NVMe migration in Step 7, the redundant eMMC CTDB tree was removed.
- Miniforge, both environments, and the shared package cache use about 4.7 GB;
  approximately 37 GB remains free on eMMC at the latest observation.

Release deployment on 2026-08-31 supersedes the earlier repository/test
checkpoint while retaining its environments for rollback:

- The prior uncommitted CME-development checkout was preserved as named stash
  `pre-release-20260831-ff8c17b`, then `main` was fast-forwarded cleanly to
  `4fbd7b9aeda539ffd7a057d3a49d063a4f503edb`.
- The exact four-platform lock was installed with micromamba at
  `/home/james/.local/share/mamba/envs/suncet-release-4fbd7b9`. Conda's
  standalone and Miniforge installers both encountered package-cache
  bookkeeping for an available, checksum-pinned epoch-versioned `x264`
  artifact; micromamba installed the same locked URLs and hashes without
  changing the environment solution.
- A wheel built from the named commit was installed into that isolated runtime.
  Native ARM64 Python 3.14.7, packaged resource discovery, ffmpeg 9.0.1, and
  `pip check` all pass outside the source checkout.
- A separate locked test prefix with only pytest tooling added passed all 348
  repository tests in 49.24 seconds on the Jetson. The checkout remained clean,
  the system remained in stock `MODE_30W` (mode 2), and the prior `suncet`,
  `suncet-test`, and dated rollback environments were retained.

The metadata-distribution maintenance release later on 2026-08-31 advanced the
reviewed deployment while retaining `4fbd7b9` as rollback:

- `main` was fast-forwarded cleanly to
  `3da31c59ce6e8880323f1b31a46b8608c25c02f6`.
- The unchanged exact lock was installed with micromamba at
  `/home/james/.local/share/mamba/envs/suncet-release-3da31c5`. A wheel built
  from that commit has SHA-256
  `d9c95519f7c4b5dbe8b271edda669f818c0500ae83a9766fe551df9d0c5e3d63`;
  the installed package resolves inside that prefix and `pip check` passes.
- The retained isolated ARM64 test environment ran the clean checkout's full
  358-test suite in 46.77 seconds. The production wheel independently passed
  the live metadata dry-run, execute, and verification path outside the source
  checkout.

The representative Level 0.5 comparison is recorded in Roadmap Step 6.

### 3. Improve processing-run reproducibility — complete

The pipeline writes an atomic JSON manifest for each processing run under the
data directory's `processing_manifests` folder. It records timing, success or
failure, sanitized arguments and configuration, Git state, environment and
package details, input and output checksums, and exception details. Successful
and intentionally failed runs have been tested.

Named processing runs additionally contain exact FITS and NetCDF/Zarr metadata
definition snapshots, their version, and a checksum manifest. Readers verify the
snapshot before use, so a modified historical definition fails visibly.

### 4. Choose the initial APL network posture — complete

Keep the Jetson on Staff Wi-Fi and off APLNIS. IT directed unsupported systems
that need APLNIS connectivity to the InfoSec exception process; this build does
not currently need that extension. Reopen this decision before moving to
Ethernet/APLNIS or expanding the node's data and service exposure.

### 4.1 Configure LASP AWS raw-data custody — replication, retention, and SOC read active

This work is independent of the Jetson NVMe installation.

- S3 Versioning is enabled on the LASP-owned X-band and UHF delivery buckets
  and the active source-neutral raw archive. Delivery custody began on
  2026-08-21; the archive was cut over to its neutral replacement on
  2026-08-31. Exact AWS resource names are kept out of this public repository.
- Same-account live replication is enabled for new objects from both delivery
  buckets to the raw archive bucket, preserving the object key and selecting
  `DEEP_ARCHIVE` as the replica storage class. Source delete markers are not
  replicated, so source cleanup cannot delete the raw archive copy. LASP UHF
  uploads use the `uhf/` key prefix so they remain collision-free and visibly
  distinct in the shared archive.
- Initially retain each ordinary delivery object for 30 days so LASP and the
  Jetson can pull independently without a race. Revisit the interval after
  measuring actual volume and operational recovery needs.
- Matching source-bucket lifecycle rules were enabled on both delivery buckets
  on 2026-08-21 to expire current delivery versions after 30 days, permanently
  expire noncurrent versions after an additional 7-day recovery interval,
  remove expired delete markers, and abort incomplete multipart uploads after
  7 days.
- Monitor replication failures and inventory `PENDING`, `COMPLETED`, and
  `FAILED` states. Lifecycle must remain the deletion authority; neither the
  LASP downloader nor the Jetson may delete delivery objects.
- The repository now includes a read-only, version-aware replication monitor
  that scans every source version inside the complete 37-day
  current-plus-noncurrent lifecycle risk window. Failed, stale pending/unknown,
  or truncated coverage fails closed; destination inventory and restore tests
  remain an independent archive-custody requirement.
- AWS CLI v2.36.34 and the monitor were deployed on the Jetson on 2026-08-31.
  Its first read-only run failed closed because the ingest identity lacked
  `s3:ListBucketVersions`. That single bucket-level action was added for only
  the two delivery buckets while preserving the approved `/32` source-address
  condition and the existing object-version read resources. The rerun inspected
  all five source versions in the 37-day risk window; all reported
  `COMPLETED`, neither source was empty, and the monitor exited successfully.
- Restrict the Jetson AWS identity to the minimum list/read permissions needed
  for ingest. Record object key, version, size, and a content checksum in the SOC
  ingest ledger or processing manifest.
- A dedicated non-console SOC identity was created on 2026-08-26. Its policy is
  restricted to locating/listing the two delivery buckets and reading their
  objects and versions from the approved SOC public IPv4 address. Simulation
  and live tests confirmed that archive access, writes, deletes, and reads from
  another source address are denied. The initial manual workflow uses one
  mode-`0600` access key; migrate to temporary external-workload credentials
  before unattended production operation.
- The existing LASP software IAM principal was authorized on 2026-08-21 to
  locate and list the UHF delivery bucket and to upload, verify, and manage
  multipart uploads under `uhf/`. It has no permission to delete UHF delivery
  objects; lifecycle remains the deletion authority. No additional long-lived
  access key was created.
- The same LASP principal was reduced to list/read-only access on the X-band
  delivery bucket on 2026-08-21. Upload, deletion, and multipart-write actions
  are denied so the legacy script will fail visibly until its archive-copy and
  source-deletion responsibilities are removed. Its historical direct-write
  permissions on the legacy archive were removed during the neutral-archive
  cutover on 2026-08-31.
- Simplify the LASP local-ingest script so it only downloads and verifies new
  delivery files. AWS replication and lifecycle are now the archive and source
  cleanup authorities.
- Live replication was validated independently for the X-band and UHF paths on
  2026-08-21: each source reached `COMPLETED` and each destination reported
  `REPLICA` in `DEEP_ARCHIVE`. Lifecycle activation was verified through the S3
  API; confirm the first time-based expirations after the 30-day retention
  windows elapse.
- **Neutral archive cutover complete:** S3 buckets cannot be renamed, so on
  2026-08-31 a source-neutral replacement archive was created with versioning,
  default server-side encryption, blocked public access,
  bucket-owner-enforced object ownership, and a lifecycle transition to
  `DEEP_ARCHIVE`. Replication from both delivery buckets was cut over and
  independently validated with live objects that reached source status
  `COMPLETED` and destination status `REPLICA` in `DEEP_ARCHIVE`. Both
  replication roles were then restricted to the replacement, and the LASP
  software principal's obsolete legacy-archive access was removed. The small
  historical inventory remains in the legacy bucket under read-only retention;
  restoring and copying existing Deep Archive objects would add cost without
  improving custody. Do not delete that bucket without a separately reviewed,
  inventory- and checksum-proven migration. Exact resource names remain in the
  private AWS inventory, not this public repository.
- **SatNOGS custody path:** the [daily collector](SATNOGS_INGEST.md) now includes
  immediate private Deep Archive uploads of original DB frame bytes and separate
  reception/provenance manifests under `satnogs/`. Verified transfer receipts,
  conditional creates and replay of pending records make interrupted runs
  recoverable. See the collector record for deployment status. IQ and other
  SatNOGS Network artifacts remain separate future work. The UHF S3 collector
  never uploads to the archive; AWS replication already handles those inputs.

### 5. Establish the permanent data layout and manual ingest — in progress

- The permanent NVMe-backed data root is active at `/srv/suncet/data`, exported
  as `suncet_data`, and initialized with the portable directory structure.
- The repository now provides a host-independent, dry-run-first AWS ingest
  command. Resource names and credentials remain in mode-`0600` host-local
  files. Each executed pull stages on NVMe, verifies reported size, computes
  SHA-256, atomically finalizes content, refuses conflicts, and writes a JSON
  receipt below the private host state directory rather than publicly copied
  `suncet_data`. It never changes the source object.
- A 29-byte real X-band delivery object was pulled successfully on 2026-08-26.
  A second execution reported `ALREADY_PRESENT`, left no partial file, and wrote
  a second idempotency receipt. Both delivery sources can be listed from the
  Jetson with the least-privilege identity.
- Dry-run-first public-copy and operational storage-preflight tooling is
  deployed. The mode-`0600` host policy validates the NVMe source, ext4 type,
  filesystem UUID, writable data path, byte/inode reserves, and a write probe;
  both the baseline check and a representative 1 GiB input reservation passed.
  Remaining work is a separately approved representative product push, the
  LASP public-server download path, and measurement-driven refinement of the
  commissioning thresholds.
- A checksum-verified native ARM64 `rclone` 1.75.0 binary is installed at
  `/home/james/.local/bin/rclone`. OAuth against the owner's paid Dropbox
  account was completed on 2026-08-31 after explicitly accepting its broader
  token scope; a separate free account could not hold the shared tree. The
  credential and task configuration are mode `0600`, remain outside the public
  data tree, and name only the reviewed SunCET root. A dedicated paid/team
  identity remains preferable if one becomes available.
- The pull task is rooted at the Dropbox and Jetson `metadata` directories and
  accepts only numeric `MAJOR.MINOR.PATCH` stable/development FITS and
  NetCDF/Zarr CSV filename families. The first execution correctly failed
  closed on modification-time differences in the independently installed
  files; no bytes changed. Pull comparison was then made content-checksum based
  while retaining `--immutable`. The final dry run and execution returned zero,
  the mandatory one-way check found zero differences and two matching files,
  and both authoritative `v1.0.2dev` SHA-256 values match the Mac/Dropbox
  copies. The obsolete Excel workbook was removed from Dropbox and its local
  deletion propagation was confirmed.
- Use explicit one-way `rclone copy` commands rather than `sync` or `bisync`:
  copy versioned metadata definitions from Dropbox to the Jetson, and copy
  finalized products and processing manifests from the Jetson to Dropbox.
  Because `copy` does not delete destination files, remote or local deletion
  will not be propagated by the initial workflow.
- Maintain reviewed direction-specific rclone filters. The pull task admits
  only top-level versioned metadata CSVs and is rooted at the metadata directory
  on both ends; the push task admits only finalized product subtrees. Exclude
  scratch space, caches, temporary/partial products, package stores, and all
  private material. `suncet_ctdb` is outside `suncet_data` and must never be an
  rclone source or destination.
- Write products outside the exported Dropbox subtree while they are incomplete,
  then move completed products atomically into their publication location.
- Before each push, freeze and review a private exact publication manifest. The
  wrapper supplies only those manifest paths to rclone and verifies every size
  and SHA-256 before and after transfer. Filters, credentials, manifests, and
  operational receipts remain outside public `suncet_data`.
- Begin with manual `--dry-run` and logged copy operations. Verify representative
  transfers in both directions before considering a systemd timer. Any later
  move to `sync` or `bisync` requires a separate review of ownership, conflicts,
  deletion propagation, and recovery behavior.
- Document a manual, resumable pull from
  <https://lasp.colorado.edu/data/store/suncet/>.
- Verify downloaded files with server metadata or checksums where available.
- The manual preflight now enforces mount identity, filesystem type/UUID,
  read/write state, a write probe, byte and inode thresholds, and a measured
  workload-expansion reserve. Revisit its commissioning thresholds after
  representative passes establish observed peak growth.
- LASP public-server write-back is authorized and manually validated as
  described below.

### 5.1 Publish finalized products to LASP — manual transport validated

- LASP whitelisted the Jetson's stable APL Staff Wi-Fi egress address. Outbound
  TCP/22 connectivity and dedicated-key SFTP authentication were verified on
  2026-08-25.
- The host-local SSH alias `lasp-sfs` keeps the endpoint, username, port, and
  identity path outside the public repository.
- A controlled test listed the remote public-data tree, uploaded and downloaded
  a 54-byte file, passed byte-for-byte `cmp`, and deleted all test artifacts.
- The repository's
  [`publish_sftp` workflow](LASP_SFTP_PUBLICATION.md) is dry-run-first and maps
  only explicit paths below `suncet_data`. It stages remotely, performs full
  SHA-256 read-back verification, atomically finalizes files, writes checksum
  sidecars and JSON transfer logs, retries bounded transient failures, skips
  matching content idempotently, and refuses conflicting content.
- Before routine publication, define the approved local-to-public directory
  mapping, product naming/versioning rules, release authority, and representative
  product validation. Do not schedule unattended publication yet.

### 6. Validate the end-to-end manual processing workflow — in progress

- A clean Python 3.14 ARM64 Mac run and a clean Python 3.14 ARM64 Jetson run
  processed the same checksum-verified 61,457,952-byte representative X-band
  file at repository commit `a7b2de2` on 2026-08-26.
- Both recovered 8,822 packets without decode failures and produced the same
  59-file non-provenance inventory, including ten CSIE image products. Forty-one
  binary and image artifacts matched SHA-256 exactly. A field-by-field
  comparison of the remaining CSVs found 1,431,630 identical non-path cells and
  zero data-value differences; the only differences were expected absolute
  working-directory strings.
- The first comparison exposed a stale private CTDB copy on the Jetson through
  32 beacon-cell differences. A checksum-based, non-destructive CTDB refresh
  resolved every value difference. Formal CTDB snapshot versioning and a
  repeatable refresh/verification procedure are therefore operational
  requirements, not optional housekeeping.
- On 2026-08-31 the authoritative off-host CTDB generated a private manifest
  covering 1,521 files and 167,013,965 bytes. The Jetson's sole CTDB tree
  matched its expected tree hash exactly with zero missing, unexpected, or
  mismatched files. The mode-`0600` manifest now resides inside the private
  CTDB root and is excluded from its own inventory.
- On 2026-09-25, read-only verification confirmed identical complete content
  inventories on the Mac and Jetson for the selected bus `2.0.5` (19 files),
  CSIE `1.1.8` (17 files), and DSPS `6.09` (one file) versions. This validates
  the intended bus-default update to `2.0.5`, but not a new whole-tree baseline:
  the Jetson's August 31 manifest reports exactly these 37 files as unexpected,
  with zero missing or modified previously recorded files. The full trees also
  retain different historical-version inventories. Refresh a reviewed,
  authoritative off-host snapshot and pass the exact integrity gate before
  the next representative decode; do not rebaseline from the Jetson alone.
- On 2026-08-31 the representative Level 2 handoff bundle was regenerated from
  the corrected-timestamp middle frame of the 241-frame synthetic sequence and
  clean release checkpoint `4fbd7b9aeda539ffd7a057d3a49d063a4f503edb`. It
  contains a checksum-valid 750 by 1000 floating-point FITS image, a successful
  public-profile processing manifest with SHA-256 hashes for the source and
  four provisional deconvolution inputs, a content-addressed calibration-set
  manifest, a complete external checksum list, and the
  [Level 2 handoff contract](LEVEL2_HANDOFF_CONTRACT.md). Astropy FITS/WCS and
  SunPy independently load the product. The header explicitly records
  `SYNTHET = T`, `L1BYPASS = T`, and `PROCSTAT = 'PROVISIONAL'`; it is suitable
  for Level 3 interface development, not radiometry or quantitative science.
- Production processing through later science levels remains dependent on an
  operational Level 1 writer and approved calibration files. Level 2 now
  defaults to a strict `LEVEL=1` boundary; the direct synthetic Level 0.5 rate
  path must be selected explicitly and cannot silently invoke the obsolete
  fixed-exposure development calibrator.
- On 2026-09-23, frame 300 of the historical `config_default` simulation was
  rebuilt through a stricter synthetic Level 1-to-Level 2 path. Generation-era
  simulator configuration at commit `b643ef3` establishes sum-minus-maximum
  stacks of nine 0.035-second inner integrations and four 15-second outer
  integrations followed by a two-bit right shift. The resulting effective
  stored-DN exposures are 0.07 seconds inside and 11.25 seconds outside. The
  analytic circle uses the generation-time radiance-map apparent solar radius,
  not the later corrected observation header, giving center
  `(499.75, 374.75)` and radius `134.570808` output pixels. The new Level 1
  product is checksum- and `v1.0.4dev`-valid with `LEVEL = 1` and
  `BUNIT = 'DN/s'`; the strict Level 2 run records `L1BYPASS = F` and conserves
  summed flux to 0.175%. This is still a provisional synthetic fixture: only
  exposure normalization was applied, the calibration references explicitly
  say that dark/flat corrections were not applied, and 3,883 pixels clipped
  at 65,535 DN cannot be radiometrically recovered. The products and native
  diagnostic are under `synthetic/level1/frame300_config_default_v1.0.4dev_20260923`
  and `synthetic/level2/frame300_config_default_v1.0.4dev_20260923`.
- On 2026-09-25, a zero-copy hybrid Level 0.5–4 preflight and three measured
  Jetson runs completed in stock 30 W mode. The exact X-band file was processed
  through Level 0.5 and DuckDB; a reviewed 241-frame, 15-second, 2×2-binned
  synthetic sequence then exercised provisional Level 1, CuPy Level 2,
  pass-through Level 3, and headless Level 4. The median image-scaled model was
  4,357.059 J in 476.911 s, or 18.079 J and 1.979 s per target frame, with a
  10.815 W observed maximum and 48.0 °C peak. All three runs produced exactly
  241 FITS files at Levels 1–3, no optional visual artifacts, identical DuckDB
  row counts, and a successful 241-frame CME detection. See the
  [end-to-end results](JETSON_END_TO_END_PIPELINE_RESULTS_20260925.md) for the
  paired Level 0.5 model, per-level values, and limits.
- Measure elapsed time, peak memory, disk growth, and failure behavior.
- A manual operator runbook now covers input discovery, private receipts,
  version-aware replication checks, quiescent CTDB integrity and exact refresh
  verification, storage backpressure, processing review, publication, retry,
  and recovery. The release/checksum gate, full repository tests, corrected
  metadata installation, CTDB integrity check, baseline/workload storage
  preflight, NVMe identity, power mode, public-IP check, and version-aware AWS
  monitor have been exercised successfully on the Jetson. Dropbox OAuth,
  read-only root discovery, and a broad diagnostic dry run succeeded; that run
  exposed an unwanted 50.1 GiB test/synthetic scope, so no files were copied and
  the pull policy was narrowed to immutable metadata CSVs only. The narrowed
  metadata dry-run, execute, checksum comparison, and post-copy verification
  now pass. The representative product push remains before the complete runbook
  is operationally proven end to end.

### 7. Add NVMe storage and establish the permanent storage split — complete

- Installed the Samsung 990 PRO 2 TB M.2 2280 NVMe. Its initial SMART report
  showed zero critical warnings, media errors, unsafe shutdowns, and endurance
  use, with 100% available spare.
- Created one GPT partition containing an ext4 filesystem labeled
  `SUNCET_NVME`. It is mounted by UUID at `/srv/suncet` with `noatime`, `nofail`,
  and a bounded systemd device timeout so an absent NVMe does not prevent
  recovery boot. The periodic `fstrim` timer is enabled and active.
- Set `suncet_data=/srv/suncet/data` and
  `suncet_ctdb=/srv/suncet/ctdb`. The paths are siblings: the mode-`700` private
  CTDB tree is not nested inside the public data tree.
- Copied 1,611 CTDB files totaling 185,914,112 bytes from eMMC to the NVMe with
  metadata preservation. Checksum comparisons before and after reboot reported
  no differences. A final comparison again passed before the redundant
  `/home/james/suncet_ctdb` source was deleted on 2026-08-25; the Jetson now has
  one CTDB tree at `/srv/suncet/ctdb`.
  This is the historical migration count, not the current authoritative
  inventory: subsequent source cleanup plus the snapshot's documented cache
  exclusions account for the later 1,521-file checkpoint. The exact manifest
  verification recorded in Step 6 is the current integrity gate.
- Initialized the canonical `suncet_data` directory tree and downloaded the
  validated `v1.0.2dev` FITS and NetCDF/Zarr metadata exports. The corrected
  2026-08-31 UTC/CALPSF/DATAMIN/DATAMAX exports superseded those initial copies
  and were atomically installed and checksum-verified on the Jetson during the
  release deployment. Mission-approved calibration FITS assets are not present
  yet.
- On 2026-09-09, the existing live metadata workbook advanced in place to
  `v1.0.3dev`; no duplicate Google Sheet was created. The revision corrects
  `solr_radius_app` to `solar_radius_app` and adds the Level 1 FITS keyword
  `SOLAR_R`, the apparent solar radius in pixels derived from
  `RSUN_OBS / abs(CDELT1)`. Separate immutable FITS and NetCDF/Zarr
  `v1.0.3dev` CSV exports were published alongside the retained `v1.0.2dev`
  files. Before activation, teach the product writer to populate and validate
  `SOLAR_R`, update the code/configuration metadata pin, pull the new CSVs to
  the Jetson, and run the metadata and Level 2 regression checks.
- On 2026-09-23, the same live workbook advanced in place to `v1.0.4dev`.
  The FITS and NetCDF/Zarr definitions now state that primary Level 0.5 image
  arrays are in DN and Level 1 and later arrays are in DN/s. The Level 0.5
  `LEVEL` value is explicitly a floating-point `0.5` rather than an integer
  Level 1 template value. Separate immutable `v1.0.4dev` CSV exports were
  published alongside the retained earlier versions, the code/configuration
  metadata pin was advanced, and the Level 0.5 FITS writer now emits
  `LEVEL = 0.5` and `BUNIT = 'DN'`. Relevant local regressions pass. Pull the
  new CSVs to the Jetson before the next metadata-snapshotted processing run.
- Verified the mount identity and fstab syntax, shell and Conda path behavior,
  pipeline path resolution, directory ownership, and available 1.8 TiB data
  capacity. A controlled reboot on 2026-08-25 automatically restored the
  correct UUID-backed mount and environment paths. The mount unit, checksum
  comparison, and a SHA-256 write/read/delete test all passed after boot.
- Require the mount before any future processing service can start.
- Keep the OS, SSH recovery path, repository, and minimal production runtime on
  eMMC. Direct high-volume and write-heavy storage to NVMe.
- Review Mamba package caches, optional environments, and Docker's data root
  before they grow; configure large stores directly on NVMe rather than copying
  installed environments afterward.
- Define backup, retention, filesystem monitoring, and recovery procedures.
- Keep code and environment reconstruction possible from Git and lock files.

### 8. Install and validate GPU compute support — initial characterization complete

On 2026-09-15, the exact provisional Level 2 calibration inputs, one frozen
synthetic input frame, and the `v1.0.3dev` reference handoff were deliberately
staged on the Jetson NVMe. This was a targeted benchmark transfer, not an
expansion of the routine Dropbox pull to synthetic or calibration data. All six
source-input SHA-256 digests and every handoff-package checksum match the Mac
copies. A Jetson CPU reproduction at pipeline commit `accb8c3` passed all
schema, FITS checksum, WCS, SunPy, and finite-pixel checks in 18 seconds wall
time. Its maximum pixel difference from the frozen Mac output is
`5.82e-11` DN/s (relative L2 error `5.78e-16`), consistent with harmless
cross-platform FFT rounding. This is a functional reference run, not yet a
controlled compute/power benchmark: its scope includes I/O, validation, and
repeated hashing of the 1.312 GB diffraction asset.

The simulator's compact-support optimization was also audited before GPU work.
It accelerates construction of individual Gaussian diffraction orders whose
omitted values are already exactly zero in binary64; it does not localize the
scene convolution. The Level 2 diffraction and scatter PSFs are fully nonzero
over their final `750 x 1000` arrays, and inverse filtering has global spatial
support. Tested PSF crops measurably changed the frozen output without reducing
the required full-frame FFT size. Do not crop these PSFs as an optimization.
The exact first optimization is instead to prepare the fixed calibration data
and cache both complex PSF FFT denominators once per Level 2 run while
preserving the existing diffraction padding and circular scatter boundary
models.

The exact cache refactor was pushed as `1aef9b7`. It remains lazy until the
first valid input image, is bound to the selected calibration paths and
correction factor, and retains `F_image / F_PSF` rather than replacing the
division with a differently rounded reciprocal multiplication. The frozen Mac
frame is bit-for-bit identical before and after the refactor, and a two-frame
test proves that calibration preparation occurs once.

The opt-in CuPy FP64 backend was pushed as `b18817e`; NumPy remains the default.
The Jetson now has the L4T-matched CUDA 13.2 runtime/JIT headers and a separate
CuPy 14.2 development environment on NVMe. A representative FP64 cuFFT smoke
test and two reverse-order controlled NumPy/CuPy trial pairs passed. In dynamic
clock `MODE_30W`, warm prepared CuPy deconvolution was `2.0133x` faster and used
`45.85%` less gross covered-rail energy per frame than NumPy (`0.154353 s` and
`1.551054 J` versus `0.310753 s` and `2.864537 J`). CuPy drew about `9.01%`
more average power during compute, but its shorter runtime more than offset that
increase. All pixel comparisons passed the FP64 engineering gate, with maximum
absolute error `7.275957614e-11` and relative L2 error
`7.711638740e-16`.

The real `make_level2` CuPy CLI path also produced a checksum-valid,
schema-valid provisional Level 2 FITS file with complete calibration
provenance. That artifact reproduces the same CPU-reference numerical errors.
This accepts the backend implementation, not the still-provisional calibration
inputs or the synthetic Level 0.5 bypass as a science product. See the
[controlled results](JETSON_LEVEL2_GPU_RESULTS_20260915.md) for exact scope,
power-rail definitions, artifacts, and limitations.

Fresh-process command-power trials then measured the complete provisional
`make_level2` path. For one product, NumPy was preferable (`7.847 s`,
`66.632 J`) to CuPy (`8.602 s`, `73.471 J`) because GPU setup dominated. For a
20-product single-process batch, CuPy became preferable (`17.012 s`,
`153.172 J`) to NumPy (`19.012 s`, `169.363 J`). A provisional two-point fit
puts both the time and energy crossover near seven products, or about 70–105
seconds of accumulated images at the 10–15 second cadence. The batch used a
documented repeated-frame timing fixture, warm/uncontrolled page cache, and no
boot/shutdown interval; repeat with distinct representative products and
external DC-input instrumentation before turning this into a flight scheduler
requirement.

Follow the [Jetson Level 2 GPU setup and benchmark
protocol](JETSON_LEVEL2_GPU_BENCHMARK.md). The Jetson-only Python overlay is
pinned separately in `requirements-gpu-jetson.txt`; CUDA and CuPy remain out of
the portable production environment and lock file.

- Retain FP64 and the existing boundary models as the science reference. Treat
  real FFTs, FP32, or algorithmic regularization changes as separate,
  tolerance-gated experiments.
- The provisional 241-frame Level 1-to-Level 4 covered-rail batch is now
  measured. Repeat it after production Level 1/3 and approved calibration
  products exist, and add cold-start/power-cycle scope at the external DC input.
- Measure the complete power-on/boot/process/persist/shutdown cycle at the
  external DC input before drawing spacecraft energy conclusions. The current
  `tegrastats` result covers on-module rails only and cannot measure off/boot
  energy or carrier-board conversion losses.

### 8.1 Resolve retained metadata documentation debt — pending

- Associate each image with the latest valid at-or-before APID 537 CSIE
  housekeeping sample so the commandable ICM circle center and radius can be
  carried into Level 0.5. Before making those fields contractual, resolve the
  contradictory FPM-inside/outside label for ICM mode 3 and confirm the circle
  coordinate origin, binning convention, and allowed housekeeping age. Level 1
  must fail closed for an unequal-exposure composite whose geometry is missing,
  stale, or ambiguous; it must not substitute the solar WCS circle.
- Obtain the authoritative internal variable names, FITS keywords, units, and
  data types for the Dual-SPS Solar Angle Error X/Y fields, then update the live
  Google Sheet and versioned exports.
- Fill the currently blank provenance/source cells for the older FITS metadata
  rows. These blanks are documentation debt, not permission to infer sources in
  production processing.
- Inventory the mission-approved dark, flat, vignette, PSF, bad-pixel, and
  stray-light calibration products; define versioning and validity intervals
  before Level 1/2 production use.

### 8.2 Develop and characterize Level 4 CME tracking — in progress

The first known-window height/speed/acceleration vertical slice, reviewed
synthetic manifest, inspectable products, and test suite are implemented. The
current historical run is an engineering smoke test. Its 30-second cadence is
verified, and project-lead visual review accepts its tracked leading edge and
angular/time association as the compute/power baseline. No authoritative truth
file exists, so quantitative front accuracy and acceleration remain
scientifically unvalidated. The stock 30 W CPU compute baseline is now
complete: 18.435 s median per 120-frame event, 150.236 J gross and 26.410 J
above idle on the covered onboard rails, with comfortable average-rate margin
at both 15 s and 10 s image cadence. A frozen-reference-equivalent CPU fast
path was retained after reducing median runtime by 0.93% and incremental energy
by 3.62%. The full 15 W/30 W/50 W/MAXN matrix is complete. Use 30 W as the
normal ground-SOC mode; 15 W currently minimizes projected fixed-horizon
covered-rail energy for an always-on architecture, while MAXN minimizes gross
compute energy. The intended flight concept is instead power-cycled batch
processing, so the next flight-oriented measurement must integrate the entire
spacecraft-bus cycle from power-on through boot, I/O, Level 2/3/4 processing,
product persistence, and shutdown. In that architecture MAXN is the
provisional compute-stage energy leader, subject to peak-power and thermal
constraints.
The corrected-timestamp 241-frame particle-snow sequence is now recovered by
automatic coherent-sector discovery without a supplied position-angle prior.
An opt-in centered three-frame temporal median passed its predeclared
engineering gates on that event: it removed 86.7% of temporally isolated
candidates, shifted the median headline height by 0.030 solar radii before raw
FOV contact, and changed the provisional median speed from 757.9 to 748.0 km/s.
It also erases a deliberately thin feature moving five pixels per frame, so it
remains disabled by default until the additional simulations are available.
The same sequence has now completed a three-trial, headless Level 0.5–4 Jetson
characterization. The modeled hybrid batch used 4.357 kJ and 476.9 s at the
median, leaving 7.58× throughput headroom at 15-second cadence and 5.05× at
10 seconds. These are gross covered-module-rail results for 2×2-binned data;
Level 3 was a validation/I/O pass-through, the Level 0.5 image term was modeled
from a paired marginal measurement, and boot/shutdown and carrier-board losses
remain outside scope. Details are in the
[end-to-end results](JETSON_END_TO_END_PIPELINE_RESULTS_20260925.md).
Deeper CPU/GPU optimization, production end-to-end scope, whole-kit DC-input
measurement, and future labeled-data validation are tracked in the dedicated
[Level 4 CME tracking plan](CME_TRACKING_LEVEL4_PLAN.md). Do not connect this
prototype to unattended post-pass processing or public publication yet.

### 9. Automate post-pass operations — future

After manual operations are dependable:

- Detect newly available LASP or Leaf Space inputs without duplicating work.
- Stage downloads atomically and validate completeness before processing.
- Run processing under a dedicated service or timer with an explicit locked
  environment and data root.
- Preserve manifests and logs; alert on failed or stale runs.
- Make retries idempotent and prevent concurrent processing of the same input.
- Coordinate maintenance and reboot windows with mission operations.

### 10. Establish product-publication policy — transport complete, policy pending

Product write-back to LASP is authorized and its manual transport is validated
under Step 5.1. Remaining work is operational policy: approved product levels,
directory and filename conventions, release authority, revision handling,
public documentation, alerting, and recovery. Public hosting on APL
infrastructure remains outside the initial SOC build.

The mission PI confirmed the Dual-SPS NASA delivery commitment on 2026-11-03:
one cumulative mission-history HDF5 time series per delivered level and
processing version, named
`suncet_dualsps_levelN_YYYYMMDD_HHMMSSZ_mission_length_vMAJOR.MINOR.PATCH.h5`.
The timestamp is the fixed mission start. See the
[Dual-SPS delivery contract](DATA_PRODUCT_VERSIONING.md#dual-sps-mission-history-delivery-contract)
for coverage, naming, versioning, and the distinction from telescope products.
Remaining work includes the dataset/calibration schema, validated complete
APID 35 decoding, the HDF5 writer, safe cumulative-file replacement, and LASP
large-file support beyond the 10 MB workaround. None of these is implied to be
complete by the telescope test publication.

### 11. Establish the public SatNOGS mission presence — in progress

Register SunCET and its UHF transmitter before launch, validate reception with
flight-representative RF data, publish a decoder for only the globally broadcast
CCSDS APID 1 beacon, build the public telemetry dashboard, and coordinate
post-launch identification. The NORAD catalog number is expected only after
launch and does not block the pre-launch work. This workstream is tracked in the
[SunCET SatNOGS onboarding plan](SATNOGS_ONBOARDING_PLAN.md).

The spacecraft record is now accepted and live as
[`MNRC-9829-4319-5529-8975`](https://db.satnogs.org/satellite/MNRC-9829-4319-5529-8975).
Verified on 2026-09-25, its history records approval of suggestion 11880 on
2026-09-01. It has `Future` status and temporary NORAD ID `98244`, with no
approved transmitters yet. The spacecraft acceptance gate has passed. The
nominal 9600-baud transmitter was submitted on 2026-09-29 as
[suggestion 13013](https://db.satnogs.org/transmitter-suggestions/13013), with
inactive/unconfirmed status and review-email notifications enabled. Its
[beacon specification at its canonical citation URL](https://github.com/suncet/suncet_processing_pipeline/blob/main/docs/SUNCET_PUBLIC_BEACON_SPEC.md)
was published and verified before submission. The saved entry awaits moderator
review. See the [submission record](SATNOGS_DB_SUBMISSION_DRAFT.md).

Mission-owner approval selects CTDB 2.0.5 as the sole public decoder definition.
The migrated public schema has 111 approved fields; the missing legacy
`csie_meta_nand_sci_write_ptr` alias was removed, and excluded fields remain
opaque. The bare-CCSDS parser enforces the exact 252-byte packet contract. Its
validated entrypoint applies Fletcher-32/envelope checks before generated
Kaitai decoding. There is no legacy-layout compatibility path. The official
Kaitai compiler 0.11 and runtime 0.11 pass local generated-parser
compilation/execution checks covering all public synthetic values, independent
engineering expectations, malformed packets, checksum corruption, and boundary
cases. CI now checks reproducible generation using the SHA-256-pinned official
compiler ZIP, runs parser tests, and exercises fixture decoding from an
installed wheel. [Remote CI passed](https://github.com/suncet/suncet_processing_pipeline/actions/runs/36600186531)
for published commit `78049a4` on 2026-09-29.

The [2026-09-23 Hydra capture comparison](SATNOGS_UHF_VALIDATION_20260923.md)
passes for all 111 public fields across 7,352 distinct valid beacons
(14,270 recorded occurrences). Thirty-four valid version packets report FSW
2.0.5. The mission accepted the captured AX.25 header layout; a local adapter
passes all 544 valid header-bearing beacons and rejects the 278 invalid ones.
All 126 local SatNOGS tests pass. No FCS was established in this capture;
the explicit full-FCS adapter mode has synthetic coverage. Early spacecraft
timestamps appear unset. Upstream preparation can proceed now, preserving
Fletcher-32 validation and checking the upstream Kaitai 0.10 toolchain and
state-value interface.
The [September 30 flight-unit IQ audit](SATNOGS_IQ_VALIDATION_20260930.md),
completed October 5, recovers ten public beacons passing both CRC-16/X-25 and
Fletcher-32, and excludes ten other CRC-valid frames. It verifies nominal
9600-baud reception, G3RUH descrambling, NRZI, HDLC flags/bit stuffing, and the
full-FCS adapter. Measured deviation is approximately ±2.4 kHz. All 144 local
SatNOGS tests pass. The original mixed IQ and all raw packet bytes stay private.
The released SatNOGS GFSK/AX.25 receiver also passes the
[local replay](../benchmarks/satnogs_receiver_replay/README.md) with standard
settings: all ten beacons match byte-for-byte, and the 268-byte output retains
the header while removing flags/FCS. The
[upstream decoder contribution](SATNOGS_DECODER_INTEGRATION_20261005.md) now
passes local Kaitai 0.10 Python/JS, static, packaging, and DB-function checks:
293 upstream tests pass, and ten flight beacons yield all 111 matching public
values while ten other frames are rejected. Following mission-maintainer review
and DCO approval, [merge request !542](https://gitlab.com/librespacefoundation/satnogs/satnogs-decoders/-/merge_requests/542)
was submitted on 2026-10-06; published commit `f31782b6` exactly matches the
reviewed local contribution tree. Follow-up `6248b1c6` fixes a test-only pylint
reference, and remote CI now passes. Upstream acceptance,
deployment/DB association, live Network reception, Gaussian BT/configuration confirmation, and 19200-baud
validation remain open. No new CTDB/FSW definition is required. Fine time is
resolved as integer milliseconds; authoritative spacecraft UTC conversion
remains a separate time-policy item.

The [dashboard plan](SATNOGS_DASHBOARD_PLAN.md) now has a saved Scratchpad draft,
[suncet-dev](https://dashboard.satnogs.org/d/ffzqpb9arppfkb/suncet-dev), updated
to 38 telemetry panels covering 82 approved fields. The mission owner reports editor
access and SunCET team membership; Scratchpad creation/editing was verified.
AEPEX supplied a read-only layout reference. The generator and saved export
are in `suncet_processing_pipeline/satnogs/dashboard/`. All queries are disabled
because no fields were returned for proposed SunCET measurement `98244`.
All 82 aliases and numeric Canvas state mappings now match locally constructed
DB points. Upstream decoder review, actual hosted ingestion, reception-age implementation, and
end-to-end display/time-policy validation remain before operational acceptance.

## Immediate next action

On 2026-12-07, bus `2.0.7` and Level 0.5/database version `2.0.7` became
the Mac and Jetson processing defaults. The Jetson's
`test-processing/runtime-f10a208-20261029` loaded all three selected decoders
after its refreshed 1,702-file private CTDB snapshot passed exact verification.
See the [flight software history](FLIGHT_SOFTWARE_HISTORY.md) for decoder
selection when reprocessing older captures.

The 2026-11-12 refresh installed bus `2.0.6`, CSIE `1.1.11`, and the replacement
DSPS `6.09` decoder. All 1,684 authoritative CTDB files match between the Mac
and Jetson, and the Jetson preflight snapshot was replaced after verification.
Bus/CSIE packet definitions and decoder code are unchanged from their preceding
versions (the CSIE XML generation date changed). The Mac defaults and the
Jetson's `test-processing/runtime-f10a208-20261029` runtime selected these versions
with Level 0.5/database schema `2.0.6`. The historical editable Jetson checkout
was not upgraded; use the verified processing runtime for current decodes.

The DSPS replacement corrects its timestamp layout and padded trailer location.
An isolated Mac diagnostic reprocess of all 16 TVAC-2 X-band files recovered
485,910 structural APID 35 candidates (429,020 distinct byte sequences), but
none passed the existing packet-checksum validator. Every revised decoder
checksum field matched the stored trailer; that is extraction, not validation.
Tom Woods's November 4 checksum email supplies the flight-source contract.
A subsequent diagnostic reconstruction of the native scalar byte layout,
with a little-endian stored checksum, validates 485,429 of those candidates
(99.901%); 481 still fail. This isolates the generic validator's byte-layout
assumption as the main issue. The dedicated APID 35 production validation path
is now installed on the Mac and in the Jetson processing runtime. It derives
scalar widths from private codegen, rejects unsupported layouts and failed
checksums, and preserves raw packets. The Mac regression suite passes 108 tests;
the deployed Jetson runtime verifies 32 passing and 32 failing real candidates,
rejects 496 one-bit mutations, and decodes passing rows with validated flags.
Earlier diagnostic exports remain unchanged; the strict TVAC-2 reprocess uses
a separate schema-2.0.6 database. Reprocessing all 16 original files accepted
and decoded 485,429 DSPS packets with checksum bypass disabled; every stored
row has both packet and trailer validation flags set. The 481 failing
structural candidates remain excluded.
Private packet examples, decoder backups, manifests, and diagnostic outputs
remain outside tracked/public products.

Validate a separately approved manifest-gated Dropbox product push, then share
the explicitly provisional Level 2 bundle with the Level 3 developer together
with its contract and checksum list. Confirm the first 30-day source lifecycle
expirations and perform an independent archive inventory/restore drill. When
Meng Jin's additional simulations arrive, generate reviewed manifests, freeze
development/validation cases, and run the same raw and temporal-median
configurations before changing thresholds or adding GPU work. SunCET's
spacecraft record is accepted and live; the public citation is published and
transmitter suggestion 13013 awaits review. The local CTDB 2.0.5 decoder
comparison against the supplied Hydra packets and the flight-unit 9600-baud
offline IQ audit pass. Released SatNOGS receiver replay and local upstream
decoder/DB-function integration also pass. Decoder merge request !542 is open
with the approved DCO sign-off. Respond to upstream review, then obtain
release/deployment and DB association.
Verify hosted ingestion and displayed values for the saved Scratchpad dashboard before
enabling its queries. No unattended ingest
or publication should begin before its separate operational gates pass.

## Definition of an initial operational SOC

The initial build is ready for routine manual use when:

- VPN/SSH administration works from an offsite network.
- The Jetson remains off APLNIS unless the required exception is approved.
- The locked ARM64 environment installs reproducibly on the Jetson.
- Unit tests and JPEG-LS validation pass on the Jetson.
- A known dataset produces products consistent with a known-good Mac run.
- Every run emits a complete provenance manifest.
- Data paths, free-space thresholds, and manual recovery steps are documented.
