# SunCET flight software and decoder history

Use this history to select the bus (CDH), CSIE, and DSPS CTDBs for Level 0.5
processing. Dates marked **release** come from the mission's *Latest Software
and Firmware versions* note. Dates marked **observed** come from a test log or
test record. A **decoder record** dates use of a CTDB by the ground pipeline.
Prelaunch units could run different versions on the same day.

## CDH bus

| FSW or CTDB version | Date | Evidence |
| --- | --- | --- |
| 0.1.0 | 2025-08-05 | Observed in a CDH startup log. |
| 1.255.255 | 2025-12-16 | Observed pre-release build in a CDH startup log. |
| 1.0.0 | 2026-01-15 | Observed in a CDH startup log. |
| 1.0.1 | 2026-01-28 | Observed in a CDH startup log. |
| 1.0.2 | 2026-02-27 | Observed in a CDH startup log. |
| 1.0.3 | 2026-03-25 | Observed in a CDH startup log. |
| 2.0.0 | 2026-05-14 | Observed in a CDH startup log. |
| 2.0.1 | 2026-05-27 | Observed in a CDH startup log. The August 20 Bluefin3 decode used this CTDB. |
| 2.0.2 | Unknown | Archived CTDB and release notes document the introduction of X-band transfer-frame checksums. |
| 2.0.3 | 2026-05-27 | Observed in a CDH startup log. A dedicated 2.0.3 CTDB has yet to be located in the decoder archive. |
| 2.0.4 | 2026-09-10 | Observed in the three-image Bluefin3 test record and confirmed by a startup event in the September 18 BPSK playback log. |
| 2.0.5 | 2026-09-21 | Observed in a CDH startup log. The November 4 CTDB refresh corrected packet padding under the same version number. |
| 2.0.6 | 2026-11-04 | Observed in a CDH startup log. The Mac and Jetson CTDB refresh was November 12. |
| 2.0.7 | 2026-12-07 | Release. Packet definitions and generated decoders match 2.0.6. Mac and Jetson defaults updated the same day. |

## CSIE

| FSW or CTDB version | Date | Evidence |
| --- | --- | --- |
| 1.0.0 | Unknown | Archived CTDB. |
| 1.0.2 | 2026-01-12 | Observed in a CSIE startup log. |
| 1.0.6 | 2026-04-17 | Observed in a CSIE startup log. |
| 1.1.1 | Unknown | Archived CTDB and release notes. |
| 1.1.2 | 2026-05-27 | Observed in a CSIE startup log. The August 20 Bluefin3 decode used this CTDB. |
| 1.1.3 | 2026-05-28 | Observed in the thermal-balance startup log. A dedicated 1.1.3 CTDB has yet to be located in the decoder archive. |
| 1.1.6 | 2026-09-10 | Observed in the three-image Bluefin3 test record. |
| 1.1.7 | Unknown | Archived CTDB. |
| 1.1.8 | 2026-09-22 | Decoder record for the September 18 playback. Use this CTDB for that replay based on the later decode. |
| 1.1.9 | 2026-10-16 | Decoder default in pipeline software tag `v1.0.0`. Defines the complete padded APID 537 packet. |
| 1.1.10 | 2026-10-19 | In-use date reported by the mission team. The October 28 processing manifests record this decoder. |
| 1.1.11 | 2026-11-02 | Release. Mac and Jetson CTDB refresh on November 12. |

## DSPS and hardware firmware

| Component | Version | Date | Evidence |
| --- | --- | --- | --- |
| DSPS FSW/CTDB | 1.11 | Unknown | Archived CTDB. |
| DSPS FSW/CTDB | 6.09 | 2026-02-09 | Release. A replacement decoder with the same version was installed November 12. Level 0.5/database version 2.0.6 added strict APID 35 checksum validation. |
| CDH hardware firmware | 70 (`0x46`) | 2026-09-10 | Release. Recorded separately from bus FSW. |
| CSIE hardware firmware | 176 (`0xB0`) | 2026-11-02 | Release. Recorded separately from CSIE FSW. |

## Processing historical data

1. Identify the acquisition session from the test record or original packet
   times. For a playback, use the version of each component when it produced the
   packets. Check startup or command logs when the capture includes a firmware
   transition or the spacecraft clock was reset.
2. For an earlier decode, check its `processing_manifests/processing_run_*.json`
   for the selected CTDBs, decoder hashes when recorded, and pipeline revision.
   A manifest records the ground configuration used for that run.
3. Copy the [default INI](../suncet_processing_pipeline/config_files/config_default.ini)
   to a run-specific config and set `version_bus`, `version_csie`, and
   `version_dsps` in `[structure]`. Pass it to Level 0.5 or `process_new_data`
   using `--config`. Set the appropriate `--folder` and input mode for the
   capture. Use a separate `--telemetry-database` path for test reprocessing
   with a different version set.

Keep this page current when flight software or CTDB definitions change. Record
the component, version, date, evidence, and any packet-definition changes. For
an update published under an existing CTDB label, record the refresh date and
use the private CTDB hashes for exact reproduction.

The processing pipeline's software releases are listed in the
[changelog](../CHANGELOG.md). See the
[data-product version policy](DATA_PRODUCT_VERSIONING.md) for the relationship
between those releases, Level 0.5 database versions, and published science data.
