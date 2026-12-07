"""Presentation names for SunCET time series returned by InfluxDB."""


LABELS = {
    "cdh_temp": "CDH",
    "eps_temp": "EPS",
    "ifb_therm1": "IFB",
    "battery_1_temp": "Battery 1",
    "batt_board_temp": "Battery board",
    "sa_minus_y_temp": "-Y solar array",
    "sa_plus_y_temp": "+Y solar array",
    "csie_temp": "CSIE",
    "dsps_sensor_board_temp": "DSPS sensor board",
    "uhf_temp": "UHF radio",
    "xband_pa_temp": "X-band power amp",
    "adcs_ana_motor1_temp": "ADCS motor 1",
    "csie_voltage": "CSIE voltage",
    "dsps_voltage": "Dual-SPS voltage",
    "csie_current": "CSIE current",
    "dsps_current": "Dual-SPS current",
    "dsps_flare_level": "Dual-SPS flare threshold",
    "dsps_flare_magnitude": "Dual-SPS flare magnitude",
    "adcs_sun_point_angle_error": "Sun pointing error",
    **{f"adcs_body_rate_{i}": f"Body rate {i}" for i in range(1, 4)},
    **{f"adcs_wheel_speed_{i}": f"Wheel {i} speed" for i in range(1, 4)},
}


def apply_series_labels(dashboard):
    """Use column names so field overrides match; preserve station/tag aliases.

    InfluxDB otherwise names fields ``measurement.column``. The legend and
    existing by-name display overrides expect the column alone. Neither the
    InfluxQL selections nor the packet values change.
    """
    for panel in dashboard.get("panels", []):
        apply_series_labels(panel)
        if panel.get("type") != "timeseries":
            continue
        for target in panel.get("targets", []):
            if target.get("resultFormat") == "time_series" and not target.get("alias"):
                target["alias"] = "$col"
        for override in panel.get("fieldConfig", {}).get("overrides", []):
            matcher = override.get("matcher", {})
            if matcher.get("id") != "byName" or matcher.get("options") not in LABELS:
                continue
            for prop in override.get("properties", []):
                if prop.get("id") == "displayName":
                    prop["value"] = LABELS[matcher["options"]]
    return dashboard
