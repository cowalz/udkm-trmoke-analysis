# ------------------
# Processing recipe for "standard" pump-probe MOKE scans
# ------------------

import numpy as np
import xarray as xr

if __package__:
    from . import helpers
else:
    import helpers


def process_moke_pp(scan_type: str, data: xr.Dataset, **spice) -> xr.Dataset:
    """
    Reduce a delay, fluence or field scan. Called as recipe(scan_type, data, **spice); the parameters
    (t0, sigma) are read from spice["trmoke"], missing ones fall back to DEFAULT_SPICE.
    """
    cfg = helpers.trmoke_spice(spice)
    # Rotation magnet measurements flip the field direction by rotating the magnet by 180°
    # instead of switching the field sign, so the recorded field values are rotation
    # angles (e.g. 0 and 180) rather than signed field values. Detected from the
    # magnet_type metadata.
    rotation_magnet = "rotat" in str(data.attrs.get("magnet_type", "")).lower()
    if rotation_magnet:
        print("Rotation magnet measurement detected: pairing field angles theta and theta + 180°.")

    # Extract parameters
    fluences = np.sort(np.unique(data.fluence.values))
    fields = np.sort(np.unique(data.field.values))
    if rotation_magnet:
        # theta and theta + 180° form one field state (analogous to +field/-field)
        fields_abs = np.sort(np.unique(np.mod(data.field.values, 180)))
    else:
        fields_abs = np.sort(np.unique(np.abs(data.field.values)))  # without sign
    delays = np.sort(np.unique(data.delay.values))
    loops = np.int64(np.sort(np.unique(data.loop.values)))
    params = ["fluence", "field", "delay"]
    params_nr = np.array([len(fluences), len(fields_abs), len(delays)])
    sorted = np.argsort(params_nr)[::-1]
    scan_param = params[sorted[0]]
    param2 = params[sorted[1]]
    param1 = params[sorted[2]]

    # Step 1: Separate chopped/unchopped data based on chopper signal
    # Chopper > 2 means unchopped (pumped), < 2 means chopped (unpumped)
    is_unchopped = data.chopper_signal > 2

    # Create separate datasets for chopped and unchopped
    data_unchop = data.where(is_unchopped, drop=True)
    data_chop = data.where(~is_unchopped, drop=True)

    diode_signal = np.abs(data_unchop.diode_signal.values - data_chop.diode_signal.values)

    # Step 2: Calculate pumped - unpumped for each detector
    n_detectors = data.sizes["detector"]
    processed_data = {}
    for det_idx in range(n_detectors):
        processed_data[f"detector_{det_idx}"] = helpers.calculate_pump_unpump_difference(
            data_unchop, data_chop, det_idx
        )

    # Step 2b: Hysteresis amplitude from the unpumped (chopped) frames
    # The unpumped frames sample the static magnetization at field up/down, so their
    # up - down difference is the full hysteresis amplitude. Dividing signal_diff by
    # this value converts detector voltage to relative magnetization change
    # (-1 = full demagnetization). Only the largest field magnitude is used so the
    # sample is saturated; a rotation magnet has constant field strength, so the
    # angle pair closest to 0°/180° is used instead.
    chop_field = data_chop.field.values
    if rotation_magnet:
        theta = fields_abs[np.argmin(np.minimum(fields_abs, 180 - fields_abs))]
        angles = np.mod(chop_field, 360)
        is_up = np.abs(angles - theta) < 0.01  # theta
        is_down = np.abs(angles - theta - 180) < 0.01  # theta + 180°
    else:
        at_max_field = np.abs(np.abs(chop_field) - np.max(fields_abs)) < 0.01
        is_up = at_max_field & (chop_field > 0)
        is_down = at_max_field & (chop_field < 0)

    # Defaults to 1 so dividing by it falls back to the raw (unnormalized) signal
    hysteresis_amplitude = np.ones(n_detectors)
    if is_up.any() and is_down.any():
        for det_idx in range(n_detectors):
            det_signal = data_chop.detector_data.isel(detector=det_idx).values
            amplitude = np.nanmean(det_signal[is_up]) - np.nanmean(det_signal[is_down])
            if np.isfinite(amplitude):
                hysteresis_amplitude[det_idx] = amplitude
    else:
        print("Warning: cannot determine hysteresis amplitude, defaulting to 1 (no normalization).")

    # Step 3: Organize into xarray with proper structure
    # One array for all detectors: [detector, fluence, field, delay, loop]
    signal_loopwise = np.full((n_detectors, len(fluences), len(fields), len(delays), len(loops)), np.nan)

    # Fill the array directly from processed_data
    for det_idx, det_array in enumerate(signal_loopwise):
        for item in processed_data[f"detector_{det_idx}"]:
            # Find indices for each coordinate
            fluence_idx = np.where(fluences == item["fluence"])[0][0]
            field_idx = np.where(fields == item["field"])[0][0]
            delay_idx = np.where(delays == item["delay"])[0][0]
            loop_idx = np.where(loops == item["loop"])[0][0]
            # Store signal
            det_array[fluence_idx, field_idx, delay_idx, loop_idx] = item["signal"]

    # Step 4: Calculate field-up minus field-down
    # signal_loopwise is [detector, fluence, field, delay, loop]
    # For each field state, find the corresponding up and down indices:
    # +field and -field for sign switching, theta and theta + 180° for field rotation
    if rotation_magnet:
        angles = np.mod(fields, 360)
        unique_field_mags = np.unique(np.mod(fields, 180))
    else:
        unique_field_mags = np.unique(np.abs(fields))
    n_fields = len(unique_field_mags)

    # Create arrays directly in desired order: [detector, fluence, field, delay, loop]
    signal_sum = np.full((n_detectors, len(fluences), n_fields, len(delays), len(loops)), np.nan)
    signal_diff = np.full((n_detectors, len(fluences), n_fields, len(delays), len(loops)), np.nan)

    for i, field_mag in enumerate(unique_field_mags):
        if rotation_magnet:
            # Find indices for theta (up) and theta + 180° (down)
            idx_up = np.where(np.abs(angles - field_mag) < 0.01)[0]
            idx_down = np.where(np.abs(angles - field_mag - 180) < 0.01)[0]
        else:
            # Find indices for +field and -field
            idx_up = np.where(np.abs(fields - field_mag) < 0.01)[0]
            idx_down = np.where(np.abs(fields + field_mag) < 0.01)[0]

        if len(idx_up) > 0 and len(idx_down) > 0:
            # signal_loopwise is [detector, fluence, field, delay, loop]
            up_data = signal_loopwise[:, :, idx_up[0], :, :]
            down_data = signal_loopwise[:, :, idx_down[0], :, :]

            # Calculate sum and difference
            signal_sum[:, :, i, :, :] = up_data + down_data
            signal_diff[:, :, i, :, :] = up_data - down_data

    # Step 5: Shift t0 (from spice)
    t0 = cfg["t0"]

    delays -= t0  # Shift time axis by t0 (0 by default)

    # Step 6: Average over loops (last dimension) and apply sigmaclipping if specified in spice
    # signal arrays are [detector, fluence, field, delay, loop]
    sigma = cfg["sigma"]
    signal_sum_avg = helpers.average_with_clip(signal_sum, sigma=sigma)  # Result: [detector, fluence, field, delay]
    signal_diff_avg = helpers.average_with_clip(signal_diff, sigma=sigma)  # Result: [detector, fluence, field, delay]

    # Step 7: Create final xarray Dataset
    processed_dataset = xr.Dataset(
        data_vars={
            # Loopwise data
            "signal_sum_loopwise": (["detector", "fluence", "field", "delay", "loop"], signal_sum),
            "signal_diff_loopwise": (["detector", "fluence", "field", "delay", "loop"], signal_diff),
            # Loop-averaged data
            "signal_sum": (["detector", "fluence", "field", "delay"], signal_sum_avg),
            "signal_diff": (["detector", "fluence", "field", "delay"], signal_diff_avg),
            # Diode data
            "diode_signal": (["frames"], diode_signal),
            # Static hysteresis amplitude per detector (field up - down of the unpumped signal)
            "hysteresis_amplitude": (["detector"], hysteresis_amplitude),
        },
        coords={
            "detector": data.detector.values,
            "field": unique_field_mags,
            "loop": loops,
            "delay": delays,
            "fluence": fluences,
            "frames": data.frames.values[::2],
        },
        attrs=data.attrs,  # Copy metadata from original dataset
    )

    # Add scan metadata
    processed_dataset.attrs["scan_param"] = scan_param
    processed_dataset.attrs["param1"] = param1
    processed_dataset.attrs["param2"] = param2
    # Record how the field states were paired (0: +/- field sign, 1: theta / theta + 180°)
    processed_dataset.attrs["rotation_magnet"] = int(rotation_magnet)

    # Step 8: Apply final adjustment: Remove offsets before t0 by subtracting mean of pre-t0 signal
    # also apply to loopwise signals
    pre_t0 = processed_dataset.sel(delay=processed_dataset.delay < 0)
    if pre_t0.sizes["delay"] > 0:
        offset_sum = pre_t0.signal_sum.mean(dim="delay")
        offset_diff = pre_t0.signal_diff.mean(dim="delay")
        processed_dataset = processed_dataset.assign(
            {
                "signal_sum": processed_dataset["signal_sum"] - offset_sum,
                "signal_diff": processed_dataset["signal_diff"] - offset_diff,
                "signal_sum_loopwise": processed_dataset["signal_sum_loopwise"] - offset_sum,
                "signal_diff_loopwise": processed_dataset["signal_diff_loopwise"] - offset_diff,
            }
        )
    else:
        # The mean of an empty selection is NaN and would wipe out the whole scan
        print("Warning: no delays before t0, skipping pre-t0 offset subtraction.")

    # Add spice parameters to dataset attributes for record-keeping
    for key, value in cfg.items():
        processed_dataset.attrs[f"spice_{key}"] = int(value) if isinstance(value, bool) else value  # NetCDF has no bool

    return processed_dataset
