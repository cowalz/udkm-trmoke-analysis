# %%
# ------------------
# Processing recipe for static and time-resolved hysteresis scans
# ------------------

import numpy as np
import xarray as xr

if __package__:
    from . import helpers
else:
    import helpers


def process_hysteresis(scan_type: str, data: xr.Dataset, **spice) -> xr.Dataset:
    """
    Reduce a hysteresis scan. Called as recipe(scan_type, data, **spice); the parameters (t0, sigma, drift_correct,
    shift_hysteresis, shift_hysteresis_x) are read from spice["trmoke"], missing ones fall back to DEFAULT_SPICE.
    """
    cfg = helpers.trmoke_spice(spice)
    # Extract parameters
    fluences = np.sort(np.unique(data.fluence.values))
    delays = np.sort(np.unique(data.delay.values))
    params = ["fluence", "delay"]
    params_nr = np.array([len(fluences), len(delays)])
    sorted = np.argsort(params_nr)[::-1]
    scan_param = "field"  # for hysteresis, field is always the scan parameter
    param2 = params[sorted[0]]
    param1 = params[sorted[1]]

    # Step 1: Separate chopped/unchopped data based on chopper signal and identify sweep directions
    # Chopper > 2 means unchopped (pumped), < 2 means chopped (unpumped)
    is_unchopped = data.chopper_signal > 2

    # Create separate datasets for chopped and unchopped
    data_unchop = data.where(is_unchopped, drop=True)
    data_chop = data.where(~is_unchopped, drop=True)

    # Create sweep direction arrays based on field values to identify up/down sweeps
    sweep_dir_unchop = data_unchop.field.differentiate("frames")
    sweep_dir_chop = data_chop.field.differentiate("frames")

    data_unchop_up = data_unchop.where(sweep_dir_unchop > 0, drop=True)
    data_unchop_down = data_unchop.where(sweep_dir_unchop < 0, drop=True)
    data_chop_up = data_chop.where(sweep_dir_chop > 0, drop=True)
    data_chop_down = data_chop.where(sweep_dir_chop < 0, drop=True)

    diode_signal = np.abs(data_unchop.diode_signal.values - data_chop.diode_signal.values)

    # Step 2: Extract and reorganize the four branches separately.
    # xarray returns new objects, so each branch must be reassigned explicitly.

    data_unchop_up = reshape_branch(data_unchop_up)
    data_unchop_down = reshape_branch(data_unchop_down)
    data_chop_up = reshape_branch(data_chop_up)
    data_chop_down = reshape_branch(data_chop_down)

    # Remove incomplete loops where either branch contains missing field values.
    data_unchop_up, data_unchop_down = remove_incomplete_loops(data_unchop_up, data_unchop_down)
    data_chop_up, data_chop_down = remove_incomplete_loops(data_chop_up, data_chop_down)

    # Step 3: Apply drift correction if specified in spice
    if cfg["drift_correct"]:
        data_unchop_up, data_unchop_down = drift_correction(data_unchop_up, data_unchop_down)
        data_chop_up, data_chop_down = drift_correction(data_chop_up, data_chop_down)

    # Step 4: Apply the averaging and sigmaclipping as specified in spice
    sigma = cfg["sigma"]
    data_unchop_up_avg = helpers.average_with_clip(data_unchop_up, sigma=sigma)
    data_unchop_down_avg = helpers.average_with_clip(data_unchop_down, sigma=sigma)
    data_chop_up_avg = helpers.average_with_clip(data_chop_up, sigma=sigma)
    data_chop_down_avg = helpers.average_with_clip(data_chop_down, sigma=sigma)

    # Step 5: Shift the hysteresis up/down and left/right to center around zero, as specified from spice
    # Rotation magnet measurements sweep the rotation angle from 0 to 180° instead of the
    # field magnitude, so the effective field crosses zero at 90° instead of 0, while the
    # axis endpoints (0° and 180°) remain the two opposite saturation field directions.
    rotation_magnet = "rotat" in str(data.attrs.get("magnet_type", "")).lower()
    zero_field = 90 if rotation_magnet else 0

    shift_y = cfg["shift_hysteresis"]
    shift_x = cfg["shift_hysteresis_x"]

    data_unchop_up_avg, data_unchop_down_avg, y_shift_value_unchop, x_shift_value_unchop = shift_hysteresis(
        data_unchop_up_avg, data_unchop_down_avg, shift_y=shift_y, shift_x=shift_x, center=zero_field
    )
    data_chop_up_avg, data_chop_down_avg, y_shift_value_chop, x_shift_value_chop = shift_hysteresis(
        data_chop_up_avg, data_chop_down_avg, shift_y=shift_y, shift_x=shift_x, center=zero_field
    )

    # Apply shifts to loopwise data as well to maintain consistency between average and loopwise data.
    data_unchop_up, data_unchop_down = shift_hysteresis_loopwise(
        data_unchop_up,
        data_unchop_down,
        shift_y=shift_y,
        shift_x=shift_x,
        y_shift=y_shift_value_unchop,
        x_shift=x_shift_value_unchop,
    )
    data_chop_up, data_chop_down = shift_hysteresis_loopwise(
        data_chop_up,
        data_chop_down,
        shift_y=shift_y,
        shift_x=shift_x,
        y_shift=y_shift_value_chop,
        x_shift=x_shift_value_chop,
    )

    # Step 6: Calculate some hysteresis properties
    remanence_unchop = (
        np.abs(data_unchop_up_avg.interp(field=zero_field)) + np.abs(data_unchop_down_avg.interp(field=zero_field))
    ) / 2
    remanence_chop = (
        np.abs(data_chop_up_avg.interp(field=zero_field)) + np.abs(data_chop_down_avg.interp(field=zero_field))
    ) / 2
    saturation_unchop = (
        np.abs(data_unchop_up_avg.isel(field=-1))
        + np.abs(data_unchop_down_avg.isel(field=-1))
        + np.abs(data_unchop_up_avg.isel(field=0))
        + np.abs(data_unchop_down_avg.isel(field=0))
    ) / 4
    saturation_chop = (
        np.abs(data_chop_up_avg.isel(field=-1))
        + np.abs(data_chop_down_avg.isel(field=-1))
        + np.abs(data_chop_up_avg.isel(field=0))
        + np.abs(data_chop_down_avg.isel(field=0))
    ) / 4

    # Step 7: Create final xarray Dataset
    t0 = cfg["t0"]

    processed_dataset = xr.Dataset(
        data_vars={
            "signal_up_pumped": data_unchop_up_avg.detector_data,
            "signal_down_pumped": data_unchop_down_avg.detector_data,
            "signal_up_unpumped": data_chop_up_avg.detector_data,
            "signal_down_unpumped": data_chop_down_avg.detector_data,
            "signal_up_pumped_loopwise": data_unchop_up.detector_data,
            "signal_down_pumped_loopwise": data_unchop_down.detector_data,
            "signal_up_unpumped_loopwise": data_chop_up.detector_data,
            "signal_down_unpumped_loopwise": data_chop_down.detector_data,
            "remanence_pumped": remanence_unchop.detector_data,
            "remanence_unpumped": remanence_chop.detector_data,
            "saturation_pumped": saturation_unchop.detector_data,
            "saturation_unpumped": saturation_chop.detector_data,
            "diode_signal": (["frames"], diode_signal),
        },
        coords={
            "detector": data_chop_up.detector.values,
            "field": data_chop_up.field.values,
            "loop": data_chop_up.loop.values,
            "delay": data_chop_up.delay.values,
            "fluence": data_chop_up.fluence.values,
            "frames": data.frames.values[::2],
        },
        attrs=data.attrs,
    )

    # Shift the delay coordinate after assembly to avoid xarray reindexing
    # the data variables against the shifted coordinate labels.
    processed_dataset = processed_dataset.assign_coords(delay=processed_dataset.delay - t0)

    # Add scan metadata
    processed_dataset.attrs["scan_param"] = scan_param
    processed_dataset.attrs["param1"] = param1
    processed_dataset.attrs["param2"] = param2
    # Record whether the field axis is a rotation angle (1) or the field magnitude (0)
    processed_dataset.attrs["rotation_magnet"] = int(rotation_magnet)

    # Add spice parameters to dataset attributes for record-keeping
    for key, value in cfg.items():
        processed_dataset.attrs[f"spice_{key}"] = int(value) if isinstance(value, bool) else value  # NetCDF has no bool

    return processed_dataset


# ------------------
# Hysteresis specific helper functions
# ------------------


def reshape_branch(ds: xr.Dataset) -> xr.Dataset:
    ds = ds.drop_vars(["chopper_signal", "diode_signal"])
    ds = ds.set_index(frames=["fluence", "field", "delay", "loop"]).unstack("frames")
    ds["loop"] = ds.loop.astype(np.int64)
    return ds


def remove_incomplete_loops(ds_up: xr.Dataset, ds_down: xr.Dataset) -> tuple[xr.Dataset, xr.Dataset]:
    """
    Remove hysteresis loops that are not finished.
    A loop is removed if either the up-branch or down-branch contains any NaN
    in the 'field' sweep (checked across detectors and field points).
    """
    # Determine which dimensions to check for completeness
    dims_to_check = []
    if "field" in ds_up["detector_data"].dims:
        dims_to_check.append("field")
    if "detector" in ds_up["detector_data"].dims:
        dims_to_check.append("detector")
    if not dims_to_check:
        dims_to_check = ["field"]

    # Compute per-loop completeness (True if no NaNs across the checked dims)
    valid_up = ds_up["detector_data"].notnull().all(dim=tuple(dims_to_check))
    valid_down = ds_down["detector_data"].notnull().all(dim=tuple(dims_to_check))
    valid_both = valid_up & valid_down

    # Keep entries only where both branches are complete for the same
    # (fluence, delay, loop) combination. Use xarray boolean masking so
    # selection respects all coordinates and dimensions.
    ds_up = ds_up.where(valid_both, drop=True).copy()
    ds_down = ds_down.where(valid_both, drop=True).copy()
    return ds_up, ds_down


def drift_correction(ds_up: xr.Dataset, ds_down: xr.Dataset) -> tuple[xr.Dataset, xr.Dataset]:
    # Correct linear drift by comparing hysteresis endpoints between adjacent loops.
    # Calculate drift in each loop by comparing the start and end point of the hysteresis loop.
    drifts = []
    for loop in range(ds_up.sizes["loop"]):
        start_up = ds_up["detector_data"].isel(loop=loop, field=0)
        end_down = ds_down["detector_data"].isel(loop=loop, field=0)
        drift = start_up - end_down
        drifts.append(drift)

    drifts = xr.concat(drifts, dim=ds_up.coords["loop"])
    avg_drift = drifts.mean(dim="loop")
    step_array = np.linspace(0, 0.5, ds_up.sizes["field"])

    loop_index = xr.DataArray(np.arange(ds_up.sizes["loop"]), dims=("loop",), coords={"loop": ds_up["loop"]})
    step_index = xr.DataArray(step_array, dims=("field",), coords={"field": ds_up["field"]})

    drift_up = (loop_index + step_index) * avg_drift
    drift_down = (loop_index + step_index + 0.5) * avg_drift

    ds_up["detector_data"] = ds_up["detector_data"] - drift_up
    ds_down["detector_data"] = ds_down["detector_data"] - drift_down

    return ds_up, ds_down


def find_zero_crossing(field_axis: np.ndarray, signal: np.ndarray) -> float:
    """
    Field value where the signal crosses zero, from the sign change with the largest signal
    jump (robust against noise and independent of branch direction and signal polarity),
    linearly interpolated between the two bracketing points.
    Returns NaN if the signal never changes sign.
    """
    valid = ~np.isnan(signal)
    field_axis, signal = field_axis[valid], signal[valid]
    if len(signal) < 2:
        return np.nan
    crossings = np.where(np.diff(np.signbit(signal)))[0]
    if len(crossings) == 0:
        return np.nan
    i = crossings[np.argmax(np.abs(np.diff(signal))[crossings])]
    return field_axis[i] - signal[i] * (field_axis[i + 1] - field_axis[i]) / (signal[i + 1] - signal[i])


def shift_hysteresis(
    ds_up: xr.Dataset, ds_down: xr.Dataset, shift_y: bool = False, shift_x: bool = False, center: float = 0
) -> tuple[xr.Dataset, xr.Dataset, xr.DataArray | float, xr.DataArray | float]:

    y_shift = 0
    x_shift = 0

    if shift_y:
        if shift_x:
            # first shift along y with minmax method first (not super precise, but needed for shifting along x)
            up_min = ds_up["detector_data"].min(dim="field")
            up_max = ds_up["detector_data"].max(dim="field")
            down_min = ds_down["detector_data"].min(dim="field")
            down_max = ds_down["detector_data"].max(dim="field")
            y_shift = (up_max + up_min + down_max + down_min) / 4
            ds_up["detector_data"] -= y_shift
            ds_down["detector_data"] -= y_shift
            # Shift along x by aligning the loop center with the zero-field position ("center",
            # 0 for field sweeps, 90° for rotation magnet sweeps). The loop center is the signed
            # midpoint of the zero crossings of the two branches, determined per detector from
            # the fluence/delay-averaged curves; the shift is then applied to all slices of that
            # detector so delay- or fluence-dependent coercivity changes are preserved.
            field_axis = ds_up["field"].values
            extra_dims = [d for d in ds_up["detector_data"].dims if d not in ("detector", "field")]
            x_shifts = []
            for det in range(ds_up["detector_data"].sizes["detector"]):
                up_curve = ds_up["detector_data"].isel(detector=det).mean(dim=extra_dims).values
                down_curve = ds_down["detector_data"].isel(detector=det).mean(dim=extra_dims).values
                crossing_up = find_zero_crossing(field_axis, up_curve)
                crossing_down = find_zero_crossing(field_axis, down_curve)
                if np.isnan(crossing_up) or np.isnan(crossing_down):
                    print(f"Warning: No zero crossing found for detector {det}, x-shift skipped for this detector.")
                    x_shifts.append(0.0)
                    continue
                x_shift_det = (crossing_up + crossing_down) / 2 - center
                # Shifts of a large fraction of the field range come from noise crossings in
                # channels without a clean hysteresis, not from a real loop offset
                if np.abs(x_shift_det) > 0.25 * (field_axis.max() - field_axis.min()):
                    print(
                        f"Warning: X-shift of {x_shift_det:.1f} for detector {det} exceeds 25% of the field range "
                        "(probably no clean hysteresis in this channel), x-shift skipped for this detector."
                    )
                    x_shifts.append(0.0)
                    continue
                x_shifts.append(x_shift_det)
                # Interpolate the signals back onto the original field axis (edge values are clamped)
                shifted_field = field_axis - x_shifts[-1]
                block_up = ds_up["detector_data"].isel(detector=det)
                field_ax_nr = block_up.get_axis_num("field")

                def interp_back(curve, shifted_field=shifted_field):
                    return np.interp(field_axis, shifted_field, curve)

                up_new = np.apply_along_axis(interp_back, field_ax_nr, block_up.values)
                down_new = np.apply_along_axis(
                    interp_back, field_ax_nr, ds_down["detector_data"].isel(detector=det).values
                )
                ds_up["detector_data"][dict(detector=det)] = up_new
                ds_down["detector_data"][dict(detector=det)] = down_new

            x_shift = xr.DataArray(np.asarray(x_shifts), dims=("detector",), coords={"detector": ds_up["detector"]})
        else:
            # only shift along y. Use the more precise overall mean method for vertical alignment
            y_shift = (ds_up["detector_data"].mean(dim="field") + ds_down["detector_data"].mean(dim="field")) / 2
            ds_up["detector_data"] -= y_shift
            ds_down["detector_data"] -= y_shift
            x_shift = 0
    elif shift_x:
        print(
            "Warning: Shifting along x without shifting along y is not supported! Please also enable shifting along y."
        )
        x_shift = 0
        y_shift = 0
    else:
        x_shift = 0
        y_shift = 0

    return ds_up, ds_down, y_shift, x_shift


def shift_hysteresis_loopwise(
    ds_up: xr.Dataset,
    ds_down: xr.Dataset,
    shift_y: bool = False,
    shift_x: bool = False,
    y_shift: xr.DataArray | float = 0,
    x_shift: xr.DataArray | float = 0,
) -> tuple[xr.Dataset, xr.Dataset]:
    if shift_y:
        ds_up["detector_data"] = ds_up["detector_data"] - y_shift
        ds_down["detector_data"] = ds_down["detector_data"] - y_shift

    if shift_x and isinstance(x_shift, xr.DataArray):
        # Apply the per-detector shifts determined from the averaged data (see shift_hysteresis)
        field_axis = ds_up["field"].values
        for det in range(ds_up["detector_data"].sizes["detector"]):
            shifted_field = field_axis - float(x_shift.isel(detector=det))
            block_up = ds_up["detector_data"].isel(detector=det)
            field_ax_nr = block_up.get_axis_num("field")

            def interp_back(curve, shifted_field=shifted_field):
                return np.interp(field_axis, shifted_field, curve)

            ds_up["detector_data"][dict(detector=det)] = np.apply_along_axis(interp_back, field_ax_nr, block_up.values)
            ds_down["detector_data"][dict(detector=det)] = np.apply_along_axis(
                interp_back, field_ax_nr, ds_down["detector_data"].isel(detector=det).values
            )

    return ds_up, ds_down
