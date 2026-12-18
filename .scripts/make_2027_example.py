"""
Build the small 2027-style CI example proposal from the legacy example files.

Stand-in until real files from trMOKE (>= 3.0.0) and Simple View MOKE (>= 2.0.0) exist. The files follow
"The new convention" of calibration-convention-2027.md: every file is NNNN.nc, calibrations are typed by
scan_parameter, detector_data is (frames, detector), k-scan-type / k-frame-guard are set, and every text
attribute is ASCII (units "mJ/cm2" and "deg", addons as one comma-separated string, FWHM_x_um).
The trMOKE scans also carry what trMOKE 3.0.0 writes for the sweep:

    set_<axis>_values, set_nr_loops   what was entered
    <axis>_values, nr_loops           what was measured: the entered values that appear in the frames
    k-primary:N                       one per swept axis (more than one measured value), the per-frame variable
                                      name; the scan's own axis first, then fluence, field, delay
    field_calibration_scan,           scan ID of the calibration in effect (newest of that type with a lower
    fluence_calibration_scan          number), "" if there is none
    timestamp                         ISO 8601, YYYY-MM-DDTHH:MM:SS

    0000  field_calibration      from 2026_04_PtCo_SL/0010_field_calibration.nc
    0001  fluence_calibration    from 2026_04_PtCo_SL/0010_fluence_calibration.nc
    0002  diode_calibration      detector 1 of 2026_04_PtCo_SL/0010_diode_calibration.nc
    0003  diode_calibration      detector 2 of the same file
    0004  hysteresis             from 2026_04_PtCo_SL/0016.nc
    0005  diode_calibration      detector 1 again (re-measured detector)
    0006  delay                  first two loops of 2026_04_PtCo_SL/0018.nc (rotation magnet)

Run (h5py is only needed here and has no wheels for every Python yet):
    uv run --no-project --python 3.12 --with h5py,netCDF4,xarray .scripts/make_2027_example.py
"""

from datetime import datetime
from pathlib import Path

import numpy as np
import xarray as xr

REPO_ROOT = Path(__file__).resolve().parents[1]
SOURCE = REPO_ROOT / "Examples" / "Remote" / "Data" / "2026_04_PtCo_SL"
PROPOSAL_ID = "2027_01_PtCo_SL"
TARGET = REPO_ROOT / "Examples" / "Remote" / "Data" / PROPOSAL_ID

TRMOKE_VERSION = "3.0.0"
SIMPLE_VIEW_MOKE_VERSION = "2.0.0"
ASCII_UNITS = {"mJ/cm²": "mJ/cm2", "°": "deg", "µm": "um"}
AXES = ("fluence", "field", "delay")  # scan axes, each with <axis>_values and a per-frame variable of that name
OWN_AXIS = {"hysteresis": "field"}  # scan_parameter -> axis it sweeps, where the names differ
CALIBRATIONS = ("field_calibration", "fluence_calibration")


def iso_timestamp(value: str) -> str:
    """Legacy "YYYYMMDD_HHMMSS" (or any ISO string) -> "YYYY-MM-DDTHH:MM:SS"."""
    try:
        stamp = datetime.strptime(value, "%Y%m%d_%H%M%S")
    except ValueError:
        stamp = datetime.fromisoformat(value)
    return stamp.strftime("%Y-%m-%dT%H:%M:%S")


def scalar_or_array(values):
    """One value is written as a number, several as a list (NetCDF stores both as arrays)."""
    values = np.atleast_1d(values)
    return values[0] if values.size == 1 else values


def sweep_attrs(data: xr.Dataset) -> dict:
    """
    set_* = what was entered (legacy files only have it under the measured name), <axis>_values / nr_loops =
    what was measured: the entered values that appear in the frames. The per-frame field is sign-switched, so
    the frames are compared with the entered values instead of taking unique() of the frames.
    """
    attrs = dict(data.attrs)
    new = {}
    entered_loops = attrs.get("set_nr_loops", attrs.get("nr_loops"))
    new["set_nr_loops"] = entered_loops
    new["nr_loops"] = np.int64(len(np.unique(data.loop.values)))
    for axis in AXES:
        entered = attrs.get(f"set_{axis}_values", attrs.get(f"{axis}_values"))
        if entered is None:
            continue
        entered = np.atleast_1d(entered)
        frames = np.unique(data[axis].values[np.isfinite(data[axis].values)])
        new[f"set_{axis}_values"] = scalar_or_array(entered)
        new[f"{axis}_values"] = scalar_or_array(np.unique(entered[np.isclose(entered[:, None], frames).any(axis=1)]))
    return new


def primary_attrs(attrs: dict, scan_parameter: str) -> dict:
    """k-primary:N, one per swept axis (more than one measured value): the scan's own axis first."""
    own = OWN_AXIS.get(scan_parameter, scan_parameter)
    swept = [axis for axis in AXES if np.size(attrs.get(f"{axis}_values", 1)) > 1]
    swept.sort(key=lambda axis: axis != own)  # stable: own axis first, then fluence, field, delay
    return {f"k-primary:{n}": axis for n, axis in enumerate(swept)}


def calibration_links(files: dict) -> None:
    """field_calibration_scan / fluence_calibration_scan on every trMOKE scan: the newest earlier calibration."""
    for scan_id, data in files.items():
        if "loop" not in data:  # calibrations and diode calibrations have no sweep
            continue
        for kind in CALIBRATIONS:
            earlier = [n for n, d in files.items() if n < scan_id and d.attrs["scan_parameter"] == kind]
            data.attrs[f"{kind}_scan"] = max(earlier) if earlier else ""


def convention_attrs(attrs: dict, scan_id: str, scan_parameter: str) -> dict:
    """Attributes of every file: scan_id, scan type, frame guard, ASCII names and units, text lists as one string."""
    new = {}
    for key, value in attrs.items():
        key = key.replace("µm", "um")
        if isinstance(value, str):
            value = ASCII_UNITS.get(value, value)
        elif isinstance(value, (list, tuple)) or (isinstance(value, np.ndarray) and value.dtype.kind in "OUS"):
            value = ",".join(str(v) for v in value)
        new[key] = value
    if "timestamp" in new:
        new["timestamp"] = iso_timestamp(new["timestamp"])
    new.update({"scan_id": scan_id, "scan_parameter": scan_parameter, "k-scan-type": scan_parameter})
    new["k-frame-guard"] = "frames"
    return new


def trmoke_file(source: str, scan_id: str, loops: int | None = None) -> xr.Dataset:
    """A trMOKE scan or calibration in the 2027 layout (frames-first detector_data, version 3.0.0)."""
    data = xr.load_dataset(SOURCE / source)
    if loops is not None:
        data = data.isel(frames=data.loop.values < loops)
        data = data.assign_coords(frames=np.arange(data.sizes["frames"]))
    if "detector_data" in data:
        data["detector_data"] = data.detector_data.transpose("frames", "detector")
    scan_parameter = data.attrs["scan_parameter"]
    attrs = {k: v for k, v in data.attrs.items() if k != "calibration_type"}
    if "loop" in data:
        attrs.update(sweep_attrs(data))
        attrs.update(primary_attrs(attrs, scan_parameter))
    attrs.update({"proposal_name": PROPOSAL_ID, "TRMOKE_version": TRMOKE_VERSION})
    data.attrs = convention_attrs(attrs, scan_id, scan_parameter)
    return data


def diode_file(detector: int, scan_id: str) -> xr.Dataset:
    """One Simple View MOKE diode calibration series as a flat dataset (root attributes + series attributes)."""
    tree = xr.load_datatree(SOURCE / "0010_diode_calibration.nc")
    data = tree[f"detector_{detector}"].to_dataset()
    root = {k: tree.attrs[k] for k in ("program", "version", "setup", "fit_model")}
    root.update({"proposal_id": PROPOSAL_ID, "version": SIMPLE_VIEW_MOKE_VERSION})
    data.attrs = convention_attrs(root | data.attrs, scan_id, "diode_calibration")
    return data


def check(path: Path) -> None:
    """Acceptance test of the convention (h5py view and xarray round trip)."""
    import h5py

    with h5py.File(path) as f:
        for name, value in f.attrs.items():
            assert isinstance(value, np.bytes_) or value.dtype.kind in "iuf", (path.name, name, value)
            if isinstance(value, np.bytes_):
                value.decode("ascii")
        assert f.attrs["k-frame-guard"] == b"frames"
        assert f.attrs["k-scan-type"] == f.attrs["scan_parameter"]
        if "detector_data" in f:
            assert f["detector_data"].shape == (len(f["frames"]), len(f["detector"]))
    data = xr.load_dataset(path)
    assert all(data[v].dims[0] == "frames" for v in data.data_vars if "frames" in data[v].dims)


def main() -> None:
    files = {
        "0000": trmoke_file("0010_field_calibration.nc", "0000"),
        "0001": trmoke_file("0010_fluence_calibration.nc", "0001"),
        "0002": diode_file(1, "0002"),
        "0003": diode_file(2, "0003"),
        "0004": trmoke_file("0016.nc", "0004"),
        "0005": diode_file(1, "0005"),
        "0006": trmoke_file("0018.nc", "0006", loops=2),
    }
    calibration_links(files)
    TARGET.mkdir(parents=True, exist_ok=True)
    for scan_id, data in files.items():
        path = TARGET / f"{scan_id}.nc"
        data.to_netcdf(path)
        check(path)
        print(f"{path.relative_to(REPO_ROOT)}: {data.attrs['scan_parameter']}")


if __name__ == "__main__":
    main()
