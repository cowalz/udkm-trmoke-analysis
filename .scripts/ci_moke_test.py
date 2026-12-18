import os
import shutil
import sys
import tempfile
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
PROPOSAL_ID = "2026_04_PtCo_SL"
PROPOSAL_ID_2027 = "2027_01_PtCo_SL"
RAW_DATA_PATH = REPO_ROOT / "Examples" / "Remote" / "Data"
SPICE_PATH = REPO_ROOT / "Examples" / "Remote" / "Spice"


def main() -> None:
    os.chdir(REPO_ROOT)
    sys.path.insert(0, str(REPO_ROOT))

    from trmoke_analysis.datareduction import LegacyDataProposal

    # Notebook flow without the plotting cells.
    proposal = LegacyDataProposal(
        PROPOSAL_ID,
        str(RAW_DATA_PATH),
        spice_path=str(SPICE_PATH),
        overwrite=True,
    )

    print(proposal.data.r0016)
    print(proposal.data.r0017)
    print(proposal.data.r0018)

    # Calibration files of scan 10: fluence and field are flat datasets, the diode calibration
    # (Simple View MOKE) is a DataTree with one group per detector
    print(proposal.data.f0010)
    print(proposal.data.b0010)
    print(proposal.data.d0010)
    assert set(proposal.data.d0010.children) == {"detector_1", "detector_2", "detector_3"}
    for kind in ("f", "b", "d"):
        assert proposal.proposal_overview.loc[10, kind] == "✓"

    # Calibration quick plots fall back to the most recent calibration at or before the scan
    assert proposal._latest_scan_id(10, "field_calibration") == "0010"
    assert proposal._latest_scan_id("13", "field_calibration") == "0010"
    assert proposal._latest_scan_id(9, "field_calibration") is None

    proposal.spice.seed({"t0": 0})
    proposal.process([16, 17, 18], overwrite=True)

    print(proposal.data.p0016)
    print(proposal.data.p0017)
    print(proposal.data.p0018)

    proposal.spice.update(11, {"t0": 0.5})
    proposal.process([16, 17, 18], overwrite=True)

    print(proposal.data.p0016)
    print(proposal.data.p0017)
    print(proposal.data.p0018)

    # Scan 18 is a rotating-magnet measurement: field pairing must run in rotation mode,
    # while the electromagnet scan 17 keeps the +/- field sign pairing
    assert proposal.data.p0018.attrs["rotation_magnet"] == 1
    assert proposal.data.p0017.attrs["rotation_magnet"] == 0

    test_2027_proposal(proposal)

    print("CI moke test completed successfully.")


def test_2027_proposal(legacy) -> None:
    """The 2027 file convention: calibrations are plain scans, detector_data is frames-first on disk."""
    import matplotlib
    import numpy as np
    import xarray as xr

    from trmoke_analysis.datareduction import DataProposal, LegacyDataProposal
    from trmoke_analysis.recipes.hysteresis import process_hysteresis
    from trmoke_analysis.recipes.moke_pp import process_moke_pp

    matplotlib.use("Agg")  # the calibration quick plots run without a display

    proposal = DataProposal(PROPOSAL_ID_2027, str(RAW_DATA_PATH), spice_path=str(SPICE_PATH), overwrite=True)

    # Every NNNN.nc is a raw scan typed by scan_parameter; only the r/p accessors remain
    assert "p" in proposal.proposal_overview.columns
    assert not {"f", "b", "d"} & set(proposal.proposal_overview.columns)
    assert list(proposal.proposal_overview.scan_parameter) == [
        "field_calibration",
        "fluence_calibration",
        "diode_calibration",
        "diode_calibration",
        "hysteresis",
        "diode_calibration",
        "delay",
    ]
    assert [name for name in dir(proposal.data) if name[0] == "r"] == [f"r{n:04d}" for n in range(7)]
    assert {name[0] for name in dir(proposal.data)} <= {"r", "p"}  # processed files of earlier local runs
    for name in ("f0000", "b0000", "d0002"):
        assert not hasattr(proposal.data, name)

    # Frames-first on disk, (detector, frames) after loading as the recipes expect
    on_disk = xr.load_dataset(RAW_DATA_PATH / PROPOSAL_ID_2027 / "0006.nc")
    assert on_disk.detector_data.dims == ("frames", "detector")
    assert proposal.data.r0006.detector_data.dims == ("detector", "frames")

    # Calibration in effect for scan N: the newest one with a number < N, diode calibrations per detector
    assert proposal.calibration_in_effect(0, "field_calibration") == []
    assert proposal.calibration_in_effect(1, "field_calibration") == ["0000"]
    assert proposal.calibration_in_effect(1, "fluence_calibration") == []
    assert proposal.calibration_in_effect(6, "fluence_calibration") == ["0001"]
    assert proposal.calibration_in_effect(3, "diode_calibration") == ["0002"]
    assert proposal.calibration_in_effect(5, "diode_calibration") == ["0002", "0003"]
    assert proposal.calibration_in_effect(6, "diode_calibration") == ["0005", "0003"]  # detector 1 re-measured
    for scan in (0, 4, 5, 6):
        proposal.plot_field_calibration(scan)
        proposal.plot_fluence_calibration(scan)
        proposal.plot_diode_calibration(scan)

    # Calibrations are processed like any other scan
    proposal.spice.seed({"t0": 0})
    proposal.process(list(range(7)), overwrite=True)
    assert [name for name in dir(proposal.data) if name[0] == "p"] == [f"p{n:04d}" for n in range(7)]
    xr.testing.assert_identical(proposal.data.p0000, proposal.data.r0000)  # pass-through
    diode = proposal.data.r0002
    for key in ("fit_m", "fit_b", "fit_m_err", "fit_b_err", "fit_r_squared", "fit_chi2_red", "fit_n"):
        assert np.isclose(proposal.data.p0002.attrs[key], diode.attrs[key], rtol=1e-12), key

    # The transposed scans process exactly like their legacy (detector, frames) originals
    xr.testing.assert_allclose(
        proposal.data.p0004.drop_attrs(),
        process_hysteresis("hysteresis", legacy.data.r0016, trmoke={"t0": 0.0}).drop_attrs(),
    )
    raw = legacy.data.r0018
    raw = raw.isel(frames=raw.loop.values < 2)
    raw = raw.assign_coords(frames=np.arange(raw.sizes["frames"]))
    xr.testing.assert_allclose(
        proposal.data.p0006.drop_attrs(), process_moke_pp("delay", raw, trmoke={"t0": 0.0}).drop_attrs()
    )

    test_recipes_called_like_nx5d(proposal, legacy)

    # Opening a proposal with the wrong class names the right one; IDs without a year ("Test") are new
    for cls, proposal_id, right in (
        (LegacyDataProposal, PROPOSAL_ID_2027, "DataProposal"),
        (LegacyDataProposal, "Test", "DataProposal"),
        (DataProposal, PROPOSAL_ID, "LegacyDataProposal"),
    ):
        try:
            cls(proposal_id, str(RAW_DATA_PATH))
        except ValueError as error:
            assert f"open it with {right}." in str(error), error
        else:
            raise AssertionError(f"{cls.__name__} opened {proposal_id}")

    # "Test" with new-style files opens with DataProposal
    with tempfile.TemporaryDirectory() as tmp:
        shutil.copytree(RAW_DATA_PATH / PROPOSAL_ID_2027, os.path.join(tmp, "Test"))
        os.chdir(tmp)  # the local cache is created in the working directory
        try:
            assert len(DataProposal("Test", tmp).proposal_overview) == 7
        finally:
            os.chdir(REPO_ROOT)

    # A new-convention proposal must not contain suffix-style calibrations or files of an older program version
    legacy_folder = RAW_DATA_PATH / PROPOSAL_ID
    for proposal_id, files, message in (
        ("2027_02_Suffix", {"0000.nc": "0000.nc", "0000_field_calibration.nc": "0001.nc"}, "suffix-style"),
        ("Test", {"0000.nc": legacy_folder / "0016.nc"}, "TRMOKE_version 2.2.1"),  # a Test folder not emptied
    ):
        with tempfile.TemporaryDirectory() as tmp:
            os.makedirs(os.path.join(tmp, proposal_id))
            for target, source in files.items():
                source = Path(source) if os.path.isabs(source) else RAW_DATA_PATH / PROPOSAL_ID_2027 / source
                shutil.copy(source, os.path.join(tmp, proposal_id, target))
            os.chdir(tmp)  # the local cache is created in the working directory
            try:
                DataProposal(proposal_id, tmp)
            except ValueError as error:
                assert message in str(error), error
            else:
                raise AssertionError(f"DataProposal opened {proposal_id}")
            finally:
                os.chdir(REPO_ROOT)


def test_recipes_called_like_nx5d(proposal, legacy) -> None:
    """nx5d calls recipe(scan_type, data, **spice) with one entry per spice type, e.g. trmoke= and recipes=."""
    import xarray as xr

    from trmoke_analysis import DEFAULT_SPICE
    from trmoke_analysis.datareduction import RECIPE_DICT

    assert set(DEFAULT_SPICE) == {"t0", "sigma", "drift_correct", "shift_hysteresis", "shift_hysteresis_x"}
    nx5d_spice = {"trmoke": dict(DEFAULT_SPICE), "recipes": {}}  # other spice types are ignored

    # Same result as the proposal's own processing (which passes trmoke=<flat dict> only)
    for scan, scan_type in ((4, "hysteresis"), (6, "delay")):
        raw = getattr(proposal.data, f"r{scan:04d}")
        cooked = RECIPE_DICT[scan_type](scan_type, raw, **nx5d_spice)
        xr.testing.assert_allclose(cooked.drop_attrs(), getattr(proposal.data, f"p{scan:04d}").drop_attrs())

    # Parameters come from spice["trmoke"]; missing entries fall back to DEFAULT_SPICE
    raw = legacy.data.r0016
    default = RECIPE_DICT["hysteresis"]("hysteresis", raw, trmoke={}, recipes={})
    full = RECIPE_DICT["hysteresis"]("hysteresis", raw, **nx5d_spice)
    xr.testing.assert_identical(default.drop_attrs(), full.drop_attrs())  # only the recorded spice_* attrs differ
    shifted = RECIPE_DICT["hysteresis"]("hysteresis", raw, trmoke={"shift_hysteresis": True})
    assert shifted.attrs["spice_shift_hysteresis"] and {f"spice_{key}" for key in DEFAULT_SPICE} <= set(shifted.attrs)
    delayed = RECIPE_DICT["delay"]("delay", proposal.data.r0006, trmoke={"t0": 1.0})
    assert not (delayed.delay.values == proposal.data.p0006.delay.values).all()

    # Calibrations take the same call
    xr.testing.assert_identical(
        RECIPE_DICT["field_calibration"]("field_calibration", proposal.data.r0000, **nx5d_spice), proposal.data.r0000
    )
    refit = RECIPE_DICT["diode_calibration"]("diode_calibration", proposal.data.r0002, **nx5d_spice)
    assert refit.attrs["fit_n"] == proposal.data.r0002.attrs["fit_n"]


if __name__ == "__main__":
    main()
