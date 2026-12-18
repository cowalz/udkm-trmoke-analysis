# Spice overview
Spices represent metadata or parameters for the data evaluation that usually need manual adjustment in an iterative 
project. A common example in pump-probe experiments is the time-zero (t0) which is usually manually set to either the
beginning or the largest slope of the experimental signal.

## Using spice

Spice needs to be added to a proposal object as an attribute. Creating a new spice is called "seeding":
```python
init_spice = {'t0': 0}
DataProposal.spice.seed(init_spice)
```
The interface to spice is via dictionary structures. Seeding sets a new default value for any given spice for the entire proposal.
Usually, these spice parameters are modied throughout the propsal if for example the measurement geometry changes.
This is reflected in the data processing by "updating" the spice at a specific anchor point.
This anchor point is simply the scan ID (i.e. 0042) at which the spice parameter(s) have changed.
```python
DataProposal.spice.update(42, {'t0': 10})
```
In this example, time-zero is shifted by 10ps for all scans with a number >= 42.
Only expliciitly specified spice parameters are updated.
Spices can be updated multiple times at different anchor points.
To keep track of all the spice parameters and their updates, we can simply call the spice attribute of the proposal object to gat an overview table when and which spice parameters are updated:
```python
print(DataProposal.spice)
```
**Spice  |  1 parameters  |  16 scans  |  2 explicit entries**

| scan_id | t0 |
|---------|----|
| 0       | 0  |
| 42      | 10 |

## Remote spice repository

Spice data is automatically synchronized to a remote spice repository to keep a global and public record of the used parameters to help share data with others.
The `autofetch_spice` option when creating the proposal object can be used to automatically fetch the latest spice data from the remote repository.
Whenever a scan is processed, the current spice will be uploaded to the remote repository.

## Default spice

`DEFAULT_SPICE` (`from trmoke_analysis import DEFAULT_SPICE`, defined in `trmoke_analysis/recipes/helpers.py`) is the one
place that lists every parameter the recipes read, with its default:

```python
DEFAULT_SPICE = {"t0": 0, "sigma": -1, "drift_correct": False, "shift_hysteresis": False, "shift_hysteresis_x": False}
```

A recipe uses the default for every parameter that is missing from the spice it is called with, so seeding
only the parameters you want to change (e.g. `{'t0': 0}`) is enough. Add new parameters to `DEFAULT_SPICE` and to the table below.

## Calling a recipe

Every recipe in `RECIPE_DICT` is called as `recipe(scan_type, data, **spice)` (the nx5d convention), where `**spice` has
one entry per spice type. The recipes read their parameters from the `trmoke` entry and ignore other spice types:

```python
RECIPE_DICT["hysteresis"]("hysteresis", data, trmoke={"t0": 0, "shift_hysteresis": True}, recipes={})
```

A proposal does this for you: it passes the flat dictionary of `proposal.spice.get(scan_id)` as `trmoke=`. The processed
file records all effective `trmoke` parameters (defaults included) as `spice_<name>` attributes.

## Overview Table

This overview table is meant to provide a quick reference for the different spices available and to which recipe they
can apply. The defaults are those of `DEFAULT_SPICE`.

| Spice name | Description | Recipe(s) | Values |
|------------|-------------|-----------|--------|
| `t0` | Time-zero for time axis, usually set to the beginning or largest slope of the signal | moke_pp, hysteresis | float (default: 0) |
| `sigma` | Sigma value for sigma-clipping during averaging, higher values lead to more aggressive clipping of outliers | moke_pp, hysteresis | float > 0 (default: -1, no clipping) |
| `drift_correct` | Whether to apply drift correction to the signal, which can help remove slow drifts in the data | hysteresis | bool (default: False) |
| `shift_hysteresis` | Whether to shift the hysteresis loops along the y-axis (along the magnetization axis) | hysteresis | bool (default: False) |
| `shift_hysteresis_x` | Whether to shift the hysteresis loops along the x-axis (along the field axis) so the loop center (signed midpoint of the two branch zero crossings) sits at zero field (90° for rotation magnet scans). Applied per detector; channels without a clean hysteresis are skipped with a warning. Requires `shift_hysteresis` == True | hysteresis | bool (default: False) |
