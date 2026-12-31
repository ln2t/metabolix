# Input preparation and starting points

## Sign alternation (`processing.sign_alternation`: `off`, `on`)

A spatial reconstruction written `fftshift(fft(x))`, without the `ifftshift` that should come
first, multiplies voxel *n* by (-1)^n along every axis of even length. Magnitudes look normal,
but neighbouring spectra have opposite signs. FSL-MRS starts all voxel fits from the fit of the
grid mean, and that mean then largely cancels. spec2nii GE MRSI conversions can show this.

- `off` (default): the data are not changed. Metabolix measures the correlation between adjacent
  voxels and adds a report warning when it is below -0.25 along an axis. With a `coil_reference`,
  no warning is given: a reference from the same reconstruction cancels the alternation.
- `on`: signs are restored along every axis with more than one voxel. Rectangular grids are fine.
  The run stops if an axis has an odd length (the artefact is then a phase ramp, not a sign), if
  the data already agree in sign along an axis, or if a `coil_reference` is configured.

The decision and correlations are in the manifest under `input_preparation`. Test one input with
`off` first, and use `on` only if the warning appears. Data from another converter or vendor
normally do not need it. If the converter is corrected later, `on` stops instead of
recreating the artefact.

## Signal scale (`processing.signal_scale`: `auto`, `off`, a factor)

FSL-MRS writes map values above 1e10 as zero, so inputs in large vendor units silently lose their
strongest voxels. `auto` multiplies the whole input by one power of two that brings its largest
magnitude into [1, 2). This does not round floating-point data. The factor is recorded as
`signal_scale_factor`. Published raw amplitude maps and tables are divided by it, so they stay in
input units; native FSL-MRS files under `processing/` are not. Ratios, CRLB, SNR and linewidths
do not depend on it. `off` processes the input as it is.

## Fit start (`fit.start`)

| Value | Behaviour |
|---|---|
| `grid_mean` (default) | Plain `fsl_mrsi`: every voxel starts from the grid-mean fit. |
| `own` | Every voxel starts from its own FSL-MRS initialisation. |
| `neighbour` | First pass from the better of `grid_mean` and `own`, then a refit from the best-fitted of the 8 in-plane neighbours. The refit is kept. |
| `best_of_three` | The same three fits; the lowest fit error is kept. |

The fit error is the mean squared residual in the fit window, never the CRLB. Data, basis and
model are the same for the three fits. Ties keep the earlier start. Results do not depend on
voxel order or on the number of workers. `neighbour` alone is mainly useful for comparisons.
Expect more computing time than `grid_mean`, with up to three fits per voxel.

`misc/start_selection.tsv` in each native fit folder lists, for every voxel, the retained start,
the neighbour, the error of every start and the resulting ratios. The voxel QC table has
`selected_start` (0 grid mean, 1 own, 2 neighbour), `fit_error_*_start` and
`fit_error_relative`.

These options replace functions of `fsl_mrsi` in memory, without modifying FSL-MRS. They are
refused unless the FSL-MRS version is in `TESTED_FSL_MRS` (`metabolix/multi_start_fit.py`) and its
interface matches. They require Newton; `algorithm: MH` is refused.
