"""Run fsl_mrsi with a chosen starting point for every voxel fit.

FSL-MRS starts all voxels from the fit of the grid mean. When that single fit lands in a wrong
minimum, every voxel inherits it. This wrapper is executed by the FSL-MRS Python with the
fsl_mrsi arguments, preceded by the strategy. It replaces functions in memory only; the
FSL-MRS installation is unchanged. "grid_mean" is plain fsl_mrsi and does not use this file.
"""

import math
import sys

STARTS = ("grid_mean", "own", "neighbour")
# This file relies on undocumented FSL-MRS functions: add a version only after running the
# installed-interface test and comparing a real fit with it.
TESTED_FSL_MRS = ("3.0.2",)
INTERFACE = {
    "runvoxel": ["mrs_in", "args", "Fitargs", "echotime", "repetition_time"],
    "_slow_fit_logs_from_results": ["results"],
    "_get_concentration_or_nan": ["result", "scaling", "metab"],
}
_NEIGHBOUR = (
    "Every voxel is then refitted once from the first-pass solution of its best-fitted neighbour: among the up to "
    "eight fitted in-plane neighbours, the one with the lowest relative fit error (mean squared residual divided by "
    "the mean squared fitted metabolite signal, baseline excluded, in the fit window). The second pass uses "
    "first-pass solutions only, so neither voxel order nor the number of workers matters."
)
_FIRST_PASS = (
    "Each voxel is fitted from the grid-mean fit and from its own FSL-MRS initialisation; the lower fit error (mean "
    "squared residual in the fit window) is kept. "
)
RULES = {
    "own": "Each voxel is fitted from its own FSL-MRS initialisation.",
    "neighbour": _FIRST_PASS + _NEIGHBOUR + " That refit is kept; a voxel without a usable neighbour keeps its first-pass fit.",
    "best_of_three": _FIRST_PASS + _NEIGHBOUR + " The lowest fit error of the three fits is kept, never the lowest CRLB; ties keep the earlier start.",
}


def _usable(error):
    return error is not None and math.isfinite(error)


def select_start(errors):
    """Return the start with the lowest fit error; ties and unusable errors keep the earlier start."""
    selected = STARTS[0]
    for start in STARTS[1:]:
        error, best = errors.get(start), errors.get(selected)
        if _usable(error) and (not _usable(best) or error < best * (1 - 1e-6)):
            selected = start
    return selected


def best_neighbour(index, relative_errors):
    """Return the in-plane neighbour with the lowest relative fit error, or None."""
    i, j, *rest = index
    around = [(i + di, j + dj, *rest) for di in (-1, 0, 1) for dj in (-1, 0, 1) if di or dj]
    usable = [(relative_errors[voxel], voxel) for voxel in around if _usable(relative_errors.get(voxel))]
    return min(usable)[1] if usable else None


def interface_problems(version, cli, voxel_list, fit_model):
    """List the reasons why this FSL-MRS cannot be used safely; empty when it can."""
    import inspect

    problems = []
    if version not in TESTED_FSL_MRS:
        problems.append(f"FSL-MRS {version} is not a tested version ({', '.join(TESTED_FSL_MRS)})")
    for name, expected in INTERFACE.items():
        function = getattr(cli, name, None)
        found = list(inspect.signature(function).parameters) if callable(function) else None
        if found != expected:
            problems.append(f"fsl_mrsi.{name} has parameters {found}, expected {expected}")
    main_code = getattr(getattr(cli, "main", None), "__code__", None)
    codes, called = [main_code] if main_code else [], set()
    while codes:
        code = codes.pop()
        called.update(code.co_names)
        codes.extend(item for item in code.co_consts if inspect.iscode(item))
    for name in ("runvoxel", "_slow_fit_logs_from_results"):
        if name not in called:
            problems.append(f"fsl_mrsi.main no longer uses {name}")
    if "__iter__" not in vars(voxel_list):
        problems.append("MRSI no longer defines __iter__")
    missing = {"x0", "capture_minimize_output"} - set(inspect.signature(fit_model).parameters)
    if missing:
        problems.append(f"fit_FSLModel no longer accepts {', '.join(sorted(missing))}")
    return problems


def check_installed():
    """Stop with an explanation unless the running FSL-MRS is one this file was tested with."""
    try:
        import fsl_mrs
        import fsl_mrs.scripts.fsl_mrsi as cli
        from fsl_mrs.core.mrsi import MRSI
        from fsl_mrs.utils.fitting import fit_FSLModel
        from fsl_mrs.utils.misc import FIDToSpec  # noqa: F401
    except ImportError as exc:
        problems = [f"its interface could not be imported ({exc})"]
    else:
        problems = interface_problems(fsl_mrs.__version__, cli, MRSI, fit_FSLModel)
    if problems:
        sys.exit("fit.start other than grid_mean cannot run with this FSL-MRS: " + "; ".join(problems)
                 + ". Use fit.start: grid_mean, or install a tested version.")


def main(strategy):
    check_installed()
    import csv
    import json
    import os

    import fsl_mrs.scripts.fsl_mrsi as cli
    import nibabel as nib
    import numpy as np
    from fsl_mrs.core.mrsi import MRSI
    from fsl_mrs.utils.misc import FIDToSpec

    fit_once = cli.runvoxel
    collect = cli._slow_fit_logs_from_results
    iterate = MRSI.__iter__
    voxels, common, collected = {}, {}, []
    first_pass = ("own",) if strategy == "own" else ("grid_mean", "own")

    def ratios(result):
        return {name: float(np.squeeze(cli._get_concentration_or_nan(result, "internal", name))) for name in result.metabs}

    def relative_error(result, mrs):
        window = mrs.axes.ppmShiftIndices(result.ppmlim)
        signal = float(np.mean(np.abs(FIDToSpec(result.pred - result.baseline)[window]) ** 2))
        return float(result.mse) / signal if signal > 0 else math.inf

    def attempt(mrs_in, x0, args, options, echotime, repetition_time):
        options = {key: value for key, value in options.items() if key != "x0"}
        if x0 is not None:
            options["x0"] = x0
        try:
            return fit_once(mrs_in, args, options, echotime, repetition_time)[0], None
        except Exception as exc:
            return None, exc

    def runvoxel(mrs_in, args, Fitargs, echotime, repetition_time):
        fits, problem = {}, None
        for start, x0 in (("grid_mean", Fitargs["x0"]), ("own", None)):
            if start not in first_pass:
                continue
            fit, exc = attempt(mrs_in, x0, args, Fitargs, echotime, repetition_time)
            problem = problem or exc
            if fit is not None:
                fits[start] = fit
        if not fits:
            raise problem
        errors = {start: float(fit.mse) for start, fit in fits.items()}
        result = fits[select_start(errors)]
        result.start_record = {"errors": errors, "ratios": {start: ratios(fit) for start, fit in fits.items()},
                               "relative": relative_error(result, mrs_in[0])}
        return result, mrs_in[1]

    def run_first(mrs_in, args, Fitargs, echotime, repetition_time):
        """Fit the grid mean unchanged, and keep the shared options for the second pass."""
        common.update(args=args, options={**Fitargs, "capture_minimize_output": True},
                      echotime=echotime, repetition_time=repetition_time)
        cli.runvoxel = runvoxel
        return fit_once(mrs_in, args, Fitargs, echotime, repetition_time)

    def remember(self):
        for item in iterate(self):
            voxels[item[1]] = item
            yield item

    def refit(task):
        mrs_in, x0, settings = task
        fit, _ = attempt(mrs_in, x0, **settings)
        return fit, None if fit is None else ratios(fit), None if fit is None else relative_error(fit, mrs_in[0])

    def run_all(tasks):
        try:
            from distributed import default_client
            client = default_client()
        except (ImportError, ValueError):
            return [refit(task) for task in tasks]
        done = []
        for begin in range(0, len(tasks), 64):
            done.extend(client.gather(client.map(refit, tasks[begin:begin + 64], pure=False)))
        return done

    def second_pass(results):
        if strategy == "own":
            collected.extend((index, {**result.start_record, "selected": "own", "neighbour": None}) for result, index in results)
            return collect(results)
        relative = {index: result.start_record["relative"] for result, index in results}
        first = {index: result for result, index in results}
        sources = [best_neighbour(index, relative) for _, index in results]
        chosen = [n for n, source in enumerate(sources) if source is not None]
        tasks = [(voxels[results[n][1]], first[sources[n]].params, common) for n in chosen]
        refits = dict(zip(chosen, run_all(tasks)))
        for n, (result, index) in enumerate(list(results)):
            record = result.start_record
            record["neighbour"] = sources[n]
            fit, values, value = refits.get(n, (None, None, None))
            if fit is not None:
                record["errors"]["neighbour"] = float(fit.mse)
                record["ratios"]["neighbour"] = values
            record["selected"] = select_start(record["errors"])
            if strategy == "neighbour" and _usable(record["errors"].get("neighbour")):
                record["selected"] = "neighbour"
            if record["selected"] == "neighbour":
                record["relative"] = value
                results[n] = (fit, index)
            collected.append((index, record))
        return collect(results)

    MRSI.__iter__ = remember
    cli.runvoxel = run_first
    cli._slow_fit_logs_from_results = second_pass
    sys.argv[0] = "fsl_mrsi"
    cli.main()

    output = sys.argv[sys.argv.index("--output") + 1]
    reference = nib.load(os.path.join(output, "qc", "fit_failed.nii.gz"))
    maps = {name: np.full(reference.shape, np.nan) for name in
            ("selected_start", "fit_error_relative", *(f"fit_error_{start}_start" for start in STARTS))}
    names = sorted({name for _, record in collected for values in record["ratios"].values() for name in values})
    with open(os.path.join(output, "misc", "start_selection.tsv"), "w", newline="") as stream:
        writer = csv.writer(stream, delimiter="\t")
        writer.writerow(["i", "j", "k", "selected_start", "neighbour_used", *(f"fit_error_{start}_start" for start in STARTS),
                         "fit_error_relative", *(f"internal_ratio_{start}_start_{name}" for name in names for start in STARTS)])
        for index, record in collected:
            errors = [record["errors"].get(start, math.nan) for start in STARTS]
            maps["selected_start"][index] = STARTS.index(record["selected"])
            maps["fit_error_relative"][index] = record["relative"]
            for start, error in zip(STARTS, errors):
                maps[f"fit_error_{start}_start"][index] = error
            writer.writerow([*index, record["selected"], ",".join(map(str, record["neighbour"] or ())), *errors, record["relative"],
                             *(record["ratios"].get(start, {}).get(name, "") for name in names for start in STARTS)])
    with open(os.path.join(output, "misc", "start_selection.json"), "w") as stream:
        json.dump({"strategy": strategy, "rule": RULES[strategy], "selected_start_codes": dict(enumerate(STARTS))}, stream, indent=2)
    for name, values in maps.items():
        nib.save(nib.Nifti1Image(values, reference.affine), os.path.join(output, "misc", f"{name}.nii.gz"))


if __name__ == "__main__":
    if sys.argv[1:] == ["--check"]:
        check_installed()
    else:
        main(sys.argv.pop(1))
