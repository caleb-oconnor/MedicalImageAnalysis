"""
Writes the reference files in tests/reference/ from the current environment.

Run this only in the environment you trust (right now: the pinned Python 3.11 setup).
Each module is computed twice first; if the two runs differ, nothing is written for
that module, because a reference that changes between identical runs is useless.

A module that lists DEPENDS_ON (reference names it reads, e.g. test_deformable reads 'rigid') is only
written if those references were written in this same run, so it can never be built on a stale file.

reference/environment.json is written last: Python, platform, packages, threads, dataset hash, and
which modules were written in this run.
"""
import inspect

from helpers import (REFERENCE_DIR, build_environment, find_differences, load_dataset, load_reference, pin_threads,
                     quiet_vtk, save_arrays, save_reference)

pin_threads()                                  # before anything imports SimpleITK / ANTsPy
quiet_vtk()

# Environment keys that must match for references from different runs to be mixed
SAME_ENVIRONMENT_KEYS = ["python", "platform", "machine", "numpy_blas", "threads", "dataset_sha256", "packages"]


def _split(result):
    """build_reference returns either a summary dict, or (summary dict, {name: ndarray})."""
    if isinstance(result, tuple):
        return result
    return result, {}


def _comparison_tests(module):
    """The module's test functions that compare a reference against a new result: test_x(reference, new)."""
    return [function for name, function in inspect.getmembers(module, inspect.isfunction)
            if name.startswith("test_") and list(inspect.signature(function).parameters) == ["reference", "new"]]


def _failures_against_each_other(module, first, second):
    """Run the module's comparison tests with run 1 as the reference and run 2 as the new result."""
    failures = []
    for test in _comparison_tests(module):
        try:
            test(first, second)
        except AssertionError as error:
            failures.append(f"{test.__name__}: {str(error).strip()}")
    return failures


def write_module_reference(module, images, check_repeatable, written):
    """Write one module's reference. Returns True if written."""
    missing = [name for name in getattr(module, "DEPENDS_ON", []) if name not in written]
    if missing:
        print(f"[{module.REFERENCE_NAME}] NOT written: depends on {missing}, which were not written in this run")
        return False

    first_result = module.build_reference(images)
    first, first_arrays = _split(first_result)
    if check_repeatable and hasattr(module, "leave_one_out_failures"):
        # The module stores several runs and measures its own noise (e.g. PyTetWild): check each run against the
        # range of the others instead of building twice
        failures = module.leave_one_out_failures(first_result)
        if failures:
            print(f"[{module.REFERENCE_NAME}] NOT written: runs fall outside the range of the other runs:")
            for f in failures[:10]:
                print("   ", f)
            return False
        print(f"[{module.REFERENCE_NAME}] every run falls within the range of the other runs")
    elif check_repeatable:
        second_result = module.build_reference(images)
        second, second_arrays = _split(second_result)
        diffs = find_differences(first, second) + find_differences(first_arrays, second_arrays)
        if diffs and getattr(module, "REPEAT_WITHIN_TOLERANCE", False):
            # Not bit-repeatable (e.g. PyTetWild): accept if the two runs pass the module's own tests against each other
            failures = _failures_against_each_other(module, first_result, second_result)
            if failures:
                print(f"[{module.REFERENCE_NAME}] NOT written: two identical runs fail the module's own tests:")
                for f in failures[:10]:
                    print("   ", f)
                return False
            print(f"[{module.REFERENCE_NAME}] {len(diffs)} values differ between runs, all within test tolerances")
        elif diffs:
            print(f"[{module.REFERENCE_NAME}] NOT written: {len(diffs)} values differ between two runs, e.g.:")
            for d in diffs[:10]:
                print("   ", d)
            return False
    path = save_reference(module.REFERENCE_NAME, first)
    print(f"[{module.REFERENCE_NAME}] wrote {path}")
    if first_arrays:
        path = save_arrays(module.REFERENCE_NAME, first_arrays)
        print(f"[{module.REFERENCE_NAME}] wrote {path}")
    if hasattr(module, "clear_checkpoints"):          # e.g. test_mesh_volume saves each slow run as it finishes
        module.clear_checkpoints()
    return True


def write_environment(written, partial):
    """Write environment.json. A partial run merges into the existing file, but only if nothing changed."""
    if not written:
        print("[environment] not written: no reference was written in this run")
        return
    environment = build_environment()
    if partial and (REFERENCE_DIR / "environment.json").exists():
        previous = load_reference("environment")
        changed = [key for key in SAME_ENVIRONMENT_KEYS if previous.get(key) != environment[key]]
        if changed:
            print(f"[environment] NOT written: environment changed since the other references were made ({changed}). "
                  f"Rebuild every module in one environment instead.")
            return
        written = sorted(set(previous.get("modules_written", [])) | set(written))
    environment["modules_written"] = written
    print(f"[environment] wrote {save_reference('environment', environment)}")


if __name__ == "__main__":
    import test_deformable
    import test_image
    import test_mesh_surface
    import test_mesh_volume
    import test_read
    import test_rigid
    import test_roi

    # Order matters: test_deformable reads the rigid matrix written by test_rigid
    modules = [test_read, test_image, test_roi, test_rigid, test_deformable, test_mesh_surface, test_mesh_volume]
    check_repeatable = True

    # Rerun only these references (e.g. ["mesh_volume"]); empty = all. 'deformable' also needs 'rigid' in the list.
    only = []

    if only:
        modules = [module for module in modules if module.REFERENCE_NAME in only]
    images = load_dataset()
    written = []
    for module in modules:
        if write_module_reference(module, images, check_repeatable, written):
            written.append(module.REFERENCE_NAME)

    write_environment(written, partial=bool(only))
    skipped = [module.REFERENCE_NAME for module in modules if module.REFERENCE_NAME not in written]
    if skipped:
        print(f"NOT written in this run: {skipped} (their old reference files, if any, are still on disk)")