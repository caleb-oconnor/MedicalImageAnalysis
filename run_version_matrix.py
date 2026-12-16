"""
Run the medicalimageanalysis regression tests across Python versions and
dependency resolutions.

Resolutions:
    reference   exact pins from requirements-reference.txt (the environment the test
                references were built in); should always pass, so a failure here means a
                flaky test, not a version change
    lowest      every direct dependency at its lower bound in requirements.txt
    highest     every dependency at the newest version allowed by requirements.txt

ANTs modes (antspyx is an optional extra that caps numpy and scipy):
    with_ants   antspyx installed in the same resolve, so its numpy / scipy caps apply
    no_ants     antspyx left out, so numpy / scipy go as high as everything else allows;
                the 'ants' registration tests show as skipped

For each combination it:
    1. builds a fresh virtual environment with uv
    2. installs the requirements (wheels only, so a missing wheel fails fast)
    3. installs the package itself in editable mode without deps
    4. saves `pip freeze` of the environment
    5. runs pytest and saves the full output

Results go to RESULTS_DIR, one folder per combination, plus summary.txt.

Requires uv:  py -3.11 -m pip install uv
"""

import datetime
import os
import shutil
import subprocess
import sys


def check_uv():
    uv_path = shutil.which("uv")
    if uv_path is None:
        print("uv not found. Install it with:  py -3.11 -m pip install uv")
        sys.exit(1)
    return uv_path


def run_command(command, log_file, cwd):
    with open(log_file, "a", encoding="utf-8", newline="\r\n") as log:
        log.write("\n> " + " ".join(command) + "\n\n")
        log.flush()
        result = subprocess.run(command, cwd=cwd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                text=True, encoding="utf-8", errors="replace")
        log.write(result.stdout)
    return result.returncode


def last_log_line(log_file):
    """Last non-empty line of a log, so the summary shows the actual error."""
    if not os.path.isfile(log_file):
        return ""
    with open(log_file, "r", encoding="utf-8", errors="replace") as f:
        lines = [line.strip() for line in f if line.strip()]
    return lines[-1] if lines else ""


def venv_python(venv_dir):
    if os.name == "nt":
        return os.path.join(venv_dir, "Scripts", "python.exe")
    return os.path.join(venv_dir, "bin", "python")


def combinations(python_versions, resolutions, ants_modes, reference_python):
    """(python_version, resolution, ants_mode) to run. The reference pins are made for one Python and
    always include antspyx, so 'reference' runs only on reference_python and only with_ants."""
    out = []
    for python_version in python_versions:
        for resolution in resolutions:
            if resolution == "reference":
                if python_version == reference_python:
                    out.append((python_version, resolution, "with_ants"))
                continue
            for ants_mode in ants_modes:
                out.append((python_version, resolution, ants_mode))
    return out


def install_command(uv_path, python_exe, repo_dir, requirements_file, reference_requirements_file, resolution,
                    ants_mode, ants_requirement, only_binary):
    """One uv install, so the resolver sees antspyx's numpy / scipy caps together with everything else."""
    if resolution == "reference":
        command = [uv_path, "pip", "install", "--python", python_exe, "-r", reference_requirements_file]
    else:
        command = [uv_path, "pip", "install", "--python", python_exe, "-r", requirements_file]
        if ants_mode == "with_ants":
            command.append(ants_requirement)
        if resolution == "lowest":
            command += ["--resolution", "lowest-direct"]
    if only_binary:
        command += ["--only-binary", ":all:"]
    return command


def run_combination(uv_path, repo_dir, requirements_file, reference_requirements_file, tests_dir, envs_dir,
                    results_dir, python_version, resolution, ants_mode, ants_requirement, only_binary, dev_mode,
                    pytest_extra_args, min_free_gb, keep_envs):
    name = "py" + python_version.replace(".", "") + "-" + resolution + "-" + ants_mode
    venv_dir = os.path.join(envs_dir, name)
    out_dir = os.path.join(results_dir, name)
    os.makedirs(out_dir, exist_ok=True)

    install_log = os.path.join(out_dir, "install_log.txt")
    pytest_log = os.path.join(out_dir, "pytest_log.txt")
    freeze_file = os.path.join(out_dir, "freeze.txt")

    print("[" + name + "] creating environment")
    if os.path.isdir(venv_dir):
        try:
            shutil.rmtree(venv_dir)
        except OSError as error:                  # e.g. a file still open in another terminal, or antivirus
            return name, "FAILED: could not delete the old environment: " + str(error)

    free_gb = shutil.disk_usage(envs_dir).free / 1e9
    if free_gb < min_free_gb:
        return name, "FAILED: only " + format(free_gb, ".1f") + " GB free on the disk (need " + str(min_free_gb) + ")"

    code = run_command([uv_path, "venv", venv_dir, "--python", python_version, "--seed"],
                       install_log, repo_dir)
    if code != 0:
        return name, "FAILED: could not create venv: " + last_log_line(install_log)

    python_exe = venv_python(venv_dir)

    print("[" + name + "] installing requirements (" + resolution + ", " + ants_mode + ")")
    command = install_command(uv_path=uv_path,
                              python_exe=python_exe,
                              repo_dir=repo_dir,
                              requirements_file=requirements_file,
                              reference_requirements_file=reference_requirements_file,
                              resolution=resolution,
                              ants_mode=ants_mode,
                              ants_requirement=ants_requirement,
                              only_binary=only_binary)
    code = run_command(command, install_log, repo_dir)
    if code != 0:
        return name, "FAILED: requirements install: " + last_log_line(install_log)

    print("[" + name + "] installing package (editable, no deps)")
    code = run_command([uv_path, "pip", "install", "--python", python_exe, "--no-deps", "-e", repo_dir],
                       install_log, repo_dir)
    if code != 0:
        return name, "FAILED: package install: " + last_log_line(install_log)

    if resolution != "reference":                        # requirements-reference.txt already pins pytest
        code = run_command([uv_path, "pip", "install", "--python", python_exe, "pytest"],
                           install_log, repo_dir)
        if code != 0:
            return name, "FAILED: pytest install: " + last_log_line(install_log)

    freeze = subprocess.run([uv_path, "pip", "freeze", "--python", python_exe], cwd=repo_dir,
                            stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    with open(freeze_file, "w", encoding="utf-8", newline="\r\n") as f:
        f.write(freeze.stdout)

    print("[" + name + "] running tests")
    pytest_command = [python_exe]
    if dev_mode:
        pytest_command += ["-X", "dev"]
    pytest_command += ["-m", "pytest", tests_dir, "-p", "no:cacheprovider"] + pytest_extra_args
    code = run_command(pytest_command, pytest_log, repo_dir)

    last_line = ""
    with open(pytest_log, "r", encoding="utf-8") as f:
        lines = [line.strip() for line in f if line.strip()]
        if lines:
            last_line = lines[-1]

    if not keep_envs:                             # each environment is several GB; free the space for the next one
        shutil.rmtree(venv_dir, ignore_errors=True)

    if code == 0:
        return name, "PASSED  " + last_line
    return name, "FAILED  " + last_line


def main(repo_dir, requirements_file, reference_requirements_file, tests_dir, envs_dir, results_dir, python_versions,
         resolutions, ants_modes, reference_python, ants_requirement, only_binary, dev_mode, pytest_extra_args,
         min_free_gb, keep_envs, uv_link_mode):
    uv_path = check_uv()

    # uv hard-links packages from its cache by default. That fails when the cache and the environments are on
    # different drives (or a network share), or when antivirus blocks it; 'copy' always works, a little slower.
    # Every uv call below inherits this.
    if uv_link_mode:
        os.environ["UV_LINK_MODE"] = uv_link_mode

    stamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    results_dir = os.path.join(results_dir, stamp)
    os.makedirs(results_dir, exist_ok=True)
    os.makedirs(envs_dir, exist_ok=True)

    todo = combinations(python_versions, resolutions, ants_modes, reference_python)
    print(str(len(todo)) + " combinations: " + ", ".join(p + "/" + r + "/" + a for p, r, a in todo) + "\n")

    summary = []
    for python_version, resolution, ants_mode in todo:
        name, status = run_combination(uv_path=uv_path,
                                       repo_dir=repo_dir,
                                       requirements_file=requirements_file,
                                       reference_requirements_file=reference_requirements_file,
                                       tests_dir=tests_dir,
                                       envs_dir=envs_dir,
                                       results_dir=results_dir,
                                       python_version=python_version,
                                       resolution=resolution,
                                       ants_mode=ants_mode,
                                       ants_requirement=ants_requirement,
                                       only_binary=only_binary,
                                       dev_mode=dev_mode,
                                       pytest_extra_args=pytest_extra_args,
                                       min_free_gb=min_free_gb,
                                       keep_envs=keep_envs)
        print("[" + name + "] " + status)
        summary.append(name.ljust(32) + status)

    summary_file = os.path.join(results_dir, "summary.txt")
    with open(summary_file, "w", encoding="utf-8", newline="\r\n") as f:
        f.write("\n".join(summary) + "\n")

    print("\n===== SUMMARY =====")
    for line in summary:
        print(line)
    print("\nResults: " + results_dir)


if __name__ == "__main__":
    # Repo root = the folder this script lives in, so no personal paths are committed
    repo = os.path.dirname(os.path.abspath(__file__))

    main(repo_dir=repo,
         requirements_file=os.path.join(repo, "requirements.txt"),
         reference_requirements_file=os.path.join(repo, "requirements-reference.txt"),
         tests_dir=os.path.join(repo, "tests"),
         # Environments go outside the repo: OneDrive (and similar sync folders) blocks uv's hard links, locks
         # files mid-install and would upload several GB per environment. LOCALAPPDATA is never synced.
         envs_dir=os.path.join(os.environ.get("LOCALAPPDATA", os.path.expanduser("~")), "medicalimageanalysis_test_envs"),
         results_dir=os.path.join(repo, "test_results"),
         python_versions=["3.13"],
         resolutions=["lowest"],
         ants_modes=["with_ants"],
         reference_python="3.11",                    # the Python the reference pins were made for
         ants_requirement="antspyx>=0.6.3",          # same as the 'ants' extra in pyproject.toml
         only_binary=True,
         dev_mode=True,
         pytest_extra_args=["-W", "default", "-rfE", "tests/test_mesh_volume.py"],
         min_free_gb=10,                             # skip a combination if the disk has less free space than this
         keep_envs=False,                            # True keeps every environment (several GB each) for debugging
         uv_link_mode="copy")                        # "copy" works across drives; None = uv's default (hardlink)