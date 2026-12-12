"""
What changed since the references were made (reference/environment.json, written by make_reference.py).

Only a changed dataset or thread setup fails: either one invalidates every reference. Python, platform and
package changes are what this suite exists to test, so they are only reported (run pytest with -s to see them).
"""
import pytest

from helpers import build_environment, load_reference


@pytest.fixture(scope="module")
def reference():
    return load_reference("environment")


@pytest.fixture(scope="module")
def new():
    return build_environment()


def test_dataset_unchanged(reference, new):
    assert new["dataset_sha256"] == reference["dataset_sha256"], \
        "example dataset changed: every reference is invalid, rerun make_reference.py in the trusted environment"


def test_thread_settings_unchanged(reference, new):
    assert new["threads"] == reference["threads"], f"{new['threads']} vs reference {reference['threads']}"


def test_report_changes(reference, new):
    """Never fails: prints what differs from the reference environment."""
    lines = []
    for key in ("python", "implementation", "platform", "machine", "processor", "cpu_count", "numpy_blas"):
        if new[key] != reference[key]:
            lines.append(f"{key}: {reference[key]} -> {new[key]}")

    old, cur = reference["packages"], new["packages"]
    for name in sorted(set(old) | set(cur)):
        if old.get(name) != cur.get(name):
            lines.append(f"  {name}: {old.get(name, '(none)')} -> {cur.get(name, '(none)')}")
    if lines:
        print(f"\nChanged since the references were made (modules written then: "
              f"{', '.join(reference.get('modules_written', []))}):\n" + "\n".join(lines))
    else:
        print("\nEnvironment identical to the reference environment")