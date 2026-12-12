import pytest

from helpers import load_dataset, pin_threads, quiet_vtk

pin_threads()                                  # before anything imports SimpleITK / ANTsPy
quiet_vtk()

# Same order as make_reference.py: Data is global, so references and tests must see the same state.
# test_environment and test_read go first: if either fails, the rest are probably failing because of it.
MODULE_ORDER = ["test_environment", "test_read", "test_image", "test_roi", "test_rigid", "test_deformable",
                "test_mesh_surface", "test_mesh_volume"]


def pytest_configure(config):
    config.addinivalue_line("markers", "slow: long-running tests (registration); run in one CI job only")


def pytest_collection_modifyitems(config, items):
    """Run modules in MODULE_ORDER (unknown modules last); tests keep their order inside a module."""
    def rank(item):
        stem = item.path.stem
        return MODULE_ORDER.index(stem) if stem in MODULE_ORDER else len(MODULE_ORDER)
    items.sort(key=rank)


@pytest.fixture(scope="session")
def images():
    """Read the dataset once for the whole test run. {SeriesInstanceUID: image name}."""
    return load_dataset()