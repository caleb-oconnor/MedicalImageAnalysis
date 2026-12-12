import os

import pooch

# Set the MIA_DATA_DIR environment variable to override the cache folder (CI uses this)
_EXAMPLES = pooch.create(
    path=pooch.os_cache("medicalimageanalysis"),
    base_url="https://zenodo.org/records/24987135/files/",
    env="MIA_DATA_DIR",
    registry={
        "data.zip": "sha256:c475dda82dd214ac8eac8a65624e6253e0b2bb248ad2f6eb7b64c4c5055cfc2a",
    },
)


def fetch_example_dataset(file_name="data.zip"):
    """Download (once), unzip and return the folder holding all example CTs + RTSTRUCTs."""
    files = _EXAMPLES.fetch(file_name, processor=pooch.Unzip())
    return os.path.commonpath(files)