"""The University of Texas
MD Anderson Cancer Center
Author - Caleb O'Connor
Email - csoconnor@mdanderson.org

Description:
    The global session state, ``Data``, split by topic:

    * data.py          : ``Data`` itself: registries, id providers, counters, ``clear`` and ``delete``.
    * volumes.py       : images and doses: ids, names, lookup.
    * annotations.py   : ROIs and POIs (one id per name, synced across images).
    * markups.py       : markups, planes and models (one image each).
    * registrations.py : rigid / deformable names, frames of reference, every route between two images (with
                         every registration per hop), the registration map, mapping points along a chain.
    * groups.py        : the group tree (add, nest, rename, delete), composites, membership, group methods.
    * group_status.py  : match records and status ('manual', 'not run', 'unverified', 'current', 'stale').

    ``Data`` inherits every topic's methods, so they are all called as ``Data.<method>``.
"""

from .data import Data

__all__ = ['Data']
