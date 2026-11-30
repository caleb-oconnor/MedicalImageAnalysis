"""The University of Texas
MD Anderson Cancer Center
Author - Caleb O'Connor
Email - csoconnor@mdanderson.org

Description:
    Rigid and Deformable registrations: names, frames of reference, the routes between two images and carrying points
along them.

    * `frame_of` is the one rule for a volume's Frame of Reference (Rigid, Deformable and Dose all use it): a missing
      or placeholder UID becomes 'volume:<id>', so unrelated images never share a frame.
    * `rigid_list` / `deformable_list` and `rename_rigid` / `rename_deformable` (the id never changes).
    * `find_registration_path` finds the shortest chain of Rigid / Deformable registrations from one image's frame
      to another's, in either direction of each step.
    * `registration_routes` returns every route between two images, and for every hop every registration that can
      make it (default first), so the viewer can let a person choose instead of the package picking silently.
    * `registration_graph` returns every set of linked images (the registration map), including images linked to
      nothing.
    * `map_points` carries world points along a chain (a Rigid's matrix or its inverse, a Deformable's warp).

Structure:
    - RegistrationStep: one registration that can make one hop, with its direction.
    - RegistrationRoute: one route: its stops and, per hop, every registration that can make it.
    - RegistrationNetwork: one set of linked frames (``Data.registration_graph``).
    - RegistrationData: methods only, inherited by `Data`.
"""

import numpy as np


class RegistrationStep(object):
    """One registration that can make one hop between two frames of reference.

    Made by ``Data.registration_routes`` and ``Data.registration_graph``, not created directly.

    Attributes
    ----------
    kind : {'rigid', 'deformable'}
    id : int
        Permanent id in ``Data.rigid`` / ``Data.deformable``.
    name : str
        User name of the registration when the step was made.
    direction : {'forward', 'inverse'}
        'forward' = applied from its reference frame to its moving frame, as ``map_points`` uses it; 'inverse' = the
        other way (a Rigid's inverse matrix, a Deformable's inverse warp).
    from_frame, to_frame : str
        Frames of reference the hop goes from and to (see ``Data.frame_of``).

    Examples
    --------
    >>> from medicalimageanalysis import Data
    >>> step = Data.registration_routes('CT 04', 'CT 01')[1].hops[0][0]
    >>> step.kind, step.name, step.direction
    ('deformable', 'DIR fx3', 'inverse')
    """

    def __init__(self, kind, registration_id, name, direction, from_frame, to_frame):
        self.kind = kind
        self.id = registration_id
        self.name = name
        self.direction = direction
        self.from_frame = from_frame
        self.to_frame = to_frame

    def __repr__(self):
        return f'RegistrationStep({self.describe()})'

    def as_path_step(self):
        """(kind, id): the form ``Data.map_points`` and ``Data.record_group_match`` take in ``path``.

        Examples
        --------
        >>> step.as_path_step()
        ('deformable', 3)
        """
        return self.kind, self.id

    def describe(self):
        """Short label for menus and messages: "<name> (<kind>, <direction>)".

        Examples
        --------
        >>> step.describe()
        'DIR fx3 (deformable, inverse)'
        """
        return f'{self.name} ({self.kind}, {self.direction})'


class RegistrationRoute(object):
    """One way from one frame of reference to another: the frames it stops at and, for every hop, each registration
    that can make it.

    Made by ``Data.registration_routes``, not created directly. Every combination of one step per hop is a valid
    chain; the first step of each hop is the default (the one ``Data.find_registration_path`` would pick).

    Attributes
    ----------
    frames : list of str
        Frames of reference from the start to the goal. A route never visits a frame twice.
    stops : list of list of str
        Images and doses in each frame (an image and its RTDOSE, or series sharing a Frame of Reference UID, are one
        stop). A frame with no loaded volume shows the names its registrations were made with.
    hops : list of list of RegistrationStep
        hops[i] = every registration from frames[i] to frames[i + 1], default first. Empty for the same frame.

    Examples
    --------
    >>> from medicalimageanalysis import Data
    >>> route = Data.registration_routes('CT 04', 'CT 01')[1]
    >>> route.describe()
    'CT 04 -> [DIR fx3 (deformable, inverse)] -> CT 03 -> [CT 02_CT 03 (rigid, forward)] -> CT 02 -> [DIR fx2 ...'
    >>> on_ct1 = Data.map_points(points, 'CT 04', 'CT 01', path=route.path(choices=[0, 0, 2]))   # 'right hip'
    """

    def __init__(self, frames, stops, hops):
        self.frames = frames
        self.stops = stops
        self.hops = hops

    def __repr__(self):
        return f'RegistrationRoute({self.describe()})'

    def describe(self):
        """The route as one line: stops joined by their hops, each hop's default first and its alternatives after
        'also:'.

        Examples
        --------
        >>> route.describe()
        'CT 04 -> [DIR fx3 (deformable, inverse)] -> CT 03 / Dose_3'
        """
        text = ' / '.join(self.stops[0])
        for hop, stop in zip(self.hops, self.stops[1:]):
            label = hop[0].describe()
            if len(hop) > 1:
                label += '; also: ' + ', '.join(step.describe() for step in hop[1:])
            text += f' -> [{label}] -> ' + ' / '.join(stop)

        return text

    def is_ambiguous(self):
        """True when some hop can be made by more than one registration, so a person should choose.

        Examples
        --------
        >>> route.is_ambiguous()
        True
        """
        return any(len(hop) > 1 for hop in self.hops)

    def path(self, choices=None):
        """The chain as (kind, id) steps for ``Data.map_points`` / ``Data.record_group_match``.

        Parameters
        ----------
        choices : list of int, optional
            Index of the step to use in each hop. None = the default (first) step of every hop.

        Raises
        ------
        ValueError
            If choices does not have one index per hop, or an index is out of range.

        Examples
        --------
        >>> route.path()
        [('deformable', 3), ('rigid', 2), ('deformable', 7)]
        >>> route.path(choices=[0, 0, 2])
        [('deformable', 3), ('rigid', 2), ('rigid', 6)]
        """
        choices = [0] * len(self.hops) if choices is None else list(choices)
        if len(choices) != len(self.hops):
            raise ValueError(f"choices needs one index per hop ({len(self.hops)}); got {len(choices)}.")
        for hop_index, (hop, choice) in enumerate(zip(self.hops, choices)):
            if not 0 <= choice < len(hop):
                raise ValueError(f"Hop {hop_index} has {len(hop)} registration(s); choice {choice} is out of range.")

        return [hop[choice].as_path_step() for hop, choice in zip(self.hops, choices)]


class RegistrationNetwork(object):
    """One set of frames of reference linked by registrations, for drawing the registration map.

    Made by ``Data.registration_graph``, not created directly. A frame no registration touches is a network of its
    own, with one stop and no steps (an image that is not linked to anything).

    Attributes
    ----------
    frames : list of str
        Frames in the network, in the order they are reached from the first one (a chain comes out in chain order).
    stops : list of list of str
        Images and doses in each frame (see ``RegistrationRoute.stops``).
    steps : list of RegistrationStep
        Every registration between two frames of the network, each once, 'forward' (reference -> moving).

    Examples
    --------
    >>> from medicalimageanalysis import Data
    >>> [network.describe() for network in Data.registration_graph()]
    ['CT 01 / Dose_0, CT 02, CT 03, CT 04, MR 01: 6 registrations', 'US 01: not linked']
    """

    def __init__(self, frames, stops, steps):
        self.frames = frames
        self.stops = stops
        self.steps = steps

    def __repr__(self):
        return f'RegistrationNetwork({self.describe()})'

    def describe(self):
        """The network as one line: its stops and how many registrations link them.

        Examples
        --------
        >>> network.describe()
        'CT 01 / Dose_0, CT 02, CT 03: 3 registrations'
        """
        text = ', '.join(' / '.join(stop) for stop in self.stops)
        if not self.steps:
            return text + ': not linked'

        return text + f": {len(self.steps)} registration{'s' if len(self.steps) != 1 else ''}"

    def links(self, frame):
        """The steps that touch one frame of the network, each turned to lead away from it.

        Examples
        --------
        >>> [step.describe() for step in network.links(Data.frame_of('CT 02'))]
        ['CT 01_CT 02 (rigid, inverse)', 'CT 02_CT 03 (rigid, forward)']
        """
        found = []
        for step in self.steps:
            if step.from_frame == frame:
                found.append(step)
            elif step.to_frame == frame:
                found.append(RegistrationStep(step.kind, step.id, step.name, 'inverse', frame, step.from_frame))

        return found


class RegistrationData(object):
    """Rigid and Deformable methods of :class:`Data`.

    Holds no state and is not used on its own: every attribute it reads is on ``Data``, and its methods
    are called through ``Data``.
    """

    # ---- Registry ----

    @classmethod
    def deformable_list(cls) -> list[str]:
        """
        Return the names of all stored deformable registrations.

        Returns
        -------
        list[str]
            Deformable registration names, in insertion order.

        Examples
        --------
        Nothing loaded:

        >>> from medicalimageanalysis import Data
        >>> Data.clear()
        >>> Data.deformable_list()
        []

        After loading a DVF through the MHD reader:

        >>> import medicalimageanalysis as mia
        >>> mia.read_mhd(
        ...     file='C:/Data/dvf.mhd',
        ...     reference_name='CT 01',
        ...     moving_name='MR 01',
        ...     dvf=True,
        ... )
        >>> Data.deformable_list()
        ['Deformable_0']
        """
        return cls.deformable.keys()

    @classmethod
    def rename_deformable(cls, key, new_name) -> None:
        """
        Change a deformable registration's user name; its id is unchanged.

        Parameters
        ----------
        key : str | int
            Current name or permanent id.

        new_name : str
            New name, unique among deformable registrations.

        Returns
        -------
        None

        Examples
        --------
        >>> from medicalimageanalysis import Data
        >>> Data.rename_deformable('DVF_CT 01_CBCT 01', 'Fraction 3 DIR')
        """
        cls.deformable.rename(key, new_name)

    @classmethod
    def rename_rigid(cls, key, new_name) -> None:
        """
        Change a rigid registration's user name; its id is unchanged.

        Child registrations find their parent by uid, so they are unaffected.

        Parameters
        ----------
        key : str | int
            Current name or permanent id.

        new_name : str
            New name, unique among rigid registrations.

        Returns
        -------
        None

        Examples
        --------
        >>> from medicalimageanalysis import Data
        >>> Data.rename_rigid('CT 01_CBCT 01', 'right hip')
        >>> Data.rigid['right hip'].rigid_name
        'right hip'
        """
        cls.rigid.rename(key, new_name)

    @classmethod
    def rigid_list(cls) -> list[str]:
        """
        Return the names of all stored rigid registrations.

        Returns
        -------
        list[str]
            Rigid registration names, in insertion order.

        Examples
        --------
        Nothing loaded:

        >>> from medicalimageanalysis import Data
        >>> Data.clear()
        >>> Data.rigid_list()
        []

        After loading a DICOM REG file alongside its images:

        >>> import medicalimageanalysis as mia
        >>> mia.read_dicoms(
        ...     folder_path='C:/Data/Patient01',
        ...     only_modality=['CT', 'MR', 'REG'],
        ... )
        >>> Data.rigid_list()
        ['Rigid_0']
        """
        return cls.rigid.keys()

    # ---- Other ----

    @classmethod
    def _frame_images(cls, frame):
        """Names of the loaded images and doses in a frame of reference, images first. A frame with none loaded gives
        the names its registrations were made with, else the frame itself.

        Examples
        --------
        CT 01 (with Dose_0 in its frame) and CT 02 are linked by DIR fx2 (deformable 1), whole pelvis (rigid 1) and
        right hip (rigid 2), each with CT 01 as reference. US 01 has no Frame of Reference UID:

        >>> from medicalimageanalysis import Data
        >>> Data._frame_images(Data.frame_of('CT 01'))
        ['CT 01', 'Dose_0']
        >>> Data._frame_images(Data.frame_of('US 01'))
        ['US 01']

        A frame with nothing loaded shows the names its registrations know (an unloaded image is 'id <n>'):

        >>> frame = Data.frame_of('CT 02')
        >>> Data.delete_image('CT 02')
        >>> Data._frame_images(frame)
        ['id 2']
        """
        names = [volume.image_name for volume in cls.image.values() + cls.dose.values()
                 if cls.frame_of(volume.id) == frame]
        if names:
            return names

        for registration in cls.rigid.values() + cls.deformable.values():
            for side in (registration.reference, registration.moving):
                label = cls.volume_label(side.image_id)
                if side.frame == frame and label not in names:
                    names.append(label)

        return names if names else [frame]

    @classmethod
    def _registration_edges(cls, registrations=None):
        """(kind, id, reference frame, moving frame) of every registration that can carry points between two frames:
        Deformables first, then Rigids, each in registry order (this order decides the default choice). A Deformable
        with no DVF yet, and a registration inside one frame, are left out. registrations: only these, as in
        `find_registration_path`.

        Examples
        --------
        CT 01 (with Dose_0 in its frame) and CT 02 are linked by DIR fx2 (deformable 1), whole pelvis (rigid 1) and
        right hip (rigid 2), each with CT 01 as reference. US 01 has no Frame of Reference UID:

        >>> from medicalimageanalysis import Data
        >>> [(kind, reg_id) for kind, reg_id, _, _ in Data._registration_edges()]     # Deformables first
        [('deformable', 1), ('rigid', 1), ('rigid', 2)]
        >>> kind, reg_id, reference_frame, moving_frame = Data._registration_edges()[0]
        >>> reference_frame == Data.frame_of('CT 01'), moving_frame == Data.frame_of('CT 02')
        (True, True)
        >>> [(kind, reg_id) for kind, reg_id, _, _ in Data._registration_edges([('rigid', 'right hip')])]
        [('rigid', 2)]
        """
        allowed = None
        if registrations is not None:
            allowed = {(kind, (cls.rigid if kind == 'rigid' else cls.deformable).get_id(reg_key))
                       for kind, reg_key in registrations}

        edges = []
        for kind, registry in (('deformable', cls.deformable), ('rigid', cls.rigid)):
            for reg_id in registry.ids():
                registration = registry[reg_id]
                if allowed is not None and (kind, reg_id) not in allowed:
                    continue
                if kind == 'deformable' and registration.dvf is None:
                    continue
                if registration.reference.frame == registration.moving.frame:
                    continue
                edges.append((kind, reg_id, registration.reference.frame, registration.moving.frame))

        return edges

    @classmethod
    def _registration_step(cls, edge, from_frame):
        """A RegistrationStep for one edge of `_registration_edges`, leading away from from_frame.

        Examples
        --------
        CT 01 (with Dose_0 in its frame) and CT 02 are linked by DIR fx2 (deformable 1), whole pelvis (rigid 1) and
        right hip (rigid 2), each with CT 01 as reference. US 01 has no Frame of Reference UID:

        >>> from medicalimageanalysis import Data
        >>> edge = Data._registration_edges()[1]                               # whole pelvis
        >>> Data._registration_step(edge, Data.frame_of('CT 01')).describe()
        'whole pelvis (rigid, forward)'
        >>> step = Data._registration_step(edge, Data.frame_of('CT 02'))       # used from CT 02 back to CT 01
        >>> step.describe(), step.to_frame == Data.frame_of('CT 01')
        ('whole pelvis (rigid, inverse)', True)
        """
        kind, reg_id, reference_frame, moving_frame = edge
        name = (cls.rigid if kind == 'rigid' else cls.deformable).get_name(reg_id)
        if from_frame == reference_frame:
            return RegistrationStep(kind, reg_id, name, 'forward', reference_frame, moving_frame)

        return RegistrationStep(kind, reg_id, name, 'inverse', moving_frame, reference_frame)

    @classmethod
    def find_registration_path(cls, image_a, image_b, registrations=None):
        """
        Registrations that carry image_a's frame of reference to image_b's, fewest steps first: [] for the same frame,
        None when no chain connects them.

        Each step is ('rigid', id) or ('deformable', id), in order from image_a. A chain may mix both and run in
        either direction of each registration (CT 04 -> CT 03 -> CT 02 -> CT 01, or CT 04 -> CT 01 directly). Among
        equally short chains a deformable step is preferred, then registry order. A Deformable with no DVF yet is
        skipped. This picks one chain without asking; `registration_routes` returns every route and every
        registration that can make each hop, so a person can choose.

        Parameters
        ----------
        image_a, image_b : str | int
            Images or doses (name or id).

        registrations : list of (str, str | int), optional
            Only these: ('rigid', name or id) / ('deformable', name or id). None = every registration.

        Returns
        -------
        list of (str, int) or None

        Examples
        --------
        >>> from medicalimageanalysis import Data
        >>> Data.find_registration_path('CT 04', 'CT 01')
        [('deformable', 3), ('rigid', 2), ('rigid', 1)]
        >>> Data.find_registration_path('CT 04', 'CT 01', registrations=[('rigid', 'CT 01_CT 04')])
        [('rigid', 4)]
        """
        start, goal = cls.frame_of(image_a), cls.frame_of(image_b)
        if start == goal:
            return []

        edges = cls._registration_edges(registrations)

        previous = {start: None}
        queue = [start]
        while queue:
            frame = queue.pop(0)
            if frame == goal:
                break
            for kind, reg_id, frame_1, frame_2 in edges:
                for here, there in ((frame_1, frame_2), (frame_2, frame_1)):
                    if here == frame and there not in previous:
                        previous[there] = (frame, kind, reg_id)
                        queue.append(there)

        if goal not in previous:
            return None

        path, frame = [], goal
        while previous[frame] is not None:
            frame, kind, reg_id = previous[frame]
            path.append((kind, reg_id))

        return path[::-1]

    @classmethod
    def frame_of(cls, key):
        """
        Frame of Reference UID of an image or dose, or a stand-in built from its id.

        One rule for the whole package (Rigid, Deformable and Dose all use it). A missing or placeholder UID (e.g.
        '00000.00000') must never make unrelated images share a frame, so such a volume is its own frame,
        'volume:<id>'. Built from the id, not the name, so renaming never changes a frame.

        Parameters
        ----------
        key : str | int | None
            Volume name or permanent id. An id that is not loaded gives 'volume:<id>'; None gives None.

        Returns
        -------
        str | None

        Examples
        --------
        >>> from medicalimageanalysis import Data
        >>> Data.frame_of('CT 01')
        '1.2.840.113619.2.55.3.1234'
        >>> Data.frame_of('US 01')          # ultrasound has no Frame of Reference UID
        'volume:4'
        """
        if key is None:
            return None

        try:
            volume = cls.volume(key)
        except KeyError:
            return f'volume:{key}'

        frame = getattr(volume, 'frame_ref', None)
        if frame is None or not str(frame).strip(' .0'):
            return f'volume:{volume.id}'

        return str(frame)

    @classmethod
    def map_points(cls, points, from_image, to_image, path=None):
        """
        World points of one image carried into another image's world through a chain of registrations.

        Each step is applied in the direction the chain runs: a Rigid's combined matrix (or its inverse), a
        Deformable's full warp (``Deformable.warp_points``). Use it in a group method to compare pieces or points on
        a new image with the members on an image already matched.

        Parameters
        ----------
        points : (N, 3) array_like
            World points (mm) in from_image's frame of reference.

        from_image, to_image : str | int
            Images or doses (name or id).

        path : list of (str, int), optional
            Steps from `find_registration_path`. None = the shortest chain.

        Returns
        -------
        (N, 3) ndarray

        Raises
        ------
        ValueError
            If no chain connects the two frames, or `path` does not lead from one to the other.

        Examples
        --------
        >>> from medicalimageanalysis import Data
        >>> on_ct1 = Data.map_points(Data.image['CT 04'].poi['Bif 3'].point_position, 'CT 04', 'CT 01')
        """
        points = np.asarray(points, dtype=float).reshape(-1, 3)
        if path is None:
            path = cls.find_registration_path(from_image, to_image)
            if path is None:
                raise ValueError(f"No registration chain connects '{cls.volume_label(cls.volume_id(from_image))}' "
                                 f"and '{cls.volume_label(cls.volume_id(to_image))}'.")

        frame = cls.frame_of(from_image)
        for reg_kind, reg_key in path:
            registration = (cls.rigid if reg_kind == 'rigid' else cls.deformable)[reg_key]
            if frame == registration.reference.frame:
                forward, frame = True, registration.moving.frame
            elif frame == registration.moving.frame:
                forward, frame = False, registration.reference.frame
            else:
                raise ValueError(f"Step {reg_kind} {reg_key!r} does not start in frame {frame!r}.")

            if reg_kind == 'rigid':
                matrix = registration.get_combined_matrix()
                if not forward:
                    rotation = matrix[:3, :3].T
                    matrix = np.identity(4)
                    matrix[:3, :3] = rotation
                    matrix[:3, 3] = -rotation @ registration.get_combined_matrix()[:3, 3]
                points = points @ matrix[:3, :3].T + matrix[:3, 3]
            else:
                points = registration.warp_points(points, to_reference=not forward)

        if frame != cls.frame_of(to_image):
            raise ValueError(f"The path ends in frame {frame!r}, not in the frame of the target image.")

        return points

    @classmethod
    def registration_graph(cls) -> list:
        """
        Every set of linked frames of reference: which images are connected through registrations, and by what.

        For the viewer's registration map. Every loaded image and dose is in exactly one network; one that no
        registration touches is a network of its own with no steps. Networks come in load order of their first
        image; inside one, frames come in the order they are reached from it (a chain comes out in chain order).
        A Deformable with no DVF yet, and a registration inside one frame, are left out (they carry nothing between
        frames).

        Returns
        -------
        list of RegistrationNetwork

        Examples
        --------
        >>> from medicalimageanalysis import Data
        >>> for network in Data.registration_graph():
        ...     print(network.describe())
        CT 01 / Dose_0, CT 02, CT 03, CT 04: 5 registrations
        MR 01: not linked
        >>> network = Data.registration_graph()[0]
        >>> [step.describe() for step in network.links(Data.frame_of('CT 02'))]
        ['DIR fx2 (deformable, forward)', 'CT 01_CT 02 (rigid, inverse)', 'CT 02_CT 03 (rigid, forward)']
        """
        edges = cls._registration_edges()

        frames = []
        for volume in cls.image.values() + cls.dose.values():
            frame = cls.frame_of(volume.id)
            if frame not in frames:
                frames.append(frame)
        for _, _, frame_1, frame_2 in edges:
            for frame in (frame_1, frame_2):
                if frame not in frames:
                    frames.append(frame)

        networks, seen = [], set()
        for first in frames:
            if first in seen:
                continue
            members, queue = [], [first]
            seen.add(first)
            while queue:
                here = queue.pop(0)
                members.append(here)
                for _, _, frame_1, frame_2 in edges:
                    for a, b in ((frame_1, frame_2), (frame_2, frame_1)):
                        if a == here and b not in seen:
                            seen.add(b)
                            queue.append(b)

            steps = [cls._registration_step(edge, edge[2]) for edge in edges if edge[2] in members]
            networks.append(RegistrationNetwork(members, [cls._frame_images(frame) for frame in members], steps))

        return networks

    @classmethod
    def registration_routes(cls, image_a, image_b, registrations=None, max_steps=None) -> list:
        """
        Every way to carry image_a's frame of reference to image_b's, with every registration that can make each hop.

        `find_registration_path` picks one chain; this returns all of them, so a person can choose. Routes come
        fewest hops first; within each hop the default registration comes first (Deformable before Rigid, then
        registry order). The first route with its default steps is the chain `find_registration_path` returns, so
        ``routes[0].path()`` and ``find_registration_path(...)`` are the same. A route never visits a frame twice.

        Pass the chosen chain on as ``path=route.path(choices=[...])`` to `map_points` and `record_group_match`.

        Parameters
        ----------
        image_a, image_b : str | int
            Images or doses (name or id).

        registrations : list of (str, str | int), optional
            Only these: ('rigid', name or id) / ('deformable', name or id). None = every registration.

        max_steps : int, optional
            Longest route to return (hops). None = no limit; a patient's few registrations keep the list short.

        Returns
        -------
        list of RegistrationRoute
            [] when no chain connects them. One route with no hops when they share a frame.

        Examples
        --------
        >>> from medicalimageanalysis import Data
        >>> for route in Data.registration_routes('CT 04', 'CT 01'):
        ...     print(len(route.hops), route.is_ambiguous(), [' / '.join(stop) for stop in route.stops])
        1 False ['CT 04', 'CT 01 / Dose_0']
        3 True ['CT 04', 'CT 03', 'CT 02', 'CT 01 / Dose_0']
        >>> print(Data.registration_routes('CT 04', 'CT 01')[0].describe())
        CT 04 -> [CT 01_CT 04 (rigid, inverse)] -> CT 01 / Dose_0

        The viewer shows the routes, the person picks a route and a registration per hop:

        >>> route = Data.registration_routes('CT 04', 'CT 01')[1]
        >>> route.is_ambiguous()
        True
        >>> path = route.path(choices=[0, 0, 2])                       # 'right hip' on the last hop
        >>> on_ct1 = Data.map_points(points, 'CT 04', 'CT 01', path=path)
        >>> Data.record_group_match('roi', 'Liver/GTV', 'CT 04', against='CT 01', path=path)
        """
        start, goal = cls.frame_of(image_a), cls.frame_of(image_b)
        if start == goal:
            return [RegistrationRoute([start], [cls._frame_images(start)], [])]

        edges = cls._registration_edges(registrations)
        neighbors = {}
        for _, _, frame_1, frame_2 in edges:
            for a, b in ((frame_1, frame_2), (frame_2, frame_1)):
                neighbors.setdefault(a, [])
                if b not in neighbors[a]:
                    neighbors[a].append(b)

        frame_routes = []

        def walk(frames):
            if frames[-1] == goal:
                frame_routes.append(list(frames))
                return
            if max_steps is not None and len(frames) - 1 >= max_steps:
                return
            for there in neighbors.get(frames[-1], []):
                if there not in frames:
                    frames.append(there)
                    walk(frames)
                    frames.pop()

        walk([start])

        found = []
        for frames in frame_routes:
            hop_edges = [[index for index, edge in enumerate(edges) if {edge[2], edge[3]} == {here, there}]
                         for here, there in zip(frames[:-1], frames[1:])]
            found.append((len(hop_edges), tuple(indices[0] for indices in hop_edges), frames, hop_edges))
        found.sort(key=lambda item: (item[0], item[1]))           # same tie-break as find_registration_path

        routes = []
        for _, _, frames, hop_edges in found:
            hops = [[cls._registration_step(edges[index], here) for index in indices]
                    for here, indices in zip(frames[:-1], hop_edges)]
            routes.append(RegistrationRoute(frames, [cls._frame_images(frame) for frame in frames], hops))

        return routes
