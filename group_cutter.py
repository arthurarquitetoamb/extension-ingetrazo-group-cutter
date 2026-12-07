"""Group Cutter — non-destructive visual sections for selected IngeTrazo groups.

Only selected source groups are processed. Their original meshes are preserved
and hidden while clipped display proxies are shown. Unselected groups are never
modified or hidden. Remove cuts restores the originals; every operation is one
undoable history step.

The measured plane/box guides are editable wireframe groups. Plane width and
height size the reference guide only; the cut is infinite but restricted to the
selected groups. Box dimensions limit the actual clipped volume. With Flip
unchecked, an XY plane removes the top.

Install in the user plugins folder and restart IngeTrazo. The command appears as
Extensions > Group Cutter.
"""
from __future__ import annotations

import numpy as np
from PySide6.QtGui import QColor, QVector3D
from PySide6.QtWidgets import (
    QCheckBox,
    QColorDialog,
    QComboBox,
    QDoubleSpinBox,
    QFormLayout,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QMessageBox,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from core.group import Group
from core.history import SnapshotImport
from core.mesh import Mesh
from tools.base import Tool

EXT_KEY = "group_cutter"
EPS = 1.0e-7


def _key(point):
    """Stable key used to join section segments into cap loops."""
    return tuple(round(float(value), 6) for value in point)


def _clip_ring(ring, origin, normal):
    """Clip one polygon by a half-space; return its ring and cut segments."""
    if len(ring) < 3:
        return [], []
    clipped, crossings = [], []

    def append_unique(target, point):
        point = np.asarray(point, dtype=float)
        if not target or float(np.linalg.norm(target[-1] - point)) > EPS:
            target.append(point)

    for index, first in enumerate(ring):
        second = ring[(index + 1) % len(ring)]
        first_distance = float(np.dot(first - origin, normal))
        second_distance = float(np.dot(second - origin, normal))
        first_inside = first_distance >= -EPS
        second_inside = second_distance >= -EPS
        if first_inside:
            append_unique(clipped, first)
        if first_inside != second_inside:
            denominator = first_distance - second_distance
            if abs(denominator) <= EPS:
                continue
            factor = float(np.clip(first_distance / denominator, 0.0, 1.0))
            point = first + (second - first) * factor
            append_unique(clipped, point)
            append_unique(crossings, point)

    if len(clipped) > 1 and np.linalg.norm(clipped[0] - clipped[-1]) <= EPS:
        clipped.pop()
    if len(crossings) > 1 and np.linalg.norm(crossings[0] - crossings[-1]) <= EPS:
        crossings.pop()
    if len(clipped) < 3:
        clipped = []
    return clipped, crossings


def _cap_loops(segments, normal):
    """Join undirected section segments into deterministic closed cap rings.

    The previous implementation stored both directions of every edge in the
    pending-edge set, but removed only the direction it traversed. That made
    the walker immediately travel back over the same edge and could prevent
    caps from being generated (a failure especially visible when the optional
    Manifold3D package was unavailable).
    """
    if not segments:
        return []

    positions = {}
    edges = set()
    adjacency = {}
    for first, second in segments:
        if first == second:
            continue
        positions[first] = np.asarray(first, dtype=float)
        positions[second] = np.asarray(second, dtype=float)
        edge = tuple(sorted((first, second)))
        if edge in edges:
            continue
        edges.add(edge)
        adjacency.setdefault(first, set()).add(second)
        adjacency.setdefault(second, set()).add(first)

    loops = []
    # A valid simple contour has degree two at every vertex. Walk each
    # connected component separately so one malformed component cannot
    # corrupt otherwise valid section contours.
    while edges:
        component_start = min(
            (point for point in adjacency if any(
                tuple(sorted((point, other))) in edges
                for other in adjacency[point])),
            key=lambda point: (point[0], point[1], point[2]),
        )
        first_neighbors = sorted(
            other for other in adjacency[component_start]
            if tuple(sorted((component_start, other))) in edges
        )
        if not first_neighbors:
            break

        start = component_start
        previous = None
        current = first_neighbors[0]
        loop = [start]
        closed = False
        guard = 0
        while guard <= len(edges) + len(adjacency) + 2:
            guard += 1
            edge = tuple(sorted((current, loop[-1])))
            edges.discard(edge)
            if current == start:
                closed = True
                break
            loop.append(current)

            candidates = sorted(
                other for other in adjacency.get(current, ())
                if tuple(sorted((current, other))) in edges
                and other != previous
            )
            if len(candidates) != 1:
                # Branching/open contours are not safe to cap as a polygon.
                break
            previous, current = loop[-2], candidates[0]

        if not closed or len(loop) < 3:
            continue

        points = [positions[point] for point in loop]
        center = np.mean(points, axis=0)
        cap_normal = np.zeros(3, dtype=float)
        for index, point in enumerate(points):
            following = points[(index + 1) % len(points)]
            cap_normal += np.cross(point - center, following - center)
        if float(np.dot(cap_normal, normal)) > 0.0:
            loop.reverse()
            points.reverse()
        loops.append(points)

    # Preserve the legacy visual fallback for open/non-manifold meshes, but
    # only when no proper closed contour could be recovered.
    if not loops and len(positions) >= 3:
        reference = (np.array([0.0, 0.0, 1.0])
                     if abs(float(normal[2])) < 0.9
                     else np.array([1.0, 0.0, 0.0]))
        horizontal = np.cross(normal, reference)
        length = float(np.linalg.norm(horizontal))
        if length > 1.0e-12:
            horizontal /= length
            vertical = np.cross(normal, horizontal)
            points = list(positions.values())
            center = np.mean(points, axis=0)
            projected = sorted(
                (float(np.dot(point - center, horizontal)),
                 float(np.dot(point - center, vertical)), point)
                for point in points
            )

            def cross_2d(first, second, third):
                return ((second[0] - first[0]) * (third[1] - first[1])
                        - (second[1] - first[1]) * (third[0] - first[0]))

            lower = []
            for point in projected:
                while len(lower) >= 2 and cross_2d(
                        lower[-2], lower[-1], point) <= 0.0:
                    lower.pop()
                lower.append(point)
            upper = []
            for point in reversed(projected):
                while len(upper) >= 2 and cross_2d(
                        upper[-2], upper[-1], point) <= 0.0:
                    upper.pop()
                upper.append(point)
            hull = lower[:-1] + upper[:-1]
            if len(hull) >= 3:
                ring = [entry[2] for entry in hull]
                cap_normal = np.zeros(3, dtype=float)
                for index, point in enumerate(ring):
                    following = ring[(index + 1) % len(ring)]
                    cap_normal += np.cross(point - center, following - center)
                if float(np.dot(cap_normal, normal)) > 0.0:
                    ring.reverse()
                loops.append(ring)
    return loops


def _boolean_cap_triangles(source, planes, kind, parameters):
    """Build cap triangles by intersecting the source with thin plane slabs."""
    from manifold3d import Manifold, Mesh as ManifoldMesh

    positions = [vertex.position for vertex in source.mesh.vertices]
    lookup = {(_key((point.x(), point.y(), point.z()))): index
              for index, point in enumerate(positions)}
    triangles = []
    for face in source.mesh.faces:
        ring = [lookup[_key((point.x(), point.y(), point.z()))]
                for point in face.vertices]
        triangles.extend((ring[0], ring[index], ring[index + 1])
                         for index in range(1, len(ring) - 1))
    if not triangles:
        return {}
    vertices = np.array([[point.x(), point.y(), point.z()]
                         for point in positions], dtype=np.float64)
    solid = Manifold(ManifoldMesh(
        vert_properties=vertices,
        tri_verts=np.array(triangles, dtype=np.uint32),
    ))
    if solid.is_empty():
        return {}

    bounds_low = np.min(vertices, axis=0)
    bounds_high = np.max(vertices, axis=0)
    bounds_span = bounds_high - bounds_low
    result = {}
    for plane_index, (origin, normal) in enumerate(planes):
        dominant = int(np.argmax(np.abs(normal)))
        if dominant == 2:       # XY plane, normal Z
            horizontal = np.array([1.0, 0.0, 0.0])
            vertical = np.array([0.0, 1.0, 0.0])
            rotation = (0.0, 0.0, 0.0)
            box_size = parameters["dimensions"][:2] if kind == "box" else None
        elif dominant == 1:     # XZ plane, normal Y
            horizontal = np.array([1.0, 0.0, 0.0])
            vertical = np.array([0.0, 0.0, 1.0])
            rotation = (90.0, 0.0, 0.0)
            box_size = ((parameters["dimensions"][0],
                         parameters["dimensions"][2])
                        if kind == "box" else None)
        else:                   # YZ plane, normal X
            horizontal = np.array([0.0, 1.0, 0.0])
            vertical = np.array([0.0, 0.0, 1.0])
            rotation = (0.0, 90.0, 0.0)
            box_size = ((parameters["dimensions"][1],
                         parameters["dimensions"][2])
                        if kind == "box" else None)
        if box_size is None:
            width = abs(float(np.dot(bounds_span, horizontal))) + 0.10
            height = abs(float(np.dot(bounds_span, vertical))) + 0.10
        else:
            width, height = float(box_size[0]), float(box_size[1])
        width, height = max(width, 0.01), max(height, 0.01)
        thickness = max(0.0002, min(0.002, max(width, height) * 0.0001))
        slab = Manifold.cube((width, height, thickness), True)
        slab = slab.rotate(rotation).translate(tuple(float(v) for v in origin))
        intersection = solid ^ slab
        if intersection.is_empty():
            continue
        output = intersection.to_mesh()
        output_vertices = np.asarray(output.vert_properties)[:, :3]
        output_triangles = np.asarray(output.tri_verts)
        for side in (-1.0, 1.0):
            surface = origin + normal * (side * thickness * 0.5)
            projected_caps = []
            for triangle in output_triangles:
                points = output_vertices[triangle]
                distances = np.dot(points - surface, normal)
                if np.max(np.abs(distances)) <= thickness * 0.1 + 1.0e-6:
                    projected_caps.append(
                        points - normal * (side * thickness * 0.5))
            if projected_caps:
                result[plane_index] = projected_caps
                break
    return result


def _boolean_cap_rings(source, planes):
    """Return clean section polygons directly from Manifold.slice()."""
    from manifold3d import Manifold, Mesh as ManifoldMesh

    positions = [vertex.position for vertex in source.mesh.vertices]
    lookup = {_key((point.x(), point.y(), point.z())): index
              for index, point in enumerate(positions)}
    triangles = []
    for face in source.mesh.faces:
        ring = [lookup[_key((point.x(), point.y(), point.z()))]
                for point in face.vertices]
        triangles.extend((ring[0], ring[index], ring[index + 1])
                         for index in range(1, len(ring) - 1))
    if not triangles:
        return {}
    vertices = np.array([[point.x(), point.y(), point.z()]
                         for point in positions], dtype=np.float64)
    solid = Manifold(ManifoldMesh(
        vert_properties=vertices,
        tri_verts=np.array(triangles, dtype=np.uint32),
    ))
    if solid.is_empty():
        return {}

    result = {}
    for plane_index, (origin, normal) in enumerate(planes):
        dominant = int(np.argmax(np.abs(normal)))
        if dominant == 2:
            rotation = (0.0, 0.0, 0.0)
            matrix = np.eye(3)
        elif dominant == 1:
            rotation = (90.0, 0.0, 0.0)
            matrix = np.array([[1.0, 0.0, 0.0],
                               [0.0, 0.0, -1.0],
                               [0.0, 1.0, 0.0]])
        else:
            rotation = (0.0, 90.0, 0.0)
            matrix = np.array([[0.0, 0.0, 1.0],
                               [0.0, 1.0, 0.0],
                               [-1.0, 0.0, 0.0]])
        # Move the requested plane to local Z=0, slice, then map the exact
        # CrossSection contours back into world coordinates.
        local = solid.translate(tuple(float(-value) for value in origin))
        local = local.rotate(rotation)
        section = local.slice(0.0)
        if section.is_empty():
            continue
        rings = []
        for polygon in section.to_polygons():
            ring = []
            for point in polygon:
                local_point = np.array([float(point[0]), float(point[1]), 0.0])
                ring.append(origin + matrix.T @ local_point)
            if len(ring) < 3:
                continue
            center = sum(ring) / len(ring)
            cap_normal = np.zeros(3)
            for index, point in enumerate(ring):
                following = ring[(index + 1) % len(ring)]
                cap_normal += np.cross(point - center, following - center)
            if float(np.dot(cap_normal, normal)) > 0.0:
                ring.reverse()
            rings.append(ring)
        if rings:
            result[plane_index] = rings
    return result


def _cap_rings_from_triangles(triangles, normal):
    """Turn a triangulated boolean cap into clean boundary-loop faces."""
    edge_use = {}
    for triangle in triangles:
        keys = [_key(point) for point in triangle]
        for index, first in enumerate(keys):
            second = keys[(index + 1) % len(keys)]
            edge = tuple(sorted((first, second)))
            edge_use[edge] = edge_use.get(edge, 0) + 1
    # Interior triangulation edges occur twice; section outlines occur once.
    boundary = [edge for edge, count in edge_use.items() if count == 1]
    return _cap_loops(boundary, normal)


def _finite_plane_group(scene, source, origin, kept_normal, dimensions,
                        name, parameters, cap_color, cap_sections=True):
    """Cut only inside the measured rectangle using a finite removal prism."""
    from manifold3d import Manifold, Mesh as ManifoldMesh

    positions = [vertex.position for vertex in source.mesh.vertices]
    lookup = {_key((point.x(), point.y(), point.z())): index
              for index, point in enumerate(positions)}
    triangles = []
    triangle_attributes = []
    for face in source.mesh.faces:
        ring = [lookup[_key((point.x(), point.y(), point.z()))]
                for point in face.vertices]
        for index in range(1, len(ring) - 1):
            triangles.append((ring[0], ring[index], ring[index + 1]))
            triangle_attributes.append(dict(face.attrs))
    if not triangles:
        raise ValueError("The selected group has no solid faces.")
    vertices = np.array([[point.x(), point.y(), point.z()]
                         for point in positions], dtype=np.float64)
    solid = Manifold(ManifoldMesh(
        vert_properties=vertices,
        tri_verts=np.array(triangles, dtype=np.uint32),
    ))
    if solid.is_empty():
        raise ValueError("The selected group is not a valid manifold solid.")

    # kept_normal points into the kept half-space. With Flip unchecked it is
    # -Z, so removed_normal is +Z and the TOP of an XY section is removed.
    removed_normal = -np.asarray(kept_normal, dtype=float)
    distances = np.dot(vertices - origin, removed_normal)
    depth = max(0.1, float(np.max(distances)) + 0.1)
    dominant = int(np.argmax(np.abs(removed_normal)))
    if dominant == 2:
        rotation = ((0.0, 0.0, 0.0) if removed_normal[2] > 0.0
                    else (180.0, 0.0, 0.0))
    elif dominant == 1:
        rotation = ((-90.0, 0.0, 0.0) if removed_normal[1] > 0.0
                    else (90.0, 0.0, 0.0))
    else:
        rotation = ((0.0, 90.0, 0.0) if removed_normal[0] > 0.0
                    else (0.0, -90.0, 0.0))
    width, height = float(dimensions[0]), float(dimensions[1])
    cutter = Manifold.cube((width, height, depth), True)
    cutter = cutter.rotate(rotation).translate(
        tuple(float(value) for value in origin + removed_normal * depth * 0.5))
    result = solid - cutter

    source_material = getattr(source, "material", None)
    source_color = None
    if isinstance(source_material, dict) and "color" in source_material:
        color = source_material["color"]
        source_color = (*color[:3], float(source_material.get("opacity", 1.0)))
    cap_attribute = {"color": (*cap_color[:3], 1.0)}
    flat_points, ring_sizes, face_attributes = [], [], []

    if not result.is_empty():
        output = result.to_mesh()
        output_vertices = np.asarray(output.vert_properties)[:, :3]
        output_triangles = np.asarray(output.tri_verts)
        face_ids = list(output.face_id)
        groups = {}
        for index, triangle in enumerate(output_triangles):
            points = output_vertices[triangle]
            on_cap = bool(np.max(np.abs(np.dot(points - origin, kept_normal)))
                          < 1.0e-5)
            key = ("cap", 0) if on_cap else ("body", int(face_ids[index]))
            groups.setdefault(key, []).append(points)

        for (group_kind, face_id), group_triangles in groups.items():
            if group_kind == "cap" and not cap_sections:
                continue
            first = group_triangles[0]
            group_normal = np.cross(first[1] - first[0], first[2] - first[0])
            length = float(np.linalg.norm(group_normal))
            if length < 1.0e-12:
                continue
            group_normal /= length
            if group_kind == "cap":
                group_normal = removed_normal
                attributes = dict(cap_attribute)
            else:
                attributes = (dict(triangle_attributes[face_id])
                              if 0 <= face_id < len(triangle_attributes) else {})
                if source_color is not None and "color" not in attributes:
                    attributes["color"] = source_color
            rings = _cap_rings_from_triangles(group_triangles, -group_normal)
            for ring in rings:
                flat_points.extend(ring)
                ring_sizes.append(len(ring))
                face_attributes.append(attributes)

    mesh = Mesh()
    if flat_points:
        welded, inverse = mesh.bulk_weld(np.array(flat_points, dtype=float))
        mesh.add_faces_welded(welded, inverse, ring_sizes,
                              [1] * len(ring_sizes), attrs=face_attributes)
    proxy = Group(mesh, name=name)
    proxy.layer = source.layer
    if isinstance(source_material, dict) and "color" not in source_material:
        proxy.material = dict(source_material)
    proxy.hidden = bool(source.hidden)
    parameters = dict(parameters)
    parameters["finite_plane"] = True
    parameters["cap_method"] = "finite_manifold_difference"
    proxy.ext = {EXT_KEY: {
        "source_uid": source.uid,
        "source_hidden": bool(source.hidden),
        "kind": "plane",
        "parameters": parameters,
        "source_layer": str(source.layer) if source.layer is not None else "",
    }}
    scene.groups.append(proxy)

    return proxy


def _clip_group(scene, source, planes, name, kind, parameters, cap_color,
                cap_sections=True, hidden_layer=None):
    """Create a clipped display proxy and preserve the source group unchanged.

    Faces that do not cross a cut plane keep their original Vertex objects,
    so smooth shading (shared vertices) survives on untouched regions such as
    the uncut side of a cylinder.
    """
    flat_points = []
    ring_sizes = []
    face_attributes = []
    if not planes:
        raise ValueError("No clipping planes were provided.")
    normalized_planes = []
    for origin, normal in planes:
        origin = np.asarray(origin, dtype=float)
        normal = np.asarray(normal, dtype=float)
        length = float(np.linalg.norm(normal))
        if origin.shape != (3,) or normal.shape != (3,) or not np.all(np.isfinite(origin)):
            raise ValueError("A clipping plane contains invalid coordinates.")
        if not np.all(np.isfinite(normal)) or length <= EPS:
            raise ValueError("A clipping plane has an invalid normal.")
        normalized_planes.append((origin, normal / length))
    planes = normalized_planes

    section_segments = {index: [] for index in range(len(planes))}
    source_material = getattr(source, "material", None)
    source_color = None
    if isinstance(source_material, dict) and "color" in source_material:
        color = source_material["color"]
        source_color = (*color[:3], float(source_material.get("opacity", 1.0)))

    for face in source.mesh.faces:
        original_vertices = list(face.vertices)
        if len(original_vertices) < 3:
            continue

        # Convert current ring to float arrays for clipping.
        ring = [np.array([vertex.x(), vertex.y(), vertex.z()], dtype=float)
                for vertex in original_vertices]
        crossed = False
        for plane_index, (origin, normal) in enumerate(planes):
            if len(ring) < 3:
                break
            ring, crossings = _clip_ring(ring, origin, normal)
            if crossings:
                crossed = True
            for index in range(0, len(crossings) - 1, 2):
                section_segments[plane_index].append(
                    (_key(crossings[index]), _key(crossings[index + 1])))

        if len(ring) >= 3:
            if not crossed:
                # Untouched face: reuse original Vertex objects to keep
                # smooth shading between adjacent faces.
                flat_points.extend(original_vertices)
                ring_sizes.append(len(original_vertices))
                attributes = dict(face.attrs)
                if source_color is not None and "color" not in attributes:
                    attributes["color"] = source_color
                face_attributes.append(attributes)
            else:
                # Cut face: add new (possibly interpolated) vertices.
                flat_points.extend(ring)
                ring_sizes.append(len(ring))
                attributes = dict(face.attrs)
                if source_color is not None and "color" not in attributes:
                    attributes["color"] = source_color
                face_attributes.append(attributes)

    # Solid cap faces (the poché), also clipped by remaining box planes.
    cap_attribute = {"color": (*cap_color[:3], 1.0)}
    boolean_caps = {}
    if cap_sections:
        try:
            boolean_caps = _boolean_cap_rings(source, planes)
        except Exception as exc:
            print(f"Group Cutter: Manifold3D cap fallback for {source.name}: {exc}")
        for plane_index, (origin, normal) in enumerate(planes):
            cap_rings = boolean_caps.get(plane_index)
            if cap_rings is None:
                cap_rings = _cap_loops(section_segments[plane_index], normal)
            clipped_rings = []
            for cap_ring in cap_rings:
                # Manifold.slice() sees the whole source; trim each cap by the
                # other planes as well, which is essential for Section Box.
                for other_index, (other_origin, other_normal) in enumerate(planes):
                    if other_index == plane_index or len(cap_ring) < 3:
                        continue
                    cap_ring, _crossings = _clip_ring(
                        cap_ring, other_origin, other_normal)
                if len(cap_ring) >= 3:
                    clipped_rings.append(cap_ring)
            # One correctly oriented cap per contour: duplicating the reverse
            # face would make the result non-manifold.
            for cap_ring in clipped_rings:
                flat_points.extend(cap_ring)
                ring_sizes.append(len(cap_ring))
                face_attributes.append(dict(cap_attribute))

    mesh = Mesh()
    if flat_points:
        # Convert QVector3D objects to arrays for bulk_weld.
        weld_positions = []
        for item in flat_points:
            if hasattr(item, "x"):
                weld_positions.append([item.x(), item.y(), item.z()])
            else:
                weld_positions.append([float(item[0]), float(item[1]), float(item[2])])
        vertices, inverse = mesh.bulk_weld(np.array(weld_positions, dtype=float))
        mesh.add_faces_welded(
            vertices,
            inverse,
            ring_sizes,
            [1] * len(ring_sizes),
            attrs=face_attributes,
        )

    proxy = Group(mesh, name=name)
    proxy.layer = source.layer
    if isinstance(source_material, dict) and "color" not in source_material:
        proxy.material = dict(source_material)
    proxy.hidden = bool(source.hidden)
    proxy.ext = {EXT_KEY: {
        "source_uid": source.uid,
        "source_hidden": bool(source.hidden),
        "kind": kind,
        "parameters": parameters,
        "source_layer": str(source.layer) if source.layer is not None else "",
    }}
    scene.groups.append(proxy)

    # Ocultar o source movendo para uma layer de ocultação (capturada pelo
    # snapshot do IngeTrazo, ao contrário do atributo group.hidden direto).
    if hidden_layer is not None:
        source.layer = hidden_layer.name
    return proxy


def _get_hidden_layer(scene):
    """Retorna (criando se necessário) uma layer invisível para ocultar fontes."""
    for layer in scene.layers:
        if getattr(layer, "name", "") == "Group Cutter · Oculto":
            return layer
    from core.layers import Layer
    hidden_layer = Layer("Group Cutter · Oculto")
    hidden_layer.visible = False
    scene.layers.append(hidden_layer)
    return hidden_layer


def _remove_cuts(scene):
    """Remove proxies/guides and restore every original source visibility."""
    sources_by_uid = {group.uid: group for group in scene.groups}
    proxies = [group for group in scene.groups
               if isinstance(getattr(group, "ext", None), dict)
               and EXT_KEY in group.ext
               and not group.ext[EXT_KEY].get("guide", False)]
    guides = [group for group in scene.groups
              if isinstance(getattr(group, "ext", None), dict)
              and EXT_KEY in group.ext
              and group.ext[EXT_KEY].get("guide", False)]

    restored = 0
    for proxy in proxies:
        data = proxy.ext[EXT_KEY]
        source = sources_by_uid.get(data.get("source_uid"))
        if source is not None:
            # Restaurar a layer original (capturada pelo snapshot).
            original_layer = data.get("source_layer", "")
            if original_layer:
                source.layer = original_layer
            source.hidden = bool(data.get("source_hidden", False))
            restored += 1
        scene.groups.remove(proxy)
    for guide in guides:
        scene.groups.remove(guide)
    return restored


def _plane_axes(orientation, flip=False):
    """Return in-plane axes and the kept-side normal."""
    if orientation == "XZ":
        horizontal = np.array([1.0, 0.0, 0.0])
        vertical = np.array([0.0, 0.0, 1.0])
        normal = np.array([0.0, -1.0, 0.0])
    elif orientation == "YZ":
        horizontal = np.array([0.0, 1.0, 0.0])
        vertical = np.array([0.0, 0.0, 1.0])
        normal = np.array([1.0, 0.0, 0.0])
    else:
        horizontal = np.array([1.0, 0.0, 0.0])
        vertical = np.array([0.0, 1.0, 0.0])
        normal = np.array([0.0, 0.0, -1.0])
    if flip:
        normal = -normal
    return horizontal, vertical, normal


def _box_planes(center, dimensions):
    """Six inward-facing half-spaces defining a measured section box."""
    half = np.array(dimensions, dtype=float) * 0.5
    low, high = center - half, center + half
    return [
        (np.array([low[0], center[1], center[2]]), np.array([1.0, 0.0, 0.0])),
        (np.array([high[0], center[1], center[2]]), np.array([-1.0, 0.0, 0.0])),
        (np.array([center[0], low[1], center[2]]), np.array([0.0, 1.0, 0.0])),
        (np.array([center[0], high[1], center[2]]), np.array([0.0, -1.0, 0.0])),
        (np.array([center[0], center[1], low[2]]), np.array([0.0, 0.0, 1.0])),
        (np.array([center[0], center[1], high[2]]), np.array([0.0, 0.0, -1.0])),
    ]


def _make_guide(scene, kind, center, dimensions, orientation, layer,
                hidden=False, flip=False, cap_color=None):
    """Create a measured wireframe guide as an ordinary editable group."""
    mesh = Mesh()
    if kind == "plane":
        width, height = dimensions
        horizontal, vertical, _normal = _plane_axes(orientation)
        half_width = horizontal * (width * 0.5)
        half_height = vertical * (height * 0.5)
        corners = [
            center - half_width - half_height,
            center + half_width - half_height,
            center + half_width + half_height,
            center - half_width + half_height,
        ]
        for index, point in enumerate(corners):
            following = corners[(index + 1) % 4]
            mesh.add_edge(QVector3D(*point), QVector3D(*following))
        name = f"Measured Section Plane · {width:.2f} × {height:.2f} m"
    else:
        width, depth, height = dimensions
        half = np.array(dimensions, dtype=float) * 0.5
        low, high = center - half, center + half
        corners = [
            (low[0], low[1], low[2]), (high[0], low[1], low[2]),
            (high[0], high[1], low[2]), (low[0], high[1], low[2]),
            (low[0], low[1], high[2]), (high[0], low[1], high[2]),
            (high[0], high[1], high[2]), (low[0], high[1], high[2]),
        ]
        edges = [(0, 1), (1, 2), (2, 3), (3, 0),
                 (4, 5), (5, 6), (6, 7), (7, 4),
                 (0, 4), (1, 5), (2, 6), (3, 7)]
        for first, second in edges:
            mesh.add_edge(QVector3D(*corners[first]),
                          QVector3D(*corners[second]))
        name = (f"Measured Section Box · {width:.2f} × {depth:.2f} × "
                f"{height:.2f} m")

    guide = Group(mesh, name=name)
    guide.layer = layer
    guide.hidden = bool(hidden)
    guide_color = cap_color if cap_color is not None else (0.95, 0.55, 0.10)
    guide.material = {"color": guide_color, "opacity": 1.0}
    guide.ext = {EXT_KEY: {
        "guide": True,
        "kind": kind,
        "center": [float(value) for value in center],
        "dimensions": [float(value) for value in dimensions],
        "orientation": orientation,
        "flip": bool(flip),
        "cap_color": ([float(value) for value in cap_color]
                      if cap_color is not None else None),
    }}
    scene.groups.append(guide)
    return guide


def _selected_sources(scene):
    """Return selected mesh groups that are not generated by this plugin."""
    sources = []
    for item in scene.selection:
        if not isinstance(item, Group):
            continue
        if not getattr(item, "mesh", None) or not item.mesh.faces:
            continue
        data = getattr(item, "ext", None)
        if isinstance(data, dict) and EXT_KEY in data:
            continue
        sources.append(item)
    return sources


def _linked_cut_sources(scene):
    """Recover original groups when only generated proxies are selected."""
    groups_by_uid = {group.uid: group for group in scene.groups}
    sources = []
    for proxy in scene.groups:
        data = getattr(proxy, "ext", None)
        if not isinstance(data, dict) or EXT_KEY not in data:
            continue
        if data[EXT_KEY].get("guide", False):
            continue
        source = groups_by_uid.get(data[EXT_KEY].get("source_uid"))
        if source is not None and source not in sources:
            sources.append(source)
    return sources


def _selection_bounds(sources):
    points = []
    for source in sources:
        points.extend(np.array([vertex.position.x(),
                                vertex.position.y(),
                                vertex.position.z()], dtype=float)
                      for vertex in source.mesh.vertices)
    if not points:
        return None
    return np.min(np.array(points), axis=0), np.max(np.array(points), axis=0)


def _guide_configuration(guide):
    """Read cut parameters from the guide's CURRENT, possibly moved geometry."""
    data = guide.ext[EXT_KEY]
    points = [np.array([vertex.position.x(), vertex.position.y(),
                        vertex.position.z()], dtype=float)
              for vertex in guide.mesh.vertices]
    if not points:
        raise ValueError("The cut guide has no measurable geometry.")
    low = np.min(np.array(points), axis=0)
    high = np.max(np.array(points), axis=0)
    center = (low + high) * 0.5
    kind = data.get("kind", "plane")
    orientation = data.get("orientation", "XY")
    flip = bool(data.get("flip", False))
    if kind == "plane":
        horizontal, vertical, normal = _plane_axes(orientation, flip)
        spans = high - low
        dimensions = (
            max(0.001, abs(float(np.dot(spans, horizontal)))),
            max(0.001, abs(float(np.dot(spans, vertical)))),
        )
        planes = [(center, normal)]
    else:
        dimensions = tuple(max(0.001, float(value)) for value in high - low)
        planes = _box_planes(center, dimensions)
    return kind, center, dimensions, orientation, flip, planes


def _restore_cuts_from_guide(scene, cap_sections=True,
                             cap_colors=None, show_source_layer=False):
    """Rebuild existing cuts after the user moves/resizes their guide."""
    guides = [group for group in scene.groups
              if isinstance(getattr(group, "ext", None), dict)
              and EXT_KEY in group.ext
              and group.ext[EXT_KEY].get("guide", False)]
    if not guides:
        raise ValueError("No measured cut guide was found.")
    guide = guides[0]
    kind, center, dimensions, orientation, flip, planes = \
        _guide_configuration(guide)
    guide_hidden = bool(guide.hidden)

    sources_by_uid = {group.uid: group for group in scene.groups}
    sources = []
    for proxy in list(scene.groups):
        data = getattr(proxy, "ext", None)
        if not isinstance(data, dict) or EXT_KEY not in data:
            continue
        if data[EXT_KEY].get("guide", False):
            continue
        source = sources_by_uid.get(data[EXT_KEY].get("source_uid"))
        if source is not None and source not in sources:
            sources.append(source)
    if not sources:
        raise ValueError("No original groups linked to the cut were found.")

    _remove_cuts(scene)
    # Trazer fontes de volta da hidden layer e garantir visibilidade antes de re-cortar
    hidden_layer = _get_hidden_layer(scene)
    hidden_layer.visible = False
    for source in sources:
        if source not in scene.groups:
            continue
        if isinstance(getattr(source, "ext", None), dict) and EXT_KEY in source.ext:
            source.layer = source.ext[EXT_KEY].get("source_layer", "")
        source.hidden = False
    cap_colors = cap_colors or {}
    created = []

    # Restore must never leave the rebuilt proxy on an invisible layer. The
    # source is moved to the dedicated hidden layer by _clip_group(), while
    # the display proxy stays on a visible layer. Prefer the source's original
    # layer, but fall back to another visible layer if that layer is hidden.
    layers_by_name = {
        str(getattr(layer, "name", "")): layer for layer in scene.layers
    }

    def visible_display_layer(preferred_name):
        preferred = layers_by_name.get(str(preferred_name or ""))
        if preferred is not None and bool(getattr(preferred, "visible", True)):
            return str(preferred.name)
        for layer in scene.layers:
            if (str(getattr(layer, "name", "")) != hidden_layer.name
                    and bool(getattr(layer, "visible", True))):
                return str(layer.name)
        # If the document has no visible display layer, make the preferred
        # layer visible. Original source groups remain on the hidden layer.
        if preferred is not None:
            preferred.visible = True
            return str(preferred.name)
        return None

    for source in sources:
        if source not in scene.groups:
            continue
        original_layer_name = getattr(source, "layer", None)
        # Optional: make the source's original layer visible on request.
        # The source group itself is still moved to the dedicated hidden
        # layer by _clip_group(), so only the regenerated display proxy shows.
        if show_source_layer and original_layer_name is not None:
            source_layer = layers_by_name.get(str(original_layer_name))
            if source_layer is not None:
                source_layer.visible = True
        proxy = _clip_group(
            scene,
            source,
            planes,
            f"{source.name} · Visual Cut",
            kind,
            {
                "center": [float(value) for value in center],
                "dimensions": [float(value) for value in dimensions],
                "orientation": orientation,
                "flip": flip,
                "cap_sections": bool(cap_sections),
                "restored_from_guide": True,
            },
            cap_colors.get(
                str(original_layer_name) if original_layer_name is not None else "",
                (0.35, 0.37, 0.41)),
            cap_sections=cap_sections,
            hidden_layer=hidden_layer,
        )
        display_layer = visible_display_layer(original_layer_name)
        if display_layer is not None:
            proxy.layer = display_layer
        proxy.hidden = False
        created.append(proxy)
    guide_cap_color = guide.ext[EXT_KEY].get("cap_color") if created else None
    _make_guide(scene, kind, center, dimensions, orientation,
                created[0].layer if created else None,
                hidden=guide_hidden, flip=flip, cap_color=guide_cap_color)
    scene.selection.clear()
    scene.selection.update(created)
    return created


def _spin(parent, value, minimum=-1000000.0, maximum=1000000.0):
    field = QDoubleSpinBox(parent)
    field.setRange(minimum, maximum)
    field.setDecimals(3)
    field.setSingleStep(0.10)
    field.setSuffix(" m")
    field.setValue(float(value))
    return field


class GroupCutterPanel(QWidget):
    """Dockable measured plane/box controls for selected-group sections."""

    def __init__(self, viewport, sources):
        super().__init__()
        self._viewport = viewport
        self._sources = list(sources)
        self._layer_colors = {}
        self._layer_color_buttons = {}
        self._color_palette = (
            (0.35, 0.37, 0.41), (0.78, 0.28, 0.22),
            (0.22, 0.48, 0.82), (0.28, 0.65, 0.38),
            (0.88, 0.58, 0.18), (0.62, 0.38, 0.76),
        )
        self.setWindowTitle("Group Cutter")
        self.setMinimumWidth(440)
        self._build_ui()
        self._fit_to_selection()

    def _build_ui(self):
        root = QVBoxLayout(self)
        self._info = QLabel(
            f"Selected source groups: {len(self._sources)}\n"
            "Only these groups are processed. Originals are preserved hidden; "
            "unselected objects remain unchanged."
        )
        self._info.setWordWrap(True)
        root.addWidget(self._info)

        layers_text = []
        for source in self._sources:
            layer = getattr(source, "layer", None)
            layers_text.append(f"• {source.name} → layer: {self._layer_name(self._layer_key(layer))}")
        if layers_text:
            self._layers_info = QLabel("\n".join(layers_text))
        else:
            self._layers_info = QLabel("No layers found in selection.")
        self._layers_info.setWordWrap(True)
        root.addWidget(self._layers_info)

        form = QFormLayout()
        self._mode = QComboBox(self)
        self._mode.addItems(["Section Plane", "Section Box"])
        form.addRow("Cut type", self._mode)

        self._orientation = QComboBox(self)
        self._orientation.addItems(["XY", "XZ", "YZ"])
        form.addRow("Plane orientation", self._orientation)

        self._center = [_spin(self, 0.0) for _axis in range(3)]
        for axis, field in zip("XYZ", self._center):
            form.addRow(f"Center {axis}", field)

        self._width = _spin(self, 4.0, 0.001)
        self._depth = _spin(self, 4.0, 0.001)
        self._height = _spin(self, 3.0, 0.001)
        self._width_label = QLabel("Width", self)
        self._depth_label = QLabel("Height", self)
        self._height_label = QLabel("Height", self)
        form.addRow(self._width_label, self._width)
        form.addRow(self._depth_label, self._depth)
        form.addRow(self._height_label, self._height)

        self._margin = _spin(self, 0.10, 0.0)
        form.addRow("Fit margin", self._margin)
        self._flip = QCheckBox("Flip kept side (default keeps below plane)", self)
        form.addRow(self._flip)
        self._cap = QCheckBox("Cap cross-section (solid poché faces)", self)
        self._cap.setChecked(True)
        form.addRow(self._cap)
        self._layer_color_host = QWidget(self)
        self._layer_color_grid = QGridLayout(self._layer_color_host)
        self._layer_color_grid.setContentsMargins(0, 0, 0, 0)
        form.addRow("Poché colors by layer", self._layer_color_host)
        self._hide_guide = QCheckBox("Hide measured plane/box guide", self)
        form.addRow(self._hide_guide)
        root.addLayout(form)

        fit_button = QPushButton("Fit to selected groups", self)
        fit_button.clicked.connect(self._fit_to_selection)
        root.addWidget(fit_button)

        reposition_button = QPushButton("Reposition guide to source", self)
        reposition_button.clicked.connect(self._reposition_guide_to_source)
        root.addWidget(reposition_button)

        note = QLabel(
            "Plane dimensions size the reference guide; the cut is infinite "
            "and restricted to selected groups. Box dimensions limit the volume. "
            "Poché uses exact solid section polygons from Manifold.slice(), "
            "with a polygon-loop fallback for non-solid geometry. "
            "Remove cuts restores the original groups."
        )
        note.setWordWrap(True)
        note.setEnabled(False)
        root.addWidget(note)

        buttons = QHBoxLayout()
        self._apply = QPushButton("Apply cut", self)
        self._show_source_layer = QCheckBox(
            "Make the source group's layer visible during regeneration", self)
        self._show_source_layer.setChecked(False)
        self._show_source_layer.setToolTip(
            "When enabled, turns on the original layer of each source group. "
            "The original source geometry remains hidden; the regenerated cut is shown.")
        root.addWidget(self._show_source_layer)

        self._restore = QPushButton("Restore from guide", self)
        self._remove = QPushButton("Remove cuts", self)
        self._apply.clicked.connect(self._apply_cut)
        self._restore.clicked.connect(self._restore_cut)
        self._remove.clicked.connect(self._remove_cut)
        buttons.addWidget(self._apply)
        buttons.addWidget(self._restore)
        buttons.addWidget(self._remove)
        root.addLayout(buttons)

        self._status = QLabel("", self)
        self._status.setWordWrap(True)
        root.addWidget(self._status)
        self._mode.currentTextChanged.connect(self._mode_changed)
        self._orientation.currentTextChanged.connect(self._fit_to_selection)
        self._apply.setEnabled(True)
        self._rebuild_layer_colors()
        self._mode_changed()

    @staticmethod
    def _layer_key(layer):
        return str(layer) if layer is not None else ""

    def _layer_name(self, key):
        return key if key else "No layer"

    def _rebuild_layer_colors(self):
        """Create one independently colored poché button per source layer."""
        previous = dict(self._layer_colors)
        self._layer_colors = {}
        self._layer_color_buttons = {}
        while self._layer_color_grid.count():
            item = self._layer_color_grid.takeAt(0)
            widget = item.widget()
            if widget is not None:
                widget.deleteLater()
        keys = []
        for source in self._sources:
            key = self._layer_key(getattr(source, "layer", None))
            if key not in keys:
                keys.append(key)
        for index, key in enumerate(keys):
            color = previous.get(key)
            if color is None:
                color = QColor.fromRgbF(*self._color_palette[
                    index % len(self._color_palette)])
            self._layer_colors[key] = color
            button = QPushButton(self._layer_name(key), self._layer_color_host)
            button.setStyleSheet(
                f"background-color: {color.name()}; "
                f"color: {'black' if color.lightness() > 150 else 'white'};")
            button.clicked.connect(
                lambda _checked=False, layer_key=key:
                    self._choose_layer_color(layer_key))
            self._layer_color_grid.addWidget(button, index // 2, index % 2)
            self._layer_color_buttons[key] = button

    def _choose_layer_color(self, key):
        color = QColorDialog.getColor(
            self._layer_colors[key], self,
            f"Poché color — {self._layer_name(key)}")
        if color.isValid():
            self._layer_colors[key] = color
            button = self._layer_color_buttons[key]
            button.setStyleSheet(
                f"background-color: {color.name()}; "
                f"color: {'black' if color.lightness() > 150 else 'white'};")

    def _cap_color_for(self, source):
        key = self._layer_key(getattr(source, "layer", None))
        color = self._layer_colors.get(key)
        return color.getRgbF()[:3] if color is not None else (0.35, 0.37, 0.41)

    def _cap_colors_value(self):
        return {key: color.getRgbF()[:3]
                for key, color in self._layer_colors.items()}

    def refresh_sources(self):
        """Refresh the selection whenever the docked panel is summoned."""
        self._sources = (_selected_sources(self._viewport.scene)
                         or _linked_cut_sources(self._viewport.scene))
        self._info.setText(
            f"Selected source groups: {len(self._sources)}\n"
            "Only these groups are processed. Originals are preserved hidden; "
            "unselected objects remain unchanged."
        )
        layers_text = []
        for source in self._sources:
            layer = getattr(source, "layer", None)
            layers_text.append(f"• {source.name} → layer: {self._layer_name(self._layer_key(layer))}")
        if layers_text:
            self._layers_info.setText("\n".join(layers_text))
        else:
            self._layers_info.setText("No layers found in selection.")
        self._apply.setEnabled(True)
        self._rebuild_layer_colors()
        if self._sources:
            self._fit_to_selection()

    def _mode_changed(self, *_args):
        is_plane = self._mode.currentText() == "Section Plane"
        self._orientation.setEnabled(is_plane)
        self._flip.setEnabled(is_plane)
        self._height.setVisible(not is_plane)
        self._height_label.setVisible(not is_plane)
        if is_plane:
            self._width_label.setText("Plane width de referência")
            self._depth_label.setText("Plane height de referência")
        else:
            self._width_label.setText("Width (X)")
            self._depth_label.setText("Depth (Y)")
            self._height_label.setText("Height (Z)")
        self._fit_to_selection()

    def _fit_to_selection(self, *_args):
        bounds = _selection_bounds(self._sources)
        if bounds is None:
            return
        low, high = bounds
        center = (low + high) * 0.5
        spans = high - low + 2.0 * self._margin.value()
        for field, value in zip(self._center, center):
            field.setValue(float(value))
        if self._mode.currentText() == "Section Plane":
            orientation = self._orientation.currentText()
            if orientation == "XZ":
                dimensions = (spans[0], spans[2])
            elif orientation == "YZ":
                dimensions = (spans[1], spans[2])
            else:
                dimensions = (spans[0], spans[1])
            self._width.setValue(max(0.001, float(dimensions[0])))
            self._depth.setValue(max(0.001, float(dimensions[1])))
        else:
            for field, value in zip(
                    (self._width, self._depth, self._height), spans):
                field.setValue(max(0.001, float(value)))

    def _reposition_guide_to_source(self):
        """Move the existing cut guide to cover the current source bounds."""
        viewport = self._viewport
        scene = viewport.scene
        sources = _selected_sources(scene)
        if not sources:
            self._status.setText("Select one or more source groups first.")
            return
        bounds = _selection_bounds(sources)
        if bounds is None:
            return
        low, high = bounds
        center = (low + high) * 0.5
        spans = high - low + 2.0 * self._margin.value()

        # Find the existing guide and move it
        guides = [g for g in scene.groups
                  if isinstance(getattr(g, "ext", None), dict)
                  and EXT_KEY in g.ext
                  and g.ext[EXT_KEY].get("guide", False)]
        if not guides:
            self._status.setText("No cut guide found to reposition.")
            return
        guide = guides[0]

        def move_guide(scene):
            kind = guide.ext[EXT_KEY].get("kind", "plane")
            orientation = guide.ext[EXT_KEY].get("orientation", "XY")
            if kind == "plane":
                # Reposition the plane corners
                horizontal, vertical, _normal = _plane_axes(orientation)
                half_width = horizontal * (spans[0] * 0.5)
                half_height = vertical * (spans[1] * 0.5)
                corners = [
                    center - half_width - half_height,
                    center + half_width - half_height,
                    center + half_width + half_height,
                    center - half_width + half_height,
                ]
                vertices = list(guide.mesh.vertices)
                for i, v in enumerate(vertices):
                    if i < len(corners):
                        v.position = QVector3D(*corners[i])
                guide.ext[EXT_KEY]["center"] = [float(c) for c in center]
                guide.ext[EXT_KEY]["dimensions"] = [float(spans[0]), float(spans[1])]
            else:
                # Reposition the box corners
                half = np.array(spans, dtype=float) * 0.5
                box_low, box_high = center - half, center + half
                corners = [
                    (box_low[0], box_low[1], box_low[2]),
                    (box_high[0], box_low[1], box_low[2]),
                    (box_high[0], box_high[1], box_low[2]),
                    (box_low[0], box_high[1], box_low[2]),
                    (box_low[0], box_low[1], box_high[2]),
                    (box_high[0], box_low[1], box_high[2]),
                    (box_high[0], box_high[1], box_high[2]),
                    (box_low[0], box_high[1], box_high[2]),
                ]
                vertices = list(guide.mesh.vertices)
                for i, v in enumerate(vertices):
                    if i < len(corners):
                        v.position = QVector3D(*corners[i])
                guide.ext[EXT_KEY]["center"] = [float(c) for c in center]
                guide.ext[EXT_KEY]["dimensions"] = [float(spans[0]), float(spans[1]), float(spans[2])]
            viewport.notify_scene_changed()
            viewport.update()

        history = viewport.history
        history.execute(SnapshotImport(move_guide))
        self._status.setText("Guide repositioned to source bounds.")
        flash = getattr(viewport, "flash_status", None)
        if callable(flash):
            flash("Guide repositioned to source.", 3000)

    def _parameters(self):
        center = np.array([field.value() for field in self._center], dtype=float)
        is_plane = self._mode.currentText() == "Section Plane"
        if is_plane:
            dimensions = (self._width.value(), self._depth.value())
            orientation = self._orientation.currentText()
            _horizontal, _vertical, normal = _plane_axes(
                orientation, self._flip.isChecked())
            planes = [(center, normal)]
            kind = "plane"
        else:
            dimensions = (
                self._width.value(), self._depth.value(), self._height.value())
            planes = _box_planes(center, dimensions)
            orientation = "XYZ"
            kind = "box"
        return kind, center, dimensions, orientation, planes

    def _apply_cut(self):
        # The dock may have been created before the user selected anything.
        # Read the live selection at click time instead of disabling the button.
        current_sources = (_selected_sources(self._viewport.scene)
                           or _linked_cut_sources(self._viewport.scene))
        if current_sources:
            self._sources = current_sources
        if not self._sources:
            self._status.setText("Select one or more mesh groups first.")
            return
        self._rebuild_layer_colors()
        viewport = self._viewport
        sources = list(self._sources)
        kind, center, dimensions, orientation, planes = self._parameters()
        cap_sections = self._cap.isChecked()
        cap_colors = self._cap_colors_value()
        cap_color = next(iter(cap_colors.values()), (0.35, 0.37, 0.41))
        hide_guide = self._hide_guide.isChecked()
        created = []

        scene = viewport.scene

        # Layer de ocultação é coberta pelo snapshot do IngeTrazo, então o
        # Ctrl+Z restaura os fontes automaticamente. A layer deve permanecer
        # invisível após o corte para ocultar os fontes originais.
        hidden_layer = _get_hidden_layer(scene)
        hidden_layer.visible = False

        def build(scene):
            _remove_cuts(scene)
            for source in sources:
                if source not in scene.groups:
                    continue
                proxy = _clip_group(
                    scene,
                    source,
                    planes,
                    f"{source.name} · Visual Cut",
                    kind,
                    {
                        "center": [float(value) for value in center],
                        "dimensions": [float(value) for value in dimensions],
                        "orientation": orientation,
                        "flip": self._flip.isChecked(),
                        "cap_sections": cap_sections,
                    },
                    cap_colors.get(
                        self._layer_key(getattr(source, "layer", None)),
                        (0.35, 0.37, 0.41)),
                    cap_sections=cap_sections,
                    hidden_layer=hidden_layer,
                )
                created.append(proxy)
                proxy.hidden = False  # Garantir que o proxy fique visível
            if created:
                _make_guide(scene, kind, center, dimensions, orientation,
                            created[0].layer, hidden=hide_guide,
                            flip=self._flip.isChecked(), cap_color=cap_color)
            scene.selection.clear()
            scene.selection.update(created)

        history = viewport.history
        history.execute(SnapshotImport(build))
        if history.last_error:
            self._status.setText("Cut failed: " + str(history.last_error))
            return
        notify = getattr(viewport, "notify_scene_changed", None)
        if callable(notify):
            notify()
        viewport.update()
        self._status.setText(
            f"Created {len(created)} visual cut(s). Other groups were unchanged.")
        flash = getattr(viewport, "flash_status", None)
        if callable(flash):
            flash(f"Group Cutter: {len(created)} visual cut(s) created.", 4000)

    def _restore_cut(self):
        """Rebuild the cut after its measured guide was moved or resized."""
        viewport = self._viewport
        cap_sections = self._cap.isChecked()
        cap_colors = self._cap_colors_value()
        result = {"count": 0}

        def restore(scene):
            created = _restore_cuts_from_guide(
                scene, cap_sections=cap_sections,
                cap_colors=cap_colors,
                show_source_layer=self._show_source_layer.isChecked())
            result["count"] = len(created)

        history = viewport.history
        history.execute(SnapshotImport(restore))
        if history.last_error:
            self._status.setText("Restore failed: " + str(history.last_error))
            return
        notify = getattr(viewport, "notify_scene_changed", None)
        if callable(notify):
            notify()
        viewport.update()
        self._status.setText(
            f"Restored {result['count']} cut(s) from the guide's current position.")

    def _remove_cut(self):
        viewport = self._viewport
        result = {"count": 0}

        def restore(scene):
            result["count"] = _remove_cuts(scene)
            scene.selection.clear()

        history = viewport.history
        history.execute(SnapshotImport(restore))
        if history.last_error:
            self._status.setText("Restore failed: " + str(history.last_error))
            return
        notify = getattr(viewport, "notify_scene_changed", None)
        if callable(notify):
            notify()
        viewport.update()
        self._status.setText(
            f"Removed visual cuts and restored {result['count']} original group(s).")


class GroupCutterTool(Tool):
    """Extensions-menu entry for non-destructive selected-group sections."""

    name = "Group Cutter"
    shortcut = None
    description = (
        "Create measured visual section planes or boxes for selected groups, "
        "without modifying or hiding unselected objects."
    )
    uses_snap = False

    def on_activate(self, viewport) -> None:
        summon = getattr(viewport.window(), "_group_cutter_summon", None)
        if callable(summon):
            summon()
            return
        # Standalone fallback if the extension API did not create the dock.
        panel = GroupCutterPanel(viewport, _selected_sources(viewport.scene))
        viewport.window()._group_cutter_fallback = panel
        panel.show()

    def on_deactivate(self, viewport) -> None:
        pass


def setup(app) -> None:
    """Register the dockable panel in the side tray alongside other plugins."""
    panel = GroupCutterPanel(app.viewport, _selected_sources(app.scene))
    dock = app.add_panel("Group Cutter", panel, panel="group_cutter")

    def summon() -> None:
        panel.refresh_sources()
        app.show_panel(dock)

    app.window._group_cutter_panel = panel
    app.window._group_cutter_summon = summon

    app.add_menu_action(
        "Extensions/Group Cutter",
        summon,
        shortcut="Ctrl+Shift+B",
        description="Create measured visual section planes or boxes for selected groups.",
    )
