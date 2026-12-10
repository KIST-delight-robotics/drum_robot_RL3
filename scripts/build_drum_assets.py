"""Generate the drum USD assets in assets/instruments/ from the dimensions below.

    python scripts/build_drum_assets.py

Re-run after changing a dimension or a material value; the files are overwritten.

The kit is a Roland VAD307. In every asset the origin is the centre of the playing
surface and +z is its normal. Each trigger zone of the real pad is a separate collider.

    Mesh pads (snare, toms)                   Cymbal pads (hi-hat, crashes, ride)
    /Pad                                      /Cymbal
      visuals/      center, shell, rim          visuals/      body
      collisions/   center, shell, rim          collisions/   bow, bell, edge
      physics_materials/center                  physics_materials/surface

Colliders are static and are not rendered, so mass and inertia are not used; the
manufacturer's mass is recorded in the comments for reference. Stands are not modelled.
"""

import math
from pathlib import Path

from isaaclab.app import AppLauncher

simulation_app = AppLauncher(headless=True).app

from pxr import Gf, PhysxSchema, Usd, UsdGeom, UsdPhysics, UsdShade

ASSET_DIR = Path(__file__).resolve().parents[1] / "assets" / "instruments"
INCH = 0.0254

# Thickness of the head disc. A modelling choice, not a property of the real pad:
# the head and the shell together span the real shell depth.
HEAD_THICKNESS = 0.01
RING_COLLISION_SEGMENTS = 48
RING_VISUAL_SEGMENTS = 64

# Mesh pads. Trigger zones: center (the drum head, everything inside the rim), rim.
# The prims are named "center", not "head", because the robot has head joints.
#   shell_radius, shell_depth  manufacturer's specification (nominal shell size)
#   head_radius                radius of the playing surface. NOT PUBLISHED and not measured:
#                              provisionally equal to the nominal shell radius
#   rim_width, rim_height      ESTIMATES: not published, not measured
#   restitution, friction      drum_robot_RL2 estimates (middle of its ranges), not measured
# The overall dimensions (W x D x H) include lugs and brackets and are not used for the shape.
PADS = {
    # Snare: Roland PDA120LS-BK. 12 x 4 inch shell, overall 0.345 x 0.324 x 0.125 m, 2.0 kg.
    # https://www.roland.com/global/products/pda120ls-bk/specifications/
    "pda120ls": dict(
        color=(0.55, 0.08, 0.08),  # display colour only, to tell the drums apart
        shell_radius=0.1524,
        head_radius=0.1524,
        shell_depth=0.1016,
        rim_width=0.012,
        rim_height=0.010,
        restitution=0.775,  # ESTIMATE. RL2: 0.70-0.85, tight mesh head
        friction=0.3,  # ESTIMATE: smooth lacquered stick on woven mesh. RL2 used 0.3-0.5
    ),
    # Tom 3 (floor): Roland PDA120L-BK. 12 x 4 inch shell, overall 0.345 x 0.380 x 0.125 m, 2.3 kg.
    # https://www.roland.com/global/products/pda120l-bk/specifications/
    "pda120l": dict(
        color=(0.08, 0.18, 0.5),  # display colour only, to tell the drums apart
        shell_radius=0.1524,
        head_radius=0.1524,
        shell_depth=0.1016,
        rim_width=0.012,
        rim_height=0.010,
        # ESTIMATE: same as the snare. Same head size and, on the real kit, same tension.
        # RL2 used 0.50-0.70.
        restitution=0.775,
        friction=0.3,  # ESTIMATE, as for the snare. RL2 used 0.3-0.5
    ),
    # Tom 1 and tom 2: Roland PDA100L-BK. 10 x 4 inch shell, overall 0.295 x 0.330 x 0.125 m, 1.9 kg.
    # https://www.roland.com/global/products/pda100l-bk/specifications/
    "pda100l": dict(
        color=(0.08, 0.4, 0.18),  # display colour only, to tell the drums apart
        shell_radius=0.127,
        head_radius=0.127,
        shell_depth=0.1016,
        rim_width=0.012,
        rim_height=0.010,
        # ESTIMATE, not measured. On the real kit a dropped stick bounces more on these than
        # on the 12 inch pads (about 4 bounces against 3), so it is set above them; how far
        # above is a guess. RL2 used 0.50-0.70.
        restitution=0.85,
        friction=0.3,  # ESTIMATE, as for the snare. RL2 used 0.3-0.5
    ),
}

# Cymbal pads: a shallow dome with a bell at the centre, thin at the edge, with a flat
# underside. Trigger zones: bow and edge, and the bell on the ride. All four pads are
# given the same bell shape.
#   radius                     half of the manufacturer's overall width
#   thickness                  ESTIMATE of the thickness at the centre, bell excluded (the value
#                              drum_robot_RL2 used). It is not the overall height, which
#                              includes the mount and, for the hi-hat, the lower unit
#   edge_thickness             ESTIMATE of the thickness at the rim of the pad
#   edge_width                 ESTIMATE: radial width of the edge zone
#   restitution, friction      drum_robot_RL2 estimates (middle of its ranges), not measured
CYMBALS = {
    # Hi-hat: Roland VH-10. 12 inch, overall 0.314 x 0.314 x 0.103 m, 1.2 kg. Top pad only.
    # https://www.roland.com/global/products/vh-10/specifications/
    "vh10": dict(
        color=(0.8, 0.65, 0.15),  # display colour only, to tell the drums apart
        radius=0.157,
        thickness=0.015,
        edge_thickness=0.003,
        edge_width=0.02,
        restitution=0.50,  # RL2: 0.40-0.60, closed rubber hi-hat
        friction=0.8,  # RL2: 0.6-1.0, wooden tip on rubber
    ),
    # Crash 1 and crash 2: Roland CY-12C-T. 12 inch, overall 0.305 x 0.305 x 0.047 m, 0.83 kg.
    "cy12ct": dict(
        color=(0.85, 0.4, 0.1),  # display colour only, to tell the drums apart
        radius=0.1525,
        thickness=0.015,
        edge_thickness=0.003,
        edge_width=0.02,
        restitution=0.40,  # RL2: 0.30-0.50, rubber cymbal pad
        friction=0.8,  # RL2: 0.6-1.0
    ),
    # Ride: Roland CY-14R-T. 14 inch, overall 0.356 x 0.356 x 0.057 m, 1.2 kg.
    # https://www.roland.com/global/products/cy-14r-t/specifications/
    "cy14rt": dict(
        color=(0.45, 0.2, 0.6),  # display colour only, to tell the drums apart
        radius=0.178,
        thickness=0.015,
        edge_thickness=0.003,
        edge_width=0.02,
        restitution=0.40,  # RL2: 0.30-0.50, rubber cymbal pad
        friction=0.8,  # RL2: 0.6-1.0
    ),
}


def add_mesh(stage, path, points, counts, indices, color=None):
    mesh = UsdGeom.Mesh.Define(stage, path)
    mesh.CreatePointsAttr([Gf.Vec3f(*point) for point in points])
    mesh.CreateFaceVertexCountsAttr(counts)
    mesh.CreateFaceVertexIndicesAttr(indices)
    mesh.CreateSubdivisionSchemeAttr("none")
    mesh.CreateDoubleSidedAttr(True)
    xs, ys, zs = zip(*points)
    mesh.CreateExtentAttr([(min(xs), min(ys), min(zs)), (max(xs), max(ys), max(zs))])
    if color is not None:
        mesh.CreateDisplayColorAttr([Gf.Vec3f(*color)])
    return mesh.GetPrim()


def add_convex_collider(stage, path, points, counts, indices, material):
    """A static collider from a convex mesh. PhysX uses the convex hull of the points."""
    prim = add_mesh(stage, path, points, counts, indices)
    UsdPhysics.CollisionAPI.Apply(prim)
    UsdPhysics.MeshCollisionAPI.Apply(prim).CreateApproximationAttr("convexHull")
    bind_physics_material(prim, material)


def dome_mesh(radius, top, z_bottom, segments, rings):
    """A solid of revolution with top surface z = top(r) out to `radius` and a flat bottom."""
    points = [(0.0, 0.0, top(0.0)), (0.0, 0.0, z_bottom)]
    for j in range(1, rings + 1):
        r = radius * j / rings
        points += [(r * math.cos(2 * math.pi * i / segments), r * math.sin(2 * math.pi * i / segments), top(r)) for i in range(segments)]
    points += [(radius * math.cos(2 * math.pi * i / segments), radius * math.sin(2 * math.pi * i / segments), z_bottom) for i in range(segments)]

    def ring(j, i):  # j = 1..rings: top surface; j = rings + 1: bottom rim
        return 2 + (j - 1) * segments + i % segments

    counts, indices = [], []
    for i in range(segments):
        counts += [3]
        indices += [0, ring(1, i), ring(1, i + 1)]  # centre of the top
        for j in range(1, rings + 1):  # rest of the top, then the side wall
            counts += [4]
            indices += [ring(j, i), ring(j + 1, i), ring(j + 1, i + 1), ring(j, i + 1)]
        counts += [3]
        indices += [1, ring(rings + 1, i + 1), ring(rings + 1, i)]  # bottom
    return points, counts, indices


def add_cylinder(stage, path, radius, height, z_centre):
    cylinder = UsdGeom.Cylinder.Define(stage, path)
    cylinder.CreateRadiusAttr(radius)
    cylinder.CreateHeightAttr(height)
    cylinder.CreateAxisAttr("Z")
    cylinder.CreateExtentAttr([(-radius, -radius, -height / 2), (radius, radius, height / 2)])
    cylinder.AddTranslateOp().Set(Gf.Vec3d(0.0, 0.0, z_centre))
    return cylinder.GetPrim()


def add_disc_mesh(stage, path, radius, z_bottom, z_top, color):
    """A solid cylinder as a mesh. Used for visuals: a Cylinder prim is rendered with few sides."""
    n = RING_VISUAL_SEGMENTS
    points = [Gf.Vec3f(0.0, 0.0, z_bottom), Gf.Vec3f(0.0, 0.0, z_top)]
    for i in range(n):
        c, s = math.cos(2 * math.pi * i / n), math.sin(2 * math.pi * i / n)
        points += [Gf.Vec3f(radius * c, radius * s, z_bottom), Gf.Vec3f(radius * c, radius * s, z_top)]
    counts, indices = [], []
    for i in range(n):
        a, b = 2 + 2 * i, 2 + 2 * ((i + 1) % n)
        counts += [4, 3, 3]
        indices += [a, b, b + 1, a + 1]  # side
        indices += [1, a + 1, b + 1]  # top
        indices += [0, b, a]  # bottom
    mesh = UsdGeom.Mesh.Define(stage, path)
    mesh.CreatePointsAttr(points)
    mesh.CreateFaceVertexCountsAttr(counts)
    mesh.CreateFaceVertexIndicesAttr(indices)
    mesh.CreateSubdivisionSchemeAttr("none")
    mesh.CreateDoubleSidedAttr(True)
    mesh.CreateExtentAttr([(-radius, -radius, z_bottom), (radius, radius, z_top)])
    mesh.CreateDisplayColorAttr([Gf.Vec3f(*color)])


def add_ring_mesh(stage, path, inner_radius, outer_radius, z_bottom, z_top, color):
    """A ring with a rectangular cross-section."""
    n = RING_VISUAL_SEGMENTS
    points, counts, indices = [], [], []
    for i in range(n):
        c, s = math.cos(2 * math.pi * i / n), math.sin(2 * math.pi * i / n)
        # Cross-section corners: inner bottom, outer bottom, outer top, inner top.
        for radius, z in ((inner_radius, z_bottom), (outer_radius, z_bottom), (outer_radius, z_top), (inner_radius, z_top)):
            points.append(Gf.Vec3f(radius * c, radius * s, z))
    for i in range(n):
        a, b = 4 * i, 4 * ((i + 1) % n)
        for k in range(4):  # the four sides of the cross-section
            counts.append(4)
            indices += [a + k, b + k, b + (k + 1) % 4, a + (k + 1) % 4]
    mesh = UsdGeom.Mesh.Define(stage, path)
    mesh.CreatePointsAttr(points)
    mesh.CreateFaceVertexCountsAttr(counts)
    mesh.CreateFaceVertexIndicesAttr(indices)
    mesh.CreateSubdivisionSchemeAttr("none")
    mesh.CreateDoubleSidedAttr(True)
    mesh.CreateExtentAttr([(-outer_radius, -outer_radius, z_bottom), (outer_radius, outer_radius, z_top)])
    mesh.CreateDisplayColorAttr([Gf.Vec3f(*color)])


def add_ring_collider(stage, path, profile, material=None):
    """A ring as one collider prim. profile: corners (radius, z) of its cross-section, in order.

    A ring is not convex, so PhysX splits the mesh into convex pieces when it loads it.
    It stays one prim, which is what lets a contact sensor report the ring as one zone.
    """
    n, k = RING_COLLISION_SEGMENTS, len(profile)
    points, counts, indices = [], [], []
    for i in range(n):
        c, s = math.cos(2 * math.pi * i / n), math.sin(2 * math.pi * i / n)
        points += [(radius * c, radius * s, z) for radius, z in profile]
    for i in range(n):
        a, b = k * i, k * ((i + 1) % n)
        for j in range(k):  # the sides of the cross-section
            counts.append(4)
            indices += [a + j, b + j, b + (j + 1) % k, a + (j + 1) % k]
    prim = add_mesh(stage, path, points, counts, indices)
    UsdPhysics.CollisionAPI.Apply(prim)
    UsdPhysics.MeshCollisionAPI.Apply(prim).CreateApproximationAttr("convexDecomposition")
    decomposition = PhysxSchema.PhysxConvexDecompositionCollisionAPI.Apply(prim)
    decomposition.CreateMaxConvexHullsAttr(32)
    decomposition.CreateHullVertexLimitAttr(16)
    decomposition.CreateShrinkWrapAttr(True)
    if material is not None:
        bind_physics_material(prim, material)


def bind_physics_material(prim, material):
    UsdShade.MaterialBindingAPI.Apply(prim).Bind(material, UsdShade.Tokens.weakerThanDescendants, "physics")


def new_stage(name, root):
    path = ASSET_DIR / f"{name}.usda"
    path.unlink(missing_ok=True)
    stage = Usd.Stage.CreateNew(str(path))
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)
    stage.SetDefaultPrim(UsdGeom.Xform.Define(stage, root).GetPrim())
    UsdGeom.Xform.Define(stage, f"{root}/visuals")
    UsdGeom.Xform.Define(stage, f"{root}/collisions").CreatePurposeAttr(UsdGeom.Tokens.guide)  # not rendered
    UsdGeom.Scope.Define(stage, f"{root}/physics_materials")
    return stage, path


def add_contact_material(stage, path, restitution, friction):
    """Contact material of a playing surface.

    A contact uses the combine mode of highest priority among the two materials
    (average < min < multiply < max). Against a stick with the default material
    (friction 0.5, restitution 0), "max" restitution gives this material's value and
    "min" friction gives the smaller of the two.
    """
    material = UsdShade.Material.Define(stage, path)
    physics = UsdPhysics.MaterialAPI.Apply(material.GetPrim())
    physics.CreateStaticFrictionAttr(friction)
    physics.CreateDynamicFrictionAttr(friction)
    physics.CreateRestitutionAttr(restitution)
    physx = PhysxSchema.PhysxMaterialAPI.Apply(material.GetPrim())
    physx.CreateFrictionCombineModeAttr("min")
    physx.CreateRestitutionCombineModeAttr("max")
    return material


def save(stage, path):
    stage.GetRootLayer().Save()
    print(f"wrote {path}  ({len(list(stage.Traverse()))} prims)", flush=True)


def build_cymbal(name, color, radius, thickness, edge_thickness, edge_width, restitution, friction):
    stage, path = new_stage(name, "/Cymbal")
    material = add_contact_material(stage, "/Cymbal/physics_materials/surface", restitution, friction)

    # Shape choices, not measured: the bell occupies the inner quarter of the radius and
    # rises as high again as the dome, so the centre stands twice as high above the rim.
    bell_radius = radius / 4
    bell_height = thickness - edge_thickness

    def dome(r):
        """Bow surface: level at the centre (z = 0), falling as a parabola to the rim,
        where the pad is edge_thickness thick."""
        return -(thickness - edge_thickness) * (r / radius) ** 2

    def top(r):
        """Dome plus the bell, a smooth bump that meets the dome with no step."""
        bump = bell_height * (1 - (r / bell_radius) ** 2) ** 2 if r < bell_radius else 0.0
        return dome(r) + bump

    add_mesh(stage, "/Cymbal/visuals/body", *dome_mesh(radius, top, -thickness, RING_VISUAL_SEGMENTS, 32), color)

    # A GPU convex hull holds at most 64 vertices: 1 + 3 rings x 15 + 15 on the bottom + 1 = 62.
    # Bow: the dome inside the edge zone, without the bell.
    bow_radius = radius - edge_width
    add_convex_collider(stage, "/Cymbal/collisions/bow", *dome_mesh(bow_radius, dome, -thickness, 15, 3), material)
    # Bell: sits on the bow. Its lower flank is slightly concave, which the hull bridges.
    add_convex_collider(
        stage, "/Cymbal/collisions/bell", *dome_mesh(bell_radius, top, dome(bell_radius) - 0.002, 15, 3), material
    )

    # Edge: the outer ring, following the dome.
    add_ring_collider(
        stage,
        "/Cymbal/collisions/edge",
        [(bow_radius, -thickness), (radius, -thickness), (radius, top(radius)), (bow_radius, top(bow_radius))],
        material,
    )
    save(stage, path)


def build_pad(name, color, shell_radius, head_radius, shell_depth, rim_width, rim_height, restitution, friction):
    stage, path = new_stage(name, "/Pad")
    white = (0.85, 0.85, 0.85)
    shell_height = shell_depth - HEAD_THICKNESS
    shell_centre = -HEAD_THICKNESS - shell_height / 2

    add_disc_mesh(stage, "/Pad/visuals/center", head_radius, -HEAD_THICKNESS, 0.0, white)
    add_disc_mesh(stage, "/Pad/visuals/shell", shell_radius, -shell_depth, -HEAD_THICKNESS, color)
    add_ring_mesh(stage, "/Pad/visuals/rim", head_radius, head_radius + rim_width, -HEAD_THICKNESS, rim_height, color)

    head_material = add_contact_material(stage, "/Pad/physics_materials/center", restitution, friction)
    head = add_cylinder(stage, "/Pad/collisions/center", head_radius, HEAD_THICKNESS, -HEAD_THICKNESS / 2)
    UsdPhysics.CollisionAPI.Apply(head)
    bind_physics_material(head, head_material)
    UsdPhysics.CollisionAPI.Apply(add_cylinder(stage, "/Pad/collisions/shell", shell_radius, shell_height, shell_centre))
    # The rim surrounds the head and stands rim_height above it. It has no material of
    # its own: no value is known, so the simulation default applies.
    add_ring_collider(
        stage,
        "/Pad/collisions/rim",
        [
            (head_radius, -HEAD_THICKNESS),
            (head_radius + rim_width, -HEAD_THICKNESS),
            (head_radius + rim_width, rim_height),
            (head_radius, rim_height),
        ],
    )
    save(stage, path)


if __name__ == "__main__":
    ASSET_DIR.mkdir(parents=True, exist_ok=True)
    for pad_name, pad in PADS.items():
        build_pad(pad_name, **pad)
    for cymbal_name, cymbal in CYMBALS.items():
        build_cymbal(cymbal_name, **cymbal)
    simulation_app.close()
