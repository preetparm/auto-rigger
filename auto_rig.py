import bpy, bmesh, sys, json, math, re, struct
from mathutils import Vector

argv = sys.argv[sys.argv.index("--") + 1:]
args = {argv[i].lstrip("-"): argv[i + 1] for i in range(0, len(argv), 2)}
mode = args.get("mode")
SC = 10.0  # temporary scale-up so Bone Heat weighting is numerically stable

REQUIRED_PINS = [
    "hips", "spine", "chest", "neck", "head", "eye.L", "eye.R", "lip.U", "lip.D", "mouth.L", "mouth.R",
    "shoulder.L", "elbow.L", "wrist.L", "hand.L", "shoulder.R", "elbow.R", "wrist.R", "hand.R",
    "hip.L", "knee.L", "ankle.L", "toe.L", "hip.R", "knee.R", "ankle.R", "toe.R",
]

BLINK_WORDS = ("blink", "eyeclose", "eye_close", "eyesclosed", "eyes_closed", "eyelid", "wink", "eyeshut")
EYE_WORDS = ("eye", "cornea", "iris", "pupil", "sclera")
EYE_SKIP = ("lash", "brow", "lid", "glass", "shadow", "socket")


def bn(name):
    """Bone names use '_' instead of '.', because three.js GLTFLoader strips '.' from node names."""
    return name.replace(".", "_")


def clear_scene():
    bpy.ops.wm.read_factory_settings(use_empty=True)


def is_eye_mesh(name):
    n = name.lower()
    if any(s in n for s in EYE_SKIP):
        return False
    return any(w in n for w in EYE_WORDS)


def select_only(objs, active=None):
    bpy.ops.object.select_all(action='DESELECT')
    for o in objs:
        o.select_set(True)
    bpy.context.view_layer.objects.active = active if active else objs[0]


def inspect_scene():
    report = {
        "has_blink_shapekeys": [], "has_eyelid_bones": [], "separate_eye_meshes": [],
        "has_shapekeys": False, "mesh_count": 0, "recommended_mode": "weighted_lids",
    }
    for obj in bpy.context.scene.objects:
        if obj.type == 'MESH':
            report["mesh_count"] += 1
            if obj.data.shape_keys:
                report["has_shapekeys"] = True
                for kb in obj.data.shape_keys.key_blocks:
                    if any(t in kb.name.lower() for t in BLINK_WORDS):
                        report["has_blink_shapekeys"].append(f"{obj.name}:{kb.name}")
            if is_eye_mesh(obj.name):
                report["separate_eye_meshes"].append(obj.name)
        elif obj.type == 'ARMATURE':
            for b in obj.data.bones:
                if any(t in b.name.lower() for t in BLINK_WORDS):
                    report["has_eyelid_bones"].append(b.name)
    if report["has_blink_shapekeys"]:
        report["recommended_mode"] = "keep_shapekeys"
    elif report["has_eyelid_bones"]:
        report["recommended_mode"] = "bones_only"   # only when the file already has real eyelid bones
    else:
        report["recommended_mode"] = "weighted_lids"
    return report


def load_all_meshes(filepath, join_all=True):
    bpy.ops.import_scene.gltf(filepath=filepath)
    meshes = [o for o in bpy.context.scene.objects if o.type == 'MESH']
    if not meshes:
        raise RuntimeError("No mesh found in GLB file.")

    select_only(meshes)
    bpy.ops.object.parent_clear(type='CLEAR_KEEP_TRANSFORM')
    for o in list(bpy.context.scene.objects):
        if o.type != 'MESH':
            bpy.data.objects.remove(o, do_unlink=True)  # old armatures, empties
    for m in meshes:  # drop any old rig data so the new rig starts clean
        for mod in list(m.modifiers):
            if mod.type == 'ARMATURE':
                m.modifiers.remove(mod)
        m.vertex_groups.clear()

    if join_all and len(meshes) > 1:
        select_only(meshes)
        bpy.ops.object.join()
        meshes = [bpy.context.active_object]

    for m in meshes:
        select_only([m])
        bpy.ops.object.transform_apply(location=True, rotation=True, scale=True)
    return meshes


def get_combined_bounds(meshes):
    pts = []
    for obj in meshes:
        pts.extend([obj.matrix_world @ Vector(c) for c in obj.bound_box])
    return (
        min(p.x for p in pts), max(p.x for p in pts),
        min(p.y for p in pts), max(p.y for p in pts),
        min(p.z for p in pts), max(p.z for p in pts),
    )


def raycast_center(obj, x, z, min_y, max_y, depth=None):
    """Return Y between front and back surface. depth=None -> middle, 0.1 -> 10% behind the front surface."""
    hit_f, loc_f, _, _ = obj.ray_cast(Vector((x, min_y - 1.0, z)), Vector((0, 1, 0)))
    hit_b, loc_b, _, _ = obj.ray_cast(Vector((x, max_y + 1.0, z)), Vector((0, -1, 0)))
    if hit_f and hit_b:
        f = 0.5 if depth is None else depth
        return loc_f.y + (loc_b.y - loc_f.y) * f
    return (min_y + max_y) / 2.0


def to_three(v):
    return [round(v[0], 4), round(v[2], 4), round(-v[1], 4)]


def to_blender(v):
    return Vector((v[0], -v[2], v[1]))


def hex_to_rgba(hex_str, default=(0.85, 0.68, 0.56)):
    h = (hex_str or "").lstrip("#")
    if len(h) != 6:
        r, g, b = default
        return (r ** 2.2, g ** 2.2, b ** 2.2, 1.0)
    r, g, b = int(h[0:2], 16) / 255.0, int(h[2:4], 16) / 255.0, int(h[4:6], 16) / 255.0
    return (r ** 2.2, g ** 2.2, b ** 2.2, 1.0)


def make_material(name, rgba, roughness=0.65):
    mat = bpy.data.materials.new(name)
    mat.use_nodes = True
    bsdf = mat.node_tree.nodes.get("Principled BSDF")
    if bsdf:
        bsdf.inputs["Base Color"].default_value = rgba
        bsdf.inputs["Roughness"].default_value = roughness
    mat.diffuse_color = rgba
    return mat


def read_gltf_materials(path):
    """Read material definitions (alphaMode, alphaCutoff, doubleSided) from the ORIGINAL .glb."""
    try:
        with open(path, "rb") as f:
            data = f.read()
        if data[:4] != b"glTF":
            return {}
        clen, _ = struct.unpack("<II", data[12:20])
        js = json.loads(data[20:20 + clen].decode("utf-8"))
        return {m.get("name", ""): m for m in js.get("materials", [])}
    except Exception as e:
        print("RIG_WARN could not read original materials:", e)
        return {}


def restore_material_flags(defs):
    """Make sure transparent hair/ear cards keep their transparency in the exported file."""
    for mat in bpy.data.materials:
        d = defs.get(mat.name) or defs.get(re.sub(r"\.\d{3}$", "", mat.name))
        if not d:
            continue
        try:
            mat.blend_method = {"BLEND": "BLEND", "MASK": "CLIP"}.get(d.get("alphaMode", "OPAQUE"), "OPAQUE")
            mat.alpha_threshold = float(d.get("alphaCutoff", 0.5))
            mat.use_backface_culling = not d.get("doubleSided", False)
        except Exception as e:
            print("RIG_WARN material flags skipped for", mat.name, e)


def smoothstep(e0, e1, x):
    if e1 == e0:
        return 0.0 if x < e0 else 1.0
    t = max(0.0, min(1.0, (x - e0) / (e1 - e0)))
    return t * t * (3.0 - 2.0 * t)


def create_eyelid_with_lash(name, center, radius, skin_mat, lash_mat):
    """Curved upper-eyelid dome + lash rim centred on the eye pivot."""
    mesh = bpy.data.meshes.new(f"{name}_Mesh")
    obj = bpy.data.objects.new(name, mesh)
    bpy.context.collection.objects.link(obj)

    bm = bmesh.new()
    bmesh.ops.create_uvsphere(bm, u_segments=20, v_segments=14, radius=radius)
    to_del = [v for v in bm.verts if v.co.z < -radius * 0.02 or v.co.y > radius * 0.25]
    bmesh.ops.delete(bm, geom=to_del, context='VERTS')
    bm.to_mesh(mesh)
    bm.free()

    obj.location = center
    obj.rotation_euler = (math.radians(52), 0.0, 0.0)
    obj.data.materials.append(skin_mat)
    solid = obj.modifiers.new("Solidify", 'SOLIDIFY')
    solid.thickness = radius * 0.14
    solid.offset = 1.0

    lash_mesh = bpy.data.meshes.new(f"{name}_LashMesh")
    lash_obj = bpy.data.objects.new(f"{name}_Lash", lash_mesh)
    bpy.context.collection.objects.link(lash_obj)

    bm_l = bmesh.new()
    steps = 14
    r_inner, r_outer = radius * 1.02, radius * 1.24
    verts_in, verts_out = [], []
    for i in range(steps + 1):
        ang = math.radians(-165 + (150 * i / steps))
        cx, cy = math.cos(ang), math.sin(ang)
        verts_in.append(bm_l.verts.new((cx * r_inner, cy * r_inner, 0.0)))
        verts_out.append(bm_l.verts.new((cx * r_outer, cy * r_outer, -radius * 0.06)))
    for i in range(steps):
        bm_l.faces.new((verts_in[i], verts_in[i + 1], verts_out[i + 1], verts_out[i]))
    bm_l.to_mesh(lash_mesh)
    bm_l.free()

    lash_obj.location = center
    lash_obj.rotation_euler = (math.radians(52), 0.0, 0.0)
    lash_obj.data.materials.append(lash_mat)
    l_solid = lash_obj.modifiers.new("Solidify", 'SOLIDIFY')
    l_solid.thickness = radius * 0.08
    l_solid.offset = 0.0

    for o in (obj, lash_obj):
        select_only([o])
        bpy.ops.object.convert(target='MESH')
        bpy.ops.object.transform_apply(location=True, rotation=True, scale=True)

    select_only([obj, lash_obj], obj)
    bpy.ops.object.join()
    return obj


def eye_mesh_info(eye_meshes, P):
    """For separate eyeball meshes: centre + radius per side (works even if both eyes are one mesh)."""
    sides = {"L": [], "R": []}
    for em in eye_meshes:
        mw = em.matrix_world
        for v in em.data.vertices:
            p = mw @ v.co
            s = "L" if (p - P["eye.L"]).length <= (p - P["eye.R"]).length else "R"
            sides[s].append(p)
    info = {}
    for s, pts in sides.items():
        if len(pts) < 4:
            continue
        c = sum(pts, Vector()) / len(pts)
        r = max(max(p[i] for p in pts) - min(p[i] for p in pts) for i in range(3)) / 2.0
        info[s] = (c, r)
    return info


def fill_unweighted(obj, arm_obj):
    """Bone Heat sometimes fails on messy meshes. Give any vertex with no weight to its nearest bone."""
    segs = []
    for b in arm_obj.data.bones:
        if b.use_deform:
            segs.append((b.name, arm_obj.matrix_world @ b.head_local, arm_obj.matrix_world @ b.tail_local))
    if not segs:
        return 0
    mw, n = obj.matrix_world, 0
    for v in obj.data.vertices:
        if sum(g.weight for g in v.groups) > 1e-6:
            continue
        p = mw @ v.co
        best, bd = None, 1e18
        for name, a, b in segs:
            ab = b - a
            t = max(0.0, min(1.0, (p - a).dot(ab) / max(ab.length_squared, 1e-12)))
            d = (a + ab * t - p).length_squared
            if d < bd:
                bd, best = d, name
        vg = obj.vertex_groups.get(best) or obj.vertex_groups.new(name=best)
        vg.add([v.index], 1.0, 'REPLACE')
        n += 1
    return n


def clamp_head_region(obj, head_z, ed):
    """Everything above the chin belongs to the head bone (ears, hair, face). Fixes ears/hair being
    dragged by arm or chest bones, which happens with detached mesh pieces. Smooth transition at the chin."""
    vgs = obj.vertex_groups
    head = vgs.get("head") or vgs.new(name="head")
    mw = obj.matrix_world
    lo, hi = head_z - 0.3 * ed, head_z + 0.3 * ed
    n = 0
    for v in obj.data.vertices:
        z = (mw @ v.co).z
        if z < lo:
            continue
        f = smoothstep(lo, hi, z)
        moved, others = 0.0, []
        for g in v.groups:
            if g.group != head.index and g.weight > 0.0:
                others.append((g.group, g.weight))
        if not others:
            continue
        for gi, wt in others:
            vgs[gi].add([v.index], wt * (1.0 - f), 'REPLACE')
            moved += wt * f
        head.add([v.index], moved, 'ADD')
        n += 1
    return n


def smooth_all_weights(obj, factor=0.5, repeat=2):
    """Soften harsh weight borders (shoulders / collar). Skipped quietly if Blender refuses in this context."""
    try:
        select_only([obj])
        bpy.ops.object.vertex_group_smooth(group_select_mode='ALL', factor=factor, repeat=repeat)
    except Exception as e:
        print("RIG_WARN weight smoothing skipped:", e)


def blend_vertex(obj, v, grp, w):
    """Move fraction w of this vertex's total weight onto group grp (keeps the sum at its old value)."""
    vgs = obj.vertex_groups
    cur, others = 0.0, []
    for g in v.groups:
        if g.group == grp.index:
            cur = g.weight
        else:
            others.append((g.group, g.weight))
    tot = cur + sum(wt for _, wt in others)
    if tot <= 1e-6:
        tot = 1.0
    for gi, wt in others:
        vgs[gi].add([v.index], wt * (1.0 - w), 'REPLACE')
    grp.add([v.index], cur * (1.0 - w) + tot * w, 'REPLACE')


def apply_lip_weights(obj, lipU, lipD, cL, cR, extent=1.0):
    """Upper-lip area follows lip_upper, lower lip + chin follows lip_lower. Corners stay with the head."""
    vgs = obj.vertex_groups
    up = vgs.get("lip_upper") or vgs.new(name="lip_upper")
    lo = vgs.get("lip_lower") or vgs.new(name="lip_lower")
    mw = obj.matrix_world
    zc = (lipU.z + lipD.z) / 2.0
    cx = (cL.x + cR.x) / 2.0
    a = max(abs(cL.x - cR.x) / 2.0, 1e-4)
    g = max(abs(lipU.z - lipD.z), 0.12 * a)
    y_limit = (lipU.y + lipD.y) / 2.0 + 1.2 * a      # Blender +Y is "back": ignore the back of the head
    n = 0
    for v in obj.data.vertices:
        p = mw @ v.co
        if p.y > y_limit:
            continue
        dx = abs(p.x - cx)
        if dx > 1.25 * a:
            continue
        fx = 1.0 - smoothstep(0.35 * a, 1.2 * a, dx)
        h = p.z - zc
        if h >= 0:
            fy = smoothstep(0.0, g * 0.35, h) * (1.0 - smoothstep(g * 0.5 + 0.25 * a, g * 0.5 + 0.6 * a, h))
            grp = up
        else:
            d = -h
            fy = smoothstep(0.0, g * 0.35, d) * (1.0 - smoothstep(g * 0.5 + 0.9 * a * extent, g * 0.5 + 1.8 * a * extent, d))
            grp = lo
        w = fx * fy
        if w < 0.01:
            continue
        blend_vertex(obj, v, grp, w)
        n += 1
    return n


def apply_lid_weights(obj, center, R, width, side):
    """Skin around the eye follows eyelid_upper / eyelid_lower. Weight = height/R, so closing the bone by R
    flattens the eye area onto the centre line."""
    vgs = obj.vertex_groups
    up = vgs.get(f"eyelid_upper_{side}") or vgs.new(name=f"eyelid_upper_{side}")
    lo = vgs.get(f"eyelid_lower_{side}") or vgs.new(name=f"eyelid_lower_{side}")
    mw = obj.matrix_world
    W = R * width
    n = 0
    for v in obj.data.vertices:
        p = mw @ v.co
        dx, h = abs(p.x - center.x), p.z - center.z
        if dx > 1.6 * W or abs(h) > 2.2 * R or p.y > center.y + 1.5 * R:
            continue
        fx = 1.0 - smoothstep(0.8 * W, 1.5 * W, dx)
        a = abs(h)
        wv = a / R if a < R else 1.0 - smoothstep(R, 2.2 * R, a)
        w = fx * wv
        if w < 0.01:
            continue
        blend_vertex(obj, v, up if h > 0 else lo, w)
        n += 1
    return n


# ==========================================
# MODE 1: INSPECT + RENDER FRONT SNAPSHOT
# ==========================================
if mode == "render":
    clear_scene()
    bpy.ops.import_scene.gltf(filepath=args["mesh"])
    report = inspect_scene()

    meshes = [o for o in bpy.context.scene.objects if o.type == 'MESH']
    if not meshes:
        raise RuntimeError("No mesh found in GLB file.")
    min_x, max_x, min_y, max_y, min_z, max_z = get_combined_bounds(meshes)
    cx, cz = (min_x + max_x) / 2.0, (min_z + max_z) / 2.0
    ortho_scale = max(max_x - min_x, max_z - min_z) * 1.25

    cam_data = bpy.data.cameras.new("Cam")
    cam_data.type = 'ORTHO'
    cam_data.ortho_scale = ortho_scale
    cam_data.clip_end = (max_y - min_y) + 20.0
    cam = bpy.data.objects.new("Cam", cam_data)
    bpy.context.collection.objects.link(cam)
    cam.location = (cx, min_y - 5.0, cz)
    cam.rotation_euler = (1.5708, 0, 0)
    bpy.context.scene.camera = cam

    world = bpy.data.worlds.new("World")
    bpy.context.scene.world = world
    world.use_nodes = True
    world.node_tree.nodes["Background"].inputs[0].default_value = (1, 1, 1, 1)

    scene = bpy.context.scene
    scene.render.engine = 'CYCLES'
    scene.cycles.device = 'CPU'
    scene.cycles.samples = 8
    scene.cycles.use_denoising = False
    scene.view_settings.view_transform = 'Standard'  # keep real colours (AgX would wash out skin tone sampling)
    scene.render.resolution_x = 512
    scene.render.resolution_y = 512
    scene.render.filepath = args["img"]
    bpy.ops.render.render(write_still=True)

    with open(args["cam"], "w") as f:
        json.dump({"cx": cx, "cz": cz, "ortho_scale": ortho_scale,
                   "bounds": [min_x, max_x, min_y, max_y, min_z, max_z], "inspection": report}, f)

# ==========================================
# MODE 2: PROJECT 2D MEDIAPIPE -> 3D PINS
# ==========================================
elif mode == "project":
    clear_scene()
    meshes = load_all_meshes(args["mesh"], join_all=True)
    obj = meshes[0]
    with open(args["cam"]) as f:
        cam = json.load(f)
    with open(args["uv"]) as f:
        uvs = json.load(f)

    cx, cz, scale = cam["cx"], cam["cz"], cam["ortho_scale"]
    min_x, max_x, min_y, max_y, min_z, max_z = cam["bounds"]
    depth_for = {"eye.L": 0.10, "eye.R": 0.10, "mouth": 0.04}

    pins = {}
    for name, (u, v) in uvs.items():
        x = cx + (u - 0.5) * scale
        z = cz + (0.5 - v) * scale
        y = raycast_center(obj, x, z, min_y, max_y, depth_for.get(name))
        pins[name] = Vector((x, y, z))

    ed = max((pins["eye.L"] - pins["eye.R"]).length, 0.02)
    m = pins["mouth"]
    pins["mouth.L"] = m + Vector((ed * 0.45, 0.0, 0.0))
    pins["mouth.R"] = m - Vector((ed * 0.45, 0.0, 0.0))
    pins["lip.U"] = m + Vector((0.0, 0.0, ed * 0.07))
    pins["lip.D"] = m - Vector((0.0, 0.0, ed * 0.07))
    for s, sign in (("L", 1.0), ("R", -1.0)):
        wr, el = pins["wrist." + s], pins["elbow." + s]
        d = wr - el
        if d.length < 1e-4:
            d = Vector((sign * 0.1, 0, 0))
        pins["hand." + s] = wr + d * 0.4
        an, hp = pins["ankle." + s], pins["hip." + s]
        leg = abs(hp.z - an.z)
        pins["toe." + s] = Vector((an.x, an.y - 0.32 * leg, min_z + 0.35 * max(an.z - min_z, 0.0)))

    with open(args["pins"], "w") as f:
        json.dump({k: to_three(v) for k, v in pins.items()}, f, indent=2)

# ==========================================
# MODE 3: BUILD ARMATURE + EYELIDS & RIG
# ==========================================
elif mode == "rig":
    clear_scene()
    with open(args["pins"]) as f:
        payload = json.load(f)

    pins_dict = payload["pins"]
    missing = [k for k in REQUIRED_PINS if k not in pins_dict]
    if missing:
        raise RuntimeError("Missing pins: " + ", ".join(missing))
    blink_mode = payload.get("blink_mode", "auto")
    lid_color = payload.get("lid_color", "#e8be9e")
    lash_color = payload.get("lash_color") or lid_color  # null/empty -> lashes match skin
    lid_scale = float(payload.get("lid_scale", 1.0))
    lid_forward = float(payload.get("lid_forward", 0.0))
    use_lip_weights = bool(payload.get("lip_weights", True))
    lip_extent = float(payload.get("lip_extent", 1.0))
    lid_width = float(payload.get("lid_width", 1.3))

    P = {k: to_blender(v) for k, v in pins_dict.items()}

    bpy.ops.import_scene.gltf(filepath=args["mesh"])
    report = inspect_scene()
    clear_scene()

    if blink_mode == "auto":
        blink_mode = report["recommended_mode"]

    preserve_parts = bool(report["has_blink_shapekeys"] or report["separate_eye_meshes"] or report["has_shapekeys"])
    meshes = load_all_meshes(args["mesh"], join_all=not preserve_parts)
    b = get_combined_bounds(meshes)
    height = max(b[5] - b[4], 0.1)

    eye_meshes, body_meshes = [], []
    for m in meshes:
        (eye_meshes if (preserve_parts and is_eye_mesh(m.name)) else body_meshes).append(m)

    # use real eyeball position/size when eyeball meshes exist
    eye_info = eye_mesh_info(eye_meshes, P) if eye_meshes else {}
    for s in ("L", "R"):
        if s in eye_info:
            P["eye." + s] = eye_info[s][0]

    ed = max((P["eye.L"] - P["eye.R"]).length, 0.03 * height)
    eye_radius = ed * 0.24 * lid_scale
    lid_R = float(payload.get("lid_radius") or ed * 0.35 * lid_scale)   # size of the eye area for weighted lids
    mouth_w = max((P["mouth.L"] - P["mouth.R"]).length, 0.02 * height)

    arm_data = bpy.data.armatures.new("CharacterRig")
    arm_obj = bpy.data.objects.new("CharacterRig", arm_data)
    bpy.context.collection.objects.link(arm_obj)
    select_only([arm_obj])
    bpy.ops.object.mode_set(mode='EDIT')

    lids_deform = (blink_mode == "bones_only")
    bone_defs = [  # (pin-style name, head, tail, parent, deform-during-weighting)
        ("hips",           P["hips"],       P["spine"],      None,            True),
        ("spine",          P["spine"],      P["chest"],      "hips",          True),
        ("chest",          P["chest"],      P["neck"],       "spine",         True),
        ("neck",           P["neck"],       P["head"],       "chest",         True),
        ("head",           P["head"],       P["head"] + Vector((0, 0, ed * 1.6)), "neck", True),
        ("eye.L",          P["eye.L"],      P["eye.L"] + Vector((0, -eye_radius * 1.5, 0)), "head", False),
        ("eye.R",          P["eye.R"],      P["eye.R"] + Vector((0, -eye_radius * 1.5, 0)), "head", False),
        ("eyelid.upper.L", P["eye.L"],      P["eye.L"] + Vector((0, -eye_radius * 1.6, 0)), "head", lids_deform),
        ("eyelid.upper.R", P["eye.R"],      P["eye.R"] + Vector((0, -eye_radius * 1.6, 0)), "head", lids_deform),
        ("lip.upper",      P["lip.U"],      P["lip.U"] + Vector((0, -mouth_w * 0.2, 0)), "head", False),
        ("lip.lower",      P["lip.D"],      P["lip.D"] + Vector((0, -mouth_w * 0.2, 0)), "head", False),
        ("clavicle.L",     P["chest"].lerp(P["shoulder.L"], 0.25), P["shoulder.L"], "chest", True),
        ("upperarm.L",     P["shoulder.L"], P["elbow.L"],    "clavicle.L", True),
        ("forearm.L",      P["elbow.L"],    P["wrist.L"],    "upperarm.L",    True),
        ("hand.L",         P["wrist.L"],    P["hand.L"],     "forearm.L",     True),
        ("clavicle.R",     P["chest"].lerp(P["shoulder.R"], 0.25), P["shoulder.R"], "chest", True),
        ("upperarm.R",     P["shoulder.R"], P["elbow.R"],    "clavicle.R", True),
        ("forearm.R",      P["elbow.R"],    P["wrist.R"],    "upperarm.R",    True),
        ("hand.R",         P["wrist.R"],    P["hand.R"],     "forearm.R",     True),
        ("thigh.L",        P["hip.L"],      P["knee.L"],     "hips",          True),
        ("shin.L",         P["knee.L"],     P["ankle.L"],    "thigh.L",       True),
        ("foot.L",         P["ankle.L"],    P["toe.L"],      "shin.L",        True),
        ("thigh.R",        P["hip.R"],      P["knee.R"],     "hips",          True),
        ("shin.R",         P["knee.R"],     P["ankle.R"],    "thigh.R",       True),
        ("foot.R",         P["ankle.R"],    P["toe.R"],      "shin.R",        True),
    ]

    # optional finger bones: 3 bones per finger, built between the wrist and each fingertip pin
    FINGER_NAMES = ("thumb", "index", "middle", "ring", "pinky")
    use_fingers = bool(payload.get("fingers")) and all(f"{f}.{s_}" in P for f in FINGER_NAMES for s_ in ("L", "R"))
    if use_fingers:
        for s_ in ("L", "R"):
            wrist = P["wrist." + s_]
            for f in FINGER_NAMES:
                tip = P[f"{f}.{s_}"]
                base = wrist.lerp(tip, 0.15 if f == "thumb" else 0.38)
                j1, j2 = base.lerp(tip, 0.40), base.lerp(tip, 0.72)
                parent = f"hand.{s_}"
                for i, (hd, tl) in enumerate(((base, j1), (j1, j2), (j2, tip)), 1):
                    nm = f"{f}.{i}.{s_}"
                    bone_defs.append((nm, hd, tl, parent, True))
                    parent = nm
    print("RIG_INFO finger_bones:", use_fingers)

    if blink_mode == "weighted_lids":
        for s_ in ("L", "R"):
            bone_defs.append((f"eyelid.lower.{s_}", P["eye." + s_], P["eye." + s_] + Vector((0, -eye_radius * 1.6, 0)), "head", False))

    created = {}
    for name, head, tail, parent, deform in bone_defs:
        eb = arm_data.edit_bones.new(bn(name))
        eb.head = head
        eb.tail = tail if (tail - head).length > 0.005 * height else head + Vector((0, 0, 0.02 * height))
        if parent:
            eb.parent = created[parent]
        eb.use_deform = deform
        created[name] = eb
    bpy.ops.object.mode_set(mode='OBJECT')

    # ---- scale up, auto-weight, scale back (all together so mesh and bones stay in sync) ----
    for o in body_meshes + [arm_obj]:
        o.scale = (SC, SC, SC)
    select_only(body_meshes + [arm_obj], arm_obj)
    bpy.ops.object.transform_apply(location=False, rotation=False, scale=True)

    select_only(body_meshes + [arm_obj], arm_obj)
    bpy.ops.object.parent_set(type='ARMATURE_AUTO')

    select_only(body_meshes)
    bpy.ops.object.parent_clear(type='CLEAR_KEEP_TRANSFORM')
    for o in body_meshes + [arm_obj]:
        o.scale = (1.0 / SC, 1.0 / SC, 1.0 / SC)
    select_only(body_meshes + [arm_obj], arm_obj)
    bpy.ops.object.transform_apply(location=False, rotation=False, scale=True)
    select_only(body_meshes + [arm_obj], arm_obj)
    bpy.ops.object.parent_set(type='OBJECT', keep_transform=True)
    bpy.context.view_layer.update()

    # ---- repair weights ----
    fixed = 0
    for m in body_meshes:
        fixed += fill_unweighted(m, arm_obj)
    print("RIG_INFO vertices_filled_by_fallback:", fixed)

    for m in body_meshes:
        print("RIG_INFO head_clamped:", clamp_head_region(m, P["head"].z, ed))
        smooth_all_weights(m, factor=0.5, repeat=4)
    select_only(body_meshes + [arm_obj], arm_obj)

    if use_lip_weights:
        for m in body_meshes:
            print("RIG_INFO lip_vertices:", apply_lip_weights(m, P["lip.U"], P["lip.D"], P["mouth.L"], P["mouth.R"], lip_extent))
        arm_data.bones["lip_upper"].use_deform = True
        arm_data.bones["lip_lower"].use_deform = True

    if blink_mode == "weighted_lids":
        for m in body_meshes:
            for side in ("L", "R"):
                print("RIG_INFO lid_vertices", side, apply_lid_weights(m, P["eye." + side], lid_R, lid_width, side))
        for side in ("L", "R"):
            arm_data.bones[f"eyelid_upper_{side}"].use_deform = True
            arm_data.bones[f"eyelid_lower_{side}"].use_deform = True

    # ---- separate eyeball meshes follow eye bones (per vertex, so one mesh with two eyes works) ----
    for em in eye_meshes:
        groups = {}
        mw = em.matrix_world
        for v in em.data.vertices:
            p = mw @ v.co
            side = "eye_L" if (p - P["eye.L"]).length <= (p - P["eye.R"]).length else "eye_R"
            groups.setdefault(side, []).append(v.index)
        for gname, idxs in groups.items():
            em.vertex_groups.new(name=gname).add(idxs, 1.0, 'REPLACE')
        mod = em.modifiers.new("Armature", 'ARMATURE')
        mod.object = arm_obj
        em.parent = arm_obj
    if eye_meshes:
        arm_data.bones["eye_L"].use_deform = True
        arm_data.bones["eye_R"].use_deform = True

    # ---- procedural eyelids + lashes (skin and lash colours are independent materials) ----
    if blink_mode == "procedural_lids":
        for bname in ("eyelid_upper_L", "eyelid_upper_R"):
            arm_data.bones[bname].use_deform = True

        skin_mat = make_material("EyelidSkinMat", hex_to_rgba(lid_color), roughness=0.7)
        lash_mat = make_material("EyelashMat", hex_to_rgba(lash_color, (0.05, 0.04, 0.04)), roughness=0.4)

        for side in ("L", "R"):
            if side in eye_info:
                center, rad = eye_info[side][0], eye_info[side][1] * 1.06 * lid_scale
            else:
                center, rad = P["eye." + side], eye_radius
            center = center + Vector((0.0, -rad * lid_forward, 0.0))
            lid_obj = create_eyelid_with_lash(f"Eyelid_{side}", center, rad, skin_mat, lash_mat)
            bone_name = f"eyelid_upper_{side}"
            vg = lid_obj.vertex_groups.new(name=bone_name)
            vg.add([v.index for v in lid_obj.data.vertices], 1.0, 'REPLACE')
            mod = lid_obj.modifiers.new("Armature", 'ARMATURE')
            mod.object = arm_obj
            lid_obj.parent = arm_obj

    restore_material_flags(read_gltf_materials(args["mesh"]))
    bpy.ops.export_scene.gltf(filepath=args["out"], export_format='GLB', export_morph=True)
    print("RIGGING_SUCCESS", blink_mode)

# ==========================================
# MODE 4: BAKE A POSE SEQUENCE INTO AN ACTION AND EXPORT FBX / GLB
# ==========================================
elif mode == "anim":
    from mathutils import Matrix, Quaternion

    clear_scene()
    with open(args["anim"]) as f:
        adata = json.load(f)
    fps = max(1, min(120, int(adata.get("fps", 30))))
    frames = adata["frames"]
    if not frames:
        raise RuntimeError("No animation frames received.")
    fmt = args.get("fmt", "fbx")

    bpy.ops.import_scene.gltf(filepath=args["mesh"])
    arm = next((o for o in bpy.context.scene.objects if o.type == 'ARMATURE'), None)
    if arm is None:
        raise RuntimeError("No armature found in rigged.glb")

    # the glTF importer adds a helper mesh used as bone display shape: drop it so it is not exported
    for pb in arm.pose.bones:
        shp = pb.custom_shape
        if shp is not None:
            pb.custom_shape = None
            if shp.name in bpy.data.objects and shp.type == 'MESH' and not shp.modifiers:
                bpy.data.objects.remove(shp, do_unlink=True)

    # imported bones must not be 'connected', otherwise Blender ignores their location channel
    try:
        select_only([arm])
        bpy.ops.object.mode_set(mode='EDIT')
        for eb in arm.data.edit_bones:
            eb.use_connect = False
        bpy.ops.object.mode_set(mode='OBJECT')
    except Exception as e:
        print("RIG_WARN could not clear bone connections:", e)

    bones_in_order = []
    def _walk(b):
        bones_in_order.append(b)
        for c in b.children:
            _walk(c)
    for b in arm.data.bones:
        if b.parent is None:
            _walk(b)

    rest = {b.name: b.matrix_local.copy() for b in bones_in_order}
    rest_rot = {n: m.to_quaternion().to_matrix() for n, m in rest.items()}
    A3 = arm.matrix_world.to_3x3().normalized()
    A3i = A3.inverted()

    # The browser sends, per frame and per bone, the WORLD-space change from the rest pose:
    #   [qx, qy, qz, qw, dx, dy, dz]  in three.js axes (Y up).  Blender world = (x, -z, y).
    # World-space deltas do not depend on bone roll or bone orientation, so any rig imports correctly.
    tracks = {b.name: {"q": [], "p": []} for b in bones_in_order}
    prev_q = {}
    unknown = set()
    for fr in frames:
        data = fr.get("b", {})
        for k in data:
            if k not in rest:
                unknown.add(k)
        Mp = {}
        for b in bones_in_order:
            name = b.name
            d = data.get(name)
            Mr = rest[name]
            if d:
                qb = Quaternion((d[3], d[0], -d[2], d[1]))          # (w, x, -z, y)
                if qb.magnitude < 1e-9:
                    qb = Quaternion((1, 0, 0, 0))
                qb.normalize()
                Ra = A3i @ qb.to_matrix() @ A3
                dp = A3i @ Vector((d[4], -d[6], d[5]))
            else:
                Ra, dp = Matrix.Identity(3), Vector((0, 0, 0))
            Mp[name] = Matrix.Translation(Mr.translation + dp) @ (Ra @ rest_rot[name]).to_4x4()
            if b.parent:
                rel = rest[b.parent.name].inverted() @ Mr
                basis = rel.inverted() @ Mp[b.parent.name].inverted() @ Mp[name]
            else:
                basis = Mr.inverted() @ Mp[name]
            q = basis.to_quaternion()
            pq = prev_q.get(name)
            if pq is not None and q.dot(pq) < 0:
                q.negate()
            prev_q[name] = q
            tracks[name]["q"].append(q)
            tracks[name]["p"].append(basis.to_translation())
    if unknown:
        print("RIG_WARN bones not found in the rigged file:", ", ".join(sorted(unknown)))

    act = bpy.data.actions.new("Animation")
    arm.animation_data_create()
    arm.animation_data.action = act
    n = len(frames)
    for b in bones_in_order:
        name = b.name
        pb = arm.pose.bones[name]
        pb.rotation_mode = 'QUATERNION'
        t = tracks[name]
        moved_loc = max((p.length for p in t["p"]), default=0.0) > 1e-5
        chans = [("rotation_quaternion", 4, [list(q) for q in t["q"]])]
        if moved_loc:
            chans.append(("location", 3, [list(p) for p in t["p"]]))
        for path, count, vals in chans:
            for i in range(count):
                fc = act.fcurves.new(data_path=f'pose.bones["{name}"].{path}', index=i, action_group=name)
                fc.keyframe_points.add(n)
                co = []
                for fi in range(n):
                    co.extend((float(fi), float(vals[fi][i])))
                fc.keyframe_points.foreach_set("co", co)
                for kp in fc.keyframe_points:
                    kp.interpolation = 'LINEAR'
                fc.update()
    scn = bpy.context.scene
    scn.render.fps = fps
    scn.frame_start, scn.frame_end = 0, n - 1
    scn.frame_set(0)
    print("RIG_INFO anim_frames:", n, "fps:", fps, "bones:", len(bones_in_order))

    if fmt == "glb":
        restore_material_flags(read_gltf_materials(args["mesh"]))
        bpy.ops.export_scene.gltf(filepath=args["out"], export_format='GLB', export_animations=True,
                                  export_morph=True, export_force_sampling=True)
    else:
        common = dict(filepath=args["out"], object_types={'ARMATURE', 'MESH'}, add_leaf_bones=False,
                      bake_anim=True, bake_anim_use_all_bones=True, bake_anim_use_nla_strips=False,
                      bake_anim_use_all_actions=False, bake_anim_force_startend_keying=True,
                      bake_anim_simplify_factor=0.0)
        try:
            bpy.ops.export_scene.fbx(path_mode='COPY', embed_textures=True, **common)
        except Exception as e:      # textures could not be embedded: export without them
            print("RIG_WARN FBX texture embedding failed, exporting without:", e)
            bpy.ops.export_scene.fbx(**common)
    print("ANIM_SUCCESS", fmt)
