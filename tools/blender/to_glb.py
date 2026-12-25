"""Converts a file to GLB with Blender. The path tracer calls this for .blend, USD and Alembic files:

    blender --background --factory-startup --disable-autoexec --python to_glb.py -- <file> <out.glb>

Besides the GLB it can write <out.glb>.sky, the surroundings of the scene: two uint32 (width, height) and rgba16f.
What glTF cannot say is translated first: area lamps become glowing rectangles, and node materials become the nearest
plain material. Everything keeps Blender's units (watts), the path tracer converts them.
"""
import math
import os
import struct
import sys
import traceback

import bpy
import numpy as np


class Problem(Exception):
    pass


def open_file(path):
    kind = os.path.splitext(path)[1].lower()
    if kind == '.blend':
        bpy.ops.wm.open_mainfile(filepath=path, load_ui=False, use_scripts=False)
        return
    bpy.ops.wm.read_factory_settings(use_empty=True)
    if kind in ('.usd', '.usda', '.usdc', '.usdz'):
        options = {}
        if bpy.app.version < (4, 2, 0):  # newer versions read the unit themselves
            from pxr import Usd, UsdGeom
            stage = Usd.Stage.Open(path)
            if not stage:
                raise Problem('this is not a readable USD file')
            options['scale'] = UsdGeom.GetStageMetersPerUnit(stage)
        bpy.ops.wm.usd_import(filepath=path, **options)
    elif kind == '.abc':
        bpy.ops.wm.alembic_import(filepath=path, as_background_job=False)
    elif kind in ('.glb', '.gltf'):
        bpy.ops.import_scene.gltf(filepath=path)
    elif kind == '.fbx':
        bpy.ops.import_scene.fbx(filepath=path)
    elif kind == '.obj':
        bpy.ops.wm.obj_import(filepath=path)
    elif kind == '.dae':
        bpy.ops.wm.collada_import(filepath=path)
    elif kind == '.ply':
        bpy.ops.wm.ply_import(filepath=path)
    elif kind == '.stl':
        bpy.ops.wm.stl_import(filepath=path)
    else:
        raise Problem('Blender does not read ' + kind)


# ------------------------------------------------------------------------------------ materials
def socket(node, *names):
    for n in names:
        if n in node.inputs:
            return node.inputs[n]
    return None


def source(sock):
    """The node behind an input, skipping reroutes."""
    seen = 0
    while sock and sock.is_linked and seen < 50:
        link = sock.links[0]
        if link.from_node.type != 'REROUTE':
            return link.from_node, link.from_socket
        sock = link.from_node.inputs[0]
        seen += 1
    return None, None


def image_behind(sock, depth=0):
    node, out = source(sock)
    if node is None or depth > 12:
        return None
    if node.type == 'TEX_IMAGE':
        return node if node.image else None
    for i in node.inputs:
        if i.type in ('RGBA', 'VALUE', 'VECTOR') and i.is_linked and i.name not in ('Vector', 'Normal', 'UV'):
            found = image_behind(i, depth + 1)
            if found:
                return found
    return None


def average(sock, depth=0):
    """A plain color for whatever procedural pattern feeds this input."""
    def plain(s):
        v = s.default_value
        return list(v)[:3] if hasattr(v, '__len__') else [float(v)] * 3
    node, out = source(sock)
    if node is None or depth > 12:
        return plain(sock)
    if node.type == 'VALTORGB':
        e = node.color_ramp
        return [sum(e.evaluate((k + .5) / 16)[c] for k in range(16)) / 16 for c in range(3)]
    if node.type in ('RGB', 'VALUE'):
        return plain(node.outputs[0])
    if node.type in ('MIX_RGB', 'MIX'):
        cols = [i for i in node.inputs if i.enabled and i.type in ('RGBA', 'VALUE') and 'Fac' not in i.name]
        if len(cols) >= 2:
            a, b = average(cols[0], depth + 1), average(cols[1], depth + 1)
            f = next((i for i in node.inputs if i.enabled and 'Fac' in i.name), None)
            t = .5 if f is None or f.is_linked else min(1, max(0, float(f.default_value)))
            if node.blend_type == 'MULTIPLY':
                return [x * (1 - t + t * y) for x, y in zip(a, b)]
            return [x * (1 - t) + y * t for x, y in zip(a, b)]
    for i in node.inputs:
        if i.type == 'RGBA' and i.enabled:
            return average(i, depth + 1)
    return [.5] * 3


def leaves(node, weight=1.0, depth=0):
    """The surface shaders behind a mix, with their share and the image that drives the mix."""
    if node is None or depth > 8:
        return []
    if node.type == 'MIX_SHADER':
        f = node.inputs[0]
        t = .5 if f.is_linked else float(f.default_value)
        a, b = source(node.inputs[1])[0], source(node.inputs[2])[0]
        mask = image_behind(f) if a is not None and a.type == 'BSDF_TRANSPARENT' else None
        out = leaves(a, weight * (1 - t), depth + 1) + [(n, w, mask or m) for n, w, m in leaves(b, weight * t, depth + 1)]
        return out
    if node.type == 'ADD_SHADER':
        return leaves(source(node.inputs[0])[0], weight, depth + 1) + leaves(source(node.inputs[1])[0], weight, depth + 1)
    if node.type == 'GROUP' and node.node_tree:
        for n in node.node_tree.nodes:
            if n.type in ('BSDF_PRINCIPLED', 'BSDF_DIFFUSE', 'BSDF_GLASS', 'EMISSION', 'BSDF_GLOSSY'):
                return [(n, weight, None)]
        return []
    return [(node, weight, None)]


SIMPLE = {'BSDF_DIFFUSE', 'BSDF_GLOSSY', 'BSDF_ANISOTROPIC', 'BSDF_GLASS', 'BSDF_REFRACTION', 'EMISSION', 'BSDF_TRANSLUCENT',
          'BSDF_VELVET', 'BSDF_SHEEN', 'BSDF_TOON', 'SUBSURFACE_SCATTERING', 'BSDF_TRANSPARENT', 'BSDF_METALLIC'}


def copy_input(tree, target, origin, same_tree):
    """Give "target" an image or, failing that, the average color of "origin"."""
    if target is None or origin is None:
        return
    image = image_behind(origin) if same_tree else None
    if image:
        tree.links.new(image.outputs['Color'], target)
        return
    v = average(origin)
    target.default_value = (*v, 1) if target.type == 'RGBA' else sum(v) / 3


def simplify(mat):
    if not mat or not mat.use_nodes or not mat.node_tree or mat.library:
        return
    tree = mat.node_tree
    out = next((n for n in tree.nodes if n.type == 'OUTPUT_MATERIAL' and n.is_active_output), None)
    if not out:
        return
    top = source(out.inputs['Surface'])[0]
    parts = leaves(top)
    if not parts:
        return
    solid = [p for p in parts if p[0].type != 'BSDF_TRANSPARENT'] or parts
    node, share, mask = max(solid, key=lambda p: p[1])
    own = node.id_data == tree
    if node.type == 'BSDF_PRINCIPLED' and own:
        shader = node
    else:
        if node.type not in SIMPLE and node.type != 'BSDF_PRINCIPLED':
            return
        shader = tree.nodes.new('ShaderNodeBsdfPrincipled')
        base, rough, metal = shader.inputs['Base Color'], shader.inputs['Roughness'], shader.inputs['Metallic']
        color = socket(node, 'Color', 'Base Color')
        copy_input(tree, base, color, own)
        metal.default_value = 0
        rough.default_value = 1
        if node.type == 'BSDF_PRINCIPLED':
            copy_input(tree, rough, socket(node, 'Roughness'), own)
            copy_input(tree, metal, socket(node, 'Metallic'), own)
        elif node.type in ('BSDF_GLOSSY', 'BSDF_ANISOTROPIC', 'BSDF_METALLIC'):
            metal.default_value = 1
            copy_input(tree, rough, socket(node, 'Roughness'), own)
        elif node.type in ('BSDF_GLASS', 'BSDF_REFRACTION'):
            rough.default_value = 0
            socket(shader, 'Transmission Weight', 'Transmission').default_value = 1
        elif node.type == 'EMISSION':
            glow = socket(shader, 'Emission Color', 'Emission')
            copy_input(tree, glow, color, own)
            for l in list(base.links):
                tree.links.remove(l)
            base.default_value = (0, 0, 0, 1)
            strength = node.inputs['Strength']
            shader.inputs['Emission Strength'].default_value = average(strength)[0]
        elif node.type == 'BSDF_TRANSPARENT':
            shader.inputs['Alpha'].default_value = 0
        normal = source(socket(node, 'Normal'))[0] if own and socket(node, 'Normal') else None
        if normal is not None and normal.type == 'NORMAL_MAP':
            tree.links.new(normal.outputs[0], shader.inputs['Normal'])
    # glow that is added to another shader
    if node.type != 'EMISSION':
        for n, w, _ in parts:
            if n.type == 'EMISSION' and n is not node and n.id_data == tree and w > .02:
                copy_input(tree, socket(shader, 'Emission Color', 'Emission'), n.inputs['Color'], True)
                shader.inputs['Emission Strength'].default_value = average(n.inputs['Strength'])[0] * w
    if mask and not shader.inputs['Alpha'].is_linked:
        tree.links.new(mask.outputs['Color'], shader.inputs['Alpha'])
    # inputs the exporter cannot follow
    for name in ('Base Color', 'Roughness', 'Metallic', 'Alpha', 'Emission Color', 'Emission', 'Emission Strength',
                 'Transmission Weight', 'Transmission'):
        s = shader.inputs.get(name)
        if s is None or not s.is_linked:
            continue
        behind = source(s)[0]
        if behind is None or behind.type in ('TEX_IMAGE', 'VERTEX_COLOR', 'ATTRIBUTE'):
            continue
        if behind.type in ('SEPARATE_COLOR', 'SEPRGB') and source(behind.inputs[0])[0] is not None and \
                source(behind.inputs[0])[0].type == 'TEX_IMAGE':
            continue
        image = image_behind(s) if name not in ('Emission Strength', 'Transmission Weight', 'Transmission') else None
        v = average(s)
        for l in list(s.links):
            tree.links.remove(l)
        if image:
            tree.links.new(image.outputs['Alpha' if name == 'Alpha' else 'Color'], s)
        else:
            s.default_value = (*v, 1) if s.type == 'RGBA' else sum(v) / 3
    if shader.inputs['Alpha'].is_linked and getattr(mat, 'blend_method', '') == 'OPAQUE':
        mat.blend_method = 'CLIP'
    for l in list(out.inputs['Surface'].links):
        tree.links.remove(l)
    tree.links.new(shader.outputs[0], out.inputs['Surface'])


# --------------------------------------------------------------------------------------- lamps
def area_lamps(scene):
    """glTF has no area lamps, so each becomes a glowing shape that shines to one side."""
    depsgraph = bpy.context.evaluated_depsgraph_get()
    found = []
    for i in depsgraph.object_instances:
        o = i.object
        if o.type == 'LIGHT' and o.data.type == 'AREA' and not i.parent and not o.original.hide_render:
            found.append((o.original, i.matrix_world.copy()))
    for n, (o, world) in enumerate(found):
        l = o.data
        sx = l.size
        sy = l.size_y if l.shape in ('RECTANGLE', 'ELLIPSE') else l.size
        if l.shape in ('DISK', 'ELLIPSE'):
            pts = [(math.cos(a) * sx / 2, math.sin(a) * sy / 2, 0) for a in (2 * math.pi * k / 24 for k in range(24))]
            area = math.pi / 4 * sx * sy
        else:
            pts = [(-sx / 2, -sy / 2, 0), (sx / 2, -sy / 2, 0), (sx / 2, sy / 2, 0), (-sx / 2, sy / 2, 0)]
            area = sx * sy
        scale = world.to_scale()
        area *= abs(scale.x * scale.y)
        if area <= 0 or l.energy <= 0:
            continue
        mesh = bpy.data.meshes.new('area lamp')
        mesh.from_pydata(pts, [], [tuple(reversed(range(len(pts))))])  # lamps shine along -Z
        mat = bpy.data.materials.new('rt one-sided %d' % n)
        mat.use_nodes = True
        p = next(x for x in mat.node_tree.nodes if x.type == 'BSDF_PRINCIPLED')
        p.inputs['Base Color'].default_value = (0, 0, 0, 1)
        socket(p, 'Emission Color', 'Emission').default_value = (*l.color, 1)
        p.inputs['Emission Strength'].default_value = l.energy / (4 * area)
        mesh.materials.append(mat)
        shape = bpy.data.objects.new('area lamp', mesh)
        shape.matrix_world = world
        scene.collection.objects.link(shape)


# -------------------------------------------------------------------------------- surroundings
def surroundings(scene, path):
    world = scene.world
    if not world:
        return
    color, strength, image, turn = list(world.color), 1.0, None, 0.0
    if world.use_nodes and world.node_tree:
        out = next((n for n in world.node_tree.nodes if n.type == 'OUTPUT_WORLD' and n.is_active_output), None)
        back = source(out.inputs['Surface'])[0] if out else None
        if back is not None and back.type in ('MIX_SHADER', 'ADD_SHADER'):
            back = next((n for n in world.node_tree.nodes if n.type == 'BACKGROUND'), None)
        if back is None or back.type != 'BACKGROUND':
            return
        strength = average(back.inputs['Strength'])[0]
        behind = [source(back.inputs['Color'])[0]]
        while behind[-1] is not None and behind[-1].type not in ('TEX_ENVIRONMENT', 'TEX_SKY') and len(behind) < 10:
            behind.append(next((source(i)[0] for i in behind[-1].inputs if i.type == 'RGBA' and i.is_linked), None))
        node = behind[-1]
        if node is not None and node.type == 'TEX_SKY':
            # the path tracer has a sky of its own and only needs to know where the sun is
            up, around = getattr(node, 'sun_elevation', .7), getattr(node, 'sun_rotation', 0)
            sun = bpy.data.objects.new('sky sun', bpy.data.lights.new('sky sun', 'SUN'))
            sun.data.energy = 3
            sun.rotation_euler = (math.pi / 2 - up, 0, math.pi - around)
            scene.collection.objects.link(sun)
            return
        if node is not None and node.type == 'TEX_ENVIRONMENT' and node.image:
            image = node.image
            m = source(node.inputs['Vector'])[0]
            if m is not None and m.type == 'MAPPING' and not m.inputs['Rotation'].is_linked:
                turn = m.inputs['Rotation'].default_value[2]
        else:
            color = average(back.inputs['Color'])
    if image is not None:
        w, h = image.size
        if w > 1 and h > 1:
            a = np.empty(w * h * image.channels, np.float32)
            image.pixels.foreach_get(a)
            a = a.reshape(h, w, image.channels)[::-1]
            a = np.repeat(a[..., :1], 3, 2) if image.channels < 3 else a[..., :3]
            if not image.is_float and image.colorspace_settings.name == 'sRGB':
                a = np.where(a <= .04045, a / 12.92, ((np.maximum(a, 0) + .055) / 1.055) ** 2.4)
            f = max(1, math.ceil(w / 2048), math.ceil(h / 1024))
            h, w = h // f, w // f
            a = a[:h * f, :w * f].reshape(h, f, w, f, 3).mean((1, 3))
            # Blender puts -X into the middle of the picture, the path tracer +X
            a = np.roll(a, w // 2 - round(turn / (2 * math.pi) * w), 1)
        else:
            image = None
    if image is None:
        a = np.array(color, np.float32).reshape(1, 1, 3)
    a = np.nan_to_num(a * strength)
    if a.max() <= 0:
        return
    h, w = a.shape[:2]
    a = np.concatenate([np.clip(a, 0, 6e4), np.ones((h, w, 1), a.dtype)], 2).astype(np.float16)
    with open(path, 'wb') as f:
        f.write(struct.pack('<2I', w, h) + a.tobytes())


def main():
    path, out = sys.argv[sys.argv.index('--') + 1:][:2]
    open_file(path)
    scene = bpy.context.scene
    for m in list(bpy.data.materials):
        try:
            simplify(m)
        except Exception:  # one odd material must not stop the rest
            print('material', m.name)
            traceback.print_exc()
    area_lamps(scene)
    surroundings(scene, out + '.sky')
    wanted = dict(filepath=out, export_format='GLB', export_apply=True, export_animations=False, export_morph=False,
                  export_skins=False, export_cameras=True, export_lights=True, export_yup=True, use_renderable=True,
                  export_import_convert_lighting_mode='COMPAT', export_image_format='AUTO', export_tangents=False)
    known = bpy.ops.export_scene.gltf.get_rna_type().properties.keys()
    bpy.ops.export_scene.gltf(**{k: v for k, v in wanted.items() if k in known})
    if not os.path.isfile(out):
        raise Problem('the export produced nothing')


try:
    main()
except Exception as e:
    traceback.print_exc()
    print('RTRT: ' + str(e).strip().replace('\n', ' ')[:300], flush=True)
    sys.stdout.flush()
    os._exit(3)
