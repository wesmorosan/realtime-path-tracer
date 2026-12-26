"""Step 1 of 2: flatten a USD stage into raw arrays plus a JSON description.

Runs inside Blender's bundled Python, because that is where the USD library already is:

    "<Blender>/4.1/python/bin/python.exe" extract_usd.py <stage.usd> <out_dir> <blender.shared dir>

What it does
  * walks every visible mesh, following instance proxies and point instancers
  * stores each unique mesh once and records an instance (3x4 matrix) for every use
  * converts to metres and Y up
  * reads MDL materials: parses the .mdl text for defaults, then applies the USD overrides
  * bakes texture scale / rotation / cubic projection into the vertex UVs
  * splits materials with tiled textures (<UDIM>) into one material per tile

Options after the three paths:
    --root=<folder>   folder that texture names are relative to, when it is not the folder of the stage
    --skip=<text>     leave out everything whose path contains the text. Can be repeated
    --only=<text>     convert only meshes whose path contains the text
    --most=<number>   most triangles that a single mesh may keep, 40000 unless given
    --grain=<mm>      size of the smallest triangles worth keeping, 4 unless given
"""
import hashlib, json, math, os, re, sys
stage_path, out_dir, usd_dlls = sys.argv[1:4]
os.add_dll_directory(usd_dlls)
import numpy as np
np.seterr(over='ignore')
from pxr import Gf, Sdf, Usd, UsdGeom, UsdLux, UsdShade

SKIP = tuple(a[7:] for a in sys.argv[4:] if a.startswith('--skip='))
ONLY = next((a[7:] for a in sys.argv[4:] if a.startswith('--only=')), '')
MOST = int(next((a[7:] for a in sys.argv[4:] if a.startswith('--most=')), 40000))
GRAIN = float(next((a[8:] for a in sys.argv[4:] if a.startswith('--grain=')), 4)) / 1000
os.makedirs(out_dir, exist_ok=True)
root = next((a[7:] for a in sys.argv[4:] if a.startswith('--root=')), os.path.dirname(os.path.abspath(stage_path)))
root = os.path.abspath(root).replace('\\', '/')
stage = Usd.Stage.Open(stage_path)
xf = UsdGeom.XformCache(0)
MPU = UsdGeom.GetStageMetersPerUnit(stage)
ZUP = UsdGeom.GetStageUpAxis(stage) == 'Z'

# ----------------------------------------------------------------------------- MDL text parser
def matching(text, i, a='(', b=')'):
    d = 0; q = False
    for j in range(i, len(text)):
        c = text[j]
        if c == '"': q = not q
        if q: continue
        if c == a: d += 1
        elif c == b:
            d -= 1
            if d == 0: return j
    return len(text) - 1

def split_top(s):
    out = []; d = 0; q = False; cur = ''
    for c in s:
        if c == '"': q = not q
        if not q:
            if c in '([{': d += 1
            elif c in ')]}': d -= 1
            elif c == ',' and d == 0: out.append(cur); cur = ''; continue
        cur += c
    if cur.strip(): out.append(cur)
    return out

def value(v):
    v = v.strip()
    m = re.match(r'(?:::)?(?:tex::)?texture_2d\(\s*(?:"([^"]*)")?', v)
    if m: return {'tex': m.group(1) or ''}
    if v in ('true', 'false'): return v == 'true'
    m = re.match(r'(?:color|float[234]?)\((.*)\)$', v, re.S)
    if m:
        try: x = [float(t.strip().rstrip('f')) for t in m.group(1).split(',')]
        except ValueError: return None
        return x * 3 if len(x) == 1 else x
    try: return float(v.rstrip('f'))
    except ValueError: return None

MDL = {}
def mdl_defaults(path, name, depth=0):
    """Parameter defaults of one exported material, following calls to other materials in the same file."""
    key = (path, name)
    if key in MDL: return MDL[key]
    MDL[key] = {}
    text = open(path, encoding='utf8', errors='replace').read()
    text = re.sub(r'/\*.*?\*/', '', text, flags=re.S); text = re.sub(r'//[^\n]*', '', text)
    m = re.search(r'export\s+material\s+' + re.escape(name) + r'\s*\(', text)
    if not m: return {}
    j = matching(text, m.end() - 1); res = {}
    params = text[m.end():j]
    if params.strip() != '*':
        for p in split_top(re.sub(r'\[\[.*?\]\]', '', params, flags=re.S)):
            q = re.match(r'\s*(?:uniform\s+|varying\s+)?[\w:]+\s+(\w+)\s*=\s*(.*)$', p, re.S)
            if q: res[q.group(1)] = value(q.group(2))
    rest = re.sub(r'^\s*\[\[.*?\]\]', '', text[j + 1:], count=1, flags=re.S)
    c = re.match(r'\s*=\s*(?:let\s*\{)?\s*((?:::)?[\w:]+)\s*\(', rest)
    if c and depth < 4:
        callee = c.group(1).split('::')[-1]; k = matching(rest, c.end() - 1)
        args = {}
        for a in split_top(rest[c.end():k]):
            q = re.match(r'\s*(\w+)\s*:(?!:)\s*(.*)$', a, re.S)
            if q: args[q.group(1)] = value(q.group(2))
        if callee != name and re.search(r'export\s+material\s+' + re.escape(callee) + r'\s*\(', text):
            res = {**mdl_defaults(path, callee, depth + 1), **res}
        res = {**res, **{a: b for a, b in args.items() if b is not None}}
    base = os.path.dirname(path)
    for a, b in list(res.items()):
        if isinstance(b, dict) and b['tex'] and not os.path.isabs(b['tex']):
            res[a] = {'tex': os.path.normpath(os.path.join(base, b['tex'])).replace('\\', '/')}
    MDL[key] = res
    return res

def usd_inputs(shader):
    out = {}
    for i in shader.GetInputs():
        v = i.Get()
        if v is None: continue
        if isinstance(v, Sdf.AssetPath):
            if not v.path: out[i.GetBaseName()] = {'tex': ''}; continue
            p = v.resolvedPath
            if not p:
                for spec in i.GetAttr().GetPropertyStack():
                    if spec.default is not None:
                        p = spec.layer.ComputeAbsolutePath(v.path); break
            out[i.GetBaseName()] = {'tex': os.path.normpath(p).replace('\\', '/')}
        elif hasattr(v, '__len__') and not isinstance(v, str): out[i.GetBaseName()] = [float(x) for x in v]
        elif isinstance(v, (bool, int, float)): out[i.GetBaseName()] = v
    return out

def upstream(shader, name, depth=0):
    """The first texture behind a connected input. Blends list their base layer first, so stains and dirt on top are left out."""
    i = shader.GetInput(name)
    if not i or depth > 8: return ''
    for a in UsdShade.Utils.GetValueProducingAttributes(i):
        v = a.Get()
        if isinstance(v, Sdf.AssetPath) and v.path:
            layer = next(s.layer for s in a.GetPropertyStack() if s.default is not None)
            return os.path.normpath(v.resolvedPath or layer.ComputeAbsolutePath(v.path)).replace('\\', '/')
        if a.GetPrim() == shader.GetPrim(): continue
        node = UsdShade.Shader(a.GetPrim())
        for n in node.GetInputs():
            hit = upstream(node, n.GetBaseName(), depth + 1)
            if hit: return hit
    return ''

def rel(p): return p[len(root) + 1:] if p.lower().startswith(root.lower()) else p

# --------------------------------------------------------------------------- material description
def blank(name):
    return dict(name=name, base=[.5, .5, .5], baseTex='', desat=0., bright=1., add=0., alphaTex='', cut=0.,
                rough=.5, roughTex='', roughCh=0, roughInf=1., metal=0., metalTex='', metalCh=0, metalInf=0.,
                nrmTex='', nrm=1., nrmFlip=False, spec=.5, emis=[0, 0, 0], emisTex=False, glass=False, trans=[1, 1, 1],
                uv=dict(proj=False, world=False, s=[1., 1.], r=0., t=[0., 0.]))

def tint(m, c, k=1.): m['base'] = [x * k for x in (c if isinstance(c, list) else [.5, .5, .5])[:3]]

def procedural(m, f, sub, p, tdir):
    """vMaterials and other hand-written MDL: keep the textures, approximate the layering."""
    def T(n):
        hit = os.path.join(tdir, n).replace('\\', '/'); return rel(hit)
    s = p.get('texture_scale') or [1, 1]; s = s if isinstance(s, list) else [s, s]
    inv = lambda k=1.: [k / max(abs(s[0]), 1e-4), k / max(abs(s[1]), 1e-4)]
    m['uv'].update(s=inv(), r=float(p.get('texture_rotate') or 0), t=(p.get('texture_translate') or [0, 0])[:2])
    ro = lambda n, ch, inf=1.: m.update(roughTex=T(n), roughCh=ch, roughInf=inf)
    if f == 'Fabric_Cotton_Fine_Woven':
        m['baseTex'] = T('textures/fine_woven_cotton_diff.jpg'); tint(m, p.get('fabric_color'), 1.6 * p.get('fabric_brightness', .5)); m['nrmTex'] = T('textures/fine_woven_cotton_norm.jpg'); m['rough'] = .85; m['spec'] = .3
    elif f == 'PU_Split_Leather':
        m['baseTex'] = T('textures/PU_split_leather_front_diff.jpg'); tint(m, p.get('color_front'), 1.8); m['nrmTex'] = T('textures/PU_split_leather_front_norm.jpg'); m['nrm'] = .8; ro('textures/PU_split_leather_front_multi_rough_dirt_height.jpg', 0, .55); m['rough'] = .3
    elif f == 'Concrete_Precast':
        m['baseTex'] = T('textures/precastconcrete_diff.png'); tint(m, p.get('concrete_color'), 1.5); m['nrmTex'] = T('textures/precastconcrete_norm.jpg'); ro('textures/precastconcrete_rough.png', 0); m['rough'] = .6
    elif f == 'Plaster_Wall':
        tint(m, p.get('diffuse_tint'), 1.0); m['nrmTex'] = T('textures/plaster_wall_norm.jpg'); m['nrm'] = .6; ro('textures/plaster_wall_multi_r_rough_g_cracksmask_b_grunge2.jpg', 0, .7); m['rough'] = float(p.get('roughness', .5))
    elif f == 'Laminate_Oak':
        m['baseTex'] = T('textures/laminate_oak_diffuse.jpg'); tint(m, [1, 1, 1], p.get('wood_brightness', .7)); m['nrmTex'] = T('textures/laminate_oak_normal.jpg'); m['nrm'] = .5; ro('textures/laminate_oak_multi_R_rough_G_aniso.jpg', 0, .5); m['rough'] = .2
    elif f == 'Devil_Black':
        m['baseTex'] = T('textures/devil_black_diff.jpg'); tint(m, [1, 1, 1], p.get('diffuse_brightness', .8)); m['nrmTex'] = T('textures/devil_black_norm.jpg'); m['nrm'] = .1; m['rough'] = .28
    elif f == 'Felt_Plain':
        m['baseTex'] = T('textures/felt_white_diff.jpg'); tint(m, p.get('base_color')); m['rough'] = .95; m['spec'] = .2
    elif f == 'Mulch':
        m['baseTex'] = T('textures/mulch_diff.jpg'); tint(m, [1, 1, 1], .8); m['nrmTex'] = T('textures/mulch_norm.jpg'); ro('textures/mulch_multi_R_rough_G_ao_B_height.jpg', 0)
    elif f == 'Concrete_Floor_Damage':
        m['baseTex'] = T('textures/concrete_floor_damage_diff.jpg'); tint(m, p.get('stone_color', [.6, .6, .6])); m['nrmTex'] = T('textures/concrete_floor_damage_norm.jpg'); ro('textures/concrete_floor_damage_multi_R_rough_G_ao.jpg', 0)
    elif f == 'Brass_Brushed':
        tint(m, [.86, .62, .30]); m.update(metal=1., rough=.24, nrmTex=T('textures/brushed_metal_linear_norm.jpg'), nrm=.15)
    elif f in ('Gold_Brushed', 'Iron_Brushed'):
        tint(m, [.95, .70, .36] if f[0] == 'G' else [.52, .51, .50]); m.update(metal=1., rough=.26, nrmTex=T('textures/brushed_metal_linear_norm.jpg'), nrm=.25)
    elif f == 'Copper_Hammered':
        tint(m, p.get('metal_color', [.87, .61, .52])); m.update(metal=1., rough=.18 if 'Shiny' in sub else .32, nrmTex=T('textures/hammered_norm.jpg'), nrm=.8)
    elif f == 'Paint_Gun_Metal': tint(m, p.get('base_color', [.08] * 3)); m.update(metal=.6, rough=.35)
    elif f == 'Light_5000K' or f == 'Light_1900K': pass
    elif f == 'Water_Opaque': tint(m, [.02, .035, .05]); m.update(rough=.08, nrmTex=T('Water_Opaque_Water_Normal.png'), nrm=.35)
    elif f.startswith('OmniSurface'):
        tint(m, p.get('diffuse_reflection_color', [.8, .78, .7])); m['rough'] = .8
        t = lambda k: rel(p[k]['tex']) if isinstance(p.get(k), dict) and p[k]['tex'] else ''
        image = t('diffuse_reflection_color_image') or t('subsurface_transmission_color_image') or p.get('preview color', '')
        if image: m.update(baseTex=image, base=[1, 1, 1], nrmTex=t('geometry_normal_image'), rough=.5)
    else: return False
    return True

def describe(bound):
    prim = bound.GetPrim(); m = blank(prim.GetName())
    sh = None
    for c in Usd.PrimRange(prim, Usd.TraverseInstanceProxies()):
        if c.GetTypeName() == 'Shader':
            s = UsdShade.Shader(c); src = c.GetAttribute('info:mdl:sourceAsset')
            if src and src.Get():
                if src.Get().path.startswith('nvidia/'): continue            # helper nodes of a shader graph
                sh = s; break
            f = s.GetInput('file')
            if f and f.Get(): m.update(baseTex=rel(usd_inputs(s)['file']['tex']), base=[1, 1, 1], rough=.75, spec=.4, src='preview')
    preview = next((UsdShade.Shader(c) for c in Usd.PrimRange(prim, Usd.TraverseInstanceProxies()) if c.GetAttribute('info:id').Get() == 'UsdPreviewSurface'), None)
    color = upstream(preview, 'diffuseColor') if preview else ''
    if not sh:
        if color: m['baseTex'] = rel(color)
        return m
    m['baseTex'] = ''
    a = sh.GetPrim().GetAttribute('info:mdl:sourceAsset').Get()
    f = os.path.splitext(os.path.basename(a.path))[0]; path = (a.resolvedPath or '').replace('\\', '/')
    si = sh.GetPrim().GetAttribute('info:mdl:sourceAsset:subIdentifier'); sub = (si.Get() if si else '') or f
    sub = sub.split('(')[0].split('::')[-1]
    p = dict(mdl_defaults(path, sub)) if path and os.path.exists(path) else {}
    p.update(usd_inputs(sh)); m['src'] = f; m['sub'] = sub
    if color: p['preview color'] = rel(color)
    c = sh.GetInput('diffuse_color_constant')
    if c and c.HasConnectedSource() and not (p.get('diffuse_texture') or {}).get('tex'):
        t = upstream(sh, 'diffuse_color_constant')                                       # the constant is only a placeholder here
        if t: p['diffuse_texture'] = {'tex': t}
    g = lambda k, d: d if p.get(k) is None else p[k]
    tx = lambda k: rel(p[k]['tex']) if isinstance(p.get(k), dict) and p[k]['tex'] else ''
    if 'Glass' in f and 'Pendant' not in m['name']:
        c = g('transmission_color', g('glass_color', [1, 1, 1])); m.update(glass=True, trans=[min(1, x) for x in c][:3], rough=0.); return m
    if procedural(m, f, sub, p, os.path.dirname(path)): return m
    # OmniPBR family
    m['baseTex'] = tx('diffuse_texture'); m['base'] = g('diffuse_tint', [1, 1, 1])[:3]
    if not m['baseTex']: m['base'] = [a * b for a, b in zip(g('diffuse_color_constant', [.2] * 3), m['base'])]
    m.update(desat=g('albedo_desaturation', 0.), bright=g('albedo_brightness', 1.), add=g('albedo_add', 0.), spec=g('specular_level', .5))
    m.update(rough=g('reflection_roughness_constant', .5), roughInf=g('reflection_roughness_texture_influence', 0.), metal=g('metallic_constant', 0.), metalInf=g('metallic_texture_influence', 0.))
    if g('enable_ORM_texture', False) and tx('ORM_texture'): m.update(roughTex=tx('ORM_texture'), roughCh=1, metalTex=tx('ORM_texture'), metalCh=2)
    else: m.update(roughTex=tx('reflectionroughness_texture'), metalTex=tx('metallic_texture'))
    if not m['roughTex']: m['roughInf'] = 0.
    if not m['metalTex']: m['metalInf'] = 0.
    m.update(nrmTex=tx('normalmap_texture'), nrm=min(2., g('bump_factor', 1.)), nrmFlip=not g('flip_tangent_v', True))
    if g('enable_opacity', False) or re.search(r'leaf|leaves|flower|grass|fern|bamboo', f + m['baseTex'], re.I):
        m['alphaTex'] = tx('opacity_texture') if g('enable_opacity_texture', False) and tx('opacity_texture') else m['baseTex']; m['cut'] = g('opacity_threshold', 0.) or .35
    if g('enable_emission', False): m['emis'] = [x * g('emissive_intensity', 40.) for x in g('emissive_color', [1, 1, 1])[:3]]
    s = g('texture_scale', [1, 1]); s = s if isinstance(s, list) else [s, s]
    m['uv'] = dict(proj=bool(g('project_uvw', False)), world=bool(g('world_or_object', False)), s=[s[0], s[1]], r=float(g('texture_rotate', 0.)), t=g('texture_translate', [0, 0])[:2])
    return m

mats = []; mat_id = {}; mat_cache = {}
def remember(d):
    h = json.dumps(d, sort_keys=True)
    if h not in mat_id: mat_id[h] = len(mats); mats.append(d)
    return mat_id[h]

TEXTURES = ('baseTex', 'alphaTex', 'roughTex', 'metalTex', 'nrmTex')
def tiled(i): return any('<UDIM>' in mats[i][k] for k in TEXTURES)
def tile(i, n):
    """The same material with the textures of one UDIM tile."""
    return remember({**mats[i], **{k: mats[i][k].replace('<UDIM>', str(n)) for k in TEXTURES}})

def material(bound, path):
    if bound:
        k = str(bound.GetPath())
        if k in mat_cache: return mat_cache[k]
        d = describe(bound)
    else:
        k = 'none:' + ('neon' if 'Neon' in path else 'bench' if 'upholster' in path else 'bark' if 'branch' in path else 'grey')
        if k in mat_cache: return mat_cache[k]
        d = blank(k[5:])
        if 'neon' in k: d.update(emis=[14000, 2600, 1500], base=[.9, .5, .4])
        elif 'bench' in k: d.update(base=[.035, .10, .11], rough=.85, spec=.3)
        elif 'bark' in k: d.update(base=[.11, .08, .055], rough=.9)
    if 'Pendant' in d['name'] and d.get('baseTex'): d.update(emis=[900, 900, 900], emisTex=True, rough=.12)
    mat_cache[k] = remember(d)
    return mat_cache[k]

# --------------------------------------------------------------------------------------- geometry
files = {k: open(os.path.join(out_dir, k + '.bin'), 'wb') for k in ('pos', 'nrm', 'uv', 'idx')}
by_group = {}; saved = []; meshes = []; mesh_key = {}; instances = []; nv_total = ni_total = 0
C = np.array([[MPU, 0, 0], [0, 0, MPU], [0, -MPU, 0]]) if ZUP else np.eye(3) * MPU     # stage units, Z up -> metres, Y up
CI = np.linalg.inv(C)

def octa(n):
    n = n / np.maximum(np.abs(n).sum(1, keepdims=True), 1e-20)
    s = np.where(n[:, :2] >= 0, 1., -1.); xy = np.where(n[:, 2:3] < 0, (1 - np.abs(n[:, [1, 0]])) * s, n[:, :2])
    return np.round(np.clip(xy, -1, 1) * 32767).astype(np.int16)

def corner(values, interp, vi, face_of, corner_id):
    if interp in ('vertex', 'varying'): return values[vi]
    if interp == 'faceVarying': return values[corner_id]
    if interp == 'uniform': return values[face_of]
    return np.broadcast_to(values[0], (len(vi),) + values.shape[1:])

def thin_out(pts, tri, world, path):
    """A quick first pass for extremely dense meshes: merges points that are much closer than the final triangles will be.
    Returns the new points and the triangles that are left, or None when the mesh is not that dense."""
    if len(tri) < 60000: return None
    step = len(tri) // 200000 + 1; q = pts[tri[::step]] @ world[:3, :3] * MPU
    area = np.linalg.norm(np.cross(q[:, 1] - q[:, 0], q[:, 2] - q[:, 0]), axis=1).sum() / 2 * step; limit = allowance(area, path)
    if len(tri) < 5 * limit or area <= 0: return None
    scale = abs(np.linalg.det(world[:3, :3])) ** (1 / 3) or 1; cell = .4 * math.sqrt(2 * area / limit) / (MPU * scale)
    g = ((pts - pts.min(0)) / cell).astype(np.int64); _, inv = np.unique((g[:, 0] * 2097152 + g[:, 1]) * 2097152 + g[:, 2], return_inverse=True); inv = inv.ravel()
    n = np.bincount(inv); mid = np.stack([np.bincount(inv, pts[:, a]) / n for a in range(3)], 1)
    t = inv[tri]; left = np.flatnonzero((t[:, 0] != t[:, 1]) & (t[:, 1] != t[:, 2]) & (t[:, 0] != t[:, 2])); t = t[left]
    first = t.argmin(1); r = np.arange(len(t)); m = len(n)                                # keeps the winding, so both sides of a sheet survive
    key = (t[r, first] * m + t[r, (first + 1) % 3]).astype(np.uint64) * np.uint64(0x9E3779B97F4A7C15) ^ t[r, (first + 2) % 3].astype(np.uint64)
    _, one = np.unique(key, return_index=True)
    return mid[inv], left[np.sort(one)]

def read_mesh(p, world):
    m = UsdGeom.Mesh(p); api = UsdGeom.PrimvarsAPI(p)
    pts = np.array(m.GetPointsAttr().Get() or [], np.float64).reshape(-1, 3)
    cnt = np.array(m.GetFaceVertexCountsAttr().Get() or [], np.int64); vix = np.array(m.GetFaceVertexIndicesAttr().Get() or [], np.int64)
    if not len(pts) or not len(cnt) or cnt.sum() != len(vix): return None
    start = np.concatenate([[0], np.cumsum(cnt)[:-1]]); nt = np.maximum(cnt - 2, 0)
    tf = np.repeat(np.arange(len(cnt)), nt); k = np.arange(nt.sum()) - np.repeat(np.cumsum(nt) - nt, nt)
    c = np.stack([start[tf], start[tf] + k + 1, start[tf] + k + 2], 1)                    # fan triangulation, corner ids
    if m.GetOrientationAttr().Get() == 'leftHanded': c = c[:, ::-1]
    thin = thin_out(pts, vix[c], world, str(p.GetPath()))
    if thin: pts, left = thin; c, tf = c[left], tf[left]
    # material per face
    fm = np.full(len(cnt), -1); path = str(p.GetPath())
    for g in UsdGeom.Subset.GetAllGeomSubsets(m):
        b = UsdShade.MaterialBindingAPI(g.GetPrim()).ComputeBoundMaterial()[0]
        if b: fm[np.array(g.GetIndicesAttr().Get() or [], np.int64)] = material(b, path)
    if (fm < 0).any(): fm[fm < 0] = material(UsdShade.MaterialBindingAPI(p).ComputeBoundMaterial()[0], path)
    P = pts[vix[c]]                                                                       # T,3,3
    gn = np.cross(P[:, 1] - P[:, 0], P[:, 2] - P[:, 0]); area = np.linalg.norm(gn, axis=1); keep = area > 1e-12
    if not keep.any(): return None
    c, tf, P, gn = c[keep], tf[keep], P[keep], gn[keep] / area[keep][:, None]; ci = c.ravel(); vi = vix[ci]; ff = np.repeat(tf, 3)
    # normals
    N = None; pv = api.GetPrimvar('normals') if api.HasPrimvar('normals') else None
    src = np.array((pv.ComputeFlattened() if pv else m.GetNormalsAttr().Get()) or [], np.float64).reshape(-1, 3)
    if len(src):
        try: N = corner(src, pv.GetInterpolation() if pv else m.GetNormalsInterpolation(), vi, ff, ci).copy()
        except IndexError: N = None
    if N is None:
        each = np.repeat(gn, 3, 0); acc = np.stack([np.bincount(vi, each[:, a], len(pts)) for a in range(3)], 1); acc /= np.maximum(np.linalg.norm(acc, axis=1, keepdims=True), 1e-20)
        N = acc[vi]; flat = np.repeat(gn, 3, 0); hard = (N * flat).sum(1) < .6; N[hard] = flat[hard]
    ln = np.linalg.norm(N, axis=1, keepdims=True); N = np.where(ln > 1e-8, N / np.maximum(ln, 1e-20), np.repeat(gn, 3, 0))
    # texture coordinates, with each material's transform baked in
    uv = np.zeros((len(ci), 2)); found = None
    for n in ('st', 'st0', 'uv0', 'st_0', 'UVMap', 'map1'):
        if api.HasPrimvar(n): found = api.GetPrimvar(n); break
    if found:
        a = np.array(found.ComputeFlattened() or [], np.float64).reshape(-1, 2)
        try: uv = corner(a, found.GetInterpolation(), vi, ff, ci).copy()
        except IndexError: pass
    tm = fm[tf]; cm = np.repeat(tm, 3)
    for i in np.unique(tm):
        d = mats[i]['uv']; s = cm == i
        if d['proj']:
            q, n = pts[vi[s]], np.repeat(gn, 3, 0)[s]
            if d['world']: q = q @ world[:3, :3] + world[3, :3]; n = n @ np.linalg.inv(world[:3, :3]).T
            ax = np.abs(n).argmax(1); r = np.arange(len(q))
            uv[s] = np.stack([q[r, np.where(ax == 0, 1, 0)], q[r, np.where(ax == 2, 1, 2)]], 1)
        t = math.radians(d['r']); x = uv[s] * d['s']; uv[s] = x @ np.array([[math.cos(t), math.sin(t)], [-math.sin(t), math.cos(t)]]) + d['t']
    # tiles are numbered 1001 to 1010 from left to right, and the next row up starts at 1011
    for i in np.unique(tm):
        if tiled(i):
            s = np.flatnonzero(tm == i); mid = np.floor(uv.reshape(-1, 3, 2)[s].mean(1)).astype(int)
            number = 1001 + np.clip(mid[:, 0], 0, 9) + 10 * np.clip(mid[:, 1], 0, 99)
            for n in np.unique(number): tm[s[number == n]] = tile(i, n)
    uv[:, 1] = 1 - uv[:, 1]
    # merge identical corners
    order = np.argsort(tm, kind='stable'); tri = np.arange(len(ci)).reshape(-1, 3)[order]; tm = tm[order]
    pos = (pts[vi] @ C.T).astype(np.float32); nn = octa(N @ (C / MPU).T); u32 = uv.astype(np.float32)
    rec = np.concatenate([pos.view(np.uint32), nn.view(np.uint32).reshape(-1, 1), np.round(u32 * 8192).astype(np.int64).astype(np.uint32)], 1)
    # comparing one 64-bit hash per corner is several times faster than comparing whole records
    h = np.zeros(len(rec), np.uint64)
    for a in range(rec.shape[1]): h = (h ^ rec[:, a]) * np.uint64(0x9E3779B97F4A7C15); h ^= h >> np.uint64(29)
    _, first, invx = np.unique(h, return_index=True, return_inverse=True)
    idx = invx.ravel()[tri].astype(np.uint32)
    cuts = np.flatnonzero(np.diff(tm)) + 1; b = [0, *cuts.tolist(), len(tm)]
    return pos[first], nn[first], u32[first], idx, [(int(tm[x]), x, y - x) for x, y in zip(b[:-1], b[1:])]

def simplify(pos, nn, uv, idx, runs, world, limit):
    """Vertex clustering for meshes far denser than the image can show. The cell grows until the budget is met."""
    solid = [r for r in runs if not mats[r[0]]['cut']]; budget = sum(r[2] for r in solid)
    if budget <= limit: return pos, nn, uv, idx, runs
    scale = abs(np.linalg.det(world[:3, :3])) ** (1 / 3) or 1; cell = .0008 / scale; tm = np.concatenate([np.full(c, a) for a, _, c in runs]); vm = np.zeros(len(pos), np.int64); vm[idx.ravel()] = np.repeat(tm, 3)
    d = np.sign(np.stack([nn[:, 0], nn[:, 1], 32767 - np.abs(nn.astype(int)).sum(1)], 1)) + 1; side = (d @ [9, 3, 1]).astype(np.int64); lo = pos.min(0)
    e = pos[idx]; area = np.linalg.norm(np.cross(e[:, 1] - e[:, 0], e[:, 2] - e[:, 0]), axis=1).sum() / 2 * scale ** 2; cell = max(cell, .75 * math.sqrt(2 * area / limit) / scale)
    while True:
        # Everything inside a cell moves to the same point, so neighbours never come apart. Normals and texture coordinates stay separate.
        q = ((pos - lo) / cell).astype(np.int64); _, at = np.unique((q[:, 0] * 2097152 + q[:, 1]) * 2097152 + q[:, 2], return_inverse=True); at = at.ravel()
        _, first, inv = np.unique((at.astype(np.int64) * 27 + side) ^ (vm * 0x1E3779B97F4A7C15), return_index=True, return_inverse=True); inv = inv.ravel()
        g = at[idx]; ok = np.flatnonzero((g[:, 0] != g[:, 1]) & (g[:, 1] != g[:, 2]) & (g[:, 0] != g[:, 2])); g = g[ok]
        a = g.argmin(1); r = np.arange(len(g)); n = int(at.max()) + 1                    # one triangle for every three cells and winding
        _, u = np.unique((g[r, a] * n + g[r, (a + 1) % 3]).astype(np.uint64) * np.uint64(0x9E3779B97F4A7C15) ^ g[r, (a + 2) % 3].astype(np.uint64), return_index=True)
        ok = ok[np.sort(u)]; t, m = inv[idx[ok]], tm[ok]
        if len(t) <= limit * 1.15 or cell * scale > .06: break
        cell *= 1.35
    if not len(t): return pos, nn, uv, idx, runs
    k = np.bincount(at); mid = np.stack([np.bincount(at, pos[:, a]) / k for a in range(3)], 1).astype(np.float32)
    used = np.unique(t); back = np.zeros(len(first), np.uint32); back[used] = np.arange(len(used)); keep = first[used]
    cuts = np.flatnonzero(np.diff(m)) + 1; b = [0, *cuts.tolist(), len(m)]
    return mid[at[keep]], nn[keep], uv[keep], back[t], [(int(m[x]), x, y - x) for x, y in zip(b[:-1], b[1:]) if y > x]

def budget_for(r, world, path):
    """Triangles worth keeping: about two per GRAIN x GRAIN of surface, because the camera is rarely closer than two metres."""
    p = r[0] @ world[:3, :3]; t = r[3]; area = np.linalg.norm(np.cross(p[t[:, 1]] - p[t[:, 0]], p[t[:, 2]] - p[t[:, 0]]), axis=1).sum() / 2      # positions are in metres already
    return allowance(area, path)

def allowance(area, path):
    return int(min(6000 if 'context' in path.lower() else MOST, max(400, area / (.5 * GRAIN ** 2))))

def add_instance(i, world): 
    w = np.array(world); A = C @ w[:3, :3].T @ CI; t = C @ w[3, :3]
    instances.append([i, *np.concatenate([A, t[:, None]], 1).ravel().round(9).tolist()])

def mesh_index(p, world):
    """Unique index of a mesh; identical data is stored once."""
    global nv_total, ni_total
    k = str(p.GetPrimInPrototype().GetPath()) if p.IsInstanceProxy() else None
    if k and k in mesh_key: return mesh_key[k]
    if not k:
        m = UsdGeom.Mesh(p); h = hashlib.md5()
        for a in (m.GetPointsAttr(), m.GetFaceVertexCountsAttr(), m.GetFaceVertexIndicesAttr(), m.GetNormalsAttr()):
            v = a.Get()
            if v is not None: v = np.array(v); h.update(str(v.shape).encode() + v[::13].tobytes())      # copies are exact, so a sample tells them apart
        for g in [p] + [x.GetPrim() for x in UsdGeom.Subset.GetAllGeomSubsets(m)]:
            i = material(UsdShade.MaterialBindingAPI(g).ComputeBoundMaterial()[0], str(p.GetPath())); h.update(str(i).encode())
            if mats[i]['uv']['proj'] and mats[i]['uv']['world']: h.update(np.array(world).round(4).tobytes())
        k = h.hexdigest()
        if k in mesh_key: return mesh_key[k]
    r = read_mesh(p, np.array(world)); 
    if r is None: mesh_key[k] = -1; return -1
    before = len(r[3]); r = simplify(*r, np.array(world), budget_for(r, np.array(world), str(p.GetPath()))); pos, nn, uv, idx, runs = r
    if before > 1.5 * len(idx): saved.append((before, len(idx), str(p.GetPath())[-60:]))
    for n, a in (('pos', pos), ('nrm', nn), ('uv', uv), ('idx', idx)): files[n].write(np.ascontiguousarray(a).tobytes())
    mesh_key[k] = len(meshes); meshes.append(dict(v=nv_total, nv=len(pos), i=ni_total, nt=len(idx), runs=runs, path=str(p.GetPath())))
    nv_total += len(pos); ni_total += len(idx)
    g = '/'.join(str(p.GetPath()).split('/')[2:5]); by_group[g] = by_group.get(g, 0) + len(idx)
    if len(meshes) % 250 == 0: print(len(meshes), 'unique', round(ni_total / 1e6, 2), 'M', sorted(((v, k) for k, v in by_group.items()), reverse=True)[:4], flush=True)
    return mesh_key[k]

def visible(p): return UsdGeom.Imageable(p).ComputeVisibility() != 'invisible'

lights = []; cams = []; done = 0
it = iter(Usd.PrimRange(stage.GetPseudoRoot(), Usd.TraverseInstanceProxies(Usd.PrimDefaultPredicate)))
for p in it:
    path = str(p.GetPath()); t = p.GetTypeName()
    if any(s in path for s in SKIP): it.PruneChildren(); continue
    if t == 'PointInstancer':
        it.PruneChildren(); pi = UsdGeom.PointInstancer(p)
        if not visible(p): continue
        X = pi.ComputeInstanceTransformsAtTime(0, 0); proto = pi.GetProtoIndicesAttr().Get(); top = xf.GetLocalToWorldTransform(p)
        for j, target in enumerate(pi.GetPrototypesRel().GetForwardedTargets()):
            q = stage.GetPrimAtPath(target)
            if not q: continue
            parts = []; rx = xf.GetLocalToWorldTransform(q).GetInverse()
            for r in Usd.PrimRange(q, Usd.TraverseInstanceProxies()):
                if r.GetTypeName() == 'Mesh':
                    w = xf.GetLocalToWorldTransform(r); i = mesh_index(r, w)
                    if i >= 0: parts.append((i, w * rx))
            for n, x in zip(proto, X):
                if n == j:
                    for i, w in parts: add_instance(i, w * x * top)
    elif t == 'Mesh' and ONLY in path and visible(p):
        w = xf.GetLocalToWorldTransform(p); i = mesh_index(p, w)
        if i >= 0: add_instance(i, w)
        done += 1
        if done % 4000 == 0: print(done, 'meshes', len(meshes), 'unique', ni_total, 'tris', flush=True)
    elif t.endswith('Light') and visible(p):
        def L(n, d):
            for k in (n, 'inputs:' + n):
                a = p.GetAttribute(k)
                if a and a.HasAuthoredValue(): return a.Get()
            return d
        w = np.array(xf.GetLocalToWorldTransform(p)); A = C @ w[:3, :3].T; tt = C @ w[3, :3]
        lights.append(dict(type=t, name=path, m=np.concatenate([A, tt[:, None]], 1).ravel().tolist(), color=[float(x) for x in L('color', (1, 1, 1))],
            nits=float(L('intensity', 1)) * 2 ** float(L('exposure', 0)), kelvin=float(L('colorTemperature', 6500)) if L('enableColorTemperature', False) else 0,
            width=float(L('width', 1)), height=float(L('height', 1)), radius=float(L('radius', .5)), length=float(L('length', 1))))
    elif t == 'Camera':
        w = np.array(xf.GetLocalToWorldTransform(p)); c = UsdGeom.Camera(p)
        cams.append(dict(name=p.GetName(), eye=(C @ w[3, :3]).tolist(), dir=((C / MPU) @ (-w[2, :3])).tolist(), focal=c.GetFocalLengthAttr().Get(), aperture=c.GetHorizontalApertureAttr().Get()))
for f in files.values(): f.close()
json.dump(dict(root=root, materials=mats, meshes=meshes, instances=instances, lights=lights, cameras=cams), open(os.path.join(out_dir, 'scene.json'), 'w'))
print('simplified', len(saved), 'meshes', sum(a for a, _, _ in saved), '->', sum(b for _, b, _ in saved)); [print('  ', *x) for x in sorted(saved, reverse=True)[:8]]
[print('  ', m['nt'], m['path'][-90:]) for m in sorted(meshes, key=lambda m: -m['nt'])[:14]]
print('unique meshes', len(meshes), 'triangles', ni_total, 'vertices', nv_total, 'instances', len(instances), 'instanced triangles', sum(meshes[i[0]]['nt'] for i in instances), 'materials', len(mats), 'lights', len(lights))
