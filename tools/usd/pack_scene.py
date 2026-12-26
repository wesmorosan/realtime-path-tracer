"""Step 2 of 2: pack the extracted stage into one .rts file the renderer can load quickly.

    python pack_scene.py <extract_dir> <textures.zip | textures_dir> <zip prefix or ''> <sky.npy or ''> <out.rts>

Options:
    --max=512                       largest texture size, for scenes with very many textures
    --swap=/render/:/renderLow/     read textures from another folder, when a scene brings smaller versions
    --no-lights                     leave out lamps without a body, which some renderers hide from the camera
    --exposure=<number>             brightness when the scene opens, and a sky in its true colors
    --glow=<number>                 factor for glowing materials, for example 0.1 when the scene is exposed for daylight
    --view=name,x,y,z,dx,dy,dz,t    first camera: position, direction, tangent of half the vertical angle
    --workers=6                     textures that are compressed at the same time

Finished textures are kept in <out.rts>.cache, so an interrupted run continues where it stopped. Delete the folder afterwards.
"""
import hashlib, io, json, math, os, pickle, re, struct, sys, time, zipfile
from concurrent.futures import ProcessPoolExecutor
for name in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS'): os.environ.setdefault(name, '1')    # the workers are the threads
import numpy as np
from PIL import Image
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from bc import bc5, bc7
Image.MAX_IMAGE_PIXELS = None
OPTIONS = dict((a[2:] + '=').split('=', 2)[:2] for a in sys.argv[1:] if a.startswith('--'))
PATHS = [a for a in sys.argv[1:] if not a.startswith('--')]
SRC = PATHS[0]; ARCHIVE, PREFIX, SKY, OUT = (PATHS[1:5] + [''] * 4)[:4]
LARGEST = int(OPTIONS.get('max', 1024)); SWAP = OPTIONS.get('swap', '').split(':')
BC7S, BC5U = 146, 141                                         # VkFormat values
MOST_BAKED = 3000000                                          # triangles in one baked group
OPAQUE, CUTOUT, EMISSIVE = 0, 1, 2                            # geometry classes
F_GLASS, F_CUT, F_EMIS_TEX, F_ONE_SIDED = 1, 2, 4, 8

_zip = None; _names = None
def open_image(name):
    global _zip, _names
    if len(SWAP) == 2: name = name.replace(SWAP[0], SWAP[1])
    if os.path.isdir(ARCHIVE): return Image.open(os.path.join(ARCHIVE, name))
    if _zip is None: _zip = zipfile.ZipFile(ARCHIVE); _names = {n.lower(): n for n in _zip.namelist()}
    n = _names.get((PREFIX + name).lower())
    if not n: raise FileNotFoundError(name)
    return Image.open(io.BytesIO(_zip.read(n)))

lin = lambda x: np.where(x <= .04045, x / 12.92, ((x + .055) / 1.055) ** 2.4)
srgb = lambda x: np.where(x <= .0031308, x * 12.92, 1.055 * np.maximum(x, 0) ** (1 / 2.4) - .055)

def fit(im, size):
    w, h = im.size; f = min(1, size / max(w, h)); p = lambda v: max(4, 2 ** round(math.log2(v * f)))
    return im if (p(w), p(h)) == (w, h) else im.resize((p(w), p(h)), Image.LANCZOS)

def mips(a):
    out = [a]
    while min(a.shape[:2]) > 4:
        a = (a[0::2, 0::2] + a[1::2, 0::2] + a[0::2, 1::2] + a[1::2, 1::2]) / 4; out.append(a)
    return out

def build(job):
    """Compresses one texture, or takes it from the cache of an earlier run."""
    file = os.path.join(OUT + '.cache', hashlib.md5(repr((job, SWAP)).encode()).hexdigest())
    if os.path.exists(file): return pickle.load(open(file, 'rb'))
    done = compress(job)
    with open(file + '.part', 'wb') as f: pickle.dump(done, f)
    os.replace(file + '.part', file)
    return done

def prepare(job): build(job)                                   # without sending the result back

def compress(job):
    kind, a, size = job
    try:
        if kind == 'base':
            path, desat, bright, add, alpha = a
            im = fit(open_image(path), size); im = im.convert('RGBA'); x = np.asarray(im, np.float32) / 255; al = x[..., 3:]
            if alpha and alpha != path:
                q = open_image(alpha).resize(im.size, Image.LANCZOS); q = np.asarray(q.convert('RGBA'), np.float32) / 255; al = q[..., :1] if q[..., 3].min() > .99 else q[..., 3:]
            elif not alpha: al = np.ones_like(al)
            c = lin(x[..., :3]); lum = (c * [.2126, .7152, .0722]).sum(-1, keepdims=True)
            c = np.clip((c + (lum - c) * desat) * bright + add, 0, 1)
            pre = np.concatenate([c, al], -1).astype(np.float32); mean = c.reshape(-1, 3).mean(0).tolist()
            data = []
            for m in mips(pre):
                k = m.copy()
                if alpha: k[..., 3] = np.clip(k[..., 3] * 1.0, 0, 1)
                k[..., :3] = srgb(k[..., :3]); data.append(bc7((np.clip(k, 0, 1) * 255 + .5).astype(np.uint8)))
            return BC7S, pre.shape[1], pre.shape[0], data, mean
        if kind == 'nrm':
            path, flip = a; im = fit(open_image(path), size).convert('RGB'); n = np.asarray(im, np.float32) / 127.5 - 1
            if flip: n = n * [1, -1, 1]
            data = [];
            for m in mips(n.astype(np.float32)):
                m = m / np.maximum(np.linalg.norm(m, axis=-1, keepdims=True), 1e-4); data.append(bc5((np.clip(m[..., :2] * .5 + .5, 0, 1) * 255 + .5).astype(np.uint8)))
            return BC5U, n.shape[1], n.shape[0], data, [0, 0, 0]
        rp, rc, mp, mc = a; chan = []
        for p, c in ((rp, rc), (mp, mc)):
            if not p: chan.append(None); continue
            im = open_image(p); im = im.convert('RGB') if im.mode not in ('RGB', 'RGBA', 'L') else im; im = fit(im, size) if not any(x is not None for x in chan) else im.resize((chan[0].shape[1], chan[0].shape[0]), Image.LANCZOS)
            q = np.asarray(im, np.float32) / 255; chan.append(q if q.ndim == 2 else q[..., min(c, q.shape[2] - 1)])
        ref = next(x for x in chan if x is not None); chan = [np.zeros_like(ref) if x is None else x for x in chan]; x = np.stack(chan, -1).astype(np.float32)
        return BC5U, x.shape[1], x.shape[0], [bc5((np.clip(m, 0, 1) * 255 + .5).astype(np.uint8)) for m in mips(x)], x.reshape(-1, 2).mean(0).tolist() + [0]
    except FileNotFoundError as e: return None

def kelvin(k):
    """Blackbody colour with unit luminance (Tanner Helland's fit, linearised)."""
    if not k: return np.ones(3)
    t = k / 100; r = 255 if t <= 66 else 329.7 * (t - 60) ** -.1332; g = 99.47 * math.log(t) - 161.1 if t <= 66 else 288.1 * (t - 60) ** -.0755
    b = 255 if t >= 66 else 0 if t <= 19 else 138.5 * math.log(t - 10) - 305
    c = lin(np.clip([r, g, b], 0, 255) / 255); return c / (c @ [.2126, .7152, .0722])

def light_shape(l):
    """Triangles in the light's local space (stage units); rect and disk lights face -Z."""
    t = l['type']
    if t == 'RectLight':
        x, y = l['width'] / 2, l['height'] / 2; return np.array([[-x, -y, 0], [-x, y, 0], [x, y, 0], [x, -y, 0]]), [[0, 1, 2], [0, 2, 3]], True
    if t == 'DiskLight':
        n = 24; a = np.arange(n) * 2 * np.pi / n; v = np.stack([np.cos(a), np.sin(a), 0 * a], 1) * l['radius']; return np.vstack([v, [[0, 0, 0]]]), [[n, (i + 1) % n, i] for i in range(n)], True
    if t == 'CylinderLight':
        n = 10; a = np.arange(n) * 2 * np.pi / n; c = np.stack([0 * a, np.cos(a), np.sin(a)], 1) * l['radius']; h = np.array([l['length'] / 2, 0, 0]); v = np.vstack([c - h, c + h])
        return v, [q for i in range(n) for q in ([i, (i + 1) % n, i + n], [(i + 1) % n, (i + 1) % n + n, i + n])], False
    f = (1 + 5 ** .5) / 2; v = np.array([[-1, f, 0], [1, f, 0], [-1, -f, 0], [1, -f, 0], [0, -1, f], [0, 1, f], [0, -1, -f], [0, 1, -f], [f, 0, -1], [f, 0, 1], [-f, 0, -1], [-f, 0, 1]], float)
    tr = [[0, 11, 5], [0, 5, 1], [0, 1, 7], [0, 7, 10], [0, 10, 11], [1, 5, 9], [5, 11, 4], [11, 10, 2], [10, 7, 6], [7, 1, 8], [3, 9, 4], [3, 4, 2], [3, 2, 6], [3, 6, 8], [3, 8, 9], [4, 9, 5], [2, 4, 11], [6, 2, 10], [8, 6, 7], [9, 8, 1]]
    v = (v / np.linalg.norm(v[0])).tolist(); out = []
    for a, b, c in tr:
        m = [np.add(v[p], v[q]) for p, q in ((a, b), (b, c), (c, a))]; i = len(v); v += [(x / np.linalg.norm(x)).tolist() for x in m]; out += [[a, i, i + 2], [b, i + 1, i], [c, i + 2, i + 1], [i, i + 1, i + 2]]
    return np.array(v) * l['radius'], out, False

class Spool:
    """A list of byte strings that lives on disk, so that a scene larger than memory can still be packed."""
    def __init__(self, name): self.path = OUT + name; self.f = open(self.path, 'wb+')
    def append(self, b): self.f.write(b)
    def __iter__(self):
        self.f.seek(0)
        while (b := self.f.read(1 << 24)): yield b
    def close(self): self.f.close(); os.remove(self.path)

def main():
    t0 = time.time(); S = json.load(open(os.path.join(SRC, 'scene.json'))); M = S['materials']
    raw = lambda n, t, c: np.memmap(os.path.join(SRC, n + '.bin'), t, 'r').reshape(-1, c)
    pos, nrm, uv, idx = raw('pos', np.float32, 3), raw('nrm', np.int16, 2), raw('uv', np.float32, 2), raw('idx', np.uint32, 3)
    # ---- textures
    def size_for(p):
        l = p.lower()
        if '/textures/' in l and 'context_city' in l: return 256
        return min(LARGEST, 512 if 'vegetation' in l or 'context_' in l or 'planter' in l else 1024)
    jobs = {}
    def tex(kind, a, p):
        k = (kind, a, size_for(p)); return jobs.setdefault(k, len(jobs))
    for m in M: m['emis'] = [x * float(OPTIONS.get('glow', 1)) for x in m['emis']]
    rec = []; used = {x[0] for m in S['meshes'] for x in m['runs']}
    for i, m in enumerate(M):
        if i not in used: rec.append([-1, -1, -1]); continue                 # for example the untiled version of a tiled material
        tb = tex('base', (m['baseTex'], m['desat'], m['bright'], m['add'], m['alphaTex']), m['baseTex']) if m['baseTex'] else -1
        tn = tex('nrm', (m['nrmTex'], bool(m['nrmFlip'])), m['nrmTex']) if m['nrmTex'] and m['nrm'] > 0 else -1
        r, mt = m['roughTex'] if m['roughInf'] > 0 else '', m['metalTex'] if m['metalInf'] > 0 else ''
        rec.append([tb, tn, tex('rm', (r, m['roughCh'], mt, m['metalCh']), r or mt) if r or mt else -1])
    print(len(M), 'materials', len(jobs), 'textures'); keys = list(jobs)
    texd = Spool('.tex'); texh = []; remap = {}; at = 0
    os.makedirs(OUT + '.cache', exist_ok=True)
    with ProcessPoolExecutor(int(OPTIONS.get('workers', 6))) as ex:
        # First fill the cache in the order of the archive. On a hard disk this is several times faster than jumping around.
        if not os.path.isdir(ARCHIVE):
            place = {n.filename.lower(): n.header_offset for n in zipfile.ZipFile(ARCHIVE).infolist()}
            where = lambda k: place.get((PREFIX + (k[1][0] or k[1][2]).replace(*(SWAP if len(SWAP) == 2 else ('', '')))).lower(), 0)
            for n, _ in enumerate(ex.map(prepare, sorted(keys, key=where), chunksize=2)):
                if n % 200 == 199: print('  ', n + 1, 'compressed', round(time.time() - t0), 's', flush=True)
        for i, r in enumerate(ex.map(build, keys, chunksize=2)):
            if r is None: print('  missing', keys[i][1][0])
            else:
                f, w, h, data, _ = r; n = sum(map(len, data)); texh.append(struct.pack('<4IQQ', f, w, h, len(data), at, n)); at += n; remap[i] = len(texh) - 1
                for d in data: texd.append(d)
            if i % 100 == 99: print('  ', i + 1, 'textures', round(time.time() - t0), 's', flush=True)
    # ---- materials
    mat = []
    def pack_mat(base, cut, emis, flags, rough, metal, t, nscale, trans, spec): mat.append(struct.pack('<4f3fI4f3if4f', *base, cut, *emis, flags, *rough, *metal, *t, nscale, *trans, spec))
    for m, t in zip(M, rec):
        lost = t[0] >= 0 and t[0] not in remap; t = [remap.get(x, -1) for x in t]; base = m['base'][:3]
        if not m['baseTex']: base = [min(1, max(0, b * m['bright'] + m['add'])) for b in base]
        if lost: base = [.4, .4, .4]
        fl = F_GLASS * m['glass'] | F_CUT * bool(m['cut'] and t[0] >= 0) | F_EMIS_TEX * bool(m['emisTex'] and t[0] >= 0)
        ri, mi = (m['roughInf'], m['metalInf']) if t[2] >= 0 else (0, 0)
        pack_mat(base, m['cut'], [x / 1000 for x in m['emis']], fl, [m['rough'] * (1 - ri), ri], [m['metal'] * (1 - mi), mi], t, m['nrm'], m['trans'], min(1., m['spec']))
    emissive = np.array([max(m['emis']) > 0 for m in M]); cut = np.array([bool(m['cut']) or m['glass'] for m in M]); cls = np.where(emissive, EMISSIVE, np.where(cut, CUTOUT, OPAQUE))
    # ---- geometry: bake rarely used meshes into world-space groups, keep the rest as instances
    V, I, T = Spool('.vert'), Spool('.indx'), Spool('.tmat'); G, ME, IN = [], [], []; nv = nt = 0
    def octd(n):
        f = n.astype(np.float32) / 32767; z = 1 - np.abs(f).sum(1); t = np.maximum(-z, 0)[:, None]; xy = f + np.where(f >= 0, -t, t); r = np.concatenate([xy, z[:, None]], 1); return r / np.linalg.norm(r, axis=1, keepdims=True)
    def octe(n):
        n = n / np.maximum(np.abs(n).sum(1, keepdims=True), 1e-20); s = np.where(n[:, :2] >= 0, 1., -1.); xy = np.where(n[:, 2:3] < 0, (1 - np.abs(n[:, [1, 0]])) * s, n[:, :2]); return np.round(np.clip(xy, -1, 1) * 32767).astype(np.int16)
    def add_mesh(p, n, u, i, tm):
        nonlocal nv, nt
        c = cls_all[tm]; first = len(G)
        v = np.zeros(len(p), [('p', '<f4', 3), ('n', '<i2', 2), ('u', '<f4', 2)]); v['p'], v['n'], v['u'] = p, n, u; V.append(v.tobytes())
        for k in (OPAQUE, CUTOUT, EMISSIVE):
            s = c == k
            if s.any(): I.append(i[s].astype(np.uint32).tobytes()); T.append(tm[s].astype(np.uint16).tobytes()); G.append((nv, nt, int(s.sum()), len(p), k)); nt += int(s.sum())
        nv += len(p); ME.append((first, len(G) - first)); return len(ME) - 1
    # analytic lights become emissive triangles, so a BSDF ray can hit them and MIS stays simple
    lit = {}; lp, li, lm = [], [], []; base_v = 0
    for l in S['lights']:
        if l['type'] in ('DomeLight', 'DistantLight') or 'no-lights' in OPTIONS: continue
        p, tr, one = light_shape(l); A = np.array(l['m']).reshape(3, 4); e = np.array(l['color']) * kelvin(l['kelvin']) * l['nits'] / 1000; k = (tuple(e.round(4)), one)
        if k not in lit: lit[k] = len(mat); pack_mat([.8] * 3, 0, e, F_ONE_SIDED * one, [1, 0], [0, 0], [-1, -1, -1], 1, [1, 1, 1], 0)
        lp.append(p @ A[:, :3].T + A[:, 3]); li.append(np.array(tr) + base_v); lm += [lit[k]] * len(tr); base_v += len(p)
    cls_all = np.concatenate([cls, np.full(len(mat) - len(M), EMISSIVE)])
    uses = {}
    for x in S['instances']: uses.setdefault(x[0], []).append(np.array(x[1:]).reshape(3, 4))
    groups = {}; kept = 0
    for i, X in uses.items():
        m = S['meshes'][i]
        if len(X) == 1 or (len(X) <= 12 and len(X) * m['nt'] < 9000):
            q = m['path'].split('/'); g = '/'.join(q[2:5 if 'context' in q[2] else 3]); groups.setdefault(g, []).append((i, X))
        else:
            tm = np.concatenate([np.full(c, a) for a, _, c in m['runs']]); s = slice(m['v'], m['v'] + m['nv'])
            k = add_mesh(pos[s], nrm[s], uv[s], idx[m['i']:m['i'] + m['nt']], tm); IN += [(k, A) for A in X]; kept += 1
    eye = np.eye(3, 4)
    # Building one acceleration structure needs a lot of temporary memory, so large groups are split.
    parts = []
    for g, L in groups.items():
        size = MOST_BAKED
        for i, X in L:
            n = len(X) * S['meshes'][i]['nt']
            if size + n > MOST_BAKED: parts.append([]); size = 0
            parts[-1].append((i, X)); size += n
    for L in parts:
        P, N, U, J, Q = [], [], [], [], []; o = 0
        for i, X in L:
            m = S['meshes'][i]; s = slice(m['v'], m['v'] + m['nv']); tm = np.concatenate([np.full(c, a) for a, _, c in m['runs']]); n0 = octd(nrm[s])
            for A in X:
                B = A[:, :3]; d = np.linalg.det(B); inv = np.linalg.inv(B) if abs(d) > 1e-12 else np.eye(3); n = n0 @ inv
                P.append(pos[s] @ B.T + A[:, 3]); N.append(octe(n * (1 if d >= 0 else -1) if False else n)); U.append(uv[s]); J.append(idx[m['i']:m['i'] + m['nt']] + o); Q.append(tm); o += m['nv']
        IN.append((add_mesh(np.concatenate(P).astype(np.float32), np.concatenate(N), np.concatenate(U), np.concatenate(J), np.concatenate(Q)), eye))
    if lp: p = np.concatenate(lp).astype(np.float32); IN.append((add_mesh(p, np.zeros((len(p), 2), np.int16), np.zeros((len(p), 2), np.float32), np.concatenate(li), np.array(lm)), eye))
    # ---- sky
    sky = b''; sw = sh = 0
    if SKY:
        a = np.load(SKY).astype(np.float32)[..., :3]; f = a.shape[1] // 1024
        if f > 1: a = a[:a.shape[0] // f * f, :a.shape[1] // f * f].reshape(a.shape[0] // f, f, a.shape[1] // f, f, 3).mean((1, 3))
        sh, sw = a.shape[:2]; sky = np.concatenate([a, np.ones((sh, sw, 1), np.float32)], -1).astype(np.float16).tobytes()
    cams = b''.join(struct.pack('<32s3f3f2f', c['name'].encode()[:31], *c['eye'], *c['dir'], c['focal'], c['aperture']) for c in S['cameras'])
    if 'view' in OPTIONS:
        name, *x = OPTIONS['view'].split(','); x = [float(v) for v in x]
        cams = struct.pack('<32s3f3f2f', name.encode()[:31], *x[:6], 1, x[6] * 32 / 9) + cams      # the loader undoes the factor
    count = len(cams) // 64
    tris = sum(sum(g[2] for g in G[ME[k][0]:ME[k][0] + ME[k][1]]) for k, _ in IN)
    chunks = [('VERT', V, nv), ('INDX', I, nt), ('TMAT', T, nt), ('GEOM', [struct.pack('<5I', *g) for g in G], len(G)), ('MESH', [struct.pack('<2I', *g) for g in ME], len(ME)),
              ('INST', [struct.pack('<I12f', k, *A.ravel()) for k, A in IN], len(IN)), ('MATL', mat, len(mat)), ('TEXH', texh, len(texh)), ('TEXD', texd, 0), ('SKYL', [struct.pack('<2I', sw, sh), sky], 1 if sky else 0), ('CAMS', [cams], count)]
    if 'exposure' in OPTIONS: chunks.append(('LOOK', [struct.pack('<5f', float(OPTIONS['exposure']), 1, 1, 1, 1)], 1))       # exposure, sky brightness, sky tint
    with open(OUT, 'wb') as f:
        f.write(b'RTS1' + struct.pack('<I', len(chunks)) + bytes(32 * len(chunks))); table = []
        for name, parts, n in chunks:
            f.write(bytes(-f.tell() % 64)); o = f.tell()
            for x in parts: f.write(x)
            table.append(struct.pack('<8sQQQ', name.encode(), o, f.tell() - o, n))
        f.seek(8); f.write(b''.join(table))
    for x in (V, I, T, texd): x.close()
    print(f'{len(ME)} meshes ({kept} instanced), {len(IN)} instances, {nt:,} stored triangles, {tris:,} instanced triangles, {nv:,} vertices, {len(mat)} materials, {len(texh)} textures, {len(lm)} light triangles, {os.path.getsize(OUT)/1e6:.0f} MB, {time.time()-t0:.0f} s')
if __name__ == '__main__': main()
