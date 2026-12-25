"""Small vectorised block compressors (numpy only): BC7 mode 6 for colour + alpha, BC5 for two-channel data."""
import numpy as np
W4 = np.array([0, 4, 9, 13, 17, 21, 26, 30, 34, 38, 43, 47, 51, 55, 60, 64], np.float32) / 64

def blocks(img):
    h, w, c = img.shape
    return img.reshape(h // 4, 4, w // 4, 4, c).transpose(0, 2, 1, 3, 4).reshape(-1, 16, c)

def _quant(e):
    """7 bits + shared p-bit per endpoint; pick the p-bit with the smaller error."""
    q = [np.clip(np.round((e - p) / 2), 0, 127) for p in (0, 1)]
    err = [((q[p] * 2 + p - e) ** 2).sum(1) for p in (0, 1)]
    p = (err[1] < err[0]).astype(np.int64)
    v = np.where(p[:, None] == 1, q[1], q[0]).astype(np.int64)
    return v, p, (v * 2 + p[:, None]).astype(np.float32)

def bc7(img):
    """img: uint8 h,w,4 with h and w multiples of 4 -> bytes"""
    b = blocks(img).astype(np.float32); out = []
    for s in range(0, len(b), 65536):
        x = b[s:s + 65536]; mean = x.mean(1, keepdims=True); d = x - mean
        cov = np.einsum('nki,nkj->nij', d, d); v = np.abs(d).max(1) + 1e-3
        for _ in range(6):
            v = np.einsum('nij,nj->ni', cov, v); v /= np.linalg.norm(v, axis=1, keepdims=True) + 1e-9
        t = np.einsum('nki,ni->nk', d, v); lo, hi = t.min(1, keepdims=True), t.max(1, keepdims=True)
        e0 = np.clip(mean[:, 0] + v * lo, 0, 255); e1 = np.clip(mean[:, 0] + v * hi, 0, 255)
        best = None
        for it in range(3):
            q0, p0, r0 = _quant(e0); q1, p1, r1 = _quant(e1)
            ax = r1 - r0; L = (ax * ax).sum(1, keepdims=True); u = np.where(L > 0, np.einsum('nki,ni->nk', x - r0[:, None], ax) / np.maximum(L, 1e-6), 0)
            k = np.abs(np.clip(u, 0, 1)[..., None] - W4).argmin(-1); w = W4[k][..., None]
            err = ((r0[:, None] * (1 - w) + r1[:, None] * w - x) ** 2).sum((1, 2))
            cur = (err, q0, q1, p0, p1, k)
            if best is None: best = cur
            else:
                m = err < best[0]; best = tuple(np.where(m.reshape((-1,) + (1,) * (a.ndim - 1)), a, c) for a, c in zip(cur, best))
            a = 1 - w; aa = (a * a).sum(1); bb = (w * w).sum(1); ab = (a * w).sum(1); det = aa * bb - ab * ab      # least-squares endpoints
            ok = np.abs(det) > 1e-3; det = np.where(ok, det, 1); ax_, bx_ = (a * x).sum(1), (w * x).sum(1)
            e0 = np.where(ok, np.clip((bb * ax_ - ab * bx_) / det, 0, 255), e0); e1 = np.where(ok, np.clip((aa * bx_ - ab * ax_) / det, 0, 255), e1)
        _, q0, q1, p0, p1, k = best
        f = k[:, 0] >= 8; q0, q1 = np.where(f[:, None], q1, q0), np.where(f[:, None], q0, q1); p0, p1 = np.where(f, p1, p0), np.where(f, p0, p1); k = np.where(f[:, None], 15 - k, k)
        lo = np.full(len(x), 1 << 6, np.uint64); sh = 7
        for c in range(4):
            lo |= q0[:, c].astype(np.uint64) << np.uint64(sh); lo |= q1[:, c].astype(np.uint64) << np.uint64(sh + 7); sh += 14
        lo |= p0.astype(np.uint64) << np.uint64(63)
        hi = p1.astype(np.uint64) | (k[:, 0].astype(np.uint64) << np.uint64(1)); sh = 4
        for i in range(1, 16): hi |= k[:, i].astype(np.uint64) << np.uint64(sh); sh += 4
        out.append(np.stack([lo, hi], 1).tobytes())
    return b''.join(out)

def _bc4(x):
    a, b = x.max(1), x.min(1); same = a == b; r = np.maximum(a - b, 1)
    t = np.round((a[:, None] - x) / r[:, None] * 7).astype(np.int64)                     # 0 = max ... 7 = min
    code = np.where(t == 0, 0, np.where(t == 7, 1, t + 1)); code[same] = 0
    v = a.astype(np.uint64) | (b.astype(np.uint64) << np.uint64(8))
    for i in range(16): v |= code[:, i].astype(np.uint64) << np.uint64(16 + 3 * i)
    return v

def bc5(img):
    b = blocks(img).astype(np.float32)
    return np.stack([_bc4(b[..., 0]), _bc4(b[..., 1])], 1).tobytes()

def decode_bc7(data, w, h):
    """Reference decoder used by the self test."""
    d = np.frombuffer(data, np.uint64).reshape(-1, 2); lo, hi = d[:, 0], d[:, 1]; g = lambda v, s, n: ((v >> np.uint64(s)) & np.uint64((1 << n) - 1)).astype(np.int64)
    p0, p1 = g(lo, 63, 1), g(hi, 0, 1); e0 = np.stack([g(lo, 7 + 14 * c, 7) * 2 + p0 for c in range(4)], 1); e1 = np.stack([g(lo, 14 + 14 * c, 7) * 2 + p1 for c in range(4)], 1)
    k = np.stack([g(hi, 1, 3)] + [g(hi, 4 + 4 * i, 4) for i in range(15)], 1); wi = (W4[k] * 64).astype(np.int64)[..., None]
    x = ((64 - wi) * e0[:, None] + wi * e1[:, None] + 32) >> 6
    return x.reshape(h // 4, w // 4, 4, 4, 4).transpose(0, 2, 1, 3, 4).reshape(h, w, 4).astype(np.uint8)

if __name__ == '__main__':
    r = np.random.default_rng(1); y, x = np.mgrid[0:256, 0:256]
    im = np.stack([x, y, 255 - x, np.full_like(x, 255)], -1).astype(np.float32) + r.normal(0, 4, (256, 256, 4)); im = np.clip(im, 0, 255).astype(np.uint8)
    o = decode_bc7(bc7(im), 256, 256); print('BC7 rms error', np.sqrt(((o.astype(float) - im) ** 2).mean()))
