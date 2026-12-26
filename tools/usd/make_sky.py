"""Optional step: turn a panorama into the sky for pack_scene.py, with a sun painted in.

Runs inside Blender's bundled Python, which brings a reader for EXR and HDR files:

    "<Blender>/4.1/python/bin/python.exe" make_sky.py <panorama.exr> <out.npy> <blender.shared dir> [options]

Options:
    --turn=<degrees>        rotate the panorama around the vertical axis
    --scale=<number>        multiply the panorama, for example with 2 to the power of its exposure
    --sun=x,y,z             direction towards the sun, Y up
    --sunlight=<number>     brightness of the sun as light on a surface that faces it, in the units of the panorama
"""
import math, os, sys
OPTIONS = dict(a[2:].split('=', 1) for a in sys.argv[1:] if a.startswith('--'))
source, target, dlls = [a for a in sys.argv[1:] if not a.startswith('--')]
os.add_dll_directory(dlls)
import numpy as np
import OpenImageIO as oiio

W, H = 2048, 1024
image = oiio.ImageBuf(source)
image = oiio.ImageBufAlgo.resize(image, roi=oiio.ROI(0, W, 0, H, 0, 1, 0, min(3, image.nchannels)))
sky = np.nan_to_num(np.asarray(image.get_pixels(oiio.FLOAT)))[..., :3].clip(0, 6e4) * float(OPTIONS.get('scale', 1)) / 1000
sky = np.roll(sky, round(float(OPTIONS.get('turn', 0)) / 360 * W), axis=1)
if 'sun' in OPTIONS:
    d = np.array([float(x) for x in OPTIONS['sun'].split(',')]); d /= np.linalg.norm(d)
    # the direction of every pixel, with the same layout as dirToUv() in common.glsl
    u, v = np.meshgrid((np.arange(W) + .5) / W, (np.arange(H) + .5) / H)
    p, t = (u - .5) * 2 * math.pi, v * math.pi
    near = np.sin(t) * np.cos(p) * d[0] + np.cos(t) * d[1] + np.sin(t) * np.sin(p) * d[2] > math.cos(math.radians(.75))
    solid = (np.sin(t) * (2 * math.pi / W) * (math.pi / H))[near].sum()
    sky[near] = np.minimum(float(OPTIONS.get('sunlight', 5000)) / 1000 / solid, 6e4) * np.array([1, .93, .82])
np.save(target, sky.astype(np.float32))
print('sky', sky.shape, 'average', sky.mean().round(3), 'brightest', sky.max().round(1))
