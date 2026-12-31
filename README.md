# Caligo - A Real-Time Path Tracer

![A restaurant lobby with 44,925 glowing triangles, rendered in real time](docs/view-1.webp)

`C++17` · `Vulkan 1.3` · `GLSL` · `ReSTIR PT` · `DLSS Ray Reconstruction`

A real-time Vulkan path tracer running at one path per pixel. ReSTIR PT lets pixels share the light paths they find, and either DLSS Ray Reconstruction or a custom history filter cleans up the noise.

## Features

- ReSTIR PT path reuse with paired pixels, a hybrid of random replay and reconnection, vector-valued weights and a duplication map
- DLSS Ray Reconstruction with upscaling, or a temporal + à-trous filter with anti-aliasing on other cards
- Drag and drop glTF, FBX, OBJ, Collada, STL, PLY, Blender, USD or Alembic scenes
- Scripted captures, reference renders, motion vectors and a self-test for the path shifts

The test scene has 122 million instanced triangles, 44,925 of them light sources. A frame takes 9.2 ms on an RTX 4060 Laptop GPU, traced at half size and shown at 1280 × 720.

## Da Vinci's Workshop

[![The camera moves through Leonardo's workshop, lit by the sun through the windows](docs/davinci/preview.webp)](https://wesmorosan.github.io/realtime-path-tracer/davinci/workshop.mp4)

**[Watch the video in 1080p](https://wesmorosan.github.io/realtime-path-tracer/davinci/workshop.mp4)** (22 seconds)

The scene has 674 million triangles and comes as a 70 GB archive. The converter in `tools/usd` turns it into one 2 GB file that fits on an 8 GB graphics card: it thins out meshes that are denser than the picture can show, reads the tiled textures and lights the room with the sky and a sun.

| Setting | Resolution | Time per frame, RTX 4060 Laptop GPU |
|---|---|---|
| Highest, as in the video: up to 10 bounces, 32 light candidates | 1920 × 1080, traced at full size | 66 to 79 ms |
| Default | 1280 × 720, traced at half size | 14 to 25 ms |

The video was rendered frame by frame with one path per pixel and Ray Reconstruction, and plays at 60 frames per second.

*Da Vinci's Workshop* is a scene by NVIDIA, shown here for noncommercial research and evaluation. The [NVIDIA license](docs/davinci/NVIDIA-OneWay-Noncommercial-License-22Mar2022.pdf) of the scene, including its limit to noncommercial use, also applies to the video and pictures in `docs/davinci`.

## Building

Requirements: Windows, Visual Studio 2022 with C++, the Vulkan SDK 1.3 or newer, and a graphics card with Vulkan ray queries. Ray Reconstruction needs an NVIDIA RTX card and a current driver.

```powershell
git clone https://github.com/wesmorosan/realtime-path-tracer
cd realtime-path-tracer
cd src
.\build_release.bat
.\rtrt.exe
```

Without a scene the program opens a small sample room. To open your own, drop it on the window, press **O**, or name it:

```powershell
.\rtrt.exe D:\scenes\kitchen.glb
```

![The sample room](docs/sample.webp)

| Key | Action |
|---|---|
| O | Open a scene |
| Drag, W A S D, Space, C | Look around and move. Shift is faster |
| 1 to 9 | Cameras of the scene |
| N | Next denoiser: off, history filter, Ray Reconstruction |
| T | Split screen: noisy input and result |
| R | Plain accumulating path tracing, for comparison |
| G | Hide the controls |

`rtrt.exe --help` lists all options.

## One frame

| Pass | Shaders in `src/shaders/rt` | Purpose |
|---|---|---|
| Visibility | `gbuffer`, `reflect` | Surface, material and motion. Clear glass gets its own reflection path |
| Tracing | `initial`, `path.glsl` | One path per pixel, up to five bounces, 16 light candidates at each |
| Temporal reuse | `temporal`, `dupmap` | Off by default in front of Ray Reconstruction |
| Spatial reuse | `shift`, `resolve`, `pairs.glsl` | Paired pixels exchange paths |
| Denoising | `classic_temporal`, `classic_atrous`, `taa`, or Ray Reconstruction | |
| Output | `upsample`, `bloom`, `tonemap` | |

Temporal reuse is off by default with Ray Reconstruction. Paths that survive for many frames improve single frames but correlate them. The network averages over time as well and takes the leftovers for texture. In a still test view, switching it off cut the flicker from 1.22 to 0.36 (average change per pixel, out of 255), raised the match with the reference from 27.2 to 28.6 dB and saved 1.9 ms. `--temporal` turns it back on.

## Validation

| Check | Result |
|---|---|
| Average brightness against plain path tracing, spatial reuse | 1.0002 |
| The same with temporal and spatial reuse | 1.0001 |
| The same with the duplication map | 0.997 |
| Paths that do not return unchanged from their partner pixel (`--check`) | 0.035% |
| Scene importer | 240 checks |

`src\tests\run_import_tests.bat` builds small scenes with known answers and checks what the importer reads.

### Stability in motion

`tools/measure/measure.py steady` moves every frame along with the motion vectors and finds the shift that is left. All runs are at 1280 × 720.

| Camera | Speed, px per frame | Remaining tremble, px rms | Worst frame |
|---|---|---|---|
| Still | 0 | 0.001 | 0.001 |
| Pan | 7.8 | 0.002 | 0.004 |
| Strafe | 2.4 | 0.005 | 0.009 |
| Dolly | 1.0 | 0.004 | 0.007 |
| Orbit | 1.9 | 0.007 | 0.013 |

## Capturing

```powershell
.\rtrt.exe --capture 24 --path orbit --out shots\orbit
.\rtrt.exe --capture 1 --reference --spp 1500 --hdr --out shots\reference
```

`--rest 50` pauses between frames to keep a laptop cool. Measure times without it, because pauses let the clock speed drop.

## Importing scenes

- Materials cover color, roughness, metal, normal maps, emission, cutouts and glass.
- `.blend`, USD and Alembic files are converted by an installed Blender. The result is cached for two weeks.
- `--scale 0.01` and `--up z` correct files that state their unit or axis wrongly.
- Large textures are reduced until the scene fits into graphics memory.

### Large USD scenes

Two scenes by NVIDIA were converted with the tools in `tools/usd`: the *Restaurant* demo pack from the Omniverse samples, and *Da Vinci's Workshop* with 674 million triangles. The scenes are not part of this repository, only the converters. The license of the restaurant does not allow redistribution, and the workshop is a 70 GB download with a license for noncommercial use.

```powershell
powershell -ExecutionPolicy Bypass -File tools\usd\import_davinci.ps1 -Zip <Distributable_2023_Davinci_v2.zip> -Work <folder with 15 GB of space>
```

The script runs the four steps below and can be interrupted at any time. For other USD scenes, run the steps yourself. Each file explains its options at the top.

| Step | Tool | Result |
|---|---|---|
| 1 | `unpack_stage.py` | The scene description without the textures, which are read from the archive later |
| 2 | `extract_usd.py` | Triangles, instances, materials, lights and cameras. Meshes are thinned out to a given detail, and tiled textures (UDIM) become one material per tile |
| 3 | `make_sky.py` | Optional: a panorama as the sky, with a sun |
| 4 | `pack_scene.py` | One `.rts` file with compressed textures |

```powershell
& "<Blender>\4.1\python\bin\python.exe" tools\usd\extract_usd.py <stage.usd> <work folder> "<Blender>\blender.shared"
python tools\usd\pack_scene.py <work folder> <textures.zip or folder> "<folder inside the zip>" "" src\models\restaurant\restaurant.rts
```

## Repository layout

| Path | Contents |
|---|---|
| `src/rt` | Device setup, scene import, render passes, denoisers, window and capture mode |
| `src/shaders/rt` | The compute shaders |
| `src/tests` | Importer tests |
| `tools/measure` | Error, flicker, brightness and steadiness of captures |
| `tools/blender`, `tools/usd` | Scene converters |
| `tools/make_sample.py` | Writes the sample room |
| `libs` | ImGui, GLFW, GLM, Assimp with Draco, and stb, with their licenses |

## Known issues

- Static scenes only, no moving objects yet.
- In motion, Ray Reconstruction softens reflections of small lamps, and foliage behind dark glass stays slightly grainy.
- The Ray Reconstruction network is part of the NVIDIA driver and not of this repository. The program copies it from the driver into `src/ngx_cache`. Do not redistribute that folder.

## References

1. D. Lin, M. Kettunen, C. Wyman. [*ReSTIR PT Enhanced: Algorithmic Advances for Faster and More Robust ReSTIR Path Tracing*](https://research.nvidia.com/labs/rtr/publication/lin2026restirptenhanced/). I3D 2026
2. D. Lin et al. [*Generalized Resampled Importance Sampling: Foundations of ReSTIR*](https://research.nvidia.com/labs/rtr/publication/lin2022generalized/). SIGGRAPH 2022
3. B. Bitterli et al. [*Spatiotemporal Reservoir Resampling for Real-Time Ray Tracing with Dynamic Direct Lighting*](https://research.nvidia.com/labs/rtr/publication/bitterli2020spatiotemporal/). SIGGRAPH 2020
4. H. Dammertz, D. Sewtz, J. Hanika, H. P. A. Lensch. *Edge-Avoiding À-Trous Wavelet Transform for Fast Global Illumination Filtering*. High Performance Graphics 2010
5. A. J. Preetham, P. Shirley, B. Smits. *A Practical Analytic Model for Daylight*. SIGGRAPH 1999

## License

[MIT](LICENSE) for the code in this repository, with these exceptions:

- `libs/` is third-party code under its own licenses
- `src/extensions_vk.*` is from NVIDIA, under Apache 2.0
- `docs/davinci/` is under NVIDIA's noncommercial license (see above)
