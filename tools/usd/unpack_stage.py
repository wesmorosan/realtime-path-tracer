"""Optional step: unpack only the scene description of a zipped USD scene. The textures can stay in the archive.

    python unpack_stage.py <scene.zip> <out_dir> [file to extract as well ...]
"""
import sys, zipfile
archive, target, *extra = sys.argv[1:]
z = zipfile.ZipFile(archive)
files = [i for i in z.infolist() if i.filename.lower().endswith(('.usd', '.usda', '.usdc', '.mdl')) or i.filename in extra]
print(len(files), 'files,', round(sum(i.file_size for i in files) / 1e9, 1), 'GB', flush=True)
for n, i in enumerate(files, 1):
    z.extract(i, target)
    if n % 500 == 0: print('  ', n, flush=True)
