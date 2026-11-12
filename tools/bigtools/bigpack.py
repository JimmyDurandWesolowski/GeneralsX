"""Pack a directory into a BIGF archive (C&C Generals format).
Usage: bigpack.py <source_dir> <out.big>
Paths inside the archive are relative to source_dir, with backslashes (e.g. Art\\Textures\\x.dds)."""
import os, struct, sys
src, out = sys.argv[1], sys.argv[2]
files = []
for root, _, names in os.walk(src):
    for n in sorted(names):
        full = os.path.join(root, n)
        files.append((os.path.relpath(full, src).replace('/', '\\'), full))
files.sort()
header = 16 + sum(8 + len(name.encode('latin-1')) + 1 for name, _ in files)
offset, table, blobs = header, b'', []
for name, full in files:
    data = open(full, 'rb').read()
    table += struct.pack('>II', offset, len(data)) + name.encode('latin-1') + b'\0'
    blobs.append(data); offset += len(data)
with open(out, 'wb') as f:
    f.write(b'BIGF' + struct.pack('<I', offset) + struct.pack('>II', len(files), header) + table)
    for b in blobs: f.write(b)
print(f"{out}: {len(files)} files, {offset} bytes")
