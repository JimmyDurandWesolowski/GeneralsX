import sys, struct, collections
def entries(path):
    with open(path, 'rb') as f:
        magic = f.read(4)
        if magic not in (b'BIGF', b'BIG4'): raise SystemExit(f"{path}: not a BIG archive ({magic!r})")
        f.read(4)  # archive size (little-endian), unused
        count, _first = struct.unpack('>II', f.read(8))
        for _ in range(count):
            off, size = struct.unpack('>II', f.read(8))
            name = bytearray()
            while (c := f.read(1)) != b'\0': name += c
            yield name.decode('latin-1'), off, size
if __name__ == '__main__':
    for p in sys.argv[1:]:
        es = list(entries(p))
        ext = collections.Counter(n.rsplit('.',1)[-1].lower() for n,_,_ in es)
        print(f"{p.split('/')[-1]}: {len(es)} files, {sum(s for *_,s in es)/1e6:.0f} MB, types {dict(ext.most_common(6))}")
