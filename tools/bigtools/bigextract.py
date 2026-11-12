"""Extract files whose name matches a regex from BIG archives. Later archives win (ZH overrides base)."""
import sys, re, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); from biglist import entries
out, pattern, archives = sys.argv[1], re.compile(sys.argv[2], re.I), sys.argv[3:]
for path in archives:
    with open(path, 'rb') as f:
        for name, off, size in entries(path):
            if not pattern.search(name): continue
            dest = os.path.join(out, *name.replace('\\', '/').split('/'))
            os.makedirs(os.path.dirname(dest), exist_ok=True)
            f.seek(off); data = f.read(size)
            with open(dest, 'wb') as o: o.write(data)
            print(f"{os.path.basename(path):16s} {name} ({size} B)")
