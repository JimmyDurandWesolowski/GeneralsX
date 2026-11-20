"""Read and write SAGE .scb script files (the CkMp chunk format of SkirmishScripts.scb).

Every chunk keeps its id/version; the payload is decoded where it holds strings (scripts,
conditions, actions, script groups, player names, team dicts) so strings can be renamed and the
chunk sizes are recomputed on writing.
"""
import struct

COORD3D = 16
CONTAINERS = {'PlayerScriptsList', 'ScriptList', 'OrCondition'}


class Reader:
    def __init__(self, data, p=0):
        self.d, self.p = data, p

    def take(self, fmt):
        v = struct.unpack_from(fmt, self.d, self.p)
        self.p += struct.calcsize(fmt)
        return v if len(v) > 1 else v[0]

    def astr(self):
        n = self.take('<H'); s = self.d[self.p:self.p + n]; self.p += n
        return s.decode('latin-1')

    def ustr(self):
        n = self.take('<H'); s = self.d[self.p:self.p + 2 * n]; self.p += 2 * n
        return s.decode('utf-16-le')


class Writer:
    def __init__(self):
        self.b = bytearray()

    def put(self, fmt, *v):
        self.b += struct.pack(fmt, *v)

    def astr(self, s):
        e = s.encode('latin-1'); self.put('<H', len(e)); self.b += e

    def ustr(self, s):
        e = s.encode('utf-16-le'); self.put('<H', len(e) // 2); self.b += e


class Chunk:
    def __init__(self, name, version, fields=None, children=None, raw=None):
        self.name, self.version = name, version
        self.fields = fields if fields is not None else []   # list of (kind, value)
        self.children = children if children is not None else []
        self.raw = raw

    def clone(self):
        return Chunk(self.name, self.version, [tuple(f) for f in self.fields],
                     [c.clone() for c in self.children], self.raw)

    def walk(self):
        yield self
        for c in self.children:
            yield from c.walk()


class Scb:
    """names: id -> string (the file's name table); top: list of top-level Chunks."""

    def __init__(self, data):
        r = Reader(data)
        assert data[:4] == b'CkMp'
        r.p = 4
        self.names = {}
        for _ in range(r.take('<i')):
            n = r.take('<B'); s = data[r.p:r.p + n].decode('latin-1'); r.p += n
            self.names[r.take('<I')] = s
        self.top = self._chunks(r, len(data))

    # ---- names
    def key_id(self, name):
        for i, s in self.names.items():
            if s == name:
                return i
        i = max(self.names) + 1
        self.names[i] = name
        return i

    # ---- reading
    def _chunks(self, r, end):
        out = []
        while r.p < end:
            cid, ver, size = r.take('<IHi')
            name = self.names[cid]
            out.append(self._payload(Reader(r.d, r.p), name, ver, r.p + size))
            r.p += size
        return out

    def _dict(self, r):
        items = []
        for _ in range(r.take('<H')):
            kt = r.take('<i'); key, t = self.names[kt >> 8], kt & 0xff
            v = {0: lambda: r.take('<B'), 1: lambda: r.take('<i'), 2: lambda: r.take('<f'),
                 3: r.astr, 4: r.ustr}[t]()
            items.append((key, t, v))
        return items

    def _params(self, r, f):
        for _ in range(r.take('<i')):
            t = r.take('<i')
            if t == COORD3D:
                f.append(('param', (t, r.take('<3f'))))
            else:
                f.append(('param', (t, r.take('<i'), r.take('<f'), r.astr())))

    def _payload(self, r, name, ver, end):
        c = Chunk(name, ver)
        f = c.fields
        if name in CONTAINERS:
            pass
        elif name == 'ScriptGroup':
            f += [('s', r.astr()), ('b', r.take('<B'))]
            if ver >= 2:
                f.append(('b', r.take('<B')))
        elif name == 'Script':
            f += [('s', r.astr()) for _ in range(4)] + [('b', r.take('<B')) for _ in range(6)]
            if ver >= 2:
                f.append(('i', r.take('<i')))
        elif name in ('Condition', 'ScriptAction', 'ScriptActionFalse'):
            f.append(('i', r.take('<i')))
            if (name == 'Condition' and ver >= 4) or (name != 'Condition' and ver >= 2):
                f.append(('key', self.names[r.take('<i') >> 8]))
            self._params(r, f)
        elif name == 'ScriptsPlayers':
            dicts = r.take('<i') if ver >= 2 else 0
            f.append(('i', dicts))
            for _ in range(r.take('<i')):
                f.append(('player', (r.astr(), self._dict(r) if dicts else None)))
        elif name == 'ScriptTeams':
            while r.p < end:
                f.append(('dict', self._dict(r)))
        else:
            c.raw = r.d[r.p:end]
            r.p = end
        if c.raw is None and name not in ('ScriptsPlayers', 'ScriptTeams'):
            c.children = self._chunks(r, end)
        assert r.p == end, (name, r.p, end)
        return c

    # ---- writing
    def _wdict(self, w, items):
        w.put('<H', len(items))
        for key, t, v in items:
            w.put('<i', (self.key_id(key) << 8) | t)
            {0: lambda: w.put('<B', v), 1: lambda: w.put('<i', v), 2: lambda: w.put('<f', v),
             3: lambda: w.astr(v), 4: lambda: w.ustr(v)}[t]()

    def _wchunk(self, w, c):
        body = Writer()
        params = [v for k, v in c.fields if k == 'param']
        for k, v in c.fields:
            if k == 's': body.astr(v)
            elif k == 'b': body.put('<B', v)
            elif k == 'i': body.put('<i', v)
            elif k == 'key': body.put('<i', (self.key_id(v) << 8) | 3)
            elif k == 'player':
                if c.fields[0] == k: pass
            elif k in ('param', 'dict'): pass
        if c.name in ('Condition', 'ScriptAction', 'ScriptActionFalse'):
            body.put('<i', len(params))
            for p in params:
                body.put('<i', p[0])
                if p[0] == COORD3D: body.put('<3f', *p[1])
                else: body.put('<i', p[1]); body.put('<f', p[2]); body.astr(p[3])
        elif c.name == 'ScriptsPlayers':
            players = [v for k, v in c.fields if k == 'player']
            body.put('<i', len(players))
            for name, d in players:
                body.astr(name)
                if c.fields[0][1]:
                    self._wdict(body, d or [])
        elif c.name == 'ScriptTeams':
            for k, v in c.fields:
                self._wdict(body, v)
        if c.raw is not None:
            body.b += c.raw
        for ch in c.children:
            self._wchunk(body, ch)
        w.put('<Ihi', self.key_id(c.name), c.version, len(body.b))
        w.b += body.b

    def write(self):
        body = Writer()
        for c in self.top:
            self._wchunk(body, c)
        head = Writer()
        head.b += b'CkMp'
        head.put('<i', len(self.names))
        for i, s in self.names.items():
            e = s.encode('latin-1'); head.put('<B', len(e)); head.b += e; head.put('<I', i)
        return bytes(head.b + body.b)


if __name__ == '__main__':
    import sys
    d = open(sys.argv[1], 'rb').read()
    s = Scb(d)
    out = s.write()
    print('round trip identical' if out == d else f'DIFFERENT {len(out)} vs {len(d)}')
    for c in s.top:
        if c.name == 'ScriptsPlayers':
            print('players:', [v[0] for k, v in c.fields if k == 'player'], 'dicts', c.fields[0][1])
        if c.name == 'PlayerScriptsList':
            print('script lists:', len(c.children))
        if c.name == 'ScriptTeams':
            print('teams:', len(c.fields))
