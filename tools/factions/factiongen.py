"""Build new playable generals by cloning a stock general and editing the clone.

    python factiongen.py [--out ~/GeneralsX/Mods/enhanced/Factions.big] [--keep DIR] [--base MOD.big ...]

With --base, the generals are built on top of another mod (e.g. C&C Europe): its INI files replace the
stock ones of the same name, its SkirmishScripts.scb is extended instead of the stock one, and if it
ships a Data/generals.str (which the engine then uses instead of generals.csf) the new strings are
merged into that. The output must then load after the base mod (later name in the -mod folder).

For each design in designs.py:
  * every Object / ObjectReskin / CommandSet / CommandButton / ObjectCreationList of the parent
    general (names starting with its prefix, e.g. Nuke_) is copied under the new prefix, with all
    references renamed; the parent's side name becomes the new side name,
  * the parent's PlayerTemplate, ControlBarScheme, AI SideInfo and SkirmishBuildList are copied,
  * EVA voice lines and tech-building reinforcements of the parent side are extended to the new side
    (Eva.ini and Object/TechBuildings.ini are shipped as full copies with the extra entries),
  * the parent's skirmish AI (scripts and teams in SkirmishScripts.scb) is copied with the same
    renames, so the computer can play the new general,
  * the design's edits (costs, veterancy, weapons, command sets, extra cloned units) are applied,
  * new strings go into a copy of generals.csf.
Everything is packed into one .big for the -mod folder. Nothing in the game folder is modified.
"""
import argparse
import os
import re
import shutil
import subprocess
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..', 'bigtools'))
import csf  # noqa: E402
import scb  # noqa: E402
from biglist import entries  # noqa: E402

GAME = os.environ.get('CNC_GENERALS_ZH_PATH', os.path.expanduser(
    '~/.local/share/Steam/steamapps/common/Command & Conquer Generals - Zero Hour'))
CLONE_KINDS = ('Object', 'ObjectReskin', 'CommandSet', 'CommandButton', 'ObjectCreationList')
TOP_KINDS = CLONE_KINDS + ('ChildObject', 'PlayerTemplate', 'ControlBarScheme', 'Weapon', 'Locomotor',
                           'SpecialPower', 'Upgrade', 'Science', 'FXList', 'ParticleSystem', 'EvaEvent',
                           'AIData', 'Armor', 'DamageFX', 'Animation2D', 'MappedImage')
WORD = r'(?<![A-Za-z0-9_]){}(?![A-Za-z0-9_])'


# ------------------------------------------------------------------------------------------ stock data
def read_big(path, pattern):
    rx = re.compile(pattern, re.I)
    out = {}
    with open(path, 'rb') as f:
        for name, off, size in entries(path):
            if rx.search(name):
                f.seek(off)
                out[name.replace('\\', '/')] = f.read(size)
    return out


class Block:
    def __init__(self, kind, name, text, path):
        self.kind, self.name, self.text, self.path = kind, name, text, path

    def __repr__(self):
        return f'{self.kind} {self.name}'


def split_blocks(text, path):
    """Top-level definitions of an INI file (text uses \\n). A block runs from its header to the
    last column-0 End before the next header."""
    lines = text.split('\n')
    heads = []
    for i, ln in enumerate(lines):
        m = re.match(r'^([A-Za-z]+)[ \t]+([A-Za-z0-9_\-\.]+)', ln)
        if m and m.group(1) in TOP_KINDS:
            heads.append((i, m.group(1), m.group(2)))
        elif re.match(r'^AIData\b', ln):
            heads.append((i, 'AIData', 'AIData'))
    out = []
    for n, (i, kind, name) in enumerate(heads):
        j = heads[n + 1][0] if n + 1 < len(heads) else len(lines)
        end = max((k for k in range(i + 1, j) if re.match(r'^End\b', lines[k], re.I)), default=j - 1)
        out.append(Block(kind, name, '\n'.join(lines[i:end + 1]) + '\n', path))
    return out


class Stock:
    def __init__(self, bases=()):
        self.files = {}
        for big in ('INIZH.big',):
            for name, data in read_big(os.path.join(GAME, big), r'^Data\\INI\\.*\.ini$').items():
                self.files[name] = data.decode('latin-1').replace('\r\n', '\n')
        self.scb = open(os.path.join(GAME, 'Data/Scripts/SkirmishScripts.scb'), 'rb').read()
        self.str_text = None                   # a base mod's Data/generals.str
        for base in bases:
            lower = {k.lower(): k for k in self.files}
            for name, data in read_big(base, r'^Data\\INI\\.*\.ini$').items():
                key = lower.get(name.lower(), 'Data/INI/' + name[len('Data/INI/'):])
                self.files[key] = data.decode('latin-1').replace('\r\n', '\n')
            for name, data in read_big(base, r'^Data\\(Scripts\\SkirmishScripts\.scb|generals\.str)$').items():
                if name.lower().endswith('.scb'):
                    self.scb = data
                else:
                    self.str_text = data.decode('latin-1').replace('\r\n', '\n')
        self.blocks = []
        for path, text in self.files.items():
            self.blocks += split_blocks(text, path)
        self.by = {}
        for b in self.blocks:
            self.by.setdefault((b.kind, b.name), b)      # first definition wins (Default/ is loaded first)
        self.csf_path = 'Data/English/generals.csf'
        self.csf = csf.read(read_big(os.path.join(GAME, 'EnglishZH.big'), r'generals\.csf$')['Data/English/generals.csf'])

    def get(self, kind, name):
        b = self.by.get((kind, name))
        if b is None:
            raise KeyError(f'{kind} {name} not in the stock INI files')
        return b


# ------------------------------------------------------------------------------------------ editing helpers
def field(text, key, value):
    """Set the first `key = ...` line of a block (keeps indentation and comment)."""
    rx = re.compile(r'^([ \t]*' + re.escape(key) + r'[ \t]*=[ \t]*)([^;\n]*?)([ \t]*(;.*)?)$', re.M)
    m = rx.search(text)
    if not m:
        raise KeyError(f'{key} not found')
    return text[:m.start(2)] + str(value) + text[m.end(2):]


def get_field(text, key):
    m = re.search(r'^[ \t]*' + re.escape(key) + r'[ \t]*=[ \t]*([^;\n]*?)[ \t]*(;.*)?$', text, re.M)
    return m.group(1) if m else None


def scale(text, key, factor, step=5):
    v = float(get_field(text, key))
    new = round(v * factor / step) * step if step else round(v * factor, 1)
    return field(text, key, int(new) if step else new)


def add_module(text, module):
    """Insert a module before the block's closing End."""
    i = text.rstrip('\n').rfind('\nEnd')
    return text[:i] + '\n' + module.rstrip('\n') + '\n' + text[i:]


def drop_lines(text, pattern):
    return re.sub(r'^.*' + pattern + r'.*\n', '', text, flags=re.M)


def prerequisites(text, objects):
    """Replace the Prerequisites block with these objects (or remove it when empty)."""
    rx = re.compile(r'^([ \t]*)Prerequisites[ \t]*\n(.*?)^[ \t]*End[ \t]*\n', re.M | re.S)
    m = rx.search(text)
    ind = m.group(1)
    body = ''.join(f'{ind}  Object = {o}\n' for o in objects)
    rep = f'{ind}Prerequisites\n{body}{ind}End\n' if objects else ''
    return text[:m.start()] + rep + text[m.end():]


def command_slot(text, slot, button):
    """Set (or clear with None) a command-set slot."""
    rx = re.compile(r'^[ \t]*' + str(slot) + r'[ \t]*=.*\n', re.M)
    line = f'  {slot:<2} = {button}\n' if button else ''
    if rx.search(text):
        return rx.sub(line, text, count=1)
    return add_module(text, line)


# ------------------------------------------------------------------------------------------ cloning
class Faction:
    def __init__(self, stock, d):
        self.stock, self.d = stock, d
        P, N = d['parent_prefix'], d['prefix']
        self.map = {}
        for b in stock.blocks:
            if b.kind in CLONE_KINDS and b.name.startswith(P):
                self.map[b.name] = N + b.name[len(P):]
        for kind, old in d.get('extra_clones', []):           # stock definitions copied under the new prefix
            self.map[old] = N + old
        self.map[d['parent_side']] = d['side']
        self.map['Faction' + d['parent_side']] = 'Faction' + d['side']
        self.rx = re.compile('|'.join(WORD.format(re.escape(k)) for k in sorted(self.map, key=len, reverse=True)))
        self.blocks = {}                                    # (kind, new name) -> text

    def rename(self, s):
        return self.rx.sub(lambda m: self.map[m.group(0)], s)

    def clone_all(self):
        P = self.d['parent_prefix']
        for (kind, name), b in self.stock.by.items():
            if kind in CLONE_KINDS and name.startswith(P):
                self.blocks[(kind, self.map[name])] = self.rename(b.text)
        for kind, old in self.d.get('extra_clones', []):
            self.blocks[(kind, self.map[old])] = self.rename(self.stock.get(kind, old).text)
        ps, ns = self.d['parent_side'], self.d['side']
        self.blocks[('PlayerTemplate', 'Faction' + ns)] = self.rename(self.stock.get('PlayerTemplate', 'Faction' + ps).text)
        for b in self.stock.blocks:
            if b.kind == 'ControlBarScheme' and re.search(r'^\s*Side\s*=?\s*' + ps + r'\s*$', b.text, re.M):
                self.blocks[('ControlBarScheme', b.name.replace(ps, ns))] = self.rename(b.text).replace(b.name, b.name.replace(ps, ns), 1)

    def ai_data(self):
        ps = self.d['parent_side']
        ai = self.stock.files['Data/INI/Default/AIData.ini']
        parts = []
        for kw in ('SideInfo', 'SkirmishBuildList'):
            m = re.search(r'^([ \t]*)' + kw + r'[ \t]+' + ps + r'[ \t]*\n.*?^\1(?i:End)\b[^\n]*\n', ai, re.M | re.S)
            parts.append(self.rename(m.group(0)))
        return parts

    def edit(self, kind, name, fn):
        key = (kind, name)
        if key not in self.blocks:
            raise KeyError(f'{kind} {name} is not part of {self.d["side"]}')
        self.blocks[key] = fn(self.blocks[key])

    def add(self, kind, name, text):
        self.blocks[(kind, name)] = text


class AIClone:
    """Skirmish AI only, for a side that already exists (e.g. one a base mod adds without AI): the
    parent side's AI with its object names swapped through d['map'] (None = derive, see below)."""
    def __init__(self, stock, d, parent_side):
        self.stock = stock
        self.d = dict(d, parent_side=parent_side)
        self.map = {}
        for old, new in d['map'].items():
            if new is not None:
                if ('Object', new) not in stock.by:
                    raise KeyError(f'{d["side"]}: {new} (for {old}) is not an Object')
                self.map[old] = new
        # a superweapon power follows its building: SuperweaponNeutronMissile -> the power of the
        # building that replaces the parent's superweapon
        for old, new in d['map'].items():
            if new is None:
                src = next(o for o, b in self.map.items() if re.search(r'SpecialPowerTemplate\s*=\s*' + old + r'\b',
                                                                       stock.get('Object', o).text))
                m = re.search(r'SpecialPowerTemplate\s*=\s*(\S+)', stock.get('Object', self.map[src]).text)
                self.map[old] = m.group(1)
        self.rx = re.compile('|'.join(WORD.format(re.escape(k)) for k in sorted(self.map, key=len, reverse=True)))
        # side names are only swapped where a value is exactly the side (script names contain it too)
        self.exact = {parent_side: d['side'], 'Faction' + parent_side: 'Faction' + d['side']}

    def rename(self, s):
        return self.rx.sub(lambda m: self.map[m.group(0)], s)

    def ai_data(self):
        ps, ns = self.d['parent_side'], self.d['side']
        ai = self.stock.files['Data/INI/Default/AIData.ini']
        parts = []
        for kw in ('SideInfo', 'SkirmishBuildList'):
            m = re.search(r'^([ \t]*)' + kw + r'[ \t]+' + ps + r'[ \t]*\n.*?^\1(?i:End)\b[^\n]*\n', ai, re.M | re.S)
            body = self.rename(m.group(0))
            body = re.sub(r'^([ \t]*' + kw + r'[ \t]+)' + ps + r'\b', r'\g<1>' + ns, body, count=1)
            if kw == 'SideInfo':
                body = self.skill_sets(body)
            parts.append(body)
        return parts

    def skill_sets(self, body):
        """The parent's SkillSets name its own general promotions: use the side's promotion menu."""
        tmpl = next(b.text for (k, _), b in self.stock.by.items() if k == 'PlayerTemplate'
                    and re.search(r'^\s*Side\s*=\s*' + self.d['side'] + r'\s*$', b.text, re.M))
        sciences = []
        for cs in re.findall(r'PurchaseScienceCommandSetRank\d+\s*=\s*(\S+)', tmpl):
            for btn in re.findall(r'^\s*\d+\s*=\s*(\S+)', self.stock.get('CommandSet', cs).text, re.M):
                m = re.search(r'^\s*Science\s*=\s*([^;\n]+)', self.stock.get('CommandButton', btn).text, re.M)
                sciences += [x for x in (m.group(1).split() if m else []) if x not in sciences]
        sets = '    SkillSet1\n' + ''.join(f'      Science = {x}\n' for x in sciences) + '    End\n'
        body = re.sub(r'^[ \t]*SkillSet\d.*?^[ \t]*End[ \t]*\n', '', body, flags=re.M | re.S)
        return re.sub(r'(\n)([ \t]*End[^\n]*\n)$', lambda m: '\n' + sets + m.group(2), body)


# ------------------------------------------------------------------------------------------ AI scripts
def build_scb(stock, factions):
    s = scb.Scb(stock.scb)
    top = {c.name: c for c in s.top}
    players_chunk = top['ScriptsPlayers']
    names = [v[0] for k, v in players_chunk.fields if k == 'player']
    lists = top['PlayerScriptsList'].children
    teams = [v for k, v in top['ScriptTeams'].fields if k == 'dict']

    side_template = {}                                   # Side -> PlayerTemplate (FactionGeneralALL for Stein)
    for (kind, name), b in stock.by.items():
        if kind == 'PlayerTemplate':
            m = re.search(r'^\s*Side\s*=\s*(\S+)', b.text, re.M)
            if m:
                side_template.setdefault(m.group(1), name)
    for f in factions:
        side_template.setdefault(f.d['side'], 'Faction' + f.d['side'])

    def faction_of(name):
        if name == 'PlyrCivilian':
            return 'FactionCivilian'
        if not name.startswith('Skirmish'):
            return ''
        side = name[len('Skirmish'):]
        return side_template.get(side, 'Faction' + side)

    def pdict(name):
        if not name:
            return []
        return [('playerName', 3, name), ('playerIsHuman', 0, 0), ('playerDisplayName', 4, name),
                ('playerFaction', 3, faction_of(name))]

    new_players = [(n, pdict(n)) for n in names]
    for f in factions:
        d = f.d
        old_p, new_p = 'Skirmish' + d['parent_side'], 'Skirmish' + d['side']
        smap = dict(f.map)
        smap.update(getattr(f, 'exact', {}))
        smap.update({old_p: new_p, 'team' + old_p: 'team' + new_p})
        tag = d['team_tag']
        for t in teams:
            td = {k: v for k, _, v in t}
            if td.get('teamOwner') == old_p and td['teamName'] != 'team' + old_p:
                smap[td['teamName']] = f"{td['teamName']} {tag}"
        smap.update(d.get('ai_swaps', {}))                   # e.g. units the new general no longer has

        def ren(v):
            if v in smap:
                return smap[v]
            return f.rename(v) if isinstance(v, str) else v

        idx = names.index(old_p)
        lst = lists[idx].clone()
        # The shared category lists ("Tanks", "Base Defenses", ...) that every AI fills for targeting:
        # keep the parent's entries and add the new names next to them, rather than replacing them.
        for parent in list(lst.walk()):
            kids = parent.children or []
            for i in range(len(kids) - 1, -1, -1):
                a = kids[i]
                if a.name == 'ScriptAction' and dict((k, v) for k, v in a.fields if k == 'key').get('key') == 'OBJECTLIST_ADDOBJECTTYPE':
                    b = a.clone()
                    b.fields = [(k, (v[0], v[1], v[2], ren(v[3])) if k == 'param' and len(v) == 4 else v) for k, v in b.fields]
                    a.keep = True
                    if b.fields != a.fields:
                        kids.insert(i + 1, b)
        for ch in lst.walk():
            if getattr(ch, 'keep', False):
                continue
            ch.fields = [(k, (v[0], v[1], v[2], ren(v[3])) if k == 'param' and len(v) == 4 else v) for k, v in ch.fields]
        lists.append(lst)
        new_players.append((new_p, pdict(new_p)))
        for t in list(teams):
            td = {k: v for k, _, v in t}
            if td.get('teamOwner') == old_p:
                teams.append([(k, ty, ren(v) if ty == 3 else v) for k, ty, v in t])
    players_chunk.fields = [('i', 1)] + [('player', p) for p in new_players]
    top['ScriptTeams'].fields = [('dict', t) for t in teams]
    return s.write()


# ------------------------------------------------------------------------------------------ output
def merge_str(text, strings):
    """Set labels in a .str string file (LABEL / "text" / END blocks; newlines written as \\n)."""
    for label, value in strings.items():
        v = value.replace('\n', '\\n').replace('"', "'")
        block = f'{label}\n"{v}"\nEND\n'
        rx = re.compile(r'^' + re.escape(label) + r'[ \t]*\n.*?^END[ \t]*\n', re.M | re.S | re.I)
        text, n = rx.subn(lambda m: block, text, count=1)
        if not n:
            text = text.rstrip('\n') + '\n\n' + block
    return text


def ini_text(blocks):
    return '\r\n'.join(b.rstrip('\n').replace('\n', '\r\n') + '\r\n' for b in blocks)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--out', default=os.path.expanduser('~/GeneralsX/Mods/enhanced/Factions.big'))
    ap.add_argument('--keep', help='also leave the unpacked files in this folder')
    ap.add_argument('--base', action='append', default=[], help='build on top of this mod archive (repeatable)')
    ap.add_argument('--designs', default='designs', help="module with DESIGNS (new generals), or 'none'")
    ap.add_argument('--ai', help='module with AI_DESIGNS/PARENT_SIDE: skirmish AI for sides a base mod adds (e.g. cce_ai)')
    a = ap.parse_args()
    stock = Stock(a.base)
    designs = __import__(a.designs) if a.designs != 'none' else type('none', (), {'DESIGNS': []})
    factions = []
    strings = {}
    for d in designs.DESIGNS:
        f = Faction(stock, d)
        f.clone_all()
        d['edit'](f)
        factions.append(f)
        strings.update(d['strings'])
        print(f"{d['side']}: {len(f.blocks)} definitions from {d['parent_side']}")

    ai_clones = []
    if a.ai:
        mod = __import__(a.ai)
        for d in mod.AI_DESIGNS:
            c = AIClone(stock, d, mod.PARENT_SIDE)
            ai_clones.append(c)
            print(f"{d['side']}: AI from {mod.PARENT_SIDE}, {len(c.map)} names swapped")

    work = a.keep or tempfile.mkdtemp(prefix='factions-')
    if a.keep and os.path.isdir(work):
        shutil.rmtree(work)
    def put(rel, data):
        p = os.path.join(work, rel)
        os.makedirs(os.path.dirname(p), exist_ok=True)
        open(p, 'wb').write(data if isinstance(data, bytes) else data.encode('latin-1'))

    folder = {'Object': 'Object', 'ObjectReskin': 'Object', 'CommandSet': 'CommandSet',
              'CommandButton': 'CommandButton', 'ObjectCreationList': 'ObjectCreationList',
              'PlayerTemplate': 'PlayerTemplate', 'ControlBarScheme': 'ControlBarScheme', 'Weapon': 'Weapon'}
    for f in factions:
        groups = {}
        for (kind, name), text in f.blocks.items():
            groups.setdefault(folder[kind], []).append(text)
        for fold, texts in groups.items():
            put(f'Data/INI/{fold}/GX_{f.d["side"]}.ini', ini_text(texts))
        put(f'Data/INI/AIData/GX_{f.d["side"]}.ini', ini_text(['AIData\n' + ''.join(f.ai_data()) + 'End\n']))
    for c in ai_clones:
        put(f'Data/INI/AIData/GX_AI_{c.d["side"]}.ini', ini_text(['AIData\n' + ''.join(c.ai_data()) + 'End\n']))

    # EVA voice lines: copy each SideSounds entry of the parent side
    eva = stock.files['Data/INI/Eva.ini']
    for f in factions:
        ps, ns = f.d['parent_side'], f.d['side']
        eva = re.sub(r'(^([ \t]*)SideSounds[ \t]*\n[ \t]*Side[ \t]*=[ \t]*' + ps + r'[ \t]*\n.*?^\2End[ \t]*\n)',
                     lambda m: m.group(1) + re.sub(r'(Side[ \t]*=[ \t]*)' + ps, r'\g<1>' + ns, m.group(1)),
                     eva, flags=re.M | re.S)
    put('Data/INI/Eva.ini', eva.replace('\n', '\r\n'))
    # reinforcement pad tech building: same reinforcements as the parent side
    tech = stock.files['Data/INI/Object/TechBuildings.ini']
    for f in factions:
        ps, ns = f.d['parent_side'], f.d['side']
        tech = re.sub(r'^([ \t]*FactionOCL[ \t]*=[ \t]*Faction:)' + ps + r'([ \t]+OCL:\S+).*\n',
                      lambda m: m.group(0) + f'{m.group(1)}{ns}{m.group(2)}\n', tech, flags=re.M)
    put('Data/INI/Object/TechBuildings.ini', tech.replace('\n', '\r\n'))

    put('Data/Scripts/SkirmishScripts.scb', build_scb(stock, factions + ai_clones))
    if stock.str_text is not None:
        put('Data/generals.str', merge_str(stock.str_text, strings).replace('\n', '\r\n'))
    else:
        t = stock.csf
        csf.set_labels(t, strings)
        put(stock.csf_path, csf.write(t))

    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    subprocess.run([sys.executable, os.path.join(HERE, '..', 'bigtools', 'bigpack.py'), work, a.out], check=True)
    if not a.keep:
        shutil.rmtree(work)


if __name__ == '__main__':
    main()
