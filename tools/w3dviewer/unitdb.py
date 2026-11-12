"""Unit catalogue read from the game's object INI files (INIZH.big, read-only).

For every Object it keeps what the draw modules say about looks: per condition state the model,
animations, animation mode, hidden/shown sub-objects, turret bones, tire bones and tread speed.
Parsing follows W3DModelDraw::parseConditionState: a ConditionState starts as a copy of the
DefaultConditionState, AliasConditionState adds another flag set to the previous state.
State selection is the engine's SparseMatchFinder rule (most matching flags, then fewest extra ones).
"""
import os
import re
import sys
from dataclasses import dataclass, field

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'bigtools'))
from biglist import entries  # noqa: E402

from assets import GAME_DIR  # noqa: E402

INI_ARCHIVE = 'INIZH.big'
MODEL_DRAWS = {'W3DModelDraw', 'W3DTankDraw', 'W3DTruckDraw', 'W3DTankTruckDraw', 'W3DOverlordTankDraw',
               'W3DOverlordTruckDraw', 'W3DOverlordAircraftDraw', 'W3DPoliceCarDraw', 'W3DSupplyDraw'}
HEALTH = [('Full health', set()), ('Damaged', {'DAMAGED'}), ('Badly damaged', {'REALLYDAMAGED'}), ('Rubble', {'RUBBLE'})]
HEALTH_FLAGS = {'DAMAGED', 'REALLYDAMAGED', 'RUBBLE'}
TIRE_KEYS = ['LeftFrontTireBone', 'RightFrontTireBone', 'LeftRearTireBone', 'RightRearTireBone',
             'MidLeftFrontTireBone', 'MidRightFrontTireBone', 'MidLeftRearTireBone', 'MidRightRearTireBone',
             'MidLeftMidTireBone', 'MidRightMidTireBone']


@dataclass
class DrawState:
    flags: list = field(default_factory=list)       # list of frozensets (first = own, rest = aliases)
    model: str = None
    animations: list = field(default_factory=list)  # 'HIERARCHY.ANIM' names (Animation + IdleAnimation)
    idle: bool = False                              # animations came from IdleAnimation
    mode: str = 'LOOP'
    hideshow: list = field(default_factory=list)   # ordered (SUBOBJECT, visible) like m_hideShowVec
    turret: str = None
    turret_pitch: str = None

    def copy(self):
        return DrawState(list(self.flags), self.model, list(self.animations), self.idle, self.mode,
                         list(self.hideshow), self.turret, self.turret_pitch)


@dataclass
class DrawModule:
    kind: str
    tag: str
    states: list = field(default_factory=list)
    ignore: set = field(default_factory=set)
    tires: list = field(default_factory=list)
    tread_rate: float = 0.0

    def all_flags(self):
        return sorted({f for s in self.states for fs in s.flags for f in fs} - self.ignore)

    def pick(self, wanted):
        """Best state for a set of condition flags, exactly like SparseMatchFinder::findBestInfoSlow:
        most flags in common first, then fewest extra flags; earlier states win ties."""
        wanted = set(wanted) - self.ignore
        best, best_yes, best_extra = None, 0, 999
        for s in self.states:
            for fs in reversed(s.flags):
                yes, extra = len(fs & wanted), len(fs - wanted)
                if yes > best_yes or (yes >= best_yes and extra < best_extra):
                    best, best_yes, best_extra = s, yes, extra
        return best


@dataclass
class Unit:
    name: str
    side: str = ''
    sorting: str = ''
    kinds: set = field(default_factory=set)
    draws: list = field(default_factory=list)

    @property
    def category(self):
        k = self.sorting or ''
        if k in ('VEHICLE', 'INFANTRY', 'STRUCTURE', 'SYSTEM', 'MISC_MAN_MADE', 'MISC_NATURAL', 'SHRUBBERY', 'DEBRIS'):
            return k
        if 'AIRCRAFT' in self.kinds:
            return 'VEHICLE'
        return k or 'OTHER'

    def main_draw(self):
        for d in self.draws:
            if any(s.model for s in d.states):
                return d
        return None


def _clean(line):
    line = line.split(';', 1)[0].split('//', 1)[0]
    return line.strip()


def _tokens(value):
    return [t for t in re.split(r'[\s=]+', value) if t]


def _read_ini_texts():
    path = os.path.join(GAME_DIR, INI_ARCHIVE)
    texts = []
    with open(path, 'rb') as f:
        for name, off, size in entries(path):
            n = name.replace('\\', '/').lower()
            if n.startswith('data/ini/object/') and n.endswith('.ini'):
                f.seek(off)
                texts.append(f.read(size).decode('latin-1'))
    return texts


def _parse_draw(lines, i, kind, tag):
    """Parse a Draw block starting after its header line; returns (DrawModule, next index)."""
    d = DrawModule(kind, tag)
    default = None
    while i < len(lines):
        line = lines[i]; i += 1
        if not line:
            continue
        key, _, val = line.partition('=')
        key, val = key.strip(), val.strip()
        k = key.lower()
        if k == 'end':
            return d, i
        if k in ('defaultconditionstate', 'conditionstate', 'transitionstate'):
            st = default.copy() if default is not None else DrawState()
            st.flags = []
            anim_reset = True
            while i < len(lines):
                l2 = lines[i]; i += 1
                if not l2:
                    continue
                k2, _, v2 = l2.partition('=')
                k2, v2 = k2.strip().lower(), v2.strip()
                if k2 == 'end':
                    break
                if k2 == 'model':
                    st.model = None if v2.upper() == 'NONE' else v2.split()[0]
                elif k2 in ('animation', 'idleanimation'):
                    if anim_reset:
                        st.animations, anim_reset = [], False
                    st.idle = k2 == 'idleanimation'
                    if v2 and v2.split()[0].upper() != 'NONE':
                        st.animations.append(v2.split()[0])
                elif k2 == 'animationmode':
                    st.mode = v2.split()[0].upper()
                elif k2 == 'hidesubobject':
                    st.hideshow += [(t.upper(), False) for t in v2.split()]
                elif k2 == 'showsubobject':
                    st.hideshow += [(t.upper(), True) for t in v2.split()]
                elif k2 == 'turret':
                    st.turret = v2.split()[0]
                elif k2 == 'turretpitch':
                    st.turret_pitch = v2.split()[0]
            if k == 'transitionstate':
                continue
            if k == 'defaultconditionstate':
                st.flags = [frozenset()]
                default = st
            else:
                st.flags = [frozenset(t.upper() for t in _tokens(val))]
            d.states.append(st)
        elif k == 'aliasconditionstate' and d.states:
            d.states[-1].flags.append(frozenset(t.upper() for t in _tokens(val)))
        elif k == 'ignoreconditionstates':
            d.ignore |= {t.upper() for t in val.split()}
        elif key in TIRE_KEYS and val:
            d.tires.append(val.split()[0])
        elif k == 'treadanimationrate' and val:
            try:
                d.tread_rate = float(val.split()[0])
            except ValueError:
                pass
    return d, i


def load_units():
    units = {}
    for text in _read_ini_texts():
        lines = [_clean(l) for l in text.splitlines()]
        cur, i = None, 0
        while i < len(lines):
            line = lines[i]; i += 1
            if not line:
                continue
            words = line.split()
            head = words[0]
            if head in ('Object', 'ObjectReskin') and len(words) >= 2:
                cur = Unit(words[1])
                if head == 'ObjectReskin' and len(words) >= 3 and words[2] in units:
                    base = units[words[2]]
                    cur.side, cur.sorting, cur.kinds = base.side, base.sorting, set(base.kinds)
                    cur.draws = list(base.draws)
                units[cur.name] = cur
                continue
            if cur is None:
                continue
            key, _, val = line.partition('=')
            key = key.strip()
            if key == 'Draw':
                parts = val.split()
                if len(parts) >= 2 and parts[0] in MODEL_DRAWS:
                    d, i = _parse_draw(lines, i, parts[0], parts[1])
                    cur.draws = [x for x in cur.draws if x.tag != d.tag] + [d]
            elif key == 'Side':
                cur.side = val.strip()
            elif key == 'EditorSorting':
                cur.sorting = val.strip()
            elif key == 'KindOf':
                cur.kinds = set(val.split())
    return {n: u for n, u in units.items() if u.main_draw() is not None}


if __name__ == '__main__':
    us = load_units()
    import collections
    print(len(us), collections.Counter(u.category for u in us.values()))
    for n in sys.argv[1:]:
        u = us[n]
        print(u.name, u.side, u.category)
        for d in u.draws:
            print(' ', d.kind, d.tag, 'flags:', d.all_flags(), 'tires:', d.tires, 'tread:', d.tread_rate)
            for s in d.states:
                print('    ', [' '.join(sorted(f)) or 'DEFAULT' for f in s.flags], s.model, s.animations[:3], s.mode,
                      s.hideshow[:6], s.turret)
