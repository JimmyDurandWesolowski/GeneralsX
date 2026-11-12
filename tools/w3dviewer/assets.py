"""Find models and textures in the game's .big archives (read-only).

Lookup order mirrors the game: optional mod archives first, then Zero Hour, then base Generals.
Textures referenced as .tga are looked up as .dds first, like the engine does.
"""
import io
import os
import sys

from PIL import Image

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'bigtools'))
from biglist import entries  # noqa: E402

GAME_DIR = os.environ.get('CNC_GENERALS_ZH_PATH', os.path.expanduser(
    '~/.local/share/Steam/steamapps/common/Command & Conquer Generals - Zero Hour'))
ARCHIVES = ['W3DZH.big', 'TexturesZH.big', 'TerrainZH.big',
            'ZH_Generals/W3D.big', 'ZH_Generals/Textures.big', 'ZH_Generals/Terrain.big']


class Assets:
    def __init__(self, mods=()):
        self.index = {}  # lower-case base file name -> (archive, offset, size); first one wins
        for path in list(mods) + [os.path.join(GAME_DIR, a) for a in ARCHIVES]:
            if not os.path.exists(path):
                continue
            for name, off, size in entries(path):
                key = name.replace('\\', '/').rsplit('/', 1)[-1].lower()
                self.index.setdefault(key, (path, off, size))
        self._textures = {}

    def read(self, filename):
        hit = self.index.get(filename.lower())
        if not hit:
            return None
        path, off, size = hit
        with open(path, 'rb') as f:
            f.seek(off)
            return f.read(size)

    def model_bytes(self, name):
        name = name if name.lower().endswith('.w3d') else name + '.w3d'
        data = self.read(name)
        if data is None:
            raise SystemExit(f"Model '{name}' not found in the game archives")
        return data

    def texture_levels(self, name):
        """All mip levels (RGBA uint8 arrays) of a DDS texture exactly as the game uploads them, or None."""
        if not name:
            return None
        import dxt
        data = self.read(name.lower().rsplit('.', 1)[0] + '.dds')
        return dxt.decode_all(data) if data else None

    def texture(self, name):
        """RGBA PIL image for a texture name, or None."""
        if not name:
            return None
        key = name.lower()
        if key not in self._textures:
            stem = key.rsplit('.', 1)[0]
            data = self.read(stem + '.dds') or self.read(stem + '.tga')
            self._textures[key] = Image.open(io.BytesIO(data)).convert('RGBA') if data else None
        return self._textures[key]
