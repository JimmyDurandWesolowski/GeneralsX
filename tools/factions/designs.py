"""The new generals. Each design clones a stock general (parent) and edits the copy.

Edits use the helpers in factiongen: field / scale / add_module / drop_lines / prerequisites /
command_slot, on blocks addressed by kind and their NEW name.
"""
import re

from factiongen import add_module, command_slot, drop_lines, field, prerequisites, scale

VETERAN = '''  Behavior = VeterancyGainCreate ModuleTag_GX_Veteran
    StartingLevel = VETERAN
  End
'''


# ---------------------------------------------------------------------------------------------------
# USA Special Forces General: elite infantry, no tanks (as the Air Force General), weaker air force
def special_forces(f):
    infantry = {'SpcF_AmericaInfantryRanger': 0.8, 'SpcF_AmericaInfantryMissileDefender': 0.85,
                'SpcF_AmericaInfantryPathfinder': 0.75, 'SpcF_AmericaInfantryColonelBurton': 0.8}
    for name, cost in infantry.items():
        f.edit('Object', name, lambda t, c=cost: add_module(scale(t, 'BuildCost', c), VETERAN))
    # Pathfinders without the rank-1 general's power, straight from the barracks
    f.edit('Object', 'SpcF_AmericaInfantryPathfinder', lambda t: prerequisites(t, ['SpcF_AmericaBarracks']))
    # the Air Force General's cheap, strong aircraft get dearer
    for name in ('SpcF_AmericaJetRaptor', 'SpcF_AmericaVehicleComanche', 'SpcF_AmericaJetStealthFighter',
                 'SpcF_AmericaJetAurora'):
        f.edit('Object', name, lambda t: scale(t, 'BuildCost', 1.2))
    f.edit('PlayerTemplate', 'FactionAmericaSpecialForcesGeneral', lambda t: field(field(field(t,
        'DisplayName', 'INI:FactionAmericaSpecialForcesGeneral'),
        'ArmyTooltip', 'TOOLTIP:GX_BioSpecialForces'), 'Features', 'GUI:GX_FeaturesSpecialForces'))


# ---------------------------------------------------------------------------------------------------
# GLA Warlord General: captured China armour instead of bomb trucks and battle buses
def warlord(f):
    for unit, cost, extra_prereq in (('ChinaTankBattleMaster', 850, None), ('ChinaTankGattling', 850, 'Wlrd_GLABlackMarket')):
        def cap(t, cost=cost, extra=extra_prereq, unit=unit):
            t = field(t, 'Side', 'GLAWarlordGeneral')
            t = field(t, 'BuildCost', cost)
            t = field(t, 'DisplayName', f'OBJECT:GX_Captured{unit[len("ChinaTank"):]}')
            return prerequisites(t, ['Wlrd_GLAArmsDealer'] + ([extra] if extra else []))
        f.edit('Object', 'Wlrd_' + unit, cap)
    f.edit('CommandButton', 'Wlrd_Command_ConstructChinaTankGattling',
           lambda t: field(t, 'TextLabel', 'CONTROLBAR:GX_ConstructCapturedGattling'))
    f.edit('CommandSet', 'Wlrd_GLAArmsDealerCommandSet', lambda t: command_slot(command_slot(t,
        8, 'Wlrd_Command_ConstructChinaTankBattleMaster'), 12, 'Wlrd_Command_ConstructChinaTankGattling'))
    # no suicide-bomb upgrade at the palace
    f.edit('CommandSet', 'Wlrd_GLAPalaceCommandSet', lambda t: command_slot(t, 13, None))
    # technicals and marauders cheaper: the warlord's raiders
    f.edit('Object', 'Wlrd_GLAVehicleTechnical', lambda t: scale(t, 'BuildCost', 0.85))
    f.edit('Object', 'Wlrd_GLATankMarauder', lambda t: scale(t, 'BuildCost', 0.9))
    f.edit('PlayerTemplate', 'FactionGLAWarlordGeneral', lambda t: field(field(field(t,
        'DisplayName', 'INI:FactionGLAWarlordGeneral'),
        'ArmyTooltip', 'TOOLTIP:GX_BioWarlord'), 'Features', 'GUI:GX_FeaturesWarlord'))


# ---------------------------------------------------------------------------------------------------
# China Artillery General: cheaper, tougher, longer-ranged artillery; dearer tanks
def artillery(f):
    for w, rng in (('InfernoCannonGun', 1.3), ('InfernoCannonGunUpgraded', 1.3), ('NukeCannonGun', 1.25)):
        f.add('Weapon', 'Arty_' + w, scale(f.stock.get('Weapon', w).text.replace(f'Weapon {w}', f'Weapon Arty_{w}', 1),
                                           'AttackRange', rng, step=0))
    def inferno(t):
        t = re.sub(r'PRIMARY InfernoCannonGun(Upgraded)?\b', r'PRIMARY Arty_InfernoCannonGun\1', t)
        t = scale(scale(t, 'BuildCost', 0.75), 'BuildTime', 0.75, step=0)
        return scale(t, 'MaxHealth', 1.35, step=0)
    f.edit('Object', 'Arty_ChinaVehicleInfernoCannon', inferno)
    def nuke_cannon(t):
        t = re.sub(r'PRIMARY NukeCannonGun\b', 'PRIMARY Arty_NukeCannonGun', t)
        t = scale(scale(t, 'BuildCost', 0.8), 'MaxHealth', 1.25, step=0)
        return prerequisites(t, ['Arty_ChinaWarFactory'])
    f.edit('Object', 'Arty_ChinaVehicleNukeLauncher', nuke_cannon)
    for name in ('Arty_ChinaTankBattleMaster', 'Arty_ChinaTankOverlord'):
        f.edit('Object', name, lambda t: scale(t, 'BuildCost', 1.15))
    f.edit('PlayerTemplate', 'FactionChinaArtilleryGeneral', lambda t: field(field(field(t,
        'DisplayName', 'INI:FactionChinaArtilleryGeneral'),
        'ArmyTooltip', 'TOOLTIP:GX_BioArtillery'), 'Features', 'GUI:GX_FeaturesArtillery'))


DESIGNS = [
    dict(side='AmericaSpecialForcesGeneral', prefix='SpcF_', parent_side='AmericaAirForceGeneral',
         parent_prefix='AirF_', team_tag='[SpcF]', edit=special_forces,
         strings={
             'SIDE:AmericaSpecialForcesGeneral': 'USA Special Forces General',
             'INI:FactionAmericaSpecialForcesGeneral': 'USA Special Forces General',
             'TOOLTIP:GX_BioSpecialForces': 'Elite infantry from day one; no main battle tanks.',
             'GUI:GX_FeaturesSpecialForces': 'Infantry start as veterans \n Cheaper Rangers, Missile Defenders, Burton \n'
                                              ' Pathfinders without promotion \n Combat Chinook \n No Crusader or Paladin tanks'
                                              ' \n Aircraft cost 20% more',
         }),
    dict(side='GLAWarlordGeneral', prefix='Wlrd_', parent_side='GLADemolitionGeneral',
         parent_prefix='Demo_', team_tag='[Wlrd]', edit=warlord,
         extra_clones=[('Object', 'ChinaTankBattleMaster'), ('Object', 'ChinaTankGattling'),
                       ('CommandButton', 'Command_ConstructChinaTankBattleMaster'),
                       ('CommandButton', 'Command_ConstructChinaTankGattling')],
         ai_swaps={'Wlrd_GLAVehicleBombTruck': 'Wlrd_ChinaTankBattleMaster',
                   'Wlrd_GLAVehicleBattleBus': 'Wlrd_ChinaTankGattling'},
         strings={
             'SIDE:GLAWarlordGeneral': 'GLA Warlord General',
             'INI:FactionGLAWarlordGeneral': 'GLA Warlord General',
             'OBJECT:GX_CapturedBattleMaster': 'Captured Battlemaster',
             'OBJECT:GX_CapturedGattling': 'Captured Gattling Tank',
             'CONTROLBAR:GX_ConstructCapturedGattling': '&Captured Gattling Tank',
             'TOOLTIP:GX_BioWarlord': 'Raids with captured Chinese armour.',
             'GUI:GX_FeaturesWarlord': 'Captured Battlemasters and Gattling Tanks \n Cheaper Technicals and Marauders'
                                       ' \n No Bomb Truck, Battle Bus or suicide upgrade',
         }),
    dict(side='ChinaArtilleryGeneral', prefix='Arty_', parent_side='ChinaNukeGeneral',
         parent_prefix='Nuke_', team_tag='[Arty]', edit=artillery,
         strings={
             'SIDE:ChinaArtilleryGeneral': 'China Artillery General',
             'INI:FactionChinaArtilleryGeneral': 'China Artillery General',
             'TOOLTIP:GX_BioArtillery': 'Breaks defences from beyond their reach.',
             'GUI:GX_FeaturesArtillery': 'Inferno Cannons: 25% cheaper, faster to build, tougher, 30% range \n'
                                         ' Nuke Cannons: 20% cheaper, tougher, 25% range, no Propaganda Center needed'
                                         ' \n Battlemasters and Overlords cost 15% more',
         }),
]
