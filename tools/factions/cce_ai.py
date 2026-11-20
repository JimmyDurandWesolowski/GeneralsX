"""Skirmish AI for the C&C Europe factions (the mod ships none).

Each European side gets a copy of China's skirmish AI (scripts, teams, SideInfo, SkirmishBuildList)
with China's buildings and units swapped for their European counterparts. China is the closest
stock side: a power plant, a supply center whose truck gathers by road, a war factory and airfield,
a tech building and a superweapon. China-only upgrades, powers and unit commands are left in place;
the engine ignores them for a player that cannot build or use them.

Used by factiongen.py --base .../CCE_Final1.big --ai cce_ai
"""


def europe(prefix, dozer, main_tank, heavy_tank, artillery, light, anti_air, jet, heli,
           defence, adv_defence):
    P = prefix
    return {
        # structures
        'ChinaCommandCenter': P + 'EuropeCommandCenter',
        'ChinaPowerPlant': P + 'EuropeCentrale',
        'ChinaBarracks': P + 'EuropeCaserne',
        'ChinaSupplyCenter': P + 'EuropeDepot',
        'ChinaWarFactory': P + 'EuropeUsine',
        'ChinaAirfield': P + 'EuropeAirfield',
        'ChinaPropagandaCenter': P + 'EuropeCouncil',
        'ChinaInternetCenter': P + 'EuropeExpCenter',
        'ChinaNuclearMissileLauncher': P + 'EuropeRagnarok',
        'ChinaBunker': P + 'EuropeBunker',
        # China builds its Gattling Cannon early as base defence; the Venator needs the late
        # Experimental Center, and an AI ordered to build it early stalls (seen in tests)
        'ChinaGattlingCannon': defence,
        'ChinaSpeakerTower': defence,
        # units
        'ChinaVehicleDozer': dozer,
        'ChinaVehicleSupplyTruck': 'EuropeCamion',
        'ChinaInfantryRedguard': P + 'EuropeFelin',
        'ChinaInfantryHacker': P + 'EuropeFelin',
        'ChinaInfantryTankHunter': P + 'EuropeEryx',
        'ChinaInfantryBlackLotus': P + 'EuropeSterling',
        'ChinaTankBattleMaster': main_tank,
        'ChinaTankOverlord': heavy_tank,
        'ChinaTankGattling': anti_air,
        'ChinaTankECM': anti_air,
        'ChinaTankDragon': light,
        'ChinaVehicleTroopCrawler': light,
        'ChinaVehicleListeningOutpost': light,
        'ChinaVehicleInfernoCannon': artillery,
        'ChinaVehicleNukeLauncher': artillery,
        'ChinaJetMIG': jet,
        'ChinaVehicleHelix': heli,
        # the superweapon power follows the superweapon building
        'SuperweaponNeutronMissile': None,
    }


AI_DESIGNS = [
    dict(side='Europe', team_tag='[Eur]', map=europe(
        '', 'EuropeDozer', 'EuropeLeclerc', 'EuropeLeopard_III', 'EuropePZH', 'EuropeWarrior',
        'EuropeVehicleKeystone_ADS', 'EuropeJetTyphoon', 'EuropeTigre', 'EuropeBunker', 'EuropeVenator')),
    # Bundeswehr: no Venator
    dict(side='Stein', team_tag='[All]', map=europe(
        'All_', 'All_EuropeDozer', 'All_EuropeLeopardIII-A', 'All_EuropeLeopardIII-A', 'All_EuropePZH',
        'All_EuropeWarrior', 'All_EuropeVehicleKeystone_ADS', 'All_EuropeJetTyphoon', 'All_EuropeTigre',
        'All_EuropeBunker', 'All_EuropeBunker')),
    # Royal Air Force: Challenger is the only tank, no artillery
    dict(side='Ethelbert', team_tag='[Ang]', map=europe(
        'Ang_', 'Ang_EuropeVehicleDozer', 'Ang_EuropeChallenger', 'Ang_EuropeChallenger', 'Ang_EuropeChallenger',
        'Ang_EuropeWarrior', 'Ang_EuropeVehicleKeystone_ADS', 'Ang_EuropeJetTyphoon', 'Ang_EuropeTigre',
        'Ang_EuropeBunker', 'Ang_EuropeVenator')),
    # Armée de Terre: Leclerc is the only tank, Rafale instead of Typhoon, no artillery
    dict(side='Defort', team_tag='[Fra]', map=europe(
        'Fra_', 'Fra_EuropeDozer', 'Fra_EuropeLeclerc', 'Fra_EuropeLeclerc', 'Fra_EuropeLeclerc',
        'Fra_EuropeWarrior', 'Fra_EuropeVehicleKeystone_ADS', 'Fra_EuropeRafaleN', 'Fra_EuropeTigre',
        'Fra_EuropeBunker', 'Fra_EuropeVenator')),
]
PARENT_SIDE = 'China'
