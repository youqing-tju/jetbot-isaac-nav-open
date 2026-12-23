"""Load pre-migration SB3 archives that refer to the original policy modules."""
import importlib
import sys


def install_legacy_aliases():
    """Only import adapters: no duplicate implementation or archive execution."""
    aliases={
        'office_ppo':'office_nav.envs.base',
        'office_v2':'office_nav.envs.geodesic',
        'office_guided':'office_nav.envs.route_guided',
        'office_balanced':'office_nav.envs.balanced',
    }
    for old,new in aliases.items():
        sys.modules.setdefault(old,importlib.import_module(new))


def load_policy(*args,**kwargs):
    from stable_baselines3 import PPO
    install_legacy_aliases()
    return PPO.load(*args,**kwargs)
