"""Files shipped inside the package, and the writable state directory."""
import os
from pathlib import Path

from omegaconf import OmegaConf

PACKAGE_DIR = Path(__file__).resolve().parent
CONFIG_DIR = PACKAGE_DIR / "configs"
ASSETS_DIR = PACKAGE_DIR / "assets"


def config_dir(*parts: str) -> str:
    """Absolute Hydra config directory, e.g. config_dir("inference")."""
    return str(CONFIG_DIR.joinpath(*parts))


def asset(name: str) -> Path:
    """Path of a bundled data file such as tags.json or beatmap_users.json."""
    return ASSETS_DIR / name


def state_dir(*parts: str) -> Path:
    """Writable directory for logs: $MAPPU_STATE_DIR, else $XDG_STATE_HOME/mappu."""
    root = os.environ.get("MAPPU_STATE_DIR") or os.environ.get("MAPPERATORINATOR_STATE_DIR")
    if not root:
        root = Path(os.environ.get("XDG_STATE_HOME") or Path.home() / ".local" / "state") / "mappu"
    return Path(root).joinpath(*parts)


# Configs refer to bundled files as ${asset:tags.json} and to state as ${state:logs}.
if not OmegaConf.has_resolver("asset"):
    OmegaConf.register_new_resolver("asset", lambda name: str(asset(name)))
if not OmegaConf.has_resolver("state"):
    OmegaConf.register_new_resolver("state", lambda name="": str(state_dir(name)))
