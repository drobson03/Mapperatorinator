"""`pickle` replacement that maps module paths from older checkpoints to this package.

Pass it as ``torch.load(..., pickle_module=routed_pickle)``. Tokenizer and event objects
in old training checkpoints were pickled under the layouts this repo used to have
(``osuT5.osuT5.event``, ``libs.tokenizer.event`` and so on).
"""
import pickle
from pickle import *  # noqa: F401,F403  (torch.load expects the full pickle module API)

MODULE_ALIASES = {
    # osuT5 (main model)
    "osuT5.tokenizer.event": "mappu.event",
    "osuT5.osuT5.event": "mappu.event",
    "osuT5.event": "mappu.event",
    "osuT5.osuT5.tokenizer": "mappu.tokenizer",
    "osuT5.tokenizer": "mappu.tokenizer",
}


class Unpickler(pickle.Unpickler):
    def find_class(self, module, name):
        mapped = MODULE_ALIASES.get(module, module)
        if mapped == "mapperatorinator" or mapped.startswith("mapperatorinator."):
            mapped = "mappu" + mapped[len("mapperatorinator"):]
        return super().find_class(mapped, name)


def load(file, **kwargs):
    return Unpickler(file, **kwargs).load()


def loads(data, **kwargs):
    import io
    return Unpickler(io.BytesIO(data), **kwargs).load()
