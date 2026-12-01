"""Load an experiment's class from its folder: experiments/<name>/experiment.py, imported by its path (experiments are not
installed into the package, so adding or changing one needs no rebuild and touches no other).

The class is the module's EXPERIMENT if it sets one, else the one subclass of Experiment defined in that file. A folder
without experiment.py runs the base Experiment (an experiment made of config only). The folder is put first on sys.path
while the file is imported, so it can import its own helper modules; give them names that are unlikely to clash
(e.g. <name>_helpers.py), since an experiment runs in one process with the package's modules.
"""
import importlib.util
import os
import re
import sys

from gr_blocks_ros.experiments.experiment_base import Experiment

EXPERIMENT_PY = "experiment.py"


def load_class(experiment_dir):
    """The Experiment class of `experiment_dir` (None = the base class)."""
    if experiment_dir is None:
        return Experiment
    path = os.path.join(experiment_dir, EXPERIMENT_PY)
    if not os.path.isfile(path):
        return Experiment
    name = "gr_experiment_" + re.sub(r"\W", "_", os.path.abspath(experiment_dir))
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    sys.path.insert(0, os.path.abspath(experiment_dir))
    try:
        spec.loader.exec_module(module)
    finally:
        sys.path.remove(os.path.abspath(experiment_dir))
    chosen = getattr(module, "EXPERIMENT", None)
    if chosen is not None:
        if not (isinstance(chosen, type) and issubclass(chosen, Experiment)):
            raise TypeError(f"{path}: EXPERIMENT must be a subclass of Experiment")
        return chosen
    found = [c for c in vars(module).values()
             if isinstance(c, type) and issubclass(c, Experiment) and c.__module__ == name]
    if len(found) != 1:
        raise TypeError(f"{path}: expected one subclass of Experiment, found {[c.__name__ for c in found]} "
                        "(set EXPERIMENT = TheClass to choose)")
    return found[0]
