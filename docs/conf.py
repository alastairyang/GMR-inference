"""Sphinx configuration for the Pi-BASS documentation.

Build from the repository root with::

    python -m sphinx -b html docs docs/_build/html

The modules in ``src/`` are flat (``from utilities import ...``) and some also
use ``from src.x import ...``, so both the repository root and ``src/`` are put
on ``sys.path``.  Set ``GMR_REPO`` if ``docs/`` is not directly under the
repository root.
"""
import os
import sys
from pathlib import Path

os.environ.setdefault("MPLBACKEND", "Agg")  # headless import of plotting modules

REPO = Path(os.environ.get("GMR_REPO", Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "src"))

project = "Pi-BASS"
author = "Donglai Yang"
copyright = "2026, Donglai Yang"
release = "0.1.0"

extensions = [
    "sphinx.ext.autodoc",
    "sphinx.ext.autosummary",
    "sphinx.ext.napoleon",
    "sphinx.ext.intersphinx",
    "sphinx.ext.mathjax",
]

autosummary_generate = True
autodoc_default_options = {
    "members": True,
    "exclude-members": "load_ase_datasets",
    "undoc-members": True,
    "show-inheritance": True,
}
autodoc_member_order = "bysource"
napoleon_numpy_docstring = True
napoleon_google_docstring = False
napoleon_use_param = True
napoleon_use_rtype = False

# No network in the build environment: keep the inventories optional.
intersphinx_mapping = {}

templates_path = ["_templates"]
exclude_patterns = ["_build", "examples/*.py.out"]
html_theme = "alabaster"  # the only theme installed in the project environment
html_static_path = ["_static"]
html_theme_options = {
    "description": "Basal thermal state inference for ice sheets",
    "fixed_sidebar": True,
    "page_width": "1100px",
}
