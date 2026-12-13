Installation
============

Requirements
------------

Python 3.9 or newer (``pyproject.toml`` says ``>=3.9``; the project environment
uses 3.9). Main dependencies: ``numpy``, ``scipy``, ``torch``, ``scikit-learn``,
``gmr``, ``pyro-ppl``, ``xarray``, ``matplotlib``. Plotting and data-loading helpers
additionally need ``cartopy``, ``rasterio`` and ``netcdf4``.

From the Pi-BASS checkout
------------------------------

.. code-block:: bash

   uv sync
   source .venv/bin/activate

Run these commands from the repository root. Pi-BASS currently uses flat
Python modules. Keep the checkout and its ``src`` directory on the import path
when working in a notebook. The synthetic quickstart sets both paths for you.

.. code-block:: python

   import sys
   from pathlib import Path

   root = Path.cwd()  # Start Python at the repository root
   sys.path[:0] = [str(root / "src"), str(root)]
   from Simulation import Simulation

Building this documentation
---------------------------

.. code-block:: bash

   uv run python -m sphinx -b html docs docs/_build/html -W --keep-going

Open ``docs/_build/html/index.html``. The build imports every documented module, so
the full environment (torch, cartopy, rasterio, ...) must be installed. No network
is used.
