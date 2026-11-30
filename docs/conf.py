# Configuration file for the Sphinx documentation builder.
# `scverse_doc` sets the theme and shared defaults, see https://scverse-doc.readthedocs.io
# For the full list of options, see https://www.sphinx-doc.org/page/usage/configuration.html

import os
import sys
from datetime import datetime
from importlib.metadata import metadata
from pathlib import Path

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE / "extensions"))

# The CLI reference renders argparse defaults; show the target cache as a generic path,
# not the one of whoever builds the docs.
os.environ["XDG_CACHE_HOME"] = "~/.cache"

# NOTE: If you installed your project in editable mode, this might be stale.
#       If this is the case, reinstall it to refresh the metadata
info = metadata("acumen")
project = info["Name"]
author = info["Author"]
copyright = f"{datetime.now():%Y}, {author}."
version = release = info["Version"]
urls = dict(pu.split(", ") for pu in info.get_all("Project-URL"))
source_repository = urls["Source"]

extensions = [
    "scverse_doc",
    "scverse_misc.sphinx_ext",
    "sphinxcontrib.bibtex",
    "sphinx_autodoc_typehints",
    "IPython.sphinxext.ipython_console_highlighting",
    *[p.stem for p in (HERE / "extensions").glob("*.py")],
]

bibtex_bibfiles = ["references.bib"]
typehints_defaults = "braces"
always_use_bars_union = True  # use `|` instead of `Union` in types even when building with Python ≤3.14
smartquotes_action = "qe"  # keep `--flag` in argparse text from turning into an en dash

html_static_path = ["_static"]
html_css_files = ["css/custom.css"]
html_logo = "_static/images/banner.svg"
html_favicon = "_static/images/logo.svg"
# Social cards (sphinxext-opengraph) default to html_logo, which they cannot read as SVG.
ogp_social_cards = {"image": "_static/images/logo.png"}
