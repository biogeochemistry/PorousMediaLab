"""Sphinx configuration for PorousMediaLab documentation."""

import os
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from porousmedialab import __version__ as release  # noqa: E402

project = "PorousMediaLab"
author = "Igor Markelov and contributors"
copyright = "Igor Markelov and contributors"
version = ".".join(release.split(".")[:2])

_build_gallery = os.environ.get("PML_BUILD_GALLERY", "0") == "1"

extensions = [
    "myst_parser",
    "sphinx.ext.autodoc",
    "sphinx.ext.autosummary",
    "sphinx.ext.napoleon",
    "sphinx.ext.intersphinx",
    "sphinx.ext.mathjax",
    "sphinx.ext.viewcode",
    "sphinx_copybutton",
    "sphinx_design",
    "sphinx_gallery.gen_gallery",
]

myst_enable_extensions = [
    "dollarmath",
    "amsmath",
    "colon_fence",
]
myst_heading_anchors = 3

autosummary_generate = True
autodoc_default_options = {
    "members": True,
    "show-inheritance": True,
}
autodoc_member_order = "bysource"
autodoc_typehints = "description"

napoleon_google_docstring = True
napoleon_numpy_docstring = True
napoleon_include_init_with_doc = False
napoleon_use_param = True
napoleon_use_rtype = True

intersphinx_mapping = {
    "python": ("https://docs.python.org/3", None),
    "numpy": ("https://numpy.org/doc/stable/", None),
    "scipy": ("https://docs.scipy.org/doc/scipy/", None),
}
intersphinx_timeout = 10

_sha = os.environ.get("GITHUB_SHA")
_pin = (
    f"git+https://github.com/biogeochemistry/PorousMediaLab@{_sha}"
    if _sha
    else f"porousmedialab=={release}"
)
_gallery_src = "../examples/gallery"
sphinx_gallery_conf = {
    "examples_dirs": [_gallery_src],
    "gallery_dirs": ["gallery"],
    "subsection_order": [
        f"{_gallery_src}/{name}"
        for name in ("column", "batch", "flow", "calibration", "verification")
    ],
    "within_subsection_order": "FileNameSortKey",
    "filename_pattern": re.escape(os.sep) + "plot_",
    "ignore_pattern": r"(__init__|conftest)\.py$",
    "plot_gallery": _build_gallery,
    "abort_on_example_error": True,
    "only_warn_on_example_error": False,
    "reset_modules": ("matplotlib", "seaborn"),
    "reset_modules_order": "both",
    "capture_repr": (),
    "matplotlib_animations": False,
    "remove_config_comments": True,
    "first_notebook_cell": (
        f'%pip install -q "porousmedialab @ {_pin}"'
        if _sha
        else f"%pip install -q {_pin}"
    ),
}

exclude_patterns = [
    "_build",
    "Thumbs.db",
    ".DS_Store",
    "scripts",
    "requirements.txt",
]

html_theme = "pydata_sphinx_theme"
html_title = "PorousMediaLab"
html_static_path = ["_static"]
html_theme_options = {
    "github_url": "https://github.com/biogeochemistry/PorousMediaLab",
    "show_toc_level": 2,
    "navigation_with_keys": False,
    "navbar_align": "left",
    "icon_links": [
        {
            "name": "PyPI",
            "url": "https://pypi.org/project/porousmedialab/",
            "icon": "fa-solid fa-box",
        },
    ],
    "footer_start": ["copyright"],
    "footer_end": ["sphinx-version", "theme-version"],
}
html_context = {
    "default_mode": "auto",
}

_LEGACY_REDIRECTS = {
    "quickstart": "getting-started/quickstart.html",
    "richards-guide": "how-to/richards.html",
    "calibration-guide": "how-to/calibration.html",
    "column-guide": "how-to/index.html",
    "batch-guide": "how-to/index.html",
}


def _inject_legacy_redirects(app, pagename, templatename, context, doctree):
    target = _LEGACY_REDIRECTS.get(pagename)
    if target is None:
        return
    tags = (
        f'\n    <meta http-equiv="refresh" content="0; url={target}" />'
        f'\n    <link rel="canonical" href="{target}" />'
    )
    context["metatags"] = context.get("metatags", "") + tags


def setup(app):
    app.connect("html-page-context", _inject_legacy_redirects)
