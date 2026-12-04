# Configuration file for the Sphinx documentation builder.
#
# For the full list of built-in configuration values, see the documentation:
# https://www.sphinx-doc.org/en/master/usage/configuration.html

import os
import sys

sys.path.insert(0, os.path.abspath(".."))

# -- Project information -----------------------------------------------------
# https://www.sphinx-doc.org/en/master/usage/configuration.html#project-information

project = "EMMI"
copyright = "2026, ML Lab UOL & AI Lab UIBK"
author = "Sebastian Salwig, Till Kahlke"
release = "1.0"

# -- General configuration ---------------------------------------------------
# https://www.sphinx-doc.org/en/master/usage/configuration.html#general-configuration

extensions = [
    "sphinx.ext.autodoc",
    "sphinx.ext.viewcode",
    # "sphinx.ext.napoleon",
    "numpydoc",
]

autodoc_typehints = "none"
numpydoc_show_class_members = False

templates_path = ["_templates"]
exclude_patterns = ["_build", "Thumbs.db", ".DS_Store"]


# -- Options for HTML output -------------------------------------------------
# https://www.sphinx-doc.org/en/master/usage/configuration.html#options-for-html-output

html_theme = "pydata_sphinx_theme"  # "sphinx_book_theme"
html_static_path = []

html_theme_options = {
    "show_nav_level": 3,
    "navigation_depth": 4,
    "navigation_with_keys": True,
}

html_static_path = ["_static"]
html_css_files = [
    "custom.css",
]


def skip_properties(app, what, name, obj, skip, options):
    if what == "class" and isinstance(obj, property):
        return True
    return skip


def setup(app):
    # app.connect("autodoc-process-signature", process_signature)
    app.connect("autodoc-skip-member", skip_properties)
    # app.add_css_file("custom.css")
