import os
import sys

sys.path.insert(0, os.path.abspath(".."))  # so autodoc can import src

project = "Optimized Learning"
release = "0.1.0"

extensions = ["sphinx.ext.autodoc", "sphinx.ext.napoleon"]
autodoc_member_order = "bysource"
autodoc_mock_imports = ["fastmcp"]  # importing it fails inside the Sphinx process
html_theme = "alabaster"


def setup(app):
    """Show the original functions of the Modal app, not Modal's wrapper objects."""
    from src import modal_server

    for name, obj in list(vars(modal_server).items()):
        kind = type(obj).__name__
        if kind == "Function":
            setattr(modal_server, name, obj._raw_f_)  # private Modal attribute
        elif kind == "LocalEntrypoint":
            setattr(modal_server, name, obj.info.raw_f)
        elif kind == "Server":
            user_class = obj._get_user_cls()
            for method in ("start", "stop"):
                setattr(user_class, method, getattr(user_class, method)._get_raw_f())
            setattr(modal_server, name, user_class)
