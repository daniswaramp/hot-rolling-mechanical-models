"""Filesystem anchors for the app, derived once from this file's own location.

``app/core/paths.py`` -> ``app/`` -> repository root. Every module that reads a shipped
artifact (model bundles, reports, the specification workbook, the JSON bundles under
``models/``) takes its location from here, so moving a module never changes where it looks.
"""

import os

CORE_DIR = os.path.dirname(os.path.abspath(__file__))
APP_DIR = os.path.dirname(CORE_DIR)
REPO_ROOT = os.path.dirname(APP_DIR)

MODELS_DIR = os.path.join(REPO_ROOT, "models")
BOOSTED_DIR = os.path.join(MODELS_DIR, "boosted_out")
PLATE_DIR = os.path.join(REPO_ROOT, "Plate")
HRC_DIR = os.path.join(REPO_ROOT, "HRC")
HRC_SCRIPT_DIR = os.path.join(HRC_DIR, "script")
SPEC_FILE_PATH = os.path.join(REPO_ROOT, "specification-list", "SPECIFICATION LIST.xlsx")
LOGO_PATH = os.path.join(REPO_ROOT, "assets", "grp.png")
