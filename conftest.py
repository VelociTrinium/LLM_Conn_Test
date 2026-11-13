"""
Shared pytest configuration.

Makes the project root importable (``import app...``) regardless of the
directory pytest is invoked from.
"""

import os
import sys

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)
