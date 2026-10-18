"""PyInstaller entry point (it needs a script, not python -m)."""

from yolocam.app import main

raise SystemExit(main())
