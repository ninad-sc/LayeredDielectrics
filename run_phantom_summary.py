"""Run the phantom summary from a source checkout without installation."""
from pathlib import Path
import sys

# Resolve relative to this file so launchers in IDEs also find the package.
sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

from layered_dielectrics.run_phantom_summary import main

if __name__ == "__main__":
    main()
