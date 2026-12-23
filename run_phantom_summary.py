"""Run the phantom summary from a source checkout without installation."""
from pathlib import Path
import sys

# Resolve relative to this file so launchers in IDEs also find the package.
sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

from layered_dielectrics.run_phantom_summary import main

# Comment out individual names to skip those phantoms.
PHANTOM_NAMES = [
    #"PHA10_18G",
    #"PHA18_24G",
    #"PHA24_30G",
    #"PHA24_30G_V2",
    #"PHA30_45G",
    "PHAmmW45_70G",
    "PHAmmW70_85G",
    "PHAmmW85_110G",
    #"PHA_TH30G",
]

if __name__ == "__main__":
    main(phantom_names=PHANTOM_NAMES)
