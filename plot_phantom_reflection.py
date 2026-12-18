"""Plot phantom and skin reflection at normal incidence from a source checkout."""
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent / 'src'))

from layered_dielectrics.plot_phantom_reflection import main

if __name__ == '__main__':
    main()
