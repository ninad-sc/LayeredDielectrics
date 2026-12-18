"""Compare phantom and skin reflection magnitudes at k_xn = 0.

Each phantom gets its own two-panel figure. The left panel shows
20*log10(abs(r)) in dB for the phantom and skin. The right panel shows
20*log10(abs(r_pha)/abs(r_skin)),
evaluating skin at exactly the same frequencies as each phantom. TE and TM
magnitudes coincide at normal incidence, so only TE is plotted.
"""
import argparse

import numpy as np

from . import config
from .api import calculate_reflection
from .plot_skin_reflection import calculate_skin_reflection
from .plotting import get_legend_handles, plotting_context
from .run_phantom_summary import PHANTOM_CLASSES

COLORS = ['r', 'b', 'c', 'tab:orange', 'tab:purple',
          'tab:brown', 'tab:pink']


def calculate_comparison(phantom):
    """Return frequency/Hz, phantom magnitude, skin magnitude, and ratio/dB."""
    result = calculate_reflection(phantom, kxn=[0.0])
    skin_te, _ = calculate_skin_reflection(result.frequency, [0.0])
    phantom_magnitude = np.abs(result.reflection_te[:, 0])
    skin_magnitude = np.abs(skin_te[:, 0])
    with np.errstate(divide='ignore'):
        ratio_db = 20 * np.log10(phantom_magnitude / skin_magnitude)
    return result.frequency, phantom_magnitude, skin_magnitude, ratio_db


@plotting_context()
def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('phantoms', nargs='*',
                        help='PHA class names; default: all active phantom classes')
    args = parser.parse_args(argv)
    names = args.phantoms or list(PHANTOM_CLASSES)
    unknown = sorted(set(names) - set(PHANTOM_CLASSES))
    if unknown:
        parser.error('Unknown phantom(s): ' + ', '.join(unknown)
                     + '. Available: ' + ', '.join(PHANTOM_CLASSES))

    import matplotlib.pyplot as plt

    plt.rcParams.update({'font.size': 24})
    output = config.OUTPUT_PLOTS_DIR
    output.mkdir(parents=True, exist_ok=True)
    for name in dict.fromkeys(names):
        phantom = PHANTOM_CLASSES[name]()
        frequency, magnitude, skin_magnitude, ratio_db = calculate_comparison(phantom)
        fig, (left, right) = plt.subplots(
            1, 2, figsize=(16, 9), constrained_layout=True)
        with np.errstate(divide='ignore'):
            phantom_db = 20 * np.log10(magnitude)
            skin_db = 20 * np.log10(skin_magnitude)
        left.plot(frequency / 1e9, phantom_db, color=COLORS[0],
                  linewidth=2.5, label=phantom.name)
        left.plot(frequency / 1e9, skin_db, color=COLORS[1],
                  linewidth=2.5, label='Skin')
        right.plot(frequency / 1e9, ratio_db, color=COLORS[0],
                   linewidth=2.5, label=phantom.name)
        #right.axhline(0, color='0.5', linestyle='--', linewidth=1)
        left.set(ylabel=r'$20\log(|r|)$ |dB', title='Phantom and skin')
        right.set(ylabel=r'$20\log(|r_\mathrm{pha}|/|r_\mathrm{skin}|)$ |dB',
                  title='Phantom relative to skin')
        left.set_ylim(-6, 0.)
        right.set_ylim(-1., 1.)
        for axis in (left, right):
            axis.set(xlabel='Frequency/GHz',
                     xlim=(frequency.min() / 1e9, frequency.max() / 1e9))
            axis.grid(True, alpha=0.25)
        left.legend(handles=get_legend_handles(left))
        fig.suptitle(phantom.name + r': normal incidence reflection ($k_{xn}=0$)')
        for extension in ('svg', 'pdf'):
            path = output / f'{name}_skin_reflection_kxn0.{extension}'
            fig.savefig(path, transparent=True)
            print(path)
        #plt.close(fig)


if __name__ == '__main__':
    main()
