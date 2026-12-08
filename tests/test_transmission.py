"""Analytical determinants, legacy agreement, and lossy-slab transmission."""

import inspect
from types import SimpleNamespace

import numpy as np
import mpmath as mp
import pytest
from scipy.constants import epsilon_0, mu_0

from layered_dielectrics import calculate_reflection, helpers, phantoms


PHANTOM_CLASSES = [cls for name, cls in inspect.getmembers(phantoms, inspect.isclass)
                   if name.startswith('PHA') and cls.__module__ == phantoms.__name__]


@pytest.mark.parametrize('phantom_class', PHANTOM_CLASSES)
def test_existing_phantoms_agree_with_matrix_determinant(phantom_class, monkeypatch):
    phantom = phantom_class()
    # Use the legacy formula as a reference only for propagating components.
    # Evanescent components can expose precisely the determinant cancellation
    # being fixed; they are checked against high precision separately below.
    kxn = [0., 0.5, 0.9]
    actual = calculate_reflection(phantom, kxn)
    original = helpers.get_R_T
    with monkeypatch.context() as patch:
        patch.setattr(helpers, 'get_R_T', lambda matrix, determinant=None: original(matrix))
        legacy = calculate_reflection(phantom, kxn)
    for pol in ['te', 'tm']:
        np.testing.assert_array_equal(getattr(actual, f'reflection_{pol}'),
                                      getattr(legacy, f'reflection_{pol}'))
        np.testing.assert_allclose(getattr(actual, f'transmission_{pol}'),
                                   getattr(legacy, f'transmission_{pol}'),
                                   rtol=1e-10, atol=1e-12)


@pytest.mark.parametrize('material_class,overall,final', [
    (helpers.Skin_2std, helpers.get_T2, 2),
    (helpers.Skin_2std, helpers.get_overall_T, 3),
    (helpers.Phantom_3layer, helpers.get_overall_T_3layer, 4),
    (helpers.Phantom_4layer, helpers.get_overall_T_4layer, 5),
])
def test_endpoint_determinants_match_transfer_matrices(material_class, overall, final):
    frequency = np.array([10e9, 20e9, 30e9])
    omega = 2*np.pi*frequency
    kxn = np.array([0., 0.5, 0.9, 1.2])
    k_air = helpers.get_k0(omega, 1., 0.)
    kz_air = helpers.get_kz(k_air, k_air[:, None]*kxn)
    material = material_class(frequency)
    material.calc_k0(omega)
    material.calc_kz(kxn, k_air)
    matrices = overall(kxn, kz_air, np.full(frequency.shape, epsilon_0), material)
    determinants = helpers.get_transfer_determinants(
        kz_air, getattr(material, f'kz_{final}'),
        np.full(frequency.shape, epsilon_0), getattr(material, f'eps_c{final}'))
    for matrix, determinant in zip(matrices, determinants):
        direct = matrix[0, 0]*matrix[1, 1] - matrix[0, 1]*matrix[1, 0]
        np.testing.assert_allclose(determinant, direct, rtol=1e-12, atol=1e-12)


@pytest.mark.parametrize('thickness', [0., 1e-3, 0.1])
def test_lossy_slab_matches_independent_closed_form(thickness):
    frequency = np.array([10e9, 14e9, 18e9])
    kxn = np.array([0., 0.5, 0.9, 1.2])
    phantom = SimpleNamespace(
        freq=frequency, epsr_epoxy=1., epsr_foam=1., epsr_shell=10., epsr_ssl=6.,
        sigma_epoxy=0., sigma_foam=0., sigma_shell=10., sigma_ssl=2.,
        epoxy_thickness=0., foam_thickness=0., shell_thickness=thickness)
    with np.errstate(all='raise'):
        actual = calculate_reflection(phantom, kxn)
    omega = 2*np.pi*frequency[:, None]
    eps = [np.full(omega.shape, epsilon_0),
           10*epsilon_0 - 1j*10/omega, 6*epsilon_0 - 1j*2/omega]
    kx = omega*np.sqrt(mu_0*epsilon_0)*kxn
    # Independent dispersion and Fresnel slab formula; no transfer helpers.
    kz = [np.sqrt(omega**2*mu_0*e - kx**2 + 0j) for e in eps]
    kz[0] = np.where(kz[0].imag > 0, -kz[0], kz[0])
    propagation = np.exp(-1j*kz[1]*thickness)
    for pol in ['te', 'tm']:
        v = kz if pol == 'te' else [k/e for k, e in zip(kz, eps)]
        r01 = (v[0]-v[1])/(v[0]+v[1])
        r12 = (v[1]-v[2])/(v[1]+v[2])
        denominator = 1 + r01*r12*propagation**2
        expected_t = (2*v[0]/(v[0]+v[1]))*(2*v[1]/(v[1]+v[2]))*propagation/denominator
        expected_r = (r01+r12*propagation**2)/denominator
        # Zero absolute tolerance ensures tiny thick-slab transmissions are
        # checked relatively, rather than incorrectly passing when set to zero.
        np.testing.assert_allclose(getattr(actual, f'transmission_{pol}'),
                                   expected_t, rtol=1e-12, atol=0.)
        np.testing.assert_allclose(getattr(actual, f'reflection_{pol}'),
                                   expected_r, rtol=1e-12, atol=1e-14)


def high_precision_transmission(phantom, frequency_index=0, kxn=0.):
    # Independently evaluate the full transfer-matrix product and its direct
    # determinant at 100 digits. Use this environment's physical constants:
    # supported SciPy versions use different CODATA releases, whose small
    # changes are amplified by the thick shell's exponential attenuation.
    with mp.workdps(100):
        omega = mp.mpf(float(2*np.pi*phantom.freq[frequency_index]))
        eps_air = mp.mpf(float(epsilon_0))
        mu = mp.mpf(float(mu_0))

        def sample(value):
            values = np.asarray(value)
            return mp.mpf(float(values if values.ndim == 0 else values[frequency_index]))

        names = ['epoxy', 'foam', 'epoxy', 'shell', 'ssl']
        eps = [eps_air] + [
            sample(getattr(phantom, 'epsr_' + name))*eps_air
            - mp.j*sample(getattr(phantom, 'sigma_' + name))/omega
            for name in names]
        kx = omega*mp.sqrt(mu*eps_air)*mp.mpf(float(kxn))
        kz = [mp.sqrt(omega**2*mu*e-kx**2) for e in eps]
        kz = [-k if k.imag > 0 else k for k in kz]
        thicknesses = [0., phantom.epoxy_thickness, phantom.foam_thickness,
                       phantom.epoxy_thickness, phantom.shell_thickness]
        transmission = {}
        for pol in ['te', 'tm']:
            total = mp.eye(2)
            for i, thickness in enumerate(thicknesses):
                q = kz[i]/kz[i+1]
                if pol == 'tm':
                    q *= eps[i+1]/eps[i]
                forward = mp.exp(-mp.j*kz[i]*sample(thickness))
                backward = mp.exp(mp.j*kz[i]*sample(thickness))
                interface = mp.matrix([
                    [(1+q)*forward/2, (1-q)*backward/2],
                    [(1-q)*forward/2, (1+q)*backward/2]])
                total = interface*total
            transmission[pol] = complex(mp.det(total)/total[1, 1])
        return transmission


def test_thick_lossy_phantom_matches_high_precision_reference():
    phantom = phantoms.PHA10_18G()
    phantom.epsr_shell = 10.
    phantom.sigma_shell = 10.
    phantom.shell_thickness = 0.1
    result = calculate_reflection(phantom)
    expected = high_precision_transmission(phantom)
    for pol in ['te', 'tm']:
        coefficients = getattr(result, f'transmission_{pol}')
        assert np.isfinite(coefficients).all()
        np.testing.assert_allclose(coefficients[0, 0], expected[pol],
                                   rtol=1e-12, atol=0.)


@pytest.mark.parametrize('phantom_class', PHANTOM_CLASSES)
def test_evanescent_phantoms_match_high_precision(phantom_class):
    phantom = phantom_class()
    kxn = [1.1, 1.5, 2.]
    result = calculate_reflection(phantom, kxn)
    for frequency_index in [0, len(phantom.freq)-1]:
        for angle_index, transverse in enumerate(kxn):
            expected = high_precision_transmission(phantom, frequency_index, transverse)
            for pol in ['te', 'tm']:
                actual = getattr(result, f'transmission_{pol}')[frequency_index, angle_index]
                np.testing.assert_allclose(actual, expected[pol], rtol=1e-12, atol=0.)
