"""Generator obrazów orbitali"""
from pathlib import Path
import numpy as np
from scipy.special import factorial, assoc_laguerre

try:
    from scipy.special import sph_harm
except ImportError:
    from scipy.special import sph_harm_y

    def sph_harm(m, l, phi, theta):
        return sph_harm_y(l, m, theta, phi)


# Parametry generatora
IMAGE_SIZE = 201
ZAKRESY_N = [(1, 5), (6, 10)]  # obie granice włącznie
PROBEK_NA_KLASE = {"train": 200, "val": 50, "test": 50}
A0_MIN, A0_MAX = 0.02, 0.10
ZOOM = 1.25
ZOOM_MNOZNIK_MIN, ZOOM_MNOZNIK_MAX = 0.90, 1.10
SEED = 42
OUTPUT_DIR = Path(__file__).resolve().parent / "orbital_datasets"


def hydrogen_wavefunction(n, l, m, r, theta, phi, a0=1.0):
    """
    Calculates the hydrogen atom wavefunction psi_nlm(r, theta, phi).

    Args:
        n (int): Principal quantum number.
        l (int): Angular momentum quantum number.
        m (int): Magnetic quantum number.
        r (float): Radial coordinate.
        theta (float): Polar angle.
        phi (float): Azimuthal angle.
        a0 (float): Bohr radius (default is 1.0 for simplicity).

    Returns:
        complex: The complex wavefunction value.
    """
    # Radial part R_nl(r)
    rho = r*2/n/a0
    term1 = np.sqrt((2/n/a0)**3*factorial(n-l-1)/factorial(n+l)/n/2)
    term2 = rho**l
    term3 = np.exp(-rho/2)
    term4 = assoc_laguerre(rho, n-l-1, 2*l+1)
    R_nl = term1*term2*term3*term4

    # Angular part Y_lm(theta, phi)
    Y_lm = sph_harm(m, l, phi, theta)

    # Full wavefunction psi_nlm(r, theta, phi)
    psi = R_nl*Y_lm
    return psi


def main():
    rng = np.random.default_rng(SEED)

    # Przekrój xz przez jądro. Skalowanie obu osi przez R zmienia tylko r.
    axis = np.linspace(-1.0, 1.0, IMAGE_SIZE)
    x, z = np.meshgrid(axis, axis)
    r_unit = np.hypot(x, z)
    theta = np.arctan2(np.abs(x), z)
    phi = np.where(x < 0, np.pi, 0.0)

    for n_min, n_max in ZAKRESY_N:
        folder = OUTPUT_DIR / f"n_{n_min}_{n_max}"
        folder.mkdir(parents=True, exist_ok=True)
        for split, samples_per_n in PROBEK_NA_KLASE.items():
            ns = np.repeat(np.arange(n_min, n_max + 1), samples_per_n)
            rng.shuffle(ns)
            size = len(ns)
            images = np.empty((size, 1, IMAGE_SIZE, IMAGE_SIZE), dtype=np.float32)
            ls = np.empty(size, dtype=int)
            ms = np.empty(size, dtype=int)
            a0s = rng.uniform(A0_MIN, A0_MAX, size=size)
            zooms = ZOOM * rng.uniform(ZOOM_MNOZNIK_MIN, ZOOM_MNOZNIK_MAX, size=size)
            rotations = rng.integers(0, 4, size=size)

            for i, n in enumerate(ns):
                l = rng.integers(0, n)
                m = rng.integers(-l, l + 1)
                ls[i], ms[i] = l, m
                a0 = a0s[i]
                mean_r2 = 0.5 * a0**2 * n**2 * (5*n**2 + 1 - 3*l*(l+1))
                R = zooms[i] * np.sqrt(mean_r2)  # połowa szerokości kadru
                r = R * r_unit  # odległość każdego piksela od jądra

                psi = hydrogen_wavefunction(n, l, m, r, theta, phi, a0)
                image = np.rot90(np.real(psi), k=rotations[i]).copy()
                image /= np.max(np.abs(image)) + 1e-8
                images[i, 0] = image

            path = folder / f"{split}.npz"
            with path.with_suffix(".tmp").open("wb") as stream:
                np.savez(stream, images=images, labels=ns - 1, n=ns, l=ls, m=ms,
                         a0=a0s, zoom=zooms, rot_k=rotations)
            path.with_suffix(".tmp").replace(path)
            print(f"{path}: {size} obrazów")


if __name__ == "__main__":
    main()
