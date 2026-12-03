"""Matrix representations of Cl(n, 0) built from Pauli strings.

Every generator is represented by a matrix of the form ``i**t * X^x Z^z`` on m qubits, where x
and z are m-bit masks and

    X^x |c> = |c ^ x>,        Z^z |c> = (-1)**popcount(z & c) |c>.

Products of such matrices stay in the same family, so the matrix of every basis blade is
described by three integers (x, z, t) and no matrix is built in this module.

Which matrices are needed follows the classification of real Clifford algebras, with
d = 2**(n // 2):

    n mod 8    Cl(n, 0) is            stored as                      real numbers stored
    0, 2       M_d(R)                 one real d x d matrix          2**n
    1          M_d(R) + M_d(R)        two real d x d matrices        2**n
    3, 7       M_d(C)                 one complex d x d matrix       2**n
    4, 6       M_{d/2}(H)             one complex d x d matrix       2 * 2**n
    5          M_{d/2}(H) + same      two complex d x d matrices     2 * 2**n

In the quaternionic rows the multivectors fill half of the stored space; the other half is
unused. Reversion is the conjugate transpose in every row because all generators are Hermitian.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import reduce

import numpy as np

from .blades import popcount

# A generator is (x mask, z mask, power of i).
Pauli = tuple[int, int, int]

_LETTERS = {"I": (0, 0), "X": (1, 0), "Z": (0, 1), "J": (1, 1)}  # J = XZ is real with J^2 = -1

# Eight real symmetric anticommuting 16 x 16 matrices that square to +1. The first seven are
# (octonion-style antisymmetric 8 x 8 matrix) tensor J; the last is identity tensor X.
_CL8 = ("JIIJ", "XJIJ", "XXJJ", "XZJJ", "ZIJJ", "ZJXJ", "ZJZJ", "IIIX")


def _from_letters(letters: str, first_qubit: int) -> Pauli:
    x = z = 0
    for k, letter in enumerate(letters):
        lx, lz = _LETTERS[letter]
        x |= lx << (first_qubit + k)
        z |= lz << (first_qubit + k)
    return x, z, 0


def _compose(a: Pauli, b: Pauli) -> Pauli:
    """Matrix product a @ b. Moving Z^{z_a} past X^{x_b} costs (-1)**popcount(z_a & x_b)."""
    return a[0] ^ b[0], a[1] ^ b[1], (a[2] + b[2] + 2 * ((a[1] & b[0]).bit_count() & 1)) % 4


def _product(gens: list[Pauli]) -> Pauli:
    return reduce(_compose, gens, (0, 0, 0))


def _real_generators(n: int) -> tuple[list[Pauli], int]:
    """Real symmetric generators for n = 0 or 2 (mod 8), by Bott periodicity.

    Cl(k + 8, 0) = Cl(k, 0) tensor Cl(8, 0): the old generators are tensored with the
    pseudoscalar of Cl(8, 0), which squares to +1 and anticommutes with the eight new ones.
    """
    gens: list[Pauli] = [] if n % 8 == 0 else [(1, 0, 0), (0, 1, 0)]  # Cl(2, 0) = <X, Z>
    qubits = len(gens) // 2
    while len(gens) < n:
        new = [_from_letters(s, qubits) for s in _CL8]
        pseudoscalar = _product(new)
        gens = [_compose(g, pseudoscalar) for g in gens] + new
        qubits += 4
    return gens, qubits


def _jordan_wigner_generators(n: int) -> tuple[list[Pauli], int]:
    """Hermitian generators Z..Z X, Z..Z Y per qubit, plus Z..Z when n is odd."""
    qubits = n // 2
    gens: list[Pauli] = []
    for j in range(qubits):
        below = (1 << j) - 1
        gens.append((1 << j, below, 0))
        gens.append((1 << j, below | (1 << j), 1))  # Y = i XZ
    if n % 2:
        gens.append((0, (1 << qubits) - 1, 0))
    return gens, qubits


def _check_generators(gens: list[Pauli]) -> None:
    for i, (x, z, t) in enumerate(gens):
        if (2 * t + 2 * ((x & z).bit_count() & 1)) % 4 != 0:
            raise AssertionError(f"generator {i} does not square to +1")
        for j, (x2, z2, _) in enumerate(gens[:i]):
            if ((z & x2).bit_count() + (z2 & x).bit_count()) % 2 != 1:
                raise AssertionError(f"generators {j} and {i} do not anticommute")


@dataclass(frozen=True)
class PauliRep:
    """Faithful matrix representation of Cl(n, 0).

    Basis blade A is represented in block b by ``i**phase[b, A] * X^x[A] Z^z[A]``. With two
    blocks the algebra is the direct sum of both; they differ in the sign of the last generator.
    """

    n: int
    qubits: int
    blocks: int
    is_complex: bool
    x: np.ndarray  # (2**n,)
    z: np.ndarray  # (2**n,)
    phase: np.ndarray  # (blocks, 2**n), powers of i

    @property
    def size(self) -> int:
        return 1 << self.qubits


def euclidean_rep(n: int) -> PauliRep:
    if n < 0:
        raise ValueError("n must be non-negative")
    r = n % 8
    if r in (0, 2):
        gens, qubits = _real_generators(n)
        blocks = 1
    elif r == 1:
        # Add the pseudoscalar of Cl(n - 1, 0) as the last generator: it is real, squares to +1
        # and anticommutes with the others. The new pseudoscalar is then +-1, hence two blocks.
        gens, qubits = _real_generators(n - 1)
        gens = gens + [_product(gens)]
        blocks = 2
    else:
        gens, qubits = _jordan_wigner_generators(n)
        # For odd n the pseudoscalar is central. It squares to +1 when n = 1 (mod 4), which
        # splits the algebra in two; otherwise it acts as the imaginary unit of a single block.
        blocks = 2 if r == 5 else 1
    _check_generators(gens)

    dim = 1 << n
    x = np.zeros(dim, dtype=np.int64)
    z = np.zeros(dim, dtype=np.int64)
    t = np.zeros(dim, dtype=np.int64)
    for i, (gx, gz, gt) in enumerate(gens):
        # Blades whose highest generator is i are the lower blades times generator i.
        lo, hi = slice(0, 1 << i), slice(1 << i, 2 << i)
        x[hi] = x[lo] ^ gx
        z[hi] = z[lo] ^ gz
        t[hi] = (t[lo] + gt + 2 * (popcount(z[lo] & gx) & 1)) % 4

    phase = t[None, :]
    if blocks == 2:
        has_last = np.arange(dim) >> (n - 1)
        phase = np.stack([t, (t + 2 * has_last) % 4])

    size = 1 << qubits
    counts = np.bincount(x * size + z, minlength=size * size)
    if not (counts == dim // (size * size)).all():
        raise AssertionError("blades do not cover the Pauli strings evenly")

    return PauliRep(n, qubits, blocks, bool((t % 2).any()), x, z, phase)
