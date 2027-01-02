from OperatorSpreadingToolbox.util import spin_operators

import numpy as np
import math
import scipy.sparse.linalg as la
from scipy.sparse import csr_matrix
from scipy.special import factorial
from scipy.linalg import expm, schur
from scipy.sparse.csgraph import connected_components
from math import comb
from numba import njit, types
from numba.typed import Dict
from fractions import Fraction
from joblib import Parallel, delayed
from quspin.basis import boson_basis_1d
from quspin.operators import hamiltonian, exp_op

# Note: Equation numbers refer to the version 1 of https://arxiv.org/abs/2612.46790

@njit
def Hamiltonian_sparse_construction_Z(N: int, h: float, basis: np.ndarray, lookup: Dict) -> tuple:
    r"""
    Constructs the data required to build the sparse matrix representation of the Z part
    of the super-Hamiltonian in the OTSS, i.e., the part proportional to h. The
    super-Hamiltonian is defined in Eq. (27) of the paper.

    Parameters
    ----------
    N: int
        Number of spins in the system.

    h: float
        The h parameter of the LMG model.

    basis: numpy.ndarray
        The basis of the OTSS.

    lookup: numba.typed.Dict
        A lookup dictionary that maps each basis state to its index in the basis array.

    Returns
    -------
    rows: numpy.ndarray
        The row indices of the non-zero elements in the sparse matrix representation of
        the Z part of the super-Hamiltonian.

    cols: numpy.ndarray
        The column indices of the non-zero elements in the sparse matrix representation
        of the Z part of the super-Hamiltonian.

    data: numpy.ndarray
        The non-zero elements of the sparse matrix representation of the Z part of the
        super-Hamiltonian.

    Example
    -------
    >>> N = 1
    >>> h = 1.0
    >>> basis = np.array([[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]])
    >>> lookup = Dict.empty(key_type=types.UniTuple(types.int64, 4), value_type=types.int64,)
    >>> lookup[(1, 0, 0, 0)] = np.int64(0)
    >>> lookup[(0, 1, 0, 0)] = np.int64(1)
    >>> lookup[(0, 0, 1, 0)] = np.int64(2)
    >>> lookup[(0, 0, 0, 1)] = np.int64(3)
    >>> Hamiltonian_sparse_construction_Z(N, h, basis, lookup)
    (array([2, 1]), array([1, 2]), array([0.+2.j, 0.-2.j]))
    """
    nonzero_elements = int(N * (N + 1) * (N + 2) / 3)
    rows = np.empty(nonzero_elements, dtype = np.int64)
    cols = np.empty(nonzero_elements, dtype = np.int64)
    data = np.empty(nonzero_elements, dtype = np.complex128)

    D = len(basis)
    k = 0

    for i in range(D):

        M0, M1, M2, M3 = basis[i]

        candidate = (M0, M1 - 1, M2 + 1, M3)
        if candidate in lookup:
            j = lookup[candidate]
            value = 2 * (1j) * h * np.sqrt(M1 * (M2 + 1))
            if value != 0.0:
                rows[k] = j
                cols[k] = i
                data[k] = value
                k += 1

        candidate = (M0, M1 + 1, M2 - 1, M3)
        if candidate in lookup:
            j = lookup[candidate]
            value = - 2 * (1j) * h * np.sqrt((M1 + 1) * M2)
            if value != 0.0:
                rows[k] = j
                cols[k] = i
                data[k] = value
                k += 1

    return rows[:k], cols[:k], data[:k]

@njit
def Hamiltonian_sparse_construction_XX(N: int, J: float, basis: np.ndarray, lookup: Dict) -> tuple:
    r"""
    Constructs the data required to build the sparse matrix representation of the XX
    part of the super-Hamiltonian in the OTSS, i.e., the part proportional to J. The
    super-Hamiltonian is defined in Eq. (27) of the paper.

    Parameters
    ----------
    N: int
        Number of spins in the system.

    J: float
        The (unrescaled) J parameter of the LMG model. To use the rescaling of Eq. (13),
        the user must pass J / sqrt(N), as it IS NOT applied internally.

    basis: numpy.ndarray
        The basis of the OTSS.

    lookup: numba.typed.Dict
        A lookup dictionary that maps each basis state to its index in the basis array.

    Returns
    -------
    rows: numpy.ndarray
        The row indices of the non-zero elements in the sparse matrix representation of
        the XX part of the super-Hamiltonian.

    cols: numpy.ndarray
        The column indices of the non-zero elements in the sparse matrix representation
        of the XX part of the super-Hamiltonian.

    data: numpy.ndarray
        The non-zero elements of the sparse matrix representation of the XX part of the
        super-Hamiltonian.

    Example
    -------
    >>> N = 1
    >>> J = 1.0
    >>> basis = np.array([[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]])
    >>> lookup = Dict.empty(key_type=types.UniTuple(types.int64, 4), value_type=types.int64,)
    >>> lookup[(1, 0, 0, 0)] = np.int64(0)
    >>> lookup[(0, 1, 0, 0)] = np.int64(1)
    >>> lookup[(0, 0, 1, 0)] = np.int64(2)
    >>> lookup[(0, 0, 0, 1)] = np.int64(3)
    >>> Hamiltonian_sparse_construction_XX(N, J, basis, lookup)
    (array([], dtype=int64), array([], dtype=int64), array([], dtype=complex128))
    """
    nonzero_elements = int(2 * N * (N - 1) * (N + 1) / 3)
    rows = np.empty(nonzero_elements, dtype = np.int64)
    cols = np.empty(nonzero_elements, dtype = np.int64)
    data = np.empty(nonzero_elements, dtype = np.complex128)

    D = len(basis)
    k = 0

    for i in range(D):

        M0, M1, M2, M3 = basis[i]

        candidate = (M0 - 1, M1 + 1, M2 - 1, M3 + 1)
        if candidate in lookup:
            j = lookup[candidate]
            value = 4j * J * np.sqrt(M0 * (M1 + 1) * M2 * (M3 + 1))
            if value != 0.0:
                rows[k] = j
                cols[k] = i
                data[k] = value
                k += 1

        candidate = (M0 - 1, M1 + 1, M2 + 1, M3 - 1)
        if candidate in lookup:
            j = lookup[candidate]
            value = - 4j * J * np.sqrt(M0 * (M1 + 1) * (M2 + 1) * M3)
            if value != 0.0:
                rows[k] = j
                cols[k] = i
                data[k] = value
                k += 1

        candidate = (M0 + 1, M1 - 1, M2 - 1, M3 + 1)
        if candidate in lookup:
            j = lookup[candidate]
            value = 4 * J * (1j) * np.sqrt((M0 + 1) * M1 * M2 * (M3 + 1))
            if value != 0.0:
                rows[k] = j
                cols[k] = i
                data[k] = value
                k += 1

        candidate = (M0 + 1, M1 - 1, M2 + 1, M3 - 1)
        if candidate in lookup:
            j = lookup[candidate]
            value = - 4 * J * (1j) * np.sqrt((M0 + 1) * M1 * (M2 + 1) * M3)
            if value != 0.0:
                rows[k] = j
                cols[k] = i
                data[k] = value
                k += 1

    return rows[:k], cols[:k], data[:k]

def stroboscopic_evolution_vector(D: int, idx: int, H_Z: csr_matrix, H_XX: csr_matrix) -> np.ndarray:
    r"""
    Evolves a basis vector of the OTSS over one period of the non-integrable (kicked)
    dynamics. This function is called in parallel by the RP_spectrum method of the class
    OpGrowthOTSS, see below.

    Parameters
    ----------
    D: int
        Dimension of the OTSS.

    idx: int
        Index of the basis vector to be evolved.

    H_Z: scipy.sparse.csr_matrix
        Sparse matrix representation of the Z part of the super-Hamiltonian.
    
    H_XX: scipy.sparse.csr_matrix
        Sparse matrix representation of the XX part of the super-Hamiltonian.

    Returns
    -------
    evolved_vector: numpy.ndarray
        The evolved basis vector.

    Example
    -------
    See the example in the method RP_spectrum of the class OpGrowthOTSS.
    """
    vector = np.zeros(D, dtype = np.complex128)
    vector[idx] = 1.0
    vector = la.expm_multiply(-1j * H_XX, la.expm_multiply(-1j * H_Z, vector))

    return vector

class OpGrowthOTSS():
    r"""
    Note: This class is specific to the LMG super-Hamiltonian as in Eq. (27), in
    contrast to the OpGrowthHilbert class, which remains general as long as the
    Hamiltonian does not contain more than 3-body interactions. In principle, using the
    material of the paper, this class could be generalized to any super-Hamiltonian
    corresponding to a Hamiltonian with at most two-body interactions.
    """

    def __init__(self, N: int, h: float, J: float, initial_operator: list[list], basis_type: str = "QS"):
        r"""
        Constructor for the OpGrowthOTSS class, which computes the operator growth in
        the OTSS representation. 
        
        Parameters
        ----------
        N: int
            Number of spins in the system.

        h: float
            The h parameter of the LMG model.

        J: float 
            The (unrescaled) J parameter of the LMG model. To use the rescaling of Eq.
            (13), the user must pass J / sqrt(N), as it IS NOT applied internally.

        initial_operator: list of lists
            The initial operator encoded in the OTSS basis. Each element of the list is
            a list of two elements, where the first element is the index of the basis
            state and the second element is the coefficient of that basis state in the
            initial operator. The user must consistently check that the coordinates of
            the initial operator are compatible with the basis type selected, i.e., if
            the user selects the "QS" basis type, the coordinates of the initial
            operator must be compatible with the QuSpin basis, and if the user selects
            the "explicit" basis type, the coordinates of the initial operator must be
            compatible with the explicit basis.

        basis_type: str, optional
            The type of basis to use for the OTSS. Can be either "QS" for the QuSpin
            basis or "explicit" for the explicit basis. Default is "QS". Note that both
            bases contain exactly the same states, in the same order. 
        """
        if not isinstance(N, (int, np.integer)):
            raise TypeError("The number of spins N must be an integer.")
        if N < 1:
            raise ValueError("The number of spins N must be a positive integer.")
        N = int(N) 
        self._N = N
        self._D = int((N + 3) * (N + 2) * (N + 1) / 6)

        self._h = h
        self._J = J

        if not isinstance(h, (int, float, np.floating, np.integer)):
            raise TypeError("The h parameter must be a number.")
        if not isinstance(J, (int, float, np.floating, np.integer)):
            raise TypeError("The J parameter must be a number.")

        self._initial_operator = initial_operator

        if not isinstance(initial_operator, list):
            raise TypeError("The initial operator must be a list of lists.")
        if not all(isinstance(x, list) and len(x) == 2 for x in initial_operator):
            raise TypeError("Each element of the initial operator must be a list of two elements: [index, coefficient].")
        if not all(isinstance(x[0], (int, np.integer)) for x in initial_operator):
            raise TypeError("The index of each basis state in the initial operator must be an integer.")
        if not all(0 <= x[0] < self._D for x in initial_operator):
            raise ValueError("Each basis-state index must be between 0 and D-1.")
        if not all(isinstance(x[1], (int, float, complex, np.number)) for x in initial_operator):
            raise TypeError("The coefficient of each basis state in the initial operator must be a number.")

        initial_vector = np.zeros(self._D, dtype = np.complex128)
        for x in self.initial_operator:
            initial_vector[x[0]] += x[1]
        self._initial_vector = initial_vector

        if not np.any(initial_vector):
            raise ValueError("The initial operator must be non-zero.")

        self._basis_type = basis_type

        if not isinstance(basis_type, str):
            raise TypeError("basis_type must be a string.")
        if basis_type not in ["QS", "explicit"]:
            raise ValueError("basis_type must be either 'QS' or 'explicit'.")

        self._basis = self.OTSS_basis_QS() if basis_type == "QS" else self.OTSS_basis_explicit()
        if basis_type == "explicit":
            lookup = Dict.empty(key_type = types.UniTuple(types.int64, 4), value_type = types.int64,)
            for i in range(self._D):
                lookup[tuple(self._basis[i])] = i
            self._lookup = lookup

            self._basis_indexed = None
            self._G = None

            list_initial_parity = []
            for i, c in enumerate(self.initial_vector):
                if c != 0:
                    list_initial_parity.append((self.basis[i, 1] + self.basis[i, 2]) % 2)
            list_initial_parity = np.asarray(list_initial_parity)
            if np.all(list_initial_parity == 0):
                self._parity = "even"
            elif np.all(list_initial_parity == 1):
                self._parity = "odd"
            else:
                self._parity = "mixed"

        self._mask_even = None
        self._mask_odd = None

    @property
    def N(self):
        return self._N

    @property
    def D(self):
        return self._D

    @property
    def h(self):
        return self._h

    @property
    def J(self):
        return self._J

    @property
    def initial_operator(self):
        return self._initial_operator

    @property
    def initial_vector(self):
        return self._initial_vector

    @property
    def basis_type(self):
        return self._basis_type

    @property
    def basis(self):
        return self._basis

    @property
    def lookup(self):
        if self.basis_type == "explicit":
            return self._lookup
        else:
            raise ValueError("The lookup property is only available for the explicit basis type.")

    @property
    def mask_even(self):
        if self.basis_type == "explicit":
            if self._mask_even is None:
                raise ValueError("The mask_even property has not been set yet.")
            else:
                return self._mask_even
        else:
            raise ValueError("The mask_even property is only available for the explicit basis type.")
    
    @property
    def mask_odd(self):
        if self.basis_type == "explicit":
            if self._mask_odd is None:
                raise ValueError("The mask_odd property has not been set yet.")
            else:
                return self._mask_odd
        else:
            raise ValueError("The mask_odd property is only available for the explicit basis type.")

    @property
    def basis_indexed(self):
        if self.basis_type == "explicit":
            if self._basis_indexed is None:
                raise ValueError("The basis_indexed property has not been set yet.")
            else:
                return self._basis_indexed
        else:
            raise ValueError("The basis_indexed property is only available for the explicit basis type.")

    @property
    def G(self):
        if self.basis_type == "explicit":
            if self._G is None:
                raise ValueError("The G property has not been set yet.")
            else:
                return self._G
        else:
            raise ValueError("The G property is only available for the explicit basis type.")

    @property
    def parity(self):
        if self.basis_type == "explicit":
            return self._parity
        else:
            raise ValueError("The parity property is only available for the explicit basis type.")

    def OTSS_basis_explicit(self) -> np.ndarray:
        r"""
        Explicit construction of the basis of the OTSS of dimension D.

        Returns
        -------
        basis: numpy.ndarray (of shape (self.D, 4))
            Basis of the OTSS.

        Example
        -------
        >>> model_OTSS = OpGrowthOTSS(2, 1, 1, [[2, 1]], basis_type = "explicit")
        >>> model_OTSS.OTSS_basis_explicit()
        array([[2, 0, 0, 0],
                [1, 1, 0, 0],
                [1, 0, 1, 0],
                [1, 0, 0, 1],
                [0, 2, 0, 0],
                [0, 1, 1, 0],
                [0, 1, 0, 1],
                [0, 0, 2, 0],
                [0, 0, 1, 1],
                [0, 0, 0, 2]])
        """
        basis = np.empty((self.D, 4), dtype = np.int64)

        k = 0
        for N0 in range(self.N + 1):
            for N1 in range(self.N - N0 + 1):
                for N2 in range(self.N - N0 - N1 + 1):
                    basis[k] = [N0, N1, N2, self.N-N0-N1-N2]
                    k += 1
    
        return basis[::-1]

    def OTSS_basis_QS(self) -> boson_basis_1d:
        r"""
        QuSpin construction of the basis of the OTSS of dimension D. Note that the basis
        contains exactly the same states as the explicit basis, in the same order.

        Returns
        -------
        basis: quspin.basis.basis_1d.boson.boson_basis_1d
            Basis of the OTSS.

        Example
        -------
        >>> model_OTSS = OpGrowthOTSS(2, 1, 1, [[2, 1]], basis_type = "QS")
        >>> model_OTSS.OTSS_basis_QS()
        < instance of 'qspin.basis.boson_basis_1d' with 10 states >
        """
        basis = boson_basis_1d(4, self.N)

        return basis

    def Hamiltonian_explicit(self, blocks: bool = False) -> tuple:
        r"""
        Constructs the sparse matrix representation of the super-Hamiltonian in the OTSS
        using the explicit basis and the data provided by the
        Hamiltonian_sparse_construction_Z and Hamiltonian_sparse_construction_XX
        functions. If blocks is set to True, the method returns the even and odd parity
        blocks of the super-Hamiltonian. In addition, the corresponding parity masks are
        also stored internally for subsequent use by the class methods.

        Parameters
        ----------
        blocks: bool, optional
            If True, the even and odd parity blocks of the super-Hamiltonian are
            returned. If False, the full super-Hamiltonian is returned. Default is
            False.

        Returns
        ------- 
        H_Z: scipy.sparse.csr_matrix
            Sparse matrix representation of the Z part of the super-Hamiltonian.

        H_XX: scipy.sparse.csr_matrix
            Sparse matrix representation of the XX part of the super-Hamiltonian.

        Example
        -------
        >>> model_OTSS = OpGrowthOTSS(2, 1, 1, [[2, 1]], basis_type = "explicit")
        >>> model_OTSS.Hamiltonian_explicit()
        (<Compressed Sparse Row sparse matrix of dtype 'complex128' with 8 stored elements and shape (10, 10)>,
         <Compressed Sparse Row sparse matrix of dtype 'complex128' with 4 stored elements and shape (10, 10)>)
        """
        if self.basis_type == "QS":
            raise ValueError("The Hamiltonian_explicit method is only applicable for the explicit basis type. Please use the Hamiltonian_QS method for the QS basis type.")

        rows_Z, cols_Z, data_Z = Hamiltonian_sparse_construction_Z(self.N, self.h, self.basis, self.lookup)
        rows_XX, cols_XX, data_XX = Hamiltonian_sparse_construction_XX(self.N, self.J, self.basis, self.lookup)
        H_Z = csr_matrix((data_Z, (rows_Z, cols_Z)), shape = (self.D, self.D))
        H_XX = csr_matrix((data_XX, (rows_XX, cols_XX)), shape = (self.D, self.D))

        if blocks:
            parity_list = np.sum(self.basis[:, 1 : 3], axis = 1)
            mask_even = parity_list % 2 == 0
            mask_odd = parity_list % 2 == 1
            self._mask_even = mask_even
            self._mask_odd = mask_odd

            H_Z_even = H_Z[mask_even, :][:, mask_even]
            H_Z_odd = H_Z[mask_odd, :][:, mask_odd]
            H_XX_even = H_XX[mask_even, :][:, mask_even]   
            H_XX_odd = H_XX[mask_odd, :][:, mask_odd]

            return H_Z_even, H_Z_odd, H_XX_even, H_XX_odd

        return H_Z, H_XX

    def Hamiltonian_QS(self) -> hamiltonian:
        r"""
        Constructs the sparse matrix representation of the super-Hamiltonian in the OTSS
        using the QuSpin basis and the hamiltonian function from QuSpin.

        Returns
        -------
        H_QS: quspin.operators.hamiltonian_core.hamiltonian
            Sparse matrix representation of the super-Hamiltonian in the OTSS.

        Example
        -------
        >>> model_OTSS = OpGrowthOTSS(2, 1, 1, [[2, 1]], basis_type = "QS")
        >>> model_OTSS.Hamiltonian_QS()
        <quspin.operators.hamiltonian:
            static mat: <Compressed Sparse Row sparse matrix of dtype 'complex128' with 12 stored elements and shape (10, 10)>
            dynamic:>
        """
        if self.basis_type == "explicit":
            raise ValueError("The Hamiltonian_QS method is only applicable for the QS basis type. Please use the Hamiltonian_explicit method for the explicit basis type.")

        coupling1 = 4 * 1j * self.J
        coupling2 = 2 * 1j * self.h
        static = [["-+-+", [[coupling1, 0, 1, 2, 3]]], ["-++-", [[- coupling1, 0, 1, 2, 3]]], ["+--+", [[coupling1, 0, 1, 2, 3]]], ["+-+-", [[- coupling1, 0, 1, 2, 3]]], ["-+", [[coupling2, 1, 2]]], ["+-", [[- coupling2, 1, 2]]]]
        H_QS = hamiltonian(static, [ ], dtype = np.complex128, basis = self.basis, check_symm = False, check_herm = False, check_pcon = False)

        return H_QS

    def Pauli_weight_super_operator_QS(self) -> hamiltonian:
        r"""
        Constructs the Pauli-weight super-operator \hat{W}, see Eqs. (51)–(52) of the
        paper, in the OTSS using the QuSpin basis and the hamiltonian function from
        QuSpin.

        Returns
        -------
        C_QS: quspin.operators.hamiltonian_core.hamiltonian
            Sparse matrix representation of the Pauli-weight super-operator in the OTSS.

        Example
        -------
        >>> model_OTSS = OpGrowthOTSS(2, 1, 1, [[2, 1]], basis_type = "QS")
        >>> model_OTSS.Pauli_weight_super_operator_QS()
        <quspin.operators.hamiltonian:
            static mat: <DIAgonal sparse matrix of dtype 'complex128' with 10 stored elements (1 diagonals) and shape (10, 10)>
            dynamic:>
        """
        static = [["+-", [[1, 1, 1]]], ["+-", [[1, 2, 2]]], ["+-", [[1, 3, 3]]]]
        C_QS = hamiltonian(static, [ ], dtype = np.complex128, basis = self.basis, check_symm = False, check_herm = False, check_pcon = False)

        return C_QS

    def operator_growth_OTSS(self, dt: float, t: float, blocks: bool = False) -> tuple:
        r"""
        Computes the operator growth (average Pauli weight of the operator) in the OTSS
        representation using the explicit basis, see Eq. (54) of the paper, for the
        integrable (time-independent Hamiltonian) dynamics. The operator growth can also
        be computed in the even or odd subspace, depending on the parity of the initial
        operator, if blocks = True.

        Note: The method is named operator_growth_OTSS rather than
        operator_growth_OTSS_explicit for consistency with the subsequent methods below
        (operator_growth_OTSS_stroboscopic, Pauli_weight_statistics_OTSS and
        Pauli_weight_statistics_OTSS_stroboscopic), which are also defined in the
        explicit basis.
        
        Parameters
        ----------
        dt: float
            Time step of the evolution. If dt does not divide t, the actual time step is
            adjusted so that the final time point is exactly t.
        
        t: float
            Maximum time of the evolution.

        blocks: bool, optional
            If True, the computation is performed in the parity subspace of the initial
            operator. If the initial operator has components in both parity subspaces,
            the full OTSS is used. Default is False.
        
        Returns
        -------
        time: np.array (of shape (int(t / dt) + 1,))
            Time points at which the average Pauli weight is evaluated.

        av_Pauli_weight: np.array (of shape (int(t / dt) + 1,))
            Average Pauli weight at each time point.    

        Example
        -------
        >>> model_OTSS = OpGrowthOTSS(2, 1, 1, [[2, 1]], basis_type = "explicit")
        >>> model_OTSS.operator_growth_OTSS(dt = 0.1, t = 1.0)
        (array([0., 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1. ]), array([1., 1.14913573, 1.48125362, 1.7477205 , 1.77476453, 1.60410052, 1.44618045, 1.48809676, 1.72347703, 1.95245658, 1.95264696]))
        >>> model_OTSS.operator_growth_OTSS(dt = 0.1, t = 1.0, blocks = True)
        (array([0., 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1. ]), array([1., 1.14913573, 1.48125362, 1.7477205 , 1.77476453, 1.60410052, 1.44618045, 1.48809676, 1.72347703, 1.95245658, 1.95264696]))
        """
        if self.basis_type == "QS":
            raise ValueError("The operator_growth_OTSS method is only applicable for the explicit basis type. Please use the operator_growth_OTSS_QS method for the QS basis type.")
        
        C = self.basis[:, 1] + self.basis[:, 2] + self.basis[:, 3]

        initial_norm = np.vdot(self.initial_vector, self.initial_vector)

        Nt = int(t / dt) + 1
        time = np.linspace(0, t, Nt)

        if blocks:
            H_Z_even, H_Z_odd, H_XX_even, H_XX_odd = self.Hamiltonian_explicit(blocks = True)

            if self.parity == "even":
                H_even = H_Z_even + H_XX_even
                evolved_vecs = la.expm_multiply(-1j * H_even, self.initial_vector[self.mask_even], start = 0, stop = t, num = Nt, endpoint = True)
                av_Pauli_weight = np.real(np.abs(evolved_vecs) ** 2 @ C[self.mask_even] / initial_norm)

                return time, av_Pauli_weight

            elif self.parity == "odd":
                H_odd = H_Z_odd + H_XX_odd
                evolved_vecs = la.expm_multiply(-1j * H_odd, self.initial_vector[self.mask_odd], start = 0, stop = t, num = Nt, endpoint = True)
                av_Pauli_weight = np.real(np.abs(evolved_vecs) ** 2 @ C[self.mask_odd] / initial_norm)

                return time, av_Pauli_weight

            elif self.parity == "mixed":
                print("Warning: The initial operator has components in both the even and odd subspaces. The operator growth will be computed in the full OTSS.")
                pass

        H_Z, H_XX = self.Hamiltonian_explicit()
        H = H_Z + H_XX

        evolved_vecs = la.expm_multiply(-1j * H, self.initial_vector, start = 0, stop = t, num = Nt, endpoint = True)
        av_Pauli_weight = np.real(np.abs(evolved_vecs) ** 2 @ C / initial_norm)
            
        return time, av_Pauli_weight

    def operator_growth_OTSS_QS(self, dt: float, t: float) -> tuple:
        r"""
        Computes the operator growth (average Pauli weight of the operator) in the OTSS
        representation using the QuSpin basis, see Eq. (54) of the paper, for the
        integrable (time-independent Hamiltonian) dynamics. Recall that the QuSpin basis
        contains exactly the same states as the explicit basis, in the same order.

        Parameters
        ----------
        dt: float
            Time step of the evolution. If dt does not divide t, the actual time step is
            adjusted so that the final time point is exactly t.
        
        t: float
            Maximum time of the evolution.
        
        Returns
        -------
        time: np.array (of shape (int(t / dt) + 1,))
            Time points at which the average Pauli weight is evaluated.

        av_Pauli_weight: np.array (of shape (int(t / dt) + 1,))
            Average Pauli weight at each time point.    

        Example
        -------
        >>> model_OTSS = OpGrowthOTSS(2, 1, 1, [[2, 1]], basis_type = "QS")
        >>> model_OTSS.operator_growth_OTSS_QS(dt = 0.1, t = 1.0)
        (array([0., 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1. ]), array([1., 1.14913573, 1.48125362, 1.7477205 , 1.77476453, 1.60410052, 1.44618045, 1.48809676, 1.72347703, 1.95245658, 1.95264696]))
        """
        if self.basis_type == "explicit":
            raise ValueError("The operator_growth_OTSS_QS method is only applicable for the QS basis type. Please use the operator_growth_OTSS method for the explicit basis type.")

        H = self.Hamiltonian_QS()
        C = self.Pauli_weight_super_operator_QS()
        C_diag = C.tocsr().diagonal()

        initial_norm = np.vdot(self.initial_vector, self.initial_vector)
        
        Nt = int(t / dt) + 1
        time = np.linspace(0, t, Nt)

        U = exp_op(H, -1j, start = 0, stop = t, num = Nt, endpoint = True, iterate = False)
        evolved_vecs = np.transpose(U.dot(self.initial_vector))
        av_Pauli_weight = np.real(np.abs(evolved_vecs) ** 2 @ C_diag / initial_norm)
            
        return time, av_Pauli_weight

    def operator_growth_OTSS_stroboscopic(self, n_steps: int, blocks: bool = False) -> np.ndarray:
        r"""
        Computes the operator growth (average Pauli weight of the operator) in the OTSS
        representation using the explicit basis, see Eq. (54) of the paper, for the
        non-integrable (kicked) dynamics at stroboscopic times. The operator growth can
        also be computed in the even or odd subspace, depending on the parity of the
        initial operator, if blocks = True.

        Note: The Floquet super-operator is defined in Eq. (28) of the paper, and we
        shall take \tau = 1 for the driving period in the following (and throughout the
        script). Other values of \tau can be easily implemented by rescaling the
        parameters h and J.

        Parameters
        ----------
        n_steps: int
            Number of stroboscopic steps of the evolution.

        blocks: bool, optional
            If True, the computation is performed in the parity subspace of the initial
            operator. If the initial operator has components in both parity subspaces,
            the full OTSS is used. Default is False.
        
        Returns
        -------
        av_Pauli_weight: np.array (of shape (n_steps + 1,))
            Average Pauli weight at each stroboscopic step. 

        Example
        -------
        >>> model_OTSS = OpGrowthOTSS(2, 1, 1, [[2, 1]], basis_type = "explicit")
        >>> model_OTSS.operator_growth_OTSS_stroboscopic(n_steps = 10)
        array([1., 1.09918781, 1.71734092, 1.57753483, 1.55046689, 1.38999643, 1.18869116, 1.86024481, 1.98083916, 1.5656105, 1.46700856])
        >>> model_OTSS.operator_growth_OTSS_stroboscopic(n_steps = 10, blocks = True)
        array([1., 1.09918781, 1.71734092, 1.57753483, 1.55046689, 1.38999643, 1.18869116, 1.86024481, 1.98083916, 1.5656105, 1.46700856])
        """
        if self.basis_type == "QS":
            raise ValueError("The operator_growth_OTSS_stroboscopic method is only applicable for the explicit basis type.")

        if not isinstance(n_steps, (int, np.integer)):
            raise TypeError("The number of stroboscopic steps n_steps must be an integer.")
        if n_steps < 1:
            raise ValueError("The number of stroboscopic steps n_steps must be a positive integer.")
        
        C = self.basis[:, 1] + self.basis[:, 2] + self.basis[:, 3]

        av_Pauli_weight = np.zeros(n_steps + 1)
        initial_norm = np.vdot(self.initial_vector, self.initial_vector)

        if blocks:
            H_Z_even, H_Z_odd, H_XX_even, H_XX_odd = self.Hamiltonian_explicit(blocks = True)

            if self.parity == "even":
                vector = self.initial_vector[self.mask_even]
                av_Pauli_weight[0] = np.real(np.abs(vector) ** 2 @ C[self.mask_even] / initial_norm)
                for i in range(1, n_steps + 1):
                    vector = la.expm_multiply(-1j * H_Z_even, vector)
                    vector = la.expm_multiply(-1j * H_XX_even, vector)
                    av_Pauli_weight[i] = np.real(np.abs(vector) ** 2 @ C[self.mask_even] / initial_norm)

                return av_Pauli_weight
                
            elif self.parity == "odd":
                vector = self.initial_vector[self.mask_odd]
                av_Pauli_weight[0] = np.real(np.abs(vector) ** 2 @ C[self.mask_odd] / initial_norm)
                for i in range(1, n_steps + 1):
                    vector = la.expm_multiply(-1j * H_Z_odd, vector)
                    vector = la.expm_multiply(-1j * H_XX_odd, vector)
                    av_Pauli_weight[i] = np.real(np.abs(vector) ** 2 @ C[self.mask_odd] / initial_norm)

                return av_Pauli_weight

            elif self.parity == "mixed":
                print("Warning: The initial operator has components in both the even and odd subspaces. The operator growth will be computed in the full OTSS.")
                pass

        H_Z, H_XX = self.Hamiltonian_explicit()
        vector = self.initial_vector
        av_Pauli_weight[0] = np.real(np.abs(vector) ** 2 @ C / initial_norm)
        for i in range(1, n_steps + 1):
            vector = la.expm_multiply(-1j * H_Z, vector)
            vector = la.expm_multiply(-1j * H_XX, vector)
            av_Pauli_weight[i] = np.real(np.abs(vector) ** 2 @ C / initial_norm)
            
        return av_Pauli_weight

    def Pauli_weight_statistics_OTSS(self, dt: float, t: float, blocks: bool = False) -> tuple:
        r"""
        Computes the Pauli-weight full counting statistics in the OTSS representation,
        see Eq. (53) of the paper, for the integrable (time-independent Hamiltonian)
        dynamics. The Pauli-weight full counting statistics can also be computed in the
        even or odd subspace, depending on the parity of the initial operator, if blocks
        = True.

        Note: Given the Pauli-weight full counting statistics, the moments can easily be
        computed, and the average Pauli weight is the first moment of the distribution
        (see the operator_growth_OTSS and operator_growth_OTSS_QS methods above). We
        don't add a function to compute the moments, as it is trivial to do so given the
        full distribution.

        Parameters
        ----------
        dt: float
            Time step of the evolution. If dt does not divide t, the actual time step is
            adjusted so that the final time point is exactly t.
        
        t: float
            Maximum time of the evolution.

        blocks: bool, optional
            If True, the computation is performed in the parity subspace of the initial
            operator. If the initial operator has components in both parity subspaces,
            the full OTSS is used. Default is False.
        
        Returns
        -------
        time: np.array (of shape (int(t / dt) + 1,))
            Time points at which the Pauli-weight full counting statistics is evaluated.

        probability_tl: np.ndarray (of shape (int(t / dt) + 1, N + 1))
            Pauli-weight full counting statistics at each time point. Each row
            corresponds to a time point, and each column corresponds to a Pauli weight.

        Example
        -------
        >>> model_OTSS = OpGrowthOTSS(2, 1, 1, [[2, 1]], basis_type = "explicit")
        >>> model_OTSS.Pauli_weight_statistics_OTSS(dt = 0.1, t = 1.0)
        (array([0. , 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1. ]),
            array([[0., 1.     , 0.],
                [0., 0.85086427, 0.14913573],
                [0., 0.51874638, 0.48125362],
                [0., 0.2522795 , 0.7477205 ],
                [0., 0.22523547, 0.77476453],
                [0., 0.39589948, 0.60410052],
                [0., 0.55381955, 0.44618045],
                [0., 0.51190324, 0.48809676],
                [0., 0.27652297, 0.72347703],
                [0., 0.04754342, 0.95245658],
                [0., 0.04735304, 0.95264696]]))
        >>> model_OTSS.Pauli_weight_statistics_OTSS(dt = 0.1, t = 1.0, blocks = True)
        (array([0. , 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1. ]),
         array([[0., 1.        , 0.        ],
                [0., 0.85086427, 0.14913573],
                [0., 0.51874638, 0.48125362],
                [0., 0.2522795 , 0.7477205 ],
                [0., 0.22523547, 0.77476453],
                [0., 0.39589948, 0.60410052],
                [0., 0.55381955, 0.44618045],
                [0., 0.51190324, 0.48809676],
                [0., 0.27652297, 0.72347703],
                [0., 0.04754342, 0.95245658],
                [0., 0.04735304, 0.95264696]]))
        """
        if self.basis_type == "QS":
            raise ValueError("The Pauli_weight_statistics_OTSS method is only applicable for the explicit basis type.")

        initial_norm = np.real(np.vdot(self.initial_vector, self.initial_vector))

        Nt = int(t / dt) + 1
        time = np.linspace(0, t, Nt)

        if self._basis_indexed is None:
            self._basis_indexed = np.sum(self.basis[:, 1:], axis = 1)
        if self._G is None:
            self._G = csr_matrix((np.ones(self.D), (np.arange(self.D), self.basis_indexed)), shape = (self.D, self.N + 1))

        if blocks:
            H_Z_even, H_Z_odd, H_XX_even, H_XX_odd = self.Hamiltonian_explicit(blocks = True)

            if self.parity == "even":
                H_even = H_Z_even + H_XX_even
                evolved_vecs = la.expm_multiply(-1j * H_even, self.initial_vector[self.mask_even], start = 0, stop = t, num = Nt, endpoint = True)
                weights = np.abs(evolved_vecs) ** 2
                probability_tl = weights @ self.G[self.mask_even]
                probability_tl /= initial_norm

                return time, probability_tl

            elif self.parity == "odd":
                H_odd = H_Z_odd + H_XX_odd
                evolved_vecs = la.expm_multiply(-1j * H_odd, self.initial_vector[self.mask_odd], start = 0, stop = t, num = Nt, endpoint = True)
                weights = np.abs(evolved_vecs) ** 2
                probability_tl = weights @ self.G[self.mask_odd]
                probability_tl /= initial_norm

                return time, probability_tl

            elif self.parity == "mixed":
                print("Warning: The initial operator has components in both the even and odd subspaces. The Pauli-weight full counting statistics will be computed in the full OTSS.")
                pass

        H_Z, H_XX = self.Hamiltonian_explicit()
        H = H_Z + H_XX
        
        evolved_vecs = la.expm_multiply(-1j * H, self.initial_vector, start = 0, stop = t, num = Nt, endpoint = True)
        weights = np.abs(evolved_vecs) ** 2
        probability_tl = weights @ self.G
        probability_tl /= initial_norm
            
        return time, probability_tl

    def Pauli_weight_statistics_OTSS_stroboscopic(self, n_steps: int, blocks: bool = False) -> np.ndarray:
        r"""
        Computes the Pauli-weight full counting statistics in the OTSS representation,
        see Eq. (53) of the paper, for the non-integrable (kicked) dynamics at
        stroboscopic times. The Pauli-weight full counting statistics can also be
        computed in the even or odd subspace, depending on the parity of the initial
        operator, if blocks = True.

        Note: Same as in the Pauli_weight_statistics_OTSS method.

        Parameters
        ----------
        n_steps: int
            Number of stroboscopic steps of the evolution.

        blocks: bool, optional
            If True, the computation is performed in the parity subspace of the initial
            operator. If the initial operator has components in both parity subspaces,
            the full OTSS is used. Default is False.
        
        Returns
        -------
        probability_tl: np.ndarray (of shape (n_steps + 1, N + 1))
            Pauli-weight full counting statistics at each stroboscopic step. Each row
            corresponds to a stroboscopic step, and each column corresponds to a Pauli
            weight.

        Example
        -------
        >>> model_OTSS = OpGrowthOTSS(2, 1, 1, [[2, 1]], basis_type = "explicit")
        >>> model_OTSS.Pauli_weight_statistics_OTSS_stroboscopic(n_steps = 10)
        array([[0., 1.        , 0.        ],
               [0., 0.90081219, 0.09918781],
               [0., 0.28265908, 0.71734092],
               [0., 0.42246517, 0.57753483],
               [0., 0.44953311, 0.55046689],
               [0., 0.61000357, 0.38999643],
               [0., 0.81130884, 0.18869116],
               [0., 0.13975519, 0.86024481],
               [0., 0.01916084, 0.98083916],
               [0., 0.4343895 , 0.5656105 ],
               [0., 0.53299144, 0.46700856]])
        >>> model_OTSS.Pauli_weight_statistics_OTSS_stroboscopic(n_steps = 10, blocks = True)
        array([[0., 1.        , 0.        ],
               [0., 0.90081219, 0.09918781],
               [0., 0.28265908, 0.71734092],
               [0., 0.42246517, 0.57753483],
               [0., 0.44953311, 0.55046689],
               [0., 0.61000357, 0.38999643],
               [0., 0.81130884, 0.18869116],
               [0., 0.13975519, 0.86024481],
               [0., 0.01916084, 0.98083916],
               [0., 0.4343895 , 0.5656105 ],
               [0., 0.53299144, 0.46700856]])
        """
        if self.basis_type == "QS":
            raise ValueError("The Pauli_weight_statistics_OTSS_stroboscopic method is only applicable for the explicit basis type.")

        if not isinstance(n_steps, (int, np.integer)):
            raise TypeError("The number of stroboscopic steps n_steps must be an integer.")
        if n_steps < 1:
            raise ValueError("The number of stroboscopic steps n_steps must be a positive integer.")
        
        initial_norm = np.real(np.vdot(self.initial_vector, self.initial_vector))

        if self._basis_indexed is None:
            self._basis_indexed = np.sum(self.basis[:, 1:], axis = 1)
        if self._G is None:
            self._G = csr_matrix((np.ones(self.D), (np.arange(self.D), self.basis_indexed)), shape = (self.D, self.N + 1))

        if blocks:
            H_Z_even, H_Z_odd, H_XX_even, H_XX_odd = self.Hamiltonian_explicit(blocks = True)

            if self.parity == "even":
                vector = self.initial_vector[self.mask_even]
                probability_tl = np.zeros((n_steps + 1, self.N + 1), dtype = np.float64)
                probability_tl[0] = (np.abs(vector) ** 2 @ self._G[self.mask_even]) / initial_norm
                for i in range(1, n_steps + 1):
                    vector = la.expm_multiply(-1j * H_Z_even, vector)
                    vector = la.expm_multiply(-1j * H_XX_even, vector)
                    probability_tl[i] = (np.abs(vector) ** 2 @ self._G[self.mask_even]) / initial_norm

                return probability_tl
                
            elif self.parity == "odd":
                vector = self.initial_vector[self.mask_odd]
                probability_tl = np.zeros((n_steps + 1, self.N + 1), dtype = np.float64)
                probability_tl[0] = (np.abs(vector) ** 2 @ self._G[self.mask_odd]) / initial_norm
                for i in range(1, n_steps + 1):
                    vector = la.expm_multiply(-1j * H_Z_odd, vector)
                    vector = la.expm_multiply(-1j * H_XX_odd, vector)
                    probability_tl[i] = (np.abs(vector) ** 2 @ self._G[self.mask_odd]) / initial_norm

                return probability_tl

            elif self.parity == "mixed":
                print("Warning: The initial operator has components in both the even and odd subspaces. The Pauli-weight full counting statistics will be computed in the full OTSS.")
                pass

        H_Z, H_XX = self.Hamiltonian_explicit()

        vector = self.initial_vector
        probability_tl = np.zeros((n_steps + 1, self.N + 1), dtype = np.float64)
        probability_tl[0] = (np.abs(vector) ** 2 @ self._G) / initial_norm
        for i in range(1, n_steps + 1):
            vector = la.expm_multiply(-1j * H_Z, vector)
            vector = la.expm_multiply(-1j * H_XX, vector)
            probability_tl[i] = (np.abs(vector) ** 2 @ self._G) / initial_norm
            
        return probability_tl

    def RP_spectrum(self, r_max: int) -> list:
        r"""
        Computes the RP spectrum of the truncated Floquet super-operator in the OTSS
        representation, defined in Eq. (72) of the paper, for increasing values of r =
        2, 3, ..., r_max. Here, r denotes the cutoff, i.e., the maximum Pauli weight
        kept.

        Note: Eq. (72) involves the limit N -> infinity, whereas the computation is
        performed here at finite N.

        Parameters
        ----------
        r_max: int
            Maximum value of r for which the RP spectrum is computed.

        Returns
        -------
        eigvals_list: list of np.array
            List of eigenvalues of the truncated Floquet super-operator for each value
            of r = 2, 3, ..., r_max. Each element of the list is a np.array of
            eigenvalues corresponding to a specific value of r.

        Example
        -------
        >>> model_OTSS = OpGrowthOTSS(10, 1, 1, [[2, 1]], basis_type = "explicit")
        >>> model_OTSS.RP_spectrum(r_max = 3)
        [array([ 1.00000000e+00-2.77555756e-17j, -2.02718954e-01+2.99453432e-01j, -2.02718954e-01-2.99453432e-01j,  4.98071851e-03+2.46602208e-19j,
                -4.64900413e-01+2.31299089e-17j,  3.42428519e-07+7.13050515e-18j, -1.51616280e-02+2.76413579e-02j, -1.51616280e-02-2.76413579e-02j,
                -4.82669645e-07+0.00000000e+00j,  1.00000000e+00+0.00000000e+00j]),
         array([-1.89422615e-01+3.72805540e-01j, -1.89422615e-01-3.72805540e-01j, 1.00000000e+00-7.39622599e-18j, -7.29847952e-01+1.31914202e-16j,
                -9.27911476e-02+5.19091469e-02j, -9.27911476e-02-5.19091469e-02j, 1.66293705e-01+2.58577522e-17j, -3.97788496e-01-4.96008279e-17j,
                1.30313363e-01+1.56048343e-01j,  1.30313363e-01-1.56048343e-01j,  1.82958175e-01+4.69946194e-17j, -6.94869098e-02+6.69715221e-02j,
                -6.94869098e-02-6.69715221e-02j, -2.39949853e-03+0.00000000e+00j, 9.95748204e-05+0.00000000e+00j, -4.16402202e-03+0.00000000e+00j, 
                -4.99336648e-08+0.00000000e+00j, -6.52417042e-04+0.00000000e+00j, 7.06019564e-08+0.00000000e+00j,  1.00000000e+00+0.00000000e+00j])]
        """
        if self.basis_type == "QS":
            raise ValueError("The RP_spectrum method is only applicable for the explicit basis type.")
        if not isinstance(r_max, (int, np.integer)):
            raise TypeError("r_max must be an integer.")
        if r_max < 2:
            raise ValueError("r_max must be at least 2.")
        if r_max > self.N:
            raise ValueError("r_max cannot exceed N.")
        
        if self._basis_indexed is None:
            self._basis_indexed = np.sum(self.basis[:, 1:], axis = 1)
        operator_supports = [np.where(self.basis_indexed == i)[0] for i in range(r_max + 1)]
        support_r_idx = np.concatenate(operator_supports)

        H_Z, H_XX = self.Hamiltonian_explicit()
        results = Parallel(n_jobs = -1)(delayed(stroboscopic_evolution_vector)(self.D, i, H_Z, H_XX) for i in support_r_idx)
        evolved_basis = np.array(results)

        eigvals_list = []
        for r in range(2, r_max + 1):
            projected_idx = np.concatenate(operator_supports[: r + 1])
            projected_mat = evolved_basis[projected_idx][: , projected_idx]
            eigvals = np.linalg.eigvals(projected_mat)
            eigvals_list.append(eigvals)

        return eigvals_list

    def conserved_super_operators(self) -> tuple:
        r"""
        Constructs the conserved super-operators in the OTSS, see Eqs. (48), (49a) and
        (49b) of the paper. It also constructs the super-operators |O>> -> |S^3 O>> and
        |O>> -> |O S^3>>, whose super-boson expressions are given in Eqs. (G10) and
        (G11) respectively. In terms of the super-operators \hat{S}^3_\pm |O>> = |O S^3
        \pm S^3 O>>, defined as in Eq. (42) with X = S^3, they are equal to (\hat{S}^3_+
        - \hat{S}^3_-) / 2 and (\hat{S}^3_+ + \hat{S}^3_-) / 2 respectively. One
        verifies that \hat{N}, \hat{\bm{S}}^2_+ and \hat{H}_+ commute with the
        super-Hamiltonian (generated by the Hamiltonian_explicit (H = H_Z + H_XX) or
        Hamiltonian_QS methods) and are thus conserved by the dynamics. This is not true
        for the two super-operators built from S^3 (unless J = 0). For non-integrable
        (kicked) dynamics at stroboscopic times, the \hat{H}_+ super-operator
        (H_plus_op_array) does not commute with the Floquet super-operator (which must
        be constructed explicitly using the outputs of the Hamiltonian_explicit method),
        and is thus not conserved by the dynamics.

        Returns
        -------
        N_op_array: np.ndarray (of shape (self.D, self.D))
            Dense matrix representation of the \hat{N} super-operator in the OTSS.

        S2_op_array: np.ndarray (of shape (self.D, self.D))
            Dense matrix representation of the \hat{\bm{S}}^2_+ super-operator in the
            OTSS.

        H_plus_op_array: np.ndarray (of shape (self.D, self.D))
            Dense matrix representation of the \hat{H}_+ super-operator in the OTSS.

        S3_left_op_array: np.ndarray (of shape (self.D, self.D))
            Dense matrix representation of the (\hat{S}^3_+ - \hat{S}^3_-) / 2
            super-operator in the OTSS.

        S3_right_op_array: np.ndarray (of shape (self.D, self.D))
            Dense matrix representation of the (\hat{S}^3_+ + \hat{S}^3_-) / 2
            super-operator in the OTSS.

        Example
        -------
        >>> model_OTSS = OpGrowthOTSS(1, 1, 1, [[2, 1]], basis_type = "QS")
        >>> model_OTSS.conserved_super_operators()[2]
        array([[-2.+0.j,  0.+0.j,  0.+0.j, -2.+0.j],
               [ 0.+0.j, -2.+0.j,  0.+0.j,  0.+0.j],
               [ 0.+0.j,  0.+0.j, -2.+0.j,  0.+0.j],
               [-2.+0.j,  0.+0.j,  0.+0.j, -2.+0.j]])
        """
        if self.basis_type == "explicit":
            raise ValueError("The conserved_super_operators method is only applicable for the QS basis type.")

        static_N = [["+-", [[1, 0, 0]]], ["+-", [[1, 1, 1]]], ["+-", [[1, 2, 2]]], ["+-", [[1, 3, 3]]]]
        static_S2P = [["--++", [[1 / 2, 0, 0, 1, 1]]], ["--++", [[1 / 2, 0, 0, 2, 2]]], ["--++", [[1 / 2, 0, 0, 3, 3]]], ["++--", [[1 / 2, 0, 0, 1, 1]]], ["++--", [[1 / 2, 0, 0, 2, 2]]], ["++--", [[1 / 2, 0, 0, 3, 3]]], 
                      ["--++", [[- 1 / 2, 1, 1, 2, 2]]], ["--++", [[- 1 / 2, 1, 1, 3, 3]]], ["--++", [[- 1 / 2, 2, 2, 3, 3]]], ["++--", [[- 1 / 2, 1, 1, 2, 2]]], ["++--", [[- 1 / 2, 1, 1, 3, 3]]], ["++--", [[- 1 / 2, 2, 2, 3, 3]]], 
                      ["+-+-", [[1., 0, 0, 1, 1]]], ["+-+-", [[1., 0, 0, 2, 2]]], ["+-+-", [[1., 0, 0, 3, 3]]], ["+-+-", [[1., 1, 1, 2, 2]]], ["+-+-", [[1., 1, 1, 3, 3]]], ["+-+-", [[1., 2, 2, 3, 3]]],
                      ["+-", [[3 / 2, 0, 0]]], ["+-", [[3 / 2, 1, 1]]], ["+-", [[3 / 2, 2, 2]]], ["+-", [[3 / 2, 3, 3]]]]
        static_HP = [["--++", [[- 2 * self.J, 0, 0, 1, 1]]], ["++--", [[-  2 * self.J, 0, 0, 1, 1]]], ["--++", [[2 * self.J, 2, 2, 3, 3]]], ["++--", [[ 2 * self.J, 2, 2, 3, 3]]],
                    ["+-+-", [[- 4 * self.J, 0, 0, 1, 1]]], ["+-+-", [[- 4 * self.J, 2, 2, 3, 3]]], ["+-", [[- 2. * self.h, 0, 3]]], ["-+", [[- 2 * self.h, 0, 3]]],
                    ["+-", [[- 2 * self.J, 0, 0]]], ["+-", [[- 2 * self.J, 1, 1]]], ["+-", [[- 2 * self.J, 2, 2]]], ["+-", [[- 2 * self.J, 3, 3]]]]
        static_S3P = [["-+", [[1 / 2, 0, 3]]], ["+-", [[1 / 2, 0, 3]]], ["-+", [[1j / 2, 1, 2]]], ["+-", [[-1j / 2, 1, 2]]]]
        static_S3M = [["-+", [[1 / 2, 0, 3]]], ["+-", [[1 / 2, 0, 3]]], ["-+", [[-1j / 2, 1, 2]]], ["+-", [[1j / 2, 1, 2]]]]

        N_op = hamiltonian(static_N, [], dtype = np.complex128, basis = self.basis, check_symm = False, check_herm = False, check_pcon = False)
        S2_op = hamiltonian(static_S2P, [], dtype = np.complex128, basis = self.basis, check_symm = False, check_herm = False, check_pcon = False)
        HP_op = hamiltonian(static_HP, [], dtype = np.complex128, basis = self.basis, check_symm = False, check_herm = False, check_pcon = False)
        S3P_op = hamiltonian(static_S3P, [], dtype = np.complex128, basis = self.basis, check_symm = False, check_herm = False, check_pcon = False)
        S3M_op = hamiltonian(static_S3M, [], dtype = np.complex128, basis = self.basis, check_symm = False, check_herm = False, check_pcon = False)

        N_op_array = N_op.toarray()
        S2_op_array = S2_op.toarray()
        H_plus_op_array = HP_op.toarray()
        S3_left_op_array = S3P_op.toarray()
        S3_right_op_array = S3M_op.toarray()

        return N_op_array, S2_op_array, H_plus_op_array, S3_left_op_array, S3_right_op_array

    def multiplicity(self, S: float, N_other: int | None = None) -> int:
        r"""
        Computes the multiplicity of a spin-S irreducible representation of SU(2)
        contained in the sector with quantum number S, see Eq. (11) of the paper.

        Parameters
        ----------
        S: float
            Spin quantum number, which can be a non-negative integer or half-integer.

        N_other: int, optional
            Total number of spins. Defaults to self.N. Used in the g function below.

        Returns
        -------
        m: int
            Multiplicity of the spin-S irreducible representation of SU(2) in the sector
            with quantum number S.

        Example
        -------
        >>> model_OTSS = OpGrowthOTSS(10, 1, 1, [[2, 1]], basis_type = "QS")
        >>> model_OTSS.multiplicity(2)
        75
        """
        N = self.N if N_other is None else N_other

        if S < 0 or not np.isclose(2 * S, round(2 * S)):
            raise ValueError("S must be a non-negative integer or half-integer.")
        if not np.isclose(N / 2 - S, round(N / 2 - S)):
            raise ValueError("S must be an integer for even N and a half-integer for odd N.")
    
        k1 = int(N / 2 - S)
        k2 = int(N / 2 - S - 1)

        term1 = comb(N, k1) if 0 <= k1 <= N else 0
        term2 = comb(N, k2) if 0 <= k2 <= N else 0
        m = term1 - term2

        return m

    def formulas_spin_probability(self) -> tuple:
        r"""
        Returns the spin probability distribution of operators (see Eq. (39) in the
        paper) for the following classes of operators:

            - X, Y and Z (Eq. (40a))
            - XX, YY and ZZ (Eq. (40b))
            - XY, XZ and YZ (not computed in the paper)
            - XXYZ, XYYZ and XYZZ (not computed in the paper)
        
        For the first and second classes of operators, the formulas are analytical. For
        the third and fourth classes of operators, the formulas are numerical and
        obtained using Eq. (39). The analytical formulas are valid for even values of N.

        Returns
        -------
        analytical_class_I: numpy.ndarray (of shape (int(N/2) + 1,))
            Analytical formula for the spin probability distribution of the operators X,
            Y and Z.

        analytical_class_II: numpy.ndarray (of shape (int(N/2) + 1,))
            Analytical formula for the spin probability distribution of the operators
            XX, YY and ZZ.

        numerical_class_III: numpy.ndarray (of shape (int(N/2) + 1,))
            Numerical evaluation of the spin probability distribution of the operators
            XY, XZ and YZ.

        numerical_class_IV: numpy.ndarray (of shape (int(N/2) + 1,))
            Numerical evaluation of the spin probability distribution of the operators
            XXYZ, XYYZ and XYZZ.

        Example
        -------
        >>> model_OTSS = OpGrowthOTSS(10, 1, 1, [[2, 1]], basis_type = "explicit")
        >>> model_OTSS.formulas_spin_probability()
        (array([0., 0.0703125, 0.29296875, 0.3828125 , 0.2109375 ,0.04296875]),
         array([0.02278646, 0.08398438, 0.09928385, 0.3030599 , 0.36269531, 0.1281901]),
         array([0., 0.0078125, 0.13671875, 0.3828125, 0.3609375, 0.11171875]),
         array([0., 0.00446429, 0.04464286, 0.140625, 0.42723214, 0.38303571]))
        """
        if self.N % 2 == 1:
            raise ValueError("The formulas_spin_probability method is only applicable for even N.")

        analytical_class_I = np.asarray([(4 * self.multiplicity(S) * S * (S + 1) * (2 * S + 1) / 3) / (self.N * (2 ** self.N)) for S in range(int(self.N / 2 + 1))])
        analytical_class_II = np.asarray([(self.multiplicity(S) / (2 ** self.N)) * (self.N / (self.N - 1)) * 0.5 * (
                          (16.0 / self.N ** 2) * ((1.0 / 15.0) * S * (S + 1) * (2 * S + 1) * (3 * S**2 + 3 * S - 1))
                        -(8.0 / self.N) * ((1.0 / 3.0) * S * (S + 1) * (2 * S + 1)) + (2 * S + 1)) for S in range(int(self.N / 2 + 1))])

        numerical_class_III = np.zeros_like(analytical_class_I)
        numerical_class_IV = np.zeros_like(analytical_class_I)
        for S in range(int(self.N / 2 + 1)):
            Sx, Sy, Sz = spin_operators(S)
            Op_III = 4 * Sx @ Sy - 2j * Sz
            Op_IV = (8 * Sx @ Sx @ Sy @ Sz - 4j * Sx @ Sx @ Sx - 8j * Sx @ Sz @ Sz + 8j * Sx @ Sy @ Sy + 2 * (6 - self.N) * Sy @ Sz + 1j * (self.N - 6) * Sx)
            numerical_class_III[S] = np.real((self.multiplicity(S) / (2 ** self.N)) * np.trace(Op_III @ Op_III))
            numerical_class_IV[S] = np.real((self.multiplicity(S) / (2 ** self.N)) * np.trace(Op_IV @ Op_IV))

        numerical_class_III /= np.sum(numerical_class_III)
        numerical_class_IV /= np.sum(numerical_class_IV)

        return analytical_class_I, analytical_class_II, numerical_class_III, numerical_class_IV

    def approximation(self, list_operator: list) -> np.ndarray:
        r"""
        Computes the approximation of the spin probability distribution of operators for
        a given operator (encoded as a list) using the Hermite-polynomial approximation
        of the |N>> states. The approximation is valid for even N. The operator is
        encoded by the list or array [N1, N2, N3] with N0 = N - N1 - N2 - N3.

        Parameters
        ----------
        list_operator: list or np.array (of shape (3,))
            List or array encoding the operator in the form [N1, N2, N3].

        Returns
        -------
        approximation_list: numpy.ndarray (of shape (int(N/2) + 1,))
            Approximation of the spin probability distribution of the operator.

        Example
        -------
        >>> model_OTSS = OpGrowthOTSS(50, 1, 1, [[2, 1]], basis_type = "QS")
        >>> model_OTSS.approximation([3, 0, 0])
        array([0.00000000e+00, 2.72735907e-03, 1.70245170e-02, 4.26413319e-02, 6.28490011e-02, 6.19384340e-02, 4.59016448e-02, 3.85549361e-02,
               5.66766890e-02, 9.28669289e-02, 1.23363108e-01, 1.29328057e-01, 1.09589998e-01, 7.66833158e-02, 4.49222935e-02, 2.21962812e-02,
               9.27281556e-03, 3.26932007e-03, 9.66991089e-04, 2.37419508e-04, 4.76022566e-05, 7.60428283e-06, 9.31924155e-07, 8.23533329e-08,
               4.67492955e-09, 1.28106494e-10])
        """
        if self.N % 2 == 1:
            raise ValueError("The approximation method is only applicable for even N.")

        if not isinstance(list_operator, (list, np.ndarray)):
            raise TypeError("The list_operator parameter must be a list or numpy array.")
        if len(list_operator) != 3:
            raise ValueError("The list_operator parameter must have exactly three elements corresponding to [N1, N2, N3].")
        if any(not isinstance(x, (int, np.integer)) for x in list_operator):
            raise TypeError("All elements of list_operator must be integers.")
        list_operator = np.array(list_operator, dtype = np.int64)

        def chi(n, X):
            r"""
            Constructs the Hermite polynomial of order n evaluated at the matrix X using
            the Hermite polynomial definition.

            Note: The convention for the Hermite polynomials corresponds to neither the
            physicist's nor the probabilist's Hermite polynomial. The convention is
            defined in the paper https://doi.org/10.1103/PhysRevB.108.054301.

            Parameters
            ----------
            n: int
                Order of the Hermite polynomial.

            X: np.ndarray
                Matrix at which the Hermite polynomial is evaluated.

            Returns
            -------
            H_n_final: np.ndarray
                Matrix representation of the Hermite polynomial of order n evaluated at
                X, normalized by sqrt(n!).

            Example
            -------
            >>> X = np.array([[0. +0.j, 0.5+0.j], [0.5+0.j, 0. +0.j]])
            >>> chi(4, X)
            array([[-0.40824829+0.j,  0.        +0.j],
                   [ 0.        +0.j, -0.40824829+0.j]])
            """
            dim = X.shape[0]
            I = np.eye(dim, dtype = X.dtype)

            if n == 0: # He_0(2X) = 1
                return I 

            H_nm1 = I
            H_n = 2 * X # He_1(2X) = 2X

            if n == 1:
                return H_n

            for k in range(1, n): # Hermite recursion: He_{k+1}(2X) = 2X He_k(2X) - k He_{k-1}(2X)
                H_np1 = (2 * X) @ H_n - k * H_nm1
                H_nm1, H_n = H_n, H_np1

            H_n_final = H_n / np.sqrt(factorial(n, exact = False))

            return H_n_final

        approximation_list = np.zeros(int(self.N / 2 + 1), dtype = np.float64)
        for S in range(int(self.N / 2 + 1)):
            operator = np.eye(2 * S + 1, dtype = np.float64)
            for i, op in enumerate(list_operator):    
                operator = operator @ chi(op, spin_operators(S)[i] / np.sqrt(self.N))
            approximation_list[S] = np.real(self.multiplicity(S) / (2 ** self.N) * np.trace(operator.conj().T @ operator))

        return approximation_list

    def g(self, S: float, k: int) -> Fraction:
        r"""
        Computes g_k(S) defined in Eq. (60) of the paper, i.e., the probability,
        averaged over random operators in the spin-S sector, that a Pauli string drawn
        from it carries the identity on k given sites. It is used to compute the
        spin-resolved ergodic distribution p^{S,max}(w) (see p_S_max below). The
        calculation is carried out in exact rational arithmetic (fractions.Fraction):
        g_k(S) enters the alternating inclusion-exclusion sum in p_S_max, whose terms
        involve very large binomial coefficients that nearly cancel. Floating-point
        arithmetic would lose accuracy in this cancellation for large N, whereas exact
        fractions keep the result exact.

        Parameters
        ----------
        S: float
            Spin quantum number, which can be a non-negative integer or half-integer.

        k: int
            Number of fixed sites on which the Pauli string acts as the identity (0 <= k
            <= N).

        Returns
        -------
        g_k_S: Fraction
            Value of the g_k(S) function for the given S and k.

        Example
        -------
        >>> model_OTSS = OpGrowthOTSS(10, 1, 1, [[2, 1]], basis_type = "explicit")
        >>> model_OTSS.g(2, 3)
        Fraction(13, 160)
        >>> model_OTSS = OpGrowthOTSS(11, 1, 1, [[2, 1]], basis_type = "explicit")
        >>> model_OTSS.g(5.5, 2)
        Fraction(1, 12)
        """
        def C(n: int, r: int) -> int:                 
            r"""     
            Function that returns the binomial coefficient C(n, r) = n! / (r! * (n -
            r)!) if 0 <= r <= n, and returns 0 otherwise. math.comb raises a ValueError
            for negative r, which occurs in the telescoped sum below. Returning 0 there
            is the correct convention.

            Parameters
            ----------
            n: int
                Total number of items.

            r: int
                Number of items to choose.

            Returns
            -------
            C_n_r: int
                Binomial coefficient C(n, r) if 0 <= r <= n, otherwise 0.

            Example
            -------
            >>> C(5, 2)
            10
            """
            C_n_r = comb(n, r) if 0 <= r <= n else 0

            return C_n_r

        if not isinstance(k, (int, np.integer)) or not 0 <= k <= self.N:
            raise ValueError(f"k must be an integer with 0 <= k <= N = {self.N}.")

        two_S = round(2 * S)
        mS = self.multiplicity(S)
        if mS == 0:
            raise ValueError("Sector S is empty for this N.")
        n = self.N - k
        g_k_S = Fraction(0)

        for two_T in range((k % 2), k + 1, 2):
            mT = self.multiplicity(two_T / 2, N_other = k)
            if mT == 0:
                continue
            lo = abs(two_S - two_T)
            hi = two_S + two_T
            J_sum = C(n, (n - lo) // 2) - C(n, (n - hi) // 2 - 1) 
            if J_sum:
                g_k_S += Fraction(mT * mT * J_sum, two_T + 1)

        g_k_S /= ((2 ** k) * mS)

        return g_k_S

    def p_S_max(self, S: float, exact: bool = False) -> np.ndarray:
        r"""
        Returns the spin-resolved ergodic distribution p^{S,max}(w), w = 0, ..., N,
        defined in Eq. (59) of the paper and derived in Appendix J, obtained by
        uniformly averaging over operators belonging to the spin-S sector. The
        alternating sum is evaluated in exact rational arithmetic (see g function above)
        and converted to floats only at the end (if exact is set to False), so the
        result is exact up to that final conversion. In particular, sum_w p^{S,max}(w) =
        1 exactly when exact = True.

        Parameters
        ----------
        S: float
            Spin quantum number, which can be a non-negative integer or half-integer.

        exact: bool, optional
            If True, returns the exact values as fractions.Fraction objects (array of
            dtype object). If False (default), returns them as floats.

        Returns
        -------
        p_S: numpy.ndarray (of shape (N + 1,))
            Array containing the values of p^{S,max}(w) for w = 0, ..., N, either as
            fractions or floats depending on the exact parameter.

        Example
        -------
        >>> model_OTSS = OpGrowthOTSS(10, 1, 1, [[2, 1]], basis_type = "explicit")
        >>> model_OTSS.p_S_max(2, exact = True)
        array([Fraction(15, 1024), Fraction(9, 256), Fraction(29, 1024), Fraction(5, 128), Fraction(31, 512), Fraction(3, 64), Fraction(197, 2560), Fraction(63, 640), Fraction(399, 5120), 
        Fraction(231, 1280), Fraction(1749, 5120)], dtype=object)
        >>> model_OTSS.p_S_max(2, exact = False)
        array([0.01464844, 0.03515625, 0.02832031, 0.0390625 , 0.06054688, 0.046875  , 0.07695312, 0.0984375 , 0.07792969, 0.18046875, 0.34160156])
        """
        gk = [self.g(S, k) for k in range(self.N + 1)]

        p_S = np.zeros(self.N + 1, dtype = object if exact else float)
        for w in range(self.N + 1):
            s = sum((-1) ** j * comb(w, j) * gk[self.N - w + j] for j in range(w + 1))
            p_S[w] = comb(self.N, w) * s

        return p_S

    def p_O_max(self, p_O_S: np.ndarray) -> np.ndarray:
        r"""
        Computes the refined ergodic prediction for the Pauli-weight distribution of an
        operator O, p^{O,max}(w), defined in Eq. (61) of the paper, i.e., the
        spin-resolved ergodic distributions p^{S,max}(w) averaged over the spin sectors
        with weights given by the spin distribution p_O(S) of the operator [Eq. (38)].

        Note: formulas_spin_probability only covers a few operator classes. For other
        operators, p_O(S) can be obtained with the approximation method (which is only
        approximately normalized, so the result will sum to 1 only up to the same
        accuracy), or by extending formulas_spin_probability. For odd N, p_O(S) must be
        supplied by other means, since both of these methods require even N.

        Parameters
        ----------
        p_O_S: array_like (one entry per spin sector)
            Spin probability distribution p_O(S), ordered by increasing S, i.e., S = 0,
            1, ..., N/2 (even N) or S = 1/2, 3/2, ..., N/2 (odd N). Can be taken, e.g.,
            from formulas_spin_probability() or approximation().

        Returns
        -------
        p_O_max_result: np.ndarray (of shape (N + 1,))
            Array containing the values of p^{O,max}(w) for w = 0, ..., N.

        Example
        -------
        >>> model_OTSS = OpGrowthOTSS(10, 1, 1, [[2, 1]], basis_type = "explicit")
        >>> formulas_spin_probability_list = model_OTSS.formulas_spin_probability()[0]  # Example: using the analytical formula for X, Y, Z operators
        >>> model_OTSS.p_O_max(formulas_spin_probability_list)
        array([0.00843048, 0.02261353, 0.03243256, 0.04174805, 0.05158997, 0.06280518, 0.07658386, 0.09521484, 0.12467194, 0.19558716, 0.28832245])
        """
        p_O_S = np.asarray(p_O_S, dtype = float)
        p_S_max = np.array([self.p_S_max(two_S / 2) for two_S in range(self.N % 2, self.N + 1, 2)])

        if p_O_S.shape[0] != p_S_max.shape[0]:
            raise ValueError(f"p_O_S must have {p_S_max.shape[0]} entries (one per spin sector).")

        p_O_max_result = p_O_S @ p_S_max

        return p_O_max_result

    def S_star(self) -> float:
        r"""
        Computes S^*(N), defined in Eq. (A5) of the paper, for a positive integer N.

        Note: math.lgamma(x) returns ln Γ(x)

        Returns
        -------
        S_star_value: float    
            S^*(N) value for the given N.

        Example
        -------
        >>> model_OTSS = OpGrowthOTSS(10, 1, 1, [[2, 1]], basis_type = "explicit")
        >>> model_OTSS.S_star()
        np.float64(2.083984374999999)
        """
        if self.N % 2 == 0:
            ratio = math.exp(math.lgamma((1 + self.N) / 2) - math.lgamma(1 + self.N / 2))
            S_star_value = - 0.5 + (1 + 2 * self.N) / (2 * np.sqrt(np.pi)) * ratio

            return S_star_value
        
        else:
            ratio = math.exp(math.lgamma(1 + self.N / 2) - math.lgamma((1 + self.N) / 2))
            S_star_value = - 0.5 + 2 / np.sqrt(np.pi) * ratio

            return S_star_value

    def eigenoperators(self, epsilon: float) -> np.ndarray:
        r"""
        Constructs the eigenoperators |E^S_{M M'}>> of the super-Hamiltonian in the
        OTSS, see Eq. (34) of the paper. The eigenoperators are constructed in the even
        or odd subspace, depending on the parity of the initial operator, or in the full
        OTSS if the parity is mixed. They are later used to compute the infinite-time
        average of the Pauli-weight full counting statistics, see Sec. IV.D of the
        paper. For that purpose, identifying the S, M and M' quantum numbers of the
        eigenoperators is not necessary.

        Parameters
        ----------
        epsilon: float
            Threshold for identifying zero eigenvalues of the super-Hamiltonian in the
            even subspace (or when the parity is mixed). Eigenvalues with absolute value
            less than epsilon are considered to be zero.

        Returns
        -------
        eigenvectors: np.ndarray (of shape (D_block, D_block))
            Matrix whose columns are the eigenoperators of the super-Hamiltonian in the
            specified parity subspace (if any). D_block is the dimension of the
            specified parity subspace. For even or mixed parity, the zero-energy
            eigenoperators are placed first in the returned array.

        Example
        -------
        >>> model_OTSS = OpGrowthOTSS(2, 1, 1, [[2, 1], [3, 1]], basis_type = "explicit")
        >>> model_OTSS.eigenoperators(epsilon = 1e-10).shape
        (10, 10)
        """
        if self.basis_type == "QS":
            raise ValueError("The eigenoperators method is only applicable for the explicit basis type.")
        if not isinstance(epsilon, (float, np.floating)):
            raise TypeError("epsilon must be a float.")
        if epsilon < 0:
            raise ValueError("epsilon must be non-negative.")

        H_Z_even, H_Z_odd, H_XX_even, H_XX_odd = self.Hamiltonian_explicit(blocks = True)

        if self.parity == "even":
            H_even = (H_Z_even + H_XX_even).toarray()
            E, v = np.linalg.eigh(H_even)

            mask_zero = np.abs(E) < epsilon
            if np.sum(mask_zero) != (self.N + 2) ** 2 // 4:
                raise ValueError("The number of zero eigenvalues does not match the expected value. Try changing the epsilon parameter.")
            eigenvectors_even_zero = v[:, mask_zero]
            eigenvectors_even = v[:, ~mask_zero]
            eigenvectors = np.concatenate((eigenvectors_even_zero, eigenvectors_even), axis = 1)

        if self.parity == "odd":    
            H_odd = (H_Z_odd + H_XX_odd).toarray()
            E, eigenvectors = np.linalg.eigh(H_odd)

        if self.parity == "mixed":
            H_Z, H_XX = self.Hamiltonian_explicit()
            H = (H_Z + H_XX).toarray()
            E, v = np.linalg.eigh(H)

            mask_zero = np.abs(E) < epsilon
            if np.sum(mask_zero) != (self.N + 2) ** 2 // 4:
                raise ValueError("The number of zero eigenvalues does not match the expected value. Try changing the epsilon parameter.")
            eigenvectors_zero = v[:, mask_zero]
            eigenvectors_others = v[:, ~mask_zero]
            eigenvectors = np.concatenate((eigenvectors_zero, eigenvectors_others), axis = 1)

        return eigenvectors

    def Pauli_weight_statistics_OTSS_LTA(self, initial_operator_idx: list) -> tuple:
        r"""
        Computes the conserved and non-conserved components of the long-time-averaged
        (LTA) Pauli-weight full counting statistics, see Eq. (67) of the paper, for
        time-independent (Hamiltonian) dynamics for a list of initial operators
        specified by their indices in the basis. The formula is evaluated using the
        eigenoperators of the super-Hamiltonian in the even or odd subspace. Since the
        eigenoperators do not depend on the initial operator, they are computed once and
        for all and used for all initial operators.

        Note 1: It is assumed that all the initial operators in initial_operator_idx
        have the same parity, either even or odd. If they do not, a ValueError is
        raised. Note 2: The object on which this method is called must have the same
        parity as the list of initial operators, otherwise a ValueError is raised.

        Parameters
        ----------
        initial_operator_idx: list of int
            List of indices of the initial operators for which the long-time-averaged
            Pauli-weight full counting statistics is computed. Each index corresponds to
            a basis element in the explicit basis.

        Returns
        -------
        probability_non_cons: np.ndarray (of shape (len(initial_operator_idx), N + 1))
            Array containing the non-conserved component of the long-time-averaged
            Pauli-weight full counting statistics for each initial operator. Each row
            corresponds to an initial operator, and each column corresponds to a Pauli
            weight.

        probability_cons: np.ndarray (of shape (len(initial_operator_idx), N + 1))
            Array containing the conserved component of the long-time-averaged
            Pauli-weight full counting statistics for each initial operator. Each row
            corresponds to an initial operator, and each column corresponds to a Pauli
            weight. Is strictly zero for Ising-odd operators.

        Example
        -------
        >>> model_OTSS = OpGrowthOTSS(10, 1, 1, [[1, 1]], basis_type = "explicit")
        >>> initial_operator_odd = [1, 2, 6]
        >>> model_OTSS.Pauli_weight_statistics_OTSS_LTA(initial_operator_odd)
        (array([[0., 0.07747496, 0.00513901, 0.07865235, 0.01366074, 0.08326806, 0.03212485, 0.09589105, 0.07945768, 0.16471359, 0.36961772],
                [0., 0.03574644, 0.03268393, 0.05346962, 0.0436854, 0.07603719, 0.05966436, 0.11217045, 0.10117334, 0.22257631, 0.26279296],
                [0., 0.02008058, 0.03636903, 0.04850068, 0.04772397, 0.07413912, 0.06362156, 0.11972251, 0.11223957, 0.23755712, 0.24004587]]),
         array([[0., 0., 0., 0., 0., 0., 0., 0., 0., 0., 0.],
                [0., 0., 0., 0., 0., 0., 0., 0., 0., 0., 0.],
                [0., 0., 0., 0., 0., 0., 0., 0., 0., 0., 0.]]))
        """
        if self.basis_type == "QS":
            raise ValueError("The Pauli_weight_statistics_OTSS_LTA method is only applicable for the explicit basis type.")
        
        parity_list = np.sum(self.basis[:, 1 : 3], axis = 1) # Compute the parity of each basis state, as the method Hamiltonian_explicit() where it is usually constructed is not called here.
        mask_even = parity_list % 2 == 0
        mask_odd = parity_list % 2 == 1
        self._mask_even = mask_even
        self._mask_odd = mask_odd

        objects_array = [OpGrowthOTSS(self.N, self.h, self.J, [[idx, 1]], basis_type="explicit") for idx in initial_operator_idx]
        parity_array = np.array([obj.parity for obj in objects_array], dtype = str)
        if not np.all(parity_array == parity_array[0]):
            raise ValueError("All initial operators must have the same parity, either 'even' or 'odd'.")
        if parity_array[0] == "mixed":
            raise ValueError("Mixed parity is not handled here.")
        if np.all(parity_array == "even"):
            local_parity = "even"
        else:
            local_parity = "odd"

        if self.parity != local_parity:
            raise ValueError(f"The parity of the initial operators ({local_parity}) does not match the parity of the model ({self.parity}).")

        mask = mask_even if local_parity == "even" else mask_odd
        E_list = self.eigenoperators(epsilon = 1e-10)
        if E_list.shape[0] != np.count_nonzero(mask):
            raise ValueError("The eigenoperators do not match the size of the selected parity subspace.")
        n_zero = (self.N + 2) ** 2 // 4 if local_parity == "even" else 0
        E_abs2 = np.abs(E_list[:, n_zero:]) ** 2

        w_idx = np.sum(self.basis[mask, 1:], axis = 1) # w_idx and G do not depend on the initial operator, so they are computed once and for all.
        G = np.zeros((len(self.initial_vector[mask]), self.N + 1))
        G[np.arange(len(w_idx)), w_idx] = 1

        probability_non_cons = np.zeros((len(objects_array), self.N + 1))
        probability_cons = np.zeros((len(objects_array), self.N + 1))

        for i, obj in enumerate(objects_array):
            O = obj.initial_vector[mask]
            O = O / np.linalg.norm(O)

            c = E_list.conj().T @ O 

            probability_non_cons[i] = (E_abs2 @ np.abs(c[n_zero:]) ** 2) @ G
            probability_cons[i] = np.abs(E_list[:, :n_zero] @ c[:n_zero]) ** 2 @ G

            if not np.isclose(np.sum(probability_non_cons[i] + probability_cons[i]), 1):
                raise ValueError("The probabilities do not sum to 1. Check the initial operator and the eigenoperators.")

        return probability_non_cons, probability_cons

    def Pauli_weight_statistics_OTSS_stroboscopic_LTA(self, initial_operator_idx: list) -> tuple:
        r"""
        Computes the conserved and non-conserved components of the long-time-averaged
        (LTA) Pauli-weight full counting statistics, see Eq. (67) of the paper, for the
        non-integrable (kicked) dynamics at stroboscopic times for a list of initial
        operators specified by their indices in the basis. The formula is evaluated
        using the eigenoperators of the Floquet super-operator obtained using an
        efficient exponentiation and Schur decomposition in the even or odd subspace.
        Since the eigenoperators do not depend on the initial operator, they are
        computed once and for all and used for all initial operators.

        The notes of the method Pauli_weight_statistics_OTSS_LTA apply here as well.

        Parameters
        ----------
        initial_operator_idx: list of int
            List of indices of the initial operators for which the long-time-averaged
            Pauli-weight full counting statistics is computed. Each index corresponds to
            a basis element in the explicit basis.

        Returns
        -------
        probability_non_cons: np.ndarray (of shape (len(initial_operator_idx), N + 1))
            Array containing the non-conserved component of the long-time-averaged
            Pauli-weight full counting statistics for each initial operator. Each row
            corresponds to an initial operator, and each column corresponds to a Pauli
            weight.

        probability_cons: np.ndarray (of shape (len(initial_operator_idx), N + 1))
            Array containing the conserved component of the long-time-averaged
            Pauli-weight full counting statistics for each initial operator. Each row
            corresponds to an initial operator, and each column corresponds to a Pauli
            weight. Is strictly zero for Ising-odd operators.
        
        Example
        -------
        >>> model_OTSS = OpGrowthOTSS(10, 1, 1, [[1, 1]], basis_type = "explicit")
        >>> initial_operator_odd = [1, 2, 6]
        >>> model_OTSS.Pauli_weight_statistics_OTSS_stroboscopic_LTA(initial_operator_odd)
        (array([[0., 0.04345464, 0.02080699, 0.05354025, 0.04024886, 0.07537502, 0.0652859 , 0.11293181, 0.10699572, 0.21469827, 0.26666254],
                [0., 0.04101533, 0.01977412, 0.05045679, 0.03937112, 0.07658129, 0.06652299, 0.11475186, 0.10916946, 0.21719473, 0.2651623],
                [0., 0.02086655, 0.03186719, 0.04618634, 0.04718974, 0.07355108, 0.06479811, 0.11842457, 0.11957466, 0.24097146, 0.23657029]]),
         array([[0., 0., 0., 0., 0., 0., 0., 0., 0., 0., 0.], 
                [0., 0., 0., 0., 0., 0., 0., 0., 0., 0., 0.], 
                [0., 0., 0., 0., 0., 0., 0., 0., 0., 0., 0.]]))
        """
        if self.basis_type == "QS":
            raise ValueError("The Pauli_weight_statistics_OTSS_stroboscopic_LTA method is only applicable for the explicit basis type.")
        
        parity_list = np.sum(self.basis[:, 1 : 3], axis = 1) # Compute the parity of each basis state, as the method Hamiltonian_explicit() where it is usually constructed is not called here.
        mask_even = parity_list % 2 == 0
        mask_odd = parity_list % 2 == 1
        self._mask_even = mask_even
        self._mask_odd = mask_odd

        objects_array = [OpGrowthOTSS(self.N, self.h, self.J, [[idx, 1]], basis_type = "explicit") for idx in initial_operator_idx]
        parity_array = np.array([obj.parity for obj in objects_array], dtype = str)
        if not np.all(parity_array == parity_array[0]):
            raise ValueError("All initial operators must have the same parity, either 'even' or 'odd'.")
        if parity_array[0] == "mixed":
            raise ValueError("Mixed parity is not handled here.")
        if np.all(parity_array == "even"):
            local_parity = "even"
        else:
            local_parity = "odd"

        if self.parity != local_parity:
            raise ValueError(f"The parity of the initial operators ({local_parity}) does not match the parity of the model ({self.parity}).")

        H_Z_even, H_Z_odd, H_XX_even, H_XX_odd = self.Hamiltonian_explicit(blocks = True)

        if local_parity == "even":
            H_Z, H_XX = H_Z_even, H_XX_even
            mask = self._mask_even
        else:
            H_Z, H_XX = H_Z_odd, H_XX_odd
            mask = self._mask_odd

        def blockwise_expm(H):
            r"""
            This function computes exp(-iH) for a sparse Hermitian H, computed on its
            connected blocks. In our application, it takes advantage of the fact that
            H_Z only moves super-bosons between modes 1 and 2, and as such conserves
            N_0, N_3 and N_1 + N_2. Similarly, H_XX conserves N_0 + N_1 and N_2 + N_3.
            In other words, this function uses the fact that H never connects certain
            groups of basis states, finds these blocks automatically, and expm is then
            applied to each small dense block. 

            Note: H must be exactly sparse; spurious tiny nonzero entries would merge
            blocks and reduce the efficiency (the result remains correct).

            Parameters
            ----------
            H: scipy.sparse.csr_matrix
                Sparse Hermitian matrix representing the Hamiltonian (e.g., a parity
                block of the super-operator generating one step of the Floquet
                evolution).

            Returns
            -------
            E: scipy.sparse.csr_matrix
                Sparse matrix representing exp(-iH).

            blocks: list of tuples
                List of tuples, where each tuple contains the indices of the basis
                states in a block and the corresponding dense matrix exp(-iH_block) for
                that block.

            Example
            -------
            >>> model_OTSS = OpGrowthOTSS(2, 1, 1, [[2, 1]], basis_type = "explicit")
            >>> H_Z_even, H_Z_odd, H_XX_even, H_XX_odd = model_OTSS.Hamiltonian_explicit(blocks = True)
            >>> blockwise_expm(H_Z_even)
            (<Compressed Sparse Row sparse matrix of dtype 'complex128' with 12 stored elements and shape (6, 6)>,
             [(array([0]), array([[1.+0.j]])), 
              (array([1]), array([[1.+0.j]])),
              (array([2, 3, 4]), array([[ 0.17317819+0.j,  0.53514018+0.j,  0.82682181+0.j], [-0.53514018+0.j, -0.65364362+0.j,  0.53514018+0.j], [ 0.82682181+0.j, -0.53514018-0.j,  0.17317819+0.j]])),
              (array([5]), array([[1.+0.j]]))])
            """
            n_comp, labels = connected_components(abs(H), directed = False) # Treats H as a graph: basis states are nodes, and nonzero entries H_{ij} are edges.
            rows, cols, vals, blocks = [], [], [], []

            for k in range(n_comp):
                idx = np.where(labels == k)[0] # Indices of the basis states in block k.
                Ek = expm(-1j * H[idx][:, idx].toarray())

                r, cc = np.meshgrid(idx, idx, indexing = "ij") # Record where the entries of E_k go in the full matrix.
                rows.append(r.ravel()) 
                cols.append(cc.ravel())
                vals.append(Ek.ravel())
                blocks.append((idx, Ek))

            E = csr_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))), shape = H.shape) # Assemble the full sparse matrix.

            return E, blocks

        _, blocks_Z = blockwise_expm(H_Z)
        E_XX, _ = blockwise_expm(H_XX)
        E_XX = E_XX.tocsc() # Convert to csc format for efficient column slicing.
        F = np.empty(H_XX.shape, dtype = np.complex128) # F = E_XX @ E_Z, filled column block by column block (E_Z maps each block onto itself).
        for idx, Ek in blocks_Z:
            F[:, idx] = E_XX[:, idx] @ Ek # We make use of the fact that E_Z is block diagonal, so we can multiply each block separately.
        del E_XX, blocks_Z # Frees memory before the expensive Schur decomposition of F.

        T, V = schur(F, output = "complex", overwrite_a = True) # Schur decomposition of F, T is upper triangular and V is unitary. The eigenvalues of F are on the diagonal of T.
        del F
        lam = np.diag(T).copy()
        del T

        is_one = np.abs(lam - 1) < 1e-10
        if np.sum(is_one) != ((self.N + 2) ** 2 // 4 if local_parity == "even" else 0):
            raise ValueError("The number of lambda = 1 eigenvalues does not match the expected value. Check the Floquet super-operator and the parity subspace.")
        V_abs2 = np.abs(V[:, ~ is_one]) ** 2 

        w_idx = np.sum(self.basis[mask, 1:], axis = 1) # w_idx and G do not depend on the initial operator, so they are computed once and for all.
        G = np.zeros((len(self.initial_vector[mask]), self.N + 1))
        G[np.arange(len(w_idx)), w_idx] = 1

        probability_non_cons = np.zeros((len(objects_array), self.N + 1))
        probability_cons = np.zeros((len(objects_array), self.N + 1))

        for i, obj in enumerate(objects_array):
            O = obj.initial_vector[mask]
            O = O / np.linalg.norm(O)

            c = V.conj().T @ O  

            probability_non_cons[i] = (V_abs2 @ np.abs(c[~ is_one]) ** 2) @ G
            probability_cons[i] = np.abs(V[:, is_one] @ c[is_one]) ** 2 @ G

            if not np.isclose(np.sum(probability_non_cons[i] + probability_cons[i]), 1):
                raise ValueError("The probabilities do not sum to 1. Check the initial operator and the eigenoperators.")

        return probability_non_cons, probability_cons

    def __str__(self):
        str1 = f"Operator Growth in the OTSS representation with the {self.basis_type} basis initialized with: \n"
        str2 = f"Number of spins N = {self.N}, \n"
        str3 = f"h = {self.h}, \n"
        str4 = f"J = {self.J}, \n"
        str5 = f"Initial operator = {self.initial_operator}."

        return str1 + str2 + str3 + str4 + str5
