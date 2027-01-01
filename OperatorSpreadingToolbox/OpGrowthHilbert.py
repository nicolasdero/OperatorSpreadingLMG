from OperatorSpreadingToolbox.util import pauli_matrices, convert

import numpy as np
from scipy import linalg
from numba import njit
import functools as ft
from sympy.utilities.iterables import multiset_permutations
from quspin.basis import boson_basis_1d

sigma0, sigma1, sigma2, sigma3 = pauli_matrices()

Paulis = np.empty((4, 2, 2), dtype = np.complex128)
Paulis[0] = sigma0
Paulis[1] = sigma1
Paulis[2] = sigma2
Paulis[3] = sigma3

factorial_list = np.array([1, 1, 2, 6, 24, 120, 720, 5040, 40320, 362880, 3628800, 39916800, 479001600, 6227020800, 87178291200, 1307674368000, 20922789888000, 355687428096000, 6402373705728000, 121645100408832000, 2432902008176640000], dtype = np.int64)

@njit
def kron_fast(A: np.ndarray, B: np.ndarray) -> np.ndarray:
    r"""
    Computes the Kronecker product of two matrices A and B using Numba for
    optimization.

    Parameters
    ----------
    A: numpy.ndarray
        First matrix.

    B: numpy.ndarray
        Second matrix.

    Returns
    -------
    C: numpy.ndarray
        Kronecker product of A and B.

    Example
    -------
    >>> A = np.array([[1, 2], [3, 4]], dtype = np.complex128)
    >>> B = np.array([[5, 6], [7, 8]], dtype = np.complex128)
    >>> kron_fast(A, B)
    array([[ 5.+0.j,  6.+0.j, 10.+0.j, 12.+0.j],
           [ 7.+0.j,  8.+0.j, 14.+0.j, 16.+0.j],
           [15.+0.j, 18.+0.j, 20.+0.j, 24.+0.j],
           [21.+0.j, 24.+0.j, 28.+0.j, 32.+0.j]])
    """
    m = A.shape[0]
    n = A.shape[1]
    p = B.shape[0]
    q = B.shape[1]

    C = np.empty((m * p, n * q), dtype = A.dtype)

    for i in range(m):
        for j in range(n):
            a = A[i, j]
            for k in range(p):
                for l in range(q):
                    C[i * p + k, j * q + l] = a * B[k, l]

    return C

@njit
def trace_Pauli_tensor_fast(alpha_list: np.ndarray, operator: np.ndarray, paulis: np.ndarray) -> complex:
    r"""
    Computes the sum of the traces of an operator with the tensor products of Pauli
    matrices corresponding to the given |alpha>> state, as defined in Eq. (2) of the
    paper and used in Eq. (19).

    Parameters
    ----------
    alpha_list: numpy.ndarray or list
        All |alpha>> states corresponding to a given [N0, N1, N2, N3] state (not a |N>>
        state), see definition below Eq. (16) of the paper.

    operator: numpy.ndarray (of shape (2^N, 2^N))
        Operator acting on the Hilbert space.

    paulis: numpy.ndarray
        Array containing the four Pauli matrices (the identity matrix and the three
        Pauli matrices).

    Returns
    -------
    T: complex
        Trace part of the formula, see Eq. (19) of the paper.

    Example
    -------
    >>> alpha_list = np.array([[0, 1, 2], [0, 2, 1], [1, 0, 2], [1, 2, 0], [2, 0, 1], [2, 1, 0]])
    >>> operator = np.kron(np.kron(Paulis[0], Paulis[1]), Paulis[2])
    >>> trace_Pauli_tensor_fast(alpha_list, operator, Paulis)
    (8+0j)
    """
    T = 0.0j
    operator_flat = operator.ravel()

    for r in range(len(alpha_list)):
        alpha = alpha_list[r]
        sigma = paulis[alpha[0]]

        for k in range(1, len(alpha)):
            sigma = kron_fast(sigma, paulis[alpha[k]])

        T += np.vdot(sigma.ravel(), operator_flat)

    return T

class OpGrowthHilbert():
    r"""
    Note 1: In principle, the architecture and workflow of this class could be
    optimized. In our case, this is not needed, since we are only interested in
    comparing the operator growth in the Hilbert space representation with the operator
    growth in the OTSS representation, which is much more efficient. Therefore, we do
    not need to optimize this part of the code.

    Note 2: The factorial list above for N = 0 to 20 is used to avoid computing
    factorials repeatedly. The length of the factorial list imposes a limit on the
    maximum number of spins N that can be used in the code. We limit N to be less than
    or equal to 20. Note that N = 20 is already unrealistically large for the Hilbert
    space representation.
    """

    def __init__(self, N: int, structure_H: list[list], structure_operator: list[list]):
        r"""
        Constructor for the OpGrowthHilbert class, which computes the operator growth in
        the Hilbert space representation. 

        Parameters
        ----------
        N: int
            Number of spins in the system.

        structure_H: list of lists
            List of lists, where each inner list contains the structure of a term in the
            Hamiltonian in Eq. (7) of the paper. Note that p is limited here to
            three-body operators; the extension to higher-body operators is
            straightforward. For two-body and three-body terms, the sums run over all
            ordered site indices, including coincident indices, following the convention
            of Eq. (7) in the paper. Each inner list should be of the form 
            [J_{a_1 ... a_p}, a_1, ..., a_p], using the convention of Eq. (7), where the
            indices a_i correspond to the Pauli matrices (0 for identity, 1 for sigma_x,
            2 for sigma_y, 3 for sigma_z). For instance, the LMG Hamiltonian in Eq. (9)
            is encoded as [[J, 1, 1], [h, 3]]. Note 1: For the LMG model, J is the
            unrescaled parameter. To use the rescaling of Eq. (13), the user must pass 
            J / sqrt(N), as it IS NOT applied internally. Note 2: An overall minus sign
            is included in the definition of the Hamiltonian.

        structure_operator: list of lists
            List of lists, where each inner list contains the structure of a term in the
            operator, see the convention of structure_H and also limited to three-body
            operators. In particular, the overall minus sign of Eq. (7) is applied here
            as well. For instance, the initial operator -\sum_{i=1}^N sigma_i^2 is
            encoded as [[1, 2]]. Since the sums include coincident indices, terms mixing
            different Pauli matrices must be symmetrized for the operator to be
            Hermitian. For instance, the operator XY is encoded as [[0.5, 1, 2], [0.5,
            2, 1]], and not as [[1, 1, 2]]. Similarly, [[1, 1, 1]] contains an identity
            component, which is removed by using [[1, 1, 1], [-1, 0]].
        """
        if not isinstance(N, (int, np.integer)):
            raise TypeError("The number of spins N must be an integer.")
        if N < 1:
            raise ValueError("The number of spins N must be a positive integer.")
        if N > 20:
            raise ValueError("The number of spins N must be less than or equal to 20, due to the limitations of the factorial list used in the code.")
        N = int(N)  
        self._N = N

        self._structure_H = structure_H
        self._structure_operator = structure_operator

        if not isinstance(structure_H, list) or not isinstance(structure_operator, list):
            raise TypeError("The structure_H and structure_operator must be lists.")
        if len(structure_H) == 0 or len(structure_operator) == 0:
            raise ValueError("The structure_H and structure_operator lists must not be empty.")
        if not all(isinstance(x, list) for x in structure_H):
            raise TypeError("Each element of structure_H must be a list.")
        if not all(isinstance(x, list) for x in structure_operator):
            raise TypeError("Each element of structure_operator must be a list.")
        for x in structure_H:
            if len(x) < 2:
                raise ValueError("Each element of the structure_H list must have at least two elements: [coefficient, index1, index2, ...].")
            if not isinstance(x[0], (int, float, np.number)):
                raise TypeError("The first element of each element of the structure_H list, i.e., the coefficient, must be a number.")
            if not all(isinstance(i, (int, np.integer)) for i in x[1:]):
                raise TypeError("The remaining elements of each element of the structure_H list must be integers between 0 and 3.") 
            if not all(0 <= i <= 3 for i in x[1:]):
                raise ValueError("The remaining elements of each element of the structure_H list must be between 0 and 3.")
            if len(x) > 4:
                raise ValueError("The length of each element of the structure_H list must be less than or equal to 4, i.e., only one-body, two-body, or three-body operators are allowed.")
        for x in structure_operator:
            if len(x) < 2:
                raise ValueError("Each element of the structure_operator list must have at least two elements: [coefficient, index1, index2, ...].")
            if not isinstance(x[0], (int, float, np.number)):
                raise TypeError("The first element of each element of the structure_operator list, i.e., the coefficient, must be a number.")
            if not all(isinstance(i, (int, np.integer)) for i in x[1:]):
                raise TypeError("The remaining elements of each element of the structure_operator list must be integers between 0 and 3.") 
            if not all(0 <= i <= 3 for i in x[1:]):
                raise ValueError("The remaining elements of each element of the structure_operator list must be between 0 and 3.")
            if len(x) > 4:
                raise ValueError("The length of each element of the structure_operator list must be less than or equal to 4, i.e., only one-body, two-body, or three-body operators are allowed.")
            
        self._Hamiltonian = self.construct_operator(self._structure_H)
        self._operator = self.construct_operator(self._structure_operator)

        if not np.allclose(np.conj(self._Hamiltonian).T, self._Hamiltonian):
            raise ValueError("The Hamiltonian is not Hermitian.")
        if not np.allclose(np.conj(self._operator).T, self._operator):
            raise ValueError("The operator is not Hermitian.")

        basis = convert(boson_basis_1d(4, self._N))
        self._basis = basis

    @property
    def N(self):
        return self._N

    @property
    def structure_H(self):
        return self._structure_H

    @property
    def structure_operator(self):
        return self._structure_operator

    @property
    def Hamiltonian(self):
        return self._Hamiltonian

    @property
    def operator(self):
        return self._operator

    @property
    def basis(self):
        return self._basis

    def construct_operator(self, structure: list[list]) -> np.ndarray:
        r"""
        Constructs an operator acting on the Hilbert space given a specific structure,
        see documentation of the __init__ method of the OpGrowthHilbert class above for
        details. This function is not optimized with Numba, since it is only called
        twice in the code. Therefore, we do not need to optimize this part of the code.

        Parameters
        ----------
        structure: list
            List of lists, where each inner list contains the structure of a term in the
            operator, see documentation of the __init__ method of the OpGrowthHilbert
            class above for details.

        Returns
        -------
        operator: numpy.ndarray (of shape (2^N, 2^N))
            Operator acting on the Hilbert space.

        Example
        -------
        >>> model_Hilbert = OpGrowthHilbert(2, [[1, 1, 1]], [[1, 1, 1]])
        >>> model_Hilbert.construct_operator([[1, 1, 1], [2, 3]])
        array([[-6.+0.j,  0.+0.j,  0.+0.j, -2.+0.j],
               [ 0.+0.j, -2.+0.j, -2.+0.j,  0.+0.j],
               [ 0.+0.j, -2.+0.j, -2.+0.j,  0.+0.j],
               [-2.+0.j,  0.+0.j,  0.+0.j,  2.+0.j]])
        """
        operator = np.zeros((2 ** self.N, 2 ** self.N), dtype = complex)

        identity_list = np.zeros((self.N, 2, 2), dtype = complex)
        for i in range(self.N):
            identity_list[i] = sigma0

        for sigma_list in structure:
            local_Pauli_list = identity_list.copy()
            
            if len(sigma_list) == 2: # One-body operator

                term = np.zeros_like(operator)

                for i in range(self.N):
                    local_Pauli_list[i] = Paulis[sigma_list[1]]
                    term += ft.reduce(np.kron, local_Pauli_list)
                    local_Pauli_list = identity_list.copy()

                operator -= sigma_list[0] * term

            elif len(sigma_list) == 3: # Two-body operator

                local_Pauli_list = np.zeros((self.N, 2, 2), dtype = complex)
                for i in range(self.N):
                    local_Pauli_list[i] = sigma0

                term = np.zeros_like(operator)

                for i in range(self.N):
                    for j in range(self.N):
                        if i == j:
                            local_Pauli_list[i] = Paulis[sigma_list[1]] @ Paulis[sigma_list[2]]
                        else:
                            local_Pauli_list[i] = Paulis[sigma_list[1]]
                            local_Pauli_list[j] = Paulis[sigma_list[2]]

                        term += ft.reduce(np.kron, local_Pauli_list)
                        local_Pauli_list = identity_list.copy()

                operator -= sigma_list[0] * term

            elif len(sigma_list) == 4: # Three-body operator

                local_Pauli_list = np.zeros((self.N, 2, 2), dtype = complex)
                for i in range(self.N):
                    local_Pauli_list[i] = sigma0

                term = np.zeros_like(operator)

                for i in range(self.N):
                    for j in range(self.N):
                        for k in range(self.N):
                            if i == j == k:
                                local_Pauli_list[i] = Paulis[sigma_list[1]] @ Paulis[sigma_list[2]] @ Paulis[sigma_list[3]]
                            elif i == j:
                                local_Pauli_list[i] = Paulis[sigma_list[1]] @ Paulis[sigma_list[2]]
                                local_Pauli_list[k] = Paulis[sigma_list[3]]
                            elif i == k:
                                local_Pauli_list[i] = Paulis[sigma_list[1]] @ Paulis[sigma_list[3]]
                                local_Pauli_list[j] = Paulis[sigma_list[2]]
                            elif j == k:
                                local_Pauli_list[j] = Paulis[sigma_list[2]] @ Paulis[sigma_list[3]]
                                local_Pauli_list[i] = Paulis[sigma_list[1]]
                            else:
                                local_Pauli_list[i] = Paulis[sigma_list[1]]
                                local_Pauli_list[j] = Paulis[sigma_list[2]]
                                local_Pauli_list[k] = Paulis[sigma_list[3]]

                            term += ft.reduce(np.kron, local_Pauli_list)
                            local_Pauli_list = identity_list.copy()

                operator -= sigma_list[0] * term

        return operator

    def OTSS_to_Hilbert(self, OTSS_state: list) -> list:
        r"""
        (Conversion of a given operator acting on the Hilbert space to a vector of the
        OTSS, see Eq. (19) of the paper - Step 1) Given a [N0, N1, N2, N3] state (not a
        |N>> state), converts it into the corresponding |alpha>> states, see below Eq.
        (16) of the paper. The number of resulting |alpha>> states is given by the
        formula for the number of distinct permutations of a multiset, i.e., N!/(N0! N1!
        N2! N3!), where N = N0 + N1 + N2 + N3.

        Parameters
        ----------
        OTSS_state: list or numpy.ndarray (of shape (4,))
            OTSS basis state.

        Returns
        -------
        non_trivial_perm: list
            List of corresponding |alpha>> states.

        Example
        -------
        >>> model_Hilbert = OpGrowthHilbert(3, [[1, 3], [2, 1, 1]], [[1, 2]])
        >>> model_Hilbert.OTSS_to_Hilbert([2, 0, 1, 0])
        [[0, 0, 2], [0, 2, 0], [2, 0, 0]]
        """
        N0, N1, N2, N3 = OTSS_state[0], OTSS_state[1], OTSS_state[2], OTSS_state[3]
        sumN = [0] * N0 + [1] * N1 + [2] * N2 + [3] * N3
        non_trivial_perm = list(multiset_permutations(sumN))
   
        return non_trivial_perm

    def trace_Pauli_tensor(self, alpha_list: np.ndarray, operator: np.ndarray) -> complex:
        r"""
        (Conversion of a given operator acting on the Hilbert space to a vector of the
        OTSS, see Eq. (19) of the paper - Step 2) This function is a wrapper for the
        trace_Pauli_tensor_fast function, which is optimized with Numba. See
        documentation of the trace_Pauli_tensor_fast function for details.
        """ 
        return trace_Pauli_tensor_fast(alpha_list, operator, Paulis)

    def O_N(self, basis: np.ndarray, alpha_list: list[np.ndarray], operator: np.ndarray) -> np.ndarray:
        r"""
        (Conversion of a given operator acting on the Hilbert space to a vector of the
        OTSS, see Eq. (19) of the paper - Step 3) Calculates the components O_N of an
        operator in the OTSS basis as given by the formula in Eq. (19) of the paper. 

        Parameters
        ----------
        basis: numpy.ndarray
            Basis of the OTSS.

        alpha_list: list of numpy.ndarray
            List whose k-th element contains all |alpha>> states corresponding to the
            k-th OTSS basis state.

        operator: numpy.ndarray (of shape (2^N, 2^N))
            Operator acting on the Hilbert space.

        Returns
        -------
        OTSS_component: numpy.ndarray (of shape (D,))
            Real components of the operator O in the OTSS basis.

        Example
        -------
        >>> model_Hilbert = OpGrowthHilbert(2, [[1, 3], [2, 1, 1]], [[1, 2]])
        >>> basis = model_Hilbert.basis
        >>> alpha_list = [np.array([[0, 0]]), np.array([[0, 1], [1, 0]]), np.array([[0, 2], [2, 0]]), np.array([[0, 3], [3, 0]]), np.array([[1, 1]]), np.array([[1, 2], [2, 1]]), np.array([[1, 3], [3, 1]]), np.array([[2, 2]]), np.array([[2, 3], [3, 2]]), np.array([[3, 3]])]
        >>> operator = np.kron(Paulis[1], Paulis[2])
        >>> model_Hilbert.O_N(basis, alpha_list, operator)
        array([0., 0., 0., 0., 0., 0.70710678, 0., 0., 0., 0.])
        """
        D = int((self.N + 3) * (self.N + 2) * (self.N + 1) / 6)
        OTSS_component = np.empty(D, dtype = np.complex128)

        if len(alpha_list) != D:
            raise ValueError("The number of alpha states must equal the dimension of the OTSS.")

        for k in range(len(alpha_list)):
            N0 = basis[k][0]
            N1 = basis[k][1]
            N2 = basis[k][2]
            N3 = basis[k][3]

            p = alpha_list[k]
            c = (factorial_list[N0] * factorial_list[N1] * factorial_list[N2] * factorial_list[N3]) / factorial_list[N0 + N1 + N2 + N3]
            O_component = (2 **(- self.N)) * np.sqrt(c) * self.trace_Pauli_tensor(p, operator)
            OTSS_component[k] = O_component
            
        OTSS_component = np.real(np.array(OTSS_component))

        return OTSS_component

    def Heisenberg_evolution(self, t: float) -> np.ndarray:
        r"""
        Computes the time evolution of an operator in the Heisenberg picture.

        Parameters
        ----------
        t: float
            Time at which to evaluate the evolved operator.

        Returns
        -------
        Ot: numpy.ndarray (of shape (2^N, 2^N))
            Evolved operator at time t.

        Example
        -------
        >>> model_Hilbert = OpGrowthHilbert(2, [[1, 3], [2, 1, 1]], [[1, 2]])
        >>> model_Hilbert.Heisenberg_evolution(1)
        array([[ 0.+0.j,                  -0.46400223-0.17319782j, -0.46400223-0.17319782j,  0.+0.j],
               [-0.46400223+0.17319782j,  0.+0.j,                  0.+0.j,                   1.0318468 -0.83066036j],
               [-0.46400223+0.17319782j,  0.+0.j,                  0.+0.j,                   1.0318468 -0.83066036j],
               [ 0.+0.j,                  1.0318468+0.83066036j,   1.0318468 +0.83066036j,   0.+0.j]])
        """
        U = linalg.expm(-1j * self.Hamiltonian * t)
        U_dagger = np.conj(U).T
        Ot = U_dagger @ self.operator @ U

        return Ot

    def operator_growth_Hilbert(self, dt: float, t: float) -> tuple:
        r"""
        Computes the operator growth (average Pauli weight of the operator) in the
        Hilbert space representation, see Eq. (54) of the paper. The operator is evolved
        in the Hilbert space.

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
        >>> model_Hilbert = OpGrowthHilbert(3, [[1, 3], [2, 1, 1]], [[1, 2]])
        >>> model_Hilbert.operator_growth_Hilbert(0.25, 1)
        (array([0., 0.25, 0.5, 0.75, 1.]), array([1., 2.65189409, 2.24855009, 2.7142951, 2.78933171]))
        """
        alpha_list = [np.asarray(self.OTSS_to_Hilbert(x)) for x in self.basis]

        C = self.basis[:, 1] + self.basis[:, 2] + self.basis[:, 3]

        time = np.linspace(0, t, int((t) / dt) + 1)
        av_Pauli_weight = np.empty(len(time), dtype = np.float64)

        for i, t_current in enumerate(time):
            Ot = self.Heisenberg_evolution(t_current)
            evolved = self.O_N(self.basis, alpha_list, Ot)
            av_Pauli_weight[i] = (np.abs(evolved) ** 2 @ C) / np.dot(evolved, evolved)
            
        return time, av_Pauli_weight

    def __str__(self):
        str1 = "Operator Growth in the Hilbert space representation initialized with: \n"
        str2 = f"Number of spins N = {self.N}, \n"
        str3 = f"Structure of the Hamiltonian: {self.structure_H}, \n"
        str4 = f"Structure of the operator: {self.structure_operator}."

        return str1 + str2 + str3 + str4