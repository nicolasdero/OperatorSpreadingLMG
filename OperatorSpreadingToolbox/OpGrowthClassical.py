r"""
A few notes regarding this module:

1. The objective of the module is twofold: (i) to provide a set of functions to study
   the classical state dynamics of the kicked LMG model, as explained in Sec. II.B and
   Appendix B of the paper, and (ii) to provide a set of functions to study the
   classical operator dynamics of the kicked LMG model. Note that the latter is not
   discussed in the paper, and will be included in a future work (PhD thesis of N. De
   Ro). In particular, the classical operator maps use their own conventions: their
   parameters and Lyapunov exponents should therefore not be compared directly with
   those of the state maps.
2. For the state dynamics, the spin sector is fixed to S = S^*(N), see Eq. (12), and
   directly implemented in the functions of this module.
3. The parameter J that appears in the functions of this module is the unrescaled J
   parameter of the LMG model, i.e., the numerator of J / sqrt(N).
4. For the state dynamics, the parameter \tau is set to \tau = 1 throughout the
   analysis, see OpGrowthOTSS.py for more details.
5. For the operator dynamics, the phase space vectors are ordered as (q_0, q_1, q_2,
   q_3, p_0, p_1, p_2, p_3).
"""

import numpy as np
from numba import njit

@njit
def toolbox_Jacobian(J: float, phi: float, theta: float) -> tuple:
    r"""
    Evaluates useful expressions for later computation of the Jacobian of the classical
    state map \Phi (defined in Eq. (B6) of the paper).

    Parameters
    ----------
    J: float
        The J parameter of the LMG model.

    phi: float or numpy.ndarray
        The azimuthal angle in spherical coordinates.

    theta: float or numpy.ndarray
        The polar angle in spherical coordinates.

    Returns
    -------
    f: float or numpy.ndarray
        Rewriting of Eq. (B5) as \Phi_J(\varphi, \cos \theta) =
        (\text{mod}(\text{atan2}\,(f(\varphi, \theta), g(\varphi, \theta)), 2\pi),
        h(\varphi, \theta)).
    
    g: float or numpy.ndarray
        Rewriting of Eq. (B5) as \Phi_J(\varphi, \cos \theta) =
        (\text{mod}(\text{atan2}\,(f(\varphi, \theta), g(\varphi, \theta)), 2\pi),
        h(\varphi, \theta)).

    denominator: float or numpy.ndarray
        Defined as f(\varphi, \theta)^2 + g(\varphi, \theta)^2, used in the computation
        of the Jacobian.

    df_dphi: float or numpy.ndarray
        Partial derivative of f with respect to phi.

    dg_dphi: float or numpy.ndarray
        Partial derivative of g with respect to phi.
    
    dh_dphi: float or numpy.ndarray
        Partial derivative of h with respect to phi.

    df_dtheta: float or numpy.ndarray
        Partial derivative of f with respect to theta.

    dg_dtheta: float or numpy.ndarray
        Partial derivative of g with respect to theta.

    dh_dtheta: float or numpy.ndarray
        Partial derivative of h with respect to theta.

    Example
    -------
    >>> phi = np.array([4.14821432, 1.55345432, 2.01505887])
    >>> theta = np.array([2.2370698 , 0.19884809, 2.7735017])
    >>> toolbox_Jacobian(0.3, phi, theta)
    (array([-0.014961, 0.2039367, 0.58305303]),
     array([-0.42035848, 0.00342557, -0.15465421]),
     array([0.17692509, 0.04160191, 0.36386876]),
     array([-1.44545405, -0.36684112, 0.34830609]),
     array([ 0.66430389, -0.19751055, -0.32490497]),
     array([-0.28396216, 0.07710995, 0.31762251]),
     array([ 0.35450455, 1.01069876, -1.31320952]),
     array([0.33048855, 0.01699943, 0.40100293]),
     array([-0.15897474, -0.2106041, -1.03775079]))
    """
    R = np.sqrt(2 / np.pi)
    omega_x = 8 * J * R * np.cos(phi) * np.sin(theta)
    f = np.sin(phi) * np.sin(theta) * np.cos(omega_x) + np.cos(theta) * np.sin(omega_x)
    g = np.cos(phi) * np.sin(theta)
    denominator = f ** 2 + g ** 2

    df_dphi = np.sin(theta) * (np.cos(omega_x) * (np.cos(phi) - 8 * J * R * np.cos(theta) * np.sin(phi)) + 8 * J * R * np.sin(theta) * (np.sin(phi) ** 2) * np.sin(omega_x))
    df_dtheta = np.cos(theta) * np.cos(omega_x) * (8 * J * R * np.cos(theta) * np.cos(phi) + np.sin(phi)) - np.sin(theta) * (1 + 8 * J * R * np.cos(theta) * np.cos(phi) * np.sin(phi)) * np.sin(omega_x)
    dg_dphi = - (np.sin(theta) * np.sin(phi))
    dg_dtheta = np.cos(theta) * np.cos(phi)
    dh_dphi = np.sin(theta) * (8 * J * R * np.cos(omega_x) * np.sin(theta) * (np.sin(phi) ** 2) - (np.cos(phi) - 8 * J * R * np.cos(theta) * np.sin(phi)) * np.sin(omega_x))
    dh_dtheta = - (np.cos(omega_x) * np.sin(theta) * (1 + 8 * J * R * np.cos(theta) * np.cos(phi) * np.sin(phi))) - np.cos(theta) * (8 * J * R * np.cos(theta) * np.cos(phi) + np.sin(phi)) * np.sin(omega_x)

    return f, g, denominator, df_dphi, dg_dphi, dh_dphi, df_dtheta, dg_dtheta, dh_dtheta

@njit
def Jacobian_state_njit(h: float, J: float, X: np.ndarray) -> np.ndarray:
    r"""
    Computes the Jacobian of the classical state map \Phi, defined in Eq. (B6) of the
    paper. Note: The Jacobian is singular at the poles (cos(theta) = ±1), where the
    azimuthal angle phi is not well defined.

    Parameters
    ----------
    h: float
        The h parameter of the LMG model.

    J: float
        The J parameter of the LMG model.

    X: numpy.ndarray of shape (n, 2)
        State vectors in spherical coordinates (\phi, \cos \theta) for which the
        Jacobian is computed.

    Returns
    -------
    jac: numpy.ndarray of shape (n, 2, 2)
        Jacobian of the classical state map \Phi for each state vector in X.

    Example
    -------
    >>> phi = np.array([4.14821432, 1.55345432, 2.01505887])
    >>> theta = np.array([2.2370698 , 0.19884809, 2.7735017])
    >>> X = np.column_stack((phi, np.cos(theta)))
    >>> Jacobian_state_njit(0.7, 0.3, X)
    array([[[ 0.38510037,  1.39105723],
            [-0.33225399,  1.39655977]],
           [[ 0.19745559,  0.92990677],
            [-0.04896643,  4.83382511]],
           [[ 0.58526641,  0.72823226],
            [-0.28490378,  1.354125  ]]])
    """
    R = np.sqrt(2 / np.pi)
    n = X.shape[0]
    jac = np.zeros((n, 2, 2), dtype = np.float64)

    for i in range(n):
        phi, c = X[i]
        theta = np.arccos(c)
        phi = phi - 2 * h
        f, g, denominator, df_dphi, dg_dphi, dh_dphi, df_dtheta, dg_dtheta, dh_dtheta = toolbox_Jacobian(J, phi, theta)

        jac[i, 0, 0] = (df_dphi * g - f * dg_dphi) / denominator
        jac[i, 0, 1] = (- 1 / np.sin(theta)) * (df_dtheta * g - f * dg_dtheta) / denominator
        jac[i, 1, 0] = dh_dphi
        jac[i, 1, 1] = - dh_dtheta / np.sin(theta)

    return jac

@njit
def Jacobian_h_operator_njit(h: float, X: np.ndarray) -> np.ndarray:
    r"""
    Computes the Jacobian of the h-part of the classical operator map \Psi.

    Parameters
    ----------
    h: float
        The h parameter of the LMG model.

    X: numpy.ndarray of shape (n, 8)
        Points on which the Jacobian is computed.

    Returns
    -------
    jac: numpy.ndarray of shape (n, 8, 8)
        Jacobian of the h-part of the classical operator map \Psi for each point in X.

    Example
    ------- 
    >>> X = np.array([[-0.26032985, -0.88955952,  0.88954647,  0.20582599,  0.00733714, 0.7129624 ,  0.6523203 ,  0.82846714]])
    >>> Jacobian_h_operator_njit(0.7, X)
    array([[[ 1.        ,  0.        ,  0.        ,  0.        ,  0.        ,  0.        ,  0.        ,  0.        ],
            [ 0.        , -0.94222234, -0.33498815,  0.        ,  0.        ,  0.        ,  0.        ,  0.        ],
            [ 0.        ,  0.33498815, -0.94222234,  0.        ,  0.        ,  0.        ,  0.        ,  0.        ],
            [ 0.        ,  0.        ,  0.        ,  1.        ,  0.        ,  0.        ,  0.        ,  0.        ],
            [ 0.        ,  0.        ,  0.        ,  0.        ,  1.        ,  0.        ,  0.        ,  0.        ],
            [ 0.        ,  0.        ,  0.        ,  0.        ,  0.        , -0.94222234, -0.33498815,  0.        ],
            [ 0.        ,  0.        ,  0.        ,  0.        ,  0.        ,  0.33498815, -0.94222234,  0.        ],
            [ 0.        ,  0.        ,  0.        ,  0.        ,  0.        ,  0.        ,  0.        ,  1.        ]]])
    """
    n = X.shape[0]
    jac = np.zeros((n, 8, 8), dtype = np.float64)

    c = np.cos(4 * h)
    s = np.sin(4 * h)

    for i in range(n):

        jac[i] = np.eye(8)

        jac[i,1,1] = c
        jac[i,1,2] = -s
        jac[i,2,1] = s
        jac[i,2,2] = c
        jac[i,5,5] = c
        jac[i,5,6] = -s
        jac[i,6,5] = s
        jac[i,6,6] = c

    return jac

@njit
def Jacobian_J_operator_njit(J: float, X: np.ndarray) -> np.ndarray:
    r"""
    Computes the Jacobian of the J-part of the classical operator map \Psi.

    Parameters
    ----------
    J: float
        The J parameter of the LMG model.

    X: numpy.ndarray of shape (n, 8)
        Points on which the Jacobian is computed.

    Returns
    -------
    jac: numpy.ndarray of shape (n, 8, 8)
        Jacobian of the J-part of the classical operator map \Psi for each point in X.

    Example
    -------
    >>> X = np.array([[-0.26032985, -0.88955952,  0.88954647,  0.20582599,  0.00733714, 0.7129624 ,  0.6523203 ,  0.82846714]])
    >>> Jacobian_J_operator_njit(0.3, X)
    array([[[-0.96924454,  0.        , -2.49322683,  1.96312249,  0.        ,  0.24609960,  0.61942213, -2.67704176],
            [ 0.        , -0.96924454,  0.84228767, -0.66320234,  0.24609960,  0.        , -0.20925959,  0.90438592],
            [ 3.81560283,  1.11663727,  0.42060160, -0.90724544, -3.05812179, -0.03147132,  0.        ,  0.        ],
            [-0.80021916, -0.23418437,  0.90724544,  0.42060160,  0.64135807,  0.00660026,  0.        ,  0.        ],
            [ 0.        , -0.24609960, -3.43584429,  2.70532272, -0.96924454,  0.        ,  0.85360785, -3.68915436],
            [-0.24609960,  0.        , -1.70114015,  1.33944752,  0.        , -0.96924454,  0.42263457, -1.82655792],
            [ 4.01484210,  1.17494470,  0.        ,  0.        , -3.21780769, -0.03311466,  0.42060160, -0.90724544],
            [ 2.03782891,  0.59637122,  0.        ,  0.        , -1.63327507, -0.01680813,  0.90724544,  0.42060160]]])
    """
    n = X.shape[0]
    jac = np.zeros((n, 8, 8), dtype = np.float64)

    r1 = X[:, 2] * X[:, 7] - X[:, 3] * X[:, 6]
    s1 = X[:, 0] * X[:, 1] + X[:, 4] * X[:, 5]

    c_r = np.cos(16 * J * r1)
    s_r = np.sin(16 * J * r1)
    c_s = np.cos(16 * J * s1)
    s_s = np.sin(16 * J * s1)

    for i in range(n):
        jac[i, 0, 0] = c_r[i]
        jac[i, 0, 2] = 16 * J * (X[i, 5] * X[i, 7]) * c_r[i] - 16 * J * (X[i, 0] * X[i, 7]) * s_r[i]
        jac[i, 0, 3] = - 16 * J * (X[i, 5] * X[i, 6]) * c_r[i] + 16 * J * (X[i, 0] * X[i, 6]) * s_r[i]
        jac[i, 0, 5] = s_r[i] 
        jac[i, 0, 6] = - 16 * J * (X[i, 3] * X[i, 5]) * c_r[i] + 16 * J * (X[i, 0] * X[i, 3]) * s_r[i]
        jac[i, 0, 7] = 16 * J * (X[i, 2] * X[i, 5]) * c_r[i] - 16 * J * (X[i, 0] * X[i, 2]) * s_r[i]

        jac[i, 1, 1] = c_r[i]
        jac[i, 1, 2] = 16 * J * (X[i, 4] * X[i, 7]) * c_r[i] - 16 * J * (X[i, 1] * X[i, 7]) * s_r[i]
        jac[i, 1, 3] = - 16 * J * (X[i, 4] * X[i, 6]) * c_r[i] + 16 * J * (X[i, 1] * X[i, 6]) * s_r[i]
        jac[i, 1, 4] = s_r[i] 
        jac[i, 1, 6] = - 16 * J * (X[i, 3] * X[i, 4]) * c_r[i] + 16 * J  * (X[i, 1] * X[i, 3]) * s_r[i]
        jac[i, 1, 7] = 16 * J * (X[i, 2] * X[i, 4]) * c_r[i] - 16 * J * (X[i, 1] * X[i, 2]) * s_r[i]

        jac[i, 2, 0] = - 16 * J * (X[i, 1] * X[i, 3]) * c_s[i] - 16 * J * (X[i, 1] * X[i, 2]) * s_s[i]
        jac[i, 2, 1] = - 16 * J * (X[i, 0] * X[i, 3]) * c_s[i] - 16 * J * (X[i, 0] * X[i, 2]) * s_s[i]
        jac[i, 2, 2] = c_s[i]
        jac[i, 2, 3] = - s_s[i]
        jac[i, 2, 4] = - 16 * J * (X[i, 3] * X[i, 5]) * c_s[i] - 16 * J * (X[i, 2] * X[i, 5]) * s_s[i]
        jac[i, 2, 5] = - 16 * J * (X[i, 3] * X[i, 4]) * c_s[i] - 16 * J * (X[i, 2] * X[i, 4]) * s_s[i]

        jac[i, 3, 0] = 16 * J * (X[i, 1] * X[i, 2]) * c_s[i] - 16 * J * (X[i, 1] * X[i, 3]) * s_s[i]
        jac[i, 3, 1] = 16 * J * (X[i, 0] * X[i, 2]) * c_s[i] - 16 * J * (X[i, 0] * X[i, 3]) * s_s[i]
        jac[i, 3, 2] = s_s[i]
        jac[i, 3, 3] = c_s[i]
        jac[i, 3, 4] = 16 * J * (X[i, 2] * X[i, 5]) * c_s[i] - 16 * J * (X[i, 3] * X[i, 5]) * s_s[i]
        jac[i, 3, 5] = 16 * J * (X[i, 2] * X[i, 4]) * c_s[i] - 16 * J * (X[i, 3] * X[i, 4]) * s_s[i]

        jac[i, 4, 1] = - s_r[i]
        jac[i, 4, 2] = - 16 * J * (X[i, 1] * X[i, 7]) * c_r[i] - 16 * J * (X[i, 4] * X[i, 7]) * s_r[i]
        jac[i, 4, 3] = 16 * J * (X[i, 1] * X[i, 6]) * c_r[i] + 16 * J * (X[i, 4] * X[i, 6]) * s_r[i]
        jac[i, 4, 4] = c_r[i]
        jac[i, 4, 6] = 16 * J * (X[i, 1] * X[i, 3]) * c_r[i] + 16 * J * (X[i, 3] * X[i, 4]) * s_r[i]
        jac[i, 4, 7] = - 16 * J * (X[i, 1] * X[i, 2]) * c_r[i] - 16 * J * (X[i, 2] * X[i, 4]) * s_r[i]

        jac[i, 5, 0] = - s_r[i]
        jac[i, 5, 2] = - 16 * J * (X[i, 0] * X[i, 7]) * c_r[i] - 16 * J * (X[i, 5] * X[i, 7]) * s_r[i]
        jac[i, 5, 3] = 16 * J * (X[i, 0] * X[i, 6]) * c_r[i] + 16 * J * (X[i, 5] * X[i, 6]) * s_r[i]
        jac[i, 5, 5] = c_r[i]
        jac[i, 5, 6] = 16 * J * (X[i, 0] * X[i, 3]) * c_r[i] + 16 * J * (X[i, 3] * X[i, 5]) * s_r[i]
        jac[i, 5, 7] = - 16 * J * (X[i, 0] * X[i, 2]) * c_r[i] - 16 * J * (X[i, 2] * X[i, 5]) * s_r[i]

        jac[i, 6, 0] = - 16 * J * (X[i, 1] * X[i, 7]) * c_s[i] - 16 * J * (X[i, 1] * X[i, 6]) * s_s[i]
        jac[i, 6, 1] = - 16 * J * (X[i, 0] * X[i, 7]) * c_s[i] - 16 * J * (X[i, 0] * X[i, 6]) * s_s[i]
        jac[i, 6, 4] = - 16 * J * (X[i, 5] * X[i, 7]) * c_s[i] - 16 * J * (X[i, 5] * X[i, 6]) * s_s[i]
        jac[i, 6, 5] = - 16 * J * (X[i, 4] * X[i, 7]) * c_s[i] - 16 * J * (X[i, 4] * X[i, 6]) * s_s[i]
        jac[i, 6, 6] = c_s[i]
        jac[i, 6, 7] = - s_s[i]

        jac[i, 7, 0] = 16 * J * (X[i, 1] * X[i, 6]) * c_s[i] - 16 * J * (X[i, 1] * X[i, 7]) * s_s[i]
        jac[i, 7, 1] = 16 * J * (X[i, 0] * X[i, 6]) * c_s[i] - 16 * J * (X[i, 0] * X[i, 7]) * s_s[i]
        jac[i, 7, 4] = 16 * J * (X[i, 5] * X[i, 6]) * c_s[i] - 16 * J * (X[i, 5] * X[i, 7]) * s_s[i]
        jac[i, 7, 5] = 16 * J * (X[i, 4] * X[i, 6]) * c_s[i] - 16 * J * (X[i, 4] * X[i, 7]) * s_s[i]
        jac[i, 7, 6] = s_s[i]
        jac[i, 7, 7] = c_s[i]

    return jac

@njit
def MGS(A: np.ndarray) -> tuple:
    r"""
    njit-compatible modified Gram-Schmidt (MGS) method for a given collection of
    real-valued matrices that orthogonalizes the columns of each matrix in the
    collection. The function modifies the input matrices.
    
    Parameters
    ----------
    A: numpy.ndarray of shape (n_mat, n, n)
        Collection of n_mat matrices, columns to orthogonalize.

    Returns
    -------
    A: numpy.ndarray of shape (n_mat, n, n)
        Orthogonalized columns (not normalized).

    norm_vec: numpy.ndarray of shape (n_mat, n)
        Norms of the vectors during orthogonalization.

    Example
    -------
    >>> A = np.array([[[1.0, 2.0, 3.0], [4.0, 5.0, 6.0], [7.0, 8.0, 10.0]], [[9.0, 8.0, 7.0], [6.0, 5.0, 4.0], [3.0, 2.0, 2.0]]])
    >>> MGS(A)
    (array([[[ 1., 0.81818182, 0.16666667],
             [ 4., 0.27272727, -0.33333333],
             [ 7, -0.27272727, 0.16666667]],
            [[ 9., 0.28571429, 0.16666667],
             [ 6., -0.14285714, -0.33333333],
             [ 3., -0.57142857, 0.16666667]]]),
     array([[ 8.1240384, 0.90453403, 0.40824829],
            [11.22497216, 0.65465367, 0.40824829]]))
    """
    n_mat, n, _ = A.shape
    norm_vec = np.zeros((n_mat, n), dtype = A.dtype)
    
    for mat_idx in range(n_mat):
        for j in range(n):
            norm_sq = 0.0
            for i in range(n):
                norm_sq += A[mat_idx, i, j] ** 2
            norm_vec[mat_idx, j] = np.sqrt(norm_sq)
            
            for k in range(j + 1, n): 
                dot = 0.0 
                for i in range(n):
                    dot += A[mat_idx, i, k] * A[mat_idx, i, j]
                
                proj = dot / norm_sq 
                for i in range(n): 
                    A[mat_idx, i, k] -= proj * A[mat_idx, i, j]

    return A, norm_vec

class OpGrowthClassical:

    def __init__(self, h: float, J: float):
        r"""
        Constructor for the OpGrowthClassical class, which analyzes the classical limit
        of the state and operator dynamics.
        
        Parameters
        ----------
        h: float
            The h parameter of the LMG model.

        J: float
            The J parameter of the LMG model.
        """
        if not isinstance(h, (int, float, np.floating, np.integer)):
            raise TypeError("The h parameter must be a number.")
        if not isinstance(J, (int, float, np.floating, np.integer)):
            raise TypeError("The J parameter must be a number.")

        self._h = h
        self._J = J

    @property
    def h(self):
        return self._h

    @property
    def J(self):
        return self._J

    def Phi_J_state(self, phi: float | np.ndarray, c: float | np.ndarray) -> tuple:
        r"""
        Evaluates the \Phi_J map in the spherical coordinates (\phi, \cos \theta) which
        arises from the classical limit of state dynamics, see Eq. (B5) of the paper.

        Parameters
        ----------
        phi: float or numpy.ndarray
            The azimuthal angle in spherical coordinates.

        c: float or numpy.ndarray
            The cosine of the polar angle in spherical coordinates.

        Returns
        -------
        phi_new: float or numpy.ndarray
            The azimuthal angle in spherical coordinates after the application of the
            \Phi_J map.

        c_new: float or numpy.ndarray
            The cosine of the polar angle in spherical coordinates after the application
            of the \Phi_J map.

        Example
        -------
        >>> classical_model = OpGrowthClassical(0.7, 0.3)
        >>> phi = np.array([1.40880272, 0.61644555, 2.2962914 , 2.15295439, 3.57208601, 4.8076982 , 4.0828072 , 2.66590398, 6.20936027, 2.69023458])
        >>> c = np.array([-0.53500327,  0.07758998, -0.62919385,  0.82485049, -0.31638477, 0.06009916, -0.05298289,  0.81835896,  0.42669799, -0.97028694])
        >>> classical_model.Phi_J_state(phi, c)
        (array([1.36943755, 0.1042375 , 2.11852955, 3.36766556, 2.75890366, 4.81037037, 3.61272448, 3.94714473, 0.44657658, 1.9893726 ]),
         array([-7.31995322e-01, -5.75334369e-01,  1.38852212e-01,  9.47767537e-01, -3.69326309e-01,  2.38863747e-01, -7.51380575e-01,  6.75306102e-01, -5.42165921e-04, -8.44430511e-01]))
        """
        theta = np.arccos(c)
        omega_x = 8 * self.J * np.sqrt(2 / np.pi) * np.cos(phi) * np.sin(theta)

        phi_new = np.mod(np.arctan2(np.sin(phi) * np.sin(theta) * np.cos(omega_x) + np.cos(theta) * np.sin(omega_x), np.cos(phi) * np.sin(theta)), 2 * np.pi)
        c_new = np.cos(theta) * np.cos(omega_x) - np.sin(phi) * np.sin(theta) * np.sin(omega_x)

        return phi_new, c_new

    def stroboscopic_map_state(self, n_steps: int, ic: np.ndarray) -> np.ndarray:
        r"""
        Computes the stroboscopic map of the classical limit of state dynamics by
        composition of the map defined in Eq. (B6) of the paper.

        Parameters
        ----------
        n_steps: int
            Number of steps for which the system is evolved.

        ic: numpy.ndarray of shape (n_ic, 2)
            Initial conditions of the system. Each row corresponds to a state vector in
            spherical coordinates (\phi, \cos \theta).

        Returns
        -------
        stroboscopic_map: numpy.ndarray of shape (n_steps + 1, n_ic, 2)
            Stroboscopic evolution of the system. The first index corresponds to the
            time step, the second index corresponds to the initial condition, and the
            third index corresponds to the state vector in spherical coordinates (\phi,
            \cos \theta).

        Example
        -------
        >>> classical_model = OpGrowthClassical(0.7, 0.3)
        >>> n_steps = 10
        >>> ic = np.array([[0, 0], [np.pi / 2, 0], [np.pi, 0], [3 * np.pi / 2, 0]])
        >>> classical_model.stroboscopic_map_state(n_steps, ic)[-1]
        array([[ 3.58190406, -0.61179251],
               [ 4.56370963, -0.29452589],
               [ 0.44031141, -0.61179251],
               [ 1.42211698, -0.29452589]])
        """
        if not isinstance(n_steps, (int, np.integer)):
            raise TypeError("n_steps must be an integer.")
        if n_steps < 1:
            raise ValueError("n_steps must be a positive integer.")

        if not isinstance(ic, np.ndarray):
            raise TypeError("ic must be a numpy array.")
        if ic.ndim != 2 or ic.shape[1] != 2:
            raise ValueError("ic must have shape (n_ic, 2).")
        
        stroboscopic_map = np.zeros((n_steps + 1, len(ic), 2))
        stroboscopic_map[0, :] = ic

        for i in range(1, n_steps + 1):
            phi_next, c_next = self.Phi_J_state(stroboscopic_map[i - 1, :, 0] - 2 * self.h, stroboscopic_map[i - 1, :, 1])
            
            stroboscopic_map[i, :, 0] = phi_next
            stroboscopic_map[i, :, 1] = c_next

        return stroboscopic_map

    def Jacobian_state(self, X: np.ndarray) -> np.ndarray:
        r"""
        Wrapper function for the Jacobian of the classical state map.
        """
        return Jacobian_state_njit(self.h, self.J, X)

    def spectrum_Lyapunov_state(self, n_steps: int, ic_system: np.ndarray, convergence: bool = False, step_convergence: int = 10) -> np.ndarray | tuple:
        r"""
        Computes the Lyapunov spectrum of the 2-dimensional discrete Hamiltonian system
        of the form X_{n + 1} = \Phi(X_n) where X is the state vector and \Phi is the
        map associated with the classical state dynamics, see Eq. (B6) of the paper.

        Parameters
        ----------
        n_steps: int
            Number of steps for which the system is evolved to compute the Lyapunov
            spectrum.

        ic_system: numpy.ndarray (of shape (n_ic, 2))
            Initial conditions. Note that the 'n_ic' state vectors should be obtained
            after a transient integration.

        convergence: bool (optional)
            If 'True', the function returns the convergence of the Lyapunov spectrum. If
            'False', the function returns only the Lyapunov spectrum.

        step_convergence: int (optional)
            Number of steps between successive values stored for the convergence
            analysis of the Lyapunov spectrum.
        
        Returns
        -------
        spectrum_Lya: numpy.ndarray (of shape (n_ic, 2))
            The Lyapunov spectrum associated with the stroboscopic map.

        spectrum_Lya_convergence: numpy.ndarray (of shape (n_ic, 2, n_steps //
        step_convergence))
            If 'convergence' is 'True', this array contains the convergence of the
            Lyapunov spectrum.
        
        Example
        -------
        >>> classical_model = OpGrowthClassical(0.7, 0.3)
        >>> n_steps = 10 ** 4
        >>> X0 = np.array([[0, 0], [np.pi / 2, 0], [np.pi, 0], [3 * np.pi / 2, 0]])
        >>> classical_model.spectrum_Lyapunov_state(n_steps, X0, convergence = False)
        array([[0.0114297, -0.0114297],
               [0.00054985, -0.00054985],
               [0.04133776, -0.04133776],
               [0.00054985, -0.00054985]])

        These values are indicative and chaotic values change with tiny rounding 
        differences.
        """
        if not isinstance(n_steps, (int, np.integer)):
            raise TypeError("n_steps must be an integer.")
        if n_steps < 1:
            raise ValueError("n_steps must be a positive integer.")

        if not isinstance(ic_system, np.ndarray):
            raise TypeError("ic_system must be a numpy array.")
        if ic_system.ndim != 2 or ic_system.shape[1] != 2:
            raise ValueError("ic_system must have shape (n_ic, 2).")

        n_ic = ic_system.shape[0]
        A = np.array([np.eye(2) for _ in range(n_ic)]) 
        vec_norm = np.zeros((n_steps, n_ic, 2))

        if convergence:
            if not isinstance(step_convergence, (int, np.integer)):
                raise TypeError("step_convergence must be an integer.")
            if step_convergence < 1:
                raise ValueError("step_convergence must be a positive integer.")
            spectrum_Lya_convergence = np.zeros((n_ic, 2, n_steps // step_convergence)) 

            if step_convergence > n_steps:
                raise ValueError("step_convergence cannot exceed n_steps.")

        for i in range(n_steps):
            phi_next, c_next = self.Phi_J_state(ic_system[:, 0] - 2 * self.h, ic_system[:, 1])
            X_evolved = np.column_stack((phi_next, c_next)) 
            tangent_map = self.Jacobian_state(ic_system)

            transit_vectors = tangent_map @ A 
            transit_vectors, vec_norm[i] = MGS(transit_vectors) 
            A = transit_vectors / vec_norm[i][:, np.newaxis, :] 

            ic_system = X_evolved 

            if convergence and (i + 1) % step_convergence == 0:
                spectrum_Lya_convergence[:, :, ((i + 1) - step_convergence) // step_convergence] = np.sum(np.log(vec_norm[: i + 1]), axis = 0) / (i + 1)

        spectrum_Lya = np.sum(np.log(vec_norm), axis = 0) / n_steps

        if convergence:
            return spectrum_Lya, spectrum_Lya_convergence
        
        return spectrum_Lya

    def Psi_h_operator(self, X: np.ndarray) -> np.ndarray:
        r"""
        Evaluates the \Psi_h map which arises as the dynamics from the h-part of the
        classical limit of the super-Hamiltonian. 

        Parameters
        ----------
        X: numpy.ndarray (of shape (n, 8) where n is the number of points)
            Phase space vector.

        Returns
        -------
        mapH: numpy.ndarray (of shape (n, 8))
            h-part of the discrete map evaluated at X.

        Example
        -------
        >>> classical_model = OpGrowthClassical(0.7, 0.3)
        >>> X = np.array([[ 0.32321976,  0.41800655,  0.49922977, -0.41752702,  0.01299564, 0.23268779,  0.82180232,  0.13606272],
                          [-0.28976486,  0.02462802,  0.47567557, -0.68908815,  0.21582118, -0.07209985, -0.38495567,  0.8657711 ],
                          [ 0.11719779, -0.47433375, -0.32664515, -0.10860641, -0.48194396, 0.36462726, -0.00512841,  0.25550889],
                          [ 0.0976242 ,  0.30249138, -0.48789405, -0.53337829, -0.67227695, 0.51111386,  0.40972658, -0.42514333]])
        >>> classical_model.Psi_h_operator(X)
        array([[ 0.32321976, -0.56109117, -0.3303582 , -0.41752702,  0.01299564, -0.49453767, -0.69637285,  0.13606272],
               [-0.28976486, -0.18255076, -0.43994205, -0.68908815,  0.21582118, 0.19688968,  0.33856123,  0.8657711 ],
               [ 0.11719779,  0.55635011,  0.14887617, -0.10860641, -0.48194396, -0.34184199,  0.12697791,  0.25550889],
               [ 0.0976242 , -0.12157541,  0.5610357 , -0.53337829, -0.67227695, -0.61883645, -0.21483645, -0.42514333]])
        """
        mapH = np.empty(X.shape)

        c = np.cos(4 * self.h)
        s = np.sin(4 * self.h)

        mapH[:, 0] = X[:, 0]
        mapH[:, 1] = X[:, 1] * c - X[:, 2] * s
        mapH[:, 2] = X[:, 1] * s + X[:, 2] * c
        mapH[:, 3] = X[:, 3]
        mapH[:, 4] = X[:, 4]
        mapH[:, 5] = X[:, 5] * c - X[:, 6] * s
        mapH[:, 6] = X[:, 5] * s + X[:, 6] * c
        mapH[:, 7] = X[:, 7]

        return mapH

    def Psi_J_operator(self, X: np.ndarray) -> np.ndarray:
        r"""
        Evaluates the \Psi_J map which arises as the dynamics from the J-part of the
        classical limit of the super-Hamiltonian.

        Parameters
        ----------
        X: numpy.ndarray (of shape (n, 8) where n is the number of points)
            Phase space vector.

        Returns
        -------
        mapJ: numpy.ndarray (of shape (n, 8))
            J-part of the discrete map evaluated at X.

        Example
        -------
        >>> classical_model = OpGrowthClassical(0.7, 0.3)
        >>> X = np.array([[ 0.82299198, -0.30073122, -0.78357976,  0.39954752,  0.08261472, -0.68102951,  0.57399909,  0.2382628 ],
                          [-0.81281217, -0.96491866, -0.74094596,  0.72994953,  0.83018259, 0.2338789 ,  0.93329622, -0.9189809 ],
                          [-0.09353009,  0.22425877, -0.92932412,  0.98726577,  0.81507914, -0.97942272, -0.2601624 ,  0.43466391],
                          [-0.38930785,  0.31599879,  0.4945021 ,  0.02472214,  0.08462403, -0.74940136,  0.25961343, -0.63563148],
                          [-0.94702758,  0.13556254,  0.87871561,  0.96312359, -0.60752536, -0.18128569,  0.83365612, -0.18112656]])
        >>> classical_model.Psi_J_operator(X)
        array([[ 0.27988587,  0.0490976 ,  0.30886005,  0.82355385, -0.30798358, 1.03091265,  0.30132403, -0.54355124],
               [-0.81319719, -0.96628797,  0.74155164,  0.72933422,  0.82858839, 0.23253664, -0.93359498, -0.91867739],
               [ 0.56431384, -0.35820671, -0.04850893, -1.35498483,  0.76572446, -0.80595696, -0.12612229, -0.49062242],
               [ 0.73687254, -0.0747101 ,  0.32864465, -0.37031906,  0.3184884 , -0.41253105, -0.33347428, -0.60018448],
               [-0.09117305, -0.61760168,  0.95959022,  0.88257281, -0.07766874, 0.95990271,  0.81461823, -0.25335055]])
        """
        mapJ = np.empty(X.shape)

        r1 = X[:, 2] * X[:, 7] - X[:, 3] * X[:, 6]
        s1 = X[:, 0] * X[:, 1] + X[:, 4] * X[:, 5]
        c_r = np.cos(16 * self.J * r1)
        s_r = np.sin(16 * self.J * r1)
        c_s = np.cos(16 * self.J * s1)
        s_s = np.sin(16 * self.J * s1)

        mapJ[:, 0] = X[:, 5] * s_r + X[:, 0] * c_r
        mapJ[:, 1] = X[:, 4] * s_r + X[:, 1] * c_r
        mapJ[:, 2] = X[:, 2] * c_s - X[:, 3] * s_s
        mapJ[:, 3] = X[:, 2] * s_s + X[:, 3] * c_s
        mapJ[:, 4] = X[:, 4] * c_r - X[:, 1] * s_r
        mapJ[:, 5] = X[:, 5] * c_r - X[:, 0] * s_r
        mapJ[:, 6] = X[:, 6] * c_s - X[:, 7] * s_s
        mapJ[:, 7] = X[:, 6] * s_s + X[:, 7] * c_s
        
        return mapJ

    def stroboscopic_map_operator(self, n_steps: int, ic: np.ndarray) -> np.ndarray:
        r"""
        Evaluates the \Psi map which arises as the composition of the h and J discrete
        maps defined in the classical limit of the super-Hamiltonian.

        Parameters
        ----------
        n_steps: int
            Number of steps for which the system is evolved.

        ic: numpy.ndarray of shape (n_ic, 8)
            Initial conditions of the system. Each row corresponds to a phase space
            vector.

        Returns
        -------
        stroboscopic_map: numpy.ndarray of shape (n_steps + 1, n_ic, 8)
            Stroboscopic evolution of the system. The first index corresponds to the
            time step, the second index corresponds to the initial condition, and the
            third index corresponds to the phase space vector.

        Example
        -------
        >>> classical_model = OpGrowthClassical(0.7, 0.3)
        >>> n_steps = 10
        >>> ic = np.array([[1, -1, 2, 0, 1, -3, 1, 1], [0, 1, 0, 1, 2, 2, 2, 0]])
        >>> classical_model.stroboscopic_map_operator(n_steps, ic)[-1]
        array([[ 2.44032974,  1.67480566,  1.21635339,  1.29334025,  0.20683673, 1.53898487, -0.40766605,  1.87353268],
               [ 1.66201843,  0.06205488, -0.34930077, -2.17565665,  1.06801513, 0.32844384,  1.20313134, -1.91893053]])
        """
        if not isinstance(n_steps, (int, np.integer)):
            raise TypeError("n_steps must be an integer.")
        if n_steps < 1:
            raise ValueError("n_steps must be a positive integer.")

        if not isinstance(ic, np.ndarray):
            raise TypeError("ic must be a numpy array.")
        if ic.ndim != 2 or ic.shape[1] != 8:
            raise ValueError("ic must have shape (n_ic, 8).")

        stroboscopic_map = np.empty((n_steps + 1, len(ic), 8))

        stroboscopic_map[0] = ic
        for i in range(1, n_steps + 1):
            stroboscopic_map[i] = self.Psi_J_operator(self.Psi_h_operator(stroboscopic_map[i - 1]))

        return stroboscopic_map

    def Jacobian_h_operator(self, X: np.ndarray) -> np.ndarray:
        r"""
        Wrapper function for the Jacobian of the h-part of the classical operator map.
        """
        return Jacobian_h_operator_njit(self.h, X)

    def Jacobian_J_operator(self, X: np.ndarray) -> np.ndarray:
        r"""
        Wrapper function for the Jacobian of the J-part of the classical operator map.
        """
        return Jacobian_J_operator_njit(self.J, X)

    def spectrum_Lyapunov_operator(self, n_steps: int, ic_system: np.ndarray, convergence: bool = False, step_convergence: int = 10) -> np.ndarray | tuple:
        r"""
        Computes the Lyapunov spectrum of the 8-dimensional discrete Hamiltonian system
        of the form X_{n + 1} = \Psi(X_n) where X is the state vector and \Psi is the
        map associated with the classical operator dynamics.

        Parameters
        ----------
        n_steps: int
            Number of steps for which the system is evolved to compute the Lyapunov
            spectrum.

        ic_system: numpy.ndarray (of shape (n_ic, 8))
            Initial conditions. Note that the 'n_ic' state vectors should be obtained
            after a transient integration.

        convergence: bool (optional)
            If 'True', the function returns the convergence of the Lyapunov spectrum. If
            'False', the function returns only the Lyapunov spectrum.

        step_convergence: int (optional)
            Number of steps between successive values stored for the convergence
            analysis of the Lyapunov spectrum.
        
        Returns
        -------
        spectrum_Lya: numpy.ndarray (of shape (n_ic, 8))
            The Lyapunov spectrum associated with the stroboscopic map.

        spectrum_Lya_convergence: numpy.ndarray (of shape (n_ic, 8, n_steps //
        step_convergence))
            If 'convergence' is 'True', this array contains the convergence of the
            Lyapunov spectrum.
        
        Example
        -------
        >>> classical_model = OpGrowthClassical(0.7, 0.3)
        >>> n_steps = 10 ** 4
        >>> X0 = np.array([[ 0.12109215, -0.81706863,  0.45662217, -0.61661256,  0.41478949, 0.72347074,  0.82857501, -0.07534678],
                        [ 0.31692489,  0.05429491,  0.45188904, -0.76179327,  0.88985526, 0.08077823,  0.64622063,  0.01680975],
                        [-0.00993901,  0.27996637,  0.17370688, -0.84481813,  0.80555661, -0.19393585, -0.02059491, -0.68375627],
                        [-0.1305829 , -0.56344927,  0.43106944,  0.68069667, -0.17196889, -0.61382237,  0.91302925, -0.07411115]])
        >>> classical_model.spectrum_Lyapunov_operator(n_steps, X0, convergence = False)
        array([[ 3.22086410e-01,  8.25164210e-04,  3.19093451e-04, 2.64999912e-05, -8.41099410e-05, -1.18161123e-04, -8.52064795e-04, -3.22202831e-01],
               [ 1.97481223e-01,  1.32949851e-01,  4.99743335e-04, 2.95891458e-04, -5.49703743e-05, -7.16277188e-04, -1.32700510e-01, -1.97754951e-01],
               [ 1.94952570e-01,  1.23496132e-01,  7.58094790e-04, -2.84825587e-05, -4.46817661e-04, -3.15629464e-04, -1.22856452e-01, -1.95559416e-01],
               [ 2.15595325e-01,  8.21184554e-04,  2.58520067e-04, 2.50771174e-04, -2.06434514e-04, -2.38799667e-04, -8.14977709e-04, -2.15665589e-01]])

        These values are indicative and chaotic values change with tiny rounding 
        differences.
        """
        if not isinstance(n_steps, (int, np.integer)):
            raise TypeError("n_steps must be an integer.")
        if n_steps < 1:
            raise ValueError("n_steps must be a positive integer.")

        if not isinstance(ic_system, np.ndarray):
            raise TypeError("ic_system must be a numpy array.")
        if ic_system.ndim != 2 or ic_system.shape[1] != 8:
            raise ValueError("ic_system must have shape (n_ic, 8).")

        n_ic = ic_system.shape[0]
        A = np.array([np.eye(8) for _ in range(n_ic)])
        vec_norm = np.zeros((n_steps, n_ic, 8)) 

        if convergence:
            if not isinstance(step_convergence, (int, np.integer)):
                raise TypeError("step_convergence must be an integer.")
            if step_convergence < 1:
                raise ValueError("step_convergence must be a positive integer.")
            spectrum_Lya_convergence = np.zeros((n_ic, 8, n_steps // step_convergence))

            if step_convergence > n_steps:
                raise ValueError("step_convergence cannot exceed n_steps.")

        for i in range(n_steps):
            X_h = self.Psi_h_operator(ic_system)
            X_evolved = self.Psi_J_operator(X_h)

            Jac_h = self.Jacobian_h_operator(ic_system)
            Jac_J = self.Jacobian_J_operator(X_h)
            tangent_map = Jac_J @ Jac_h 

            transit_vectors = tangent_map @ A 
            transit_vectors, vec_norm[i] = MGS(transit_vectors)
            A = transit_vectors / vec_norm[i][:, np.newaxis, :]

            ic_system = X_evolved

            if convergence and (i + 1) % step_convergence == 0:
                spectrum_Lya_convergence[:, :, ((i + 1) - step_convergence) // step_convergence] = np.sum(np.log(vec_norm[: i + 1]), axis = 0) / (i + 1)

        spectrum_Lya = np.sum(np.log(vec_norm), axis = 0) / n_steps

        if convergence:
            return spectrum_Lya, spectrum_Lya_convergence
        
        return spectrum_Lya

    def __str__(self):
        str1 = "Classical analysis of the state/operator dynamics of the LMG model. Parameters:\n"
        str2 = f"h = {self.h}, \n"
        str3 = f"J = {self.J}."

        return str1 + str2 + str3