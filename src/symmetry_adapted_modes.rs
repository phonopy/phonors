//! Phonon modes and their degenerate sets found from the little group of q.
//!
//! This is the Rust version of `_run_modes` with align=False in
//! `phonopy/phonon/symmetry_adapted_modes.py`, which is its reference and
//! which `diagonalize_dynamical_matrices_by_symmetry` there calls for the
//! q-points whose little group is not trivial.  Each function here has the
//! name of the function of that module that it corresponds to, and "step n"
//! refers to the steps 1-6 in the docstring of the class
//! `SymmetryAdaptedModes` there.  Step 5 is not run.  Steps 1-3 are run with
//! one random matrix Y given by the caller, and a q-point with a subspace
//! that is not irreducible is reported to the caller, which runs it again
//! with another Y as `_run_modes` does.  Two differences from the Python
//! functions are kept on purpose:
//!
//! - A list of subspaces U_k is passed as the eigenvectors of X with the
//!   column bounds of each U_k, not as a list of matrices.
//! - `run_modes` runs steps 1-4 and 6 for one q-point and one Y, and rayon
//!   runs it for the q-points in parallel, while `_run_modes` runs all the
//!   q-points together stage by stage.
//!
//! `get_little_groups_of_qpoints` is separate from them.  It finds the
//! operations of the little group of each q-point, which the caller gives
//! to `run_symmetry_adapted_modes`.
//!
//! The equations and symbols are those of `doc/phonon-irreps.md` and
//! `doc/symmetry-adapted-modes.md` of phonopy:
//!
//! - q: q-point in crystallographic coordinates (row vector).
//! - x_j: position of atom j in crystallographic coordinates.
//! - S = {R|t}: space-group operation with integer rotation R and
//!   translation t in crystallographic coordinates.
//! - Theta: complex conjugation.  An operation of the little group of q is
//!   either a unitary operation S or an antiunitary operation S Theta,
//!   which doc/phonon-irreps.md writes S_q and S^star Theta.
//! - G = q R^-1 - q for S and G = -q R^-1 - q for S Theta.  S or S Theta
//!   belongs to the little group of q when G is an integer vector.
//! - T: 3N x 3N representation matrix of an operation, acting on C-type
//!   eigenvectors e at q as e -> T e for S and e -> T conj(e) for S Theta.
//!
//! The steps of one q-point run single-threaded, and rayon spreads the
//! q-points over cores.  faer is built without its rayon feature, so its
//! matrix products run single-threaded (`Par::Seq`) inside this loop.
//!
//! Matrices are row-major slices of `Cmplx`.  A matrix of column vectors,
//! such as the eigenvectors, has shape `(num_band, num_vecs)`, so that
//! component `a` of vector `v` is at `a * num_vecs + v`, as in numpy.

use std::f64::consts::PI;

use faer::linalg::matmul::matmul;
use faer::mat::{Mat, MatRef};
use faer::{c64, Accum, Par};
use rayon::prelude::*;

use crate::common::{
    cmplx_add, cmplx_conj, cmplx_mul, cmplx_scale, vecmat_di, Cmplx, MatD, MatI, Vec3D, CMPLX_ZERO,
};
use crate::diagonalize::{cmplx_as_c64, eigsh_one, EvdScratch};

/// Data of the space-group operations that do not depend on q.
///
/// Counterpart of `_SpaceGroupData`, with the arrays that
/// `_get_little_group_operations` uses.  The operations are indexed by
/// `s = 0..num_ops` in all the arrays.
pub struct SpaceGroupData<'a> {
    /// R_cart, rotation matrices in Cartesian coordinates.
    pub rotations_cartesian: &'a [MatD],
    /// R^-1 in crystallographic coordinates, integer matrices.
    pub inverse_rotations: &'a [MatI],
    /// t in crystallographic coordinates.
    pub translations: &'a [Vec3D],
    /// `permutations[s * num_atom + j']` is the atom j to which operation s
    /// sends atom j'.  Every value is smaller than `num_atom`.
    pub permutations: &'a [usize],
    /// Positions symmetrized over the space group, `(num_atom, 3)`.
    pub positions: &'a [Vec3D],
}

/// Tolerances of the steps, given by the caller.
///
/// They are `SUBSPACE_TOLERANCE`, `CHARACTER_TOLERANCE` and
/// `IRREDUCIBILITY_TOLERANCE` of the Python module.
#[derive(Clone, Copy)]
pub struct Tolerances {
    /// Relative tolerance of `get_eigenspaces_of_x`.
    pub subspace: f64,
    /// Tolerance of `group_by_characters`.
    pub character: f64,
    /// Tolerance of `is_irreducible`.
    pub irreducibility: f64,
}

/// Representation matrix T of one little-group operation at q.
///
/// Counterpart of `LittleGroupOperation`.  T is
///
/// ```text
/// T[3j + a, 3j' + b] = R_cart[a, b] * phases[j'] * delta(j, permutation[j'])
/// ```
///
/// with T = V(G) Gamma^{C, q}(S) for a unitary operation S and
/// T = V(G) Gamma^{C, -q}(S) for an antiunitary operation S Theta (Eqs.
/// phirreps_t and phirreps_t_anti in doc/phonon-irreps.md).  It is kept as
/// the permutation of atoms, one phase per atom and the 3 x 3 rotation.
struct LittleGroupOperation<'a> {
    rotation_cartesian: MatD,
    /// Atom j' is sent to atom j = permutation[j'].
    permutation: &'a [usize],
    /// phases[j'] = exp(2 pi i (G . x_j - (q + G) . t)) with
    /// j = permutation[j'] (Eq. phirreps_phase in doc/phonon-irreps.md).
    phases: Vec<Cmplx>,
    is_antiunitary: bool,
}

impl LittleGroupOperation<'_> {
    /// Write T v, or T conj(v) for an antiunitary operation, into `out`.
    ///
    /// `vecs` and `out` are `(num_atom * 3, num_vecs)`.  For each column v,
    /// the component of atom j' is rotated, multiplied by phases[j'] and
    /// placed at atom permutation[j'].
    fn transform_vectors(&self, vecs: &[Cmplx], num_vecs: usize, out: &mut [Cmplx]) {
        let rot = &self.rotation_cartesian;
        for (atom_src, &atom_dst) in self.permutation.iter().enumerate() {
            let phase = self.phases[atom_src];
            for v in 0..num_vecs {
                let mut comps = [CMPLX_ZERO; 3];
                for b in 0..3 {
                    let z = vecs[(3 * atom_src + b) * num_vecs + v];
                    comps[b] = if self.is_antiunitary {
                        cmplx_conj(z)
                    } else {
                        z
                    };
                }
                for a in 0..3 {
                    let mut acc = CMPLX_ZERO;
                    for b in 0..3 {
                        acc = cmplx_add(acc, cmplx_scale(rot[a][b], comps[b]));
                    }
                    out[(3 * atom_dst + a) * num_vecs + v] = cmplx_mul(phase, acc);
                }
            }
        }
    }

    /// Write T M T^dagger, or T conj(M) T^dagger for an antiunitary
    /// operation, into `out`.
    ///
    /// `mat` and `out` are `(num_atom * 3, num_atom * 3)`.  The 3 x 3 block
    /// M[j', k'] of atoms j' and k' becomes the block at atoms
    /// (permutation[j'], permutation[k']):
    ///
    /// ```text
    /// phases[j'] * conj(phases[k']) * R_cart M[j', k'] R_cart^T
    /// ```
    fn transform_matrix(&self, mat: &[Cmplx], out: &mut [Cmplx]) {
        let num_band = 3 * self.permutation.len();
        let rot = &self.rotation_cartesian;
        for (row_src, &row_dst) in self.permutation.iter().enumerate() {
            for (col_src, &col_dst) in self.permutation.iter().enumerate() {
                let phase = cmplx_mul(self.phases[row_src], cmplx_conj(self.phases[col_src]));
                let mut block = [[CMPLX_ZERO; 3]; 3];
                for c in 0..3 {
                    for d in 0..3 {
                        let z = mat[(3 * row_src + c) * num_band + 3 * col_src + d];
                        block[c][d] = if self.is_antiunitary {
                            cmplx_conj(z)
                        } else {
                            z
                        };
                    }
                }
                // block R_cart^T
                let mut right = [[CMPLX_ZERO; 3]; 3];
                for c in 0..3 {
                    for b in 0..3 {
                        for d in 0..3 {
                            right[c][b] =
                                cmplx_add(right[c][b], cmplx_scale(rot[b][d], block[c][d]));
                        }
                    }
                }
                for a in 0..3 {
                    for b in 0..3 {
                        let mut acc = CMPLX_ZERO;
                        for c in 0..3 {
                            acc = cmplx_add(acc, cmplx_scale(rot[a][c], right[c][b]));
                        }
                        out[(3 * row_dst + a) * num_band + 3 * col_dst + b] = cmplx_mul(phase, acc);
                    }
                }
            }
        }
    }
}

/// Write which operations belong to the little group of each q-point.
///
/// Counterpart of `_get_little_groups_of_qpoints`, parallel over the
/// q-points.  S_s belongs to the little group of q when q R_s^-1 - q is an
/// integer vector, and S_s Theta when -q R_s^-1 - q is, where each component
/// is taken as an integer when it is within `qpoint_tolerance` of the
/// nearest one.  With nq q-points and num_ops operations:
///
/// - `qpoints`: `(nq, 3)`.
/// - `inverse_rotations`: R_s^-1 in crystallographic coordinates, integer
///   matrices, `(num_ops, 3, 3)`.
/// - `is_unitary`, `is_antiunitary`: `(nq, num_ops)`, receive whether S_s
///   and S_s Theta belong to the little group of each q-point.  Without
///   time reversal, `is_antiunitary` is all false.
pub fn get_little_groups_of_qpoints(
    qpoints: &[Vec3D],
    inverse_rotations: &[MatI],
    with_time_reversal: bool,
    qpoint_tolerance: f64,
    is_unitary: &mut [bool],
    is_antiunitary: &mut [bool],
) {
    let num_ops = inverse_rotations.len();
    if num_ops == 0 {
        return;
    }
    let is_integer = |x: f64| (x - x.round()).abs() <= qpoint_tolerance;
    is_unitary
        .par_chunks_mut(num_ops)
        .zip(is_antiunitary.par_chunks_mut(num_ops))
        .zip(qpoints)
        .for_each(|((unitary, antiunitary), q)| {
            for (s, inv_rot) in inverse_rotations.iter().enumerate() {
                let q_dst = vecmat_di(*q, inv_rot);
                unitary[s] = (0..3).all(|a| is_integer(q_dst[a] - q[a]));
                antiunitary[s] = with_time_reversal && (0..3).all(|a| is_integer(-q_dst[a] - q[a]));
            }
        });
}

/// Return the operations of the little group of q, unitary ones first.
///
/// Counterpart of `_get_little_group_operations`.  `is_unitary` and
/// `is_antiunitary` are the rows of `get_little_groups_of_qpoints` for
/// `qpoint`, of length num_ops.  Within each part, the operations are in the
/// order of `data`.  In the loop, sign is +1 for S and -1 for S Theta, and
/// q_dst = sign q R^-1 = q + G, so that
///
/// ```text
/// phases[j'] = exp(2 pi i (G . x_j - q_dst . t)),
/// ```
///
/// where j = permutation_s[j'].
fn get_little_group_operations<'a>(
    qpoint: &Vec3D,
    data: &SpaceGroupData<'a>,
    is_unitary: &[bool],
    is_antiunitary: &[bool],
) -> Vec<LittleGroupOperation<'a>> {
    let num_atom = data.positions.len();
    let mut operations = Vec::new();
    for (sign, members, antiunitary) in [(1.0, is_unitary, false), (-1.0, is_antiunitary, true)] {
        for (s, _) in members.iter().enumerate().filter(|(_, &member)| member) {
            let q_dst = vecmat_di(*qpoint, &data.inverse_rotations[s]).map(|x| sign * x);
            let permutation = &data.permutations[s * num_atom..(s + 1) * num_atom];
            let translation = &data.translations[s];
            let q_dot_t: f64 = (0..3).map(|a| q_dst[a] * translation[a]).sum();
            let phases = permutation
                .iter()
                .map(|&atom_dst| {
                    let position = &data.positions[atom_dst];
                    let g_dot_x: f64 = (0..3).map(|a| (q_dst[a] - qpoint[a]) * position[a]).sum();
                    let angle = 2.0 * PI * (g_dot_x - q_dot_t);
                    [angle.cos(), angle.sin()]
                })
                .collect();
            operations.push(LittleGroupOperation {
                rotation_cartesian: data.rotations_cartesian[s],
                permutation,
                phases,
                is_antiunitary: antiunitary,
            });
        }
    }
    operations
}

/// Return <M>, the average of M over the little group.
///
/// Counterpart of `_symmetrize`.  <M> = (sum over operations of
/// T M T^dagger, with M replaced by conj(M) for antiunitary ones) / (number
/// of operations), made Hermitian by (<M> + <M>^dagger) / 2.  `mat` is
/// `(num_band, num_band)`.  `_symmetrize` takes a stack of matrices, and
/// here it is called once for each.
fn symmetrize(operations: &[LittleGroupOperation], mat: &[Cmplx], num_band: usize) -> Vec<Cmplx> {
    let mut mat_sum = vec![CMPLX_ZERO; num_band * num_band];
    let mut transformed = vec![CMPLX_ZERO; num_band * num_band];
    for op in operations {
        op.transform_matrix(mat, &mut transformed);
        for (acc, z) in mat_sum.iter_mut().zip(&transformed) {
            *acc = cmplx_add(*acc, *z);
        }
    }
    let scale = 1.0 / operations.len() as f64;
    let mut mat_sym = vec![CMPLX_ZERO; num_band * num_band];
    for i in 0..num_band {
        for j in 0..num_band {
            let z = cmplx_add(
                mat_sum[i * num_band + j],
                cmplx_conj(mat_sum[j * num_band + i]),
            );
            mat_sym[i * num_band + j] = cmplx_scale(0.5 * scale, z);
        }
    }
    mat_sym
}

/// Return the eigenvalues and eigenvectors of Hermitian matrices.
///
/// Counterpart of `_eigh`.  Each matrix is `(n, n)` with n given by its
/// length, and n may differ between the matrices.  The eigenvalues are in
/// ascending order and the eigenvectors are in columns.
fn eigh(mats: &[Vec<Cmplx>]) -> Vec<(Vec<f64>, Vec<Cmplx>)> {
    mats.iter()
        .map(|mat| {
            let size = (mat.len() as f64).sqrt().round() as usize;
            let mut vals = vec![0.0; size];
            let mut vecs = vec![CMPLX_ZERO; size * size];
            let mut scratch = EvdScratch::new(size);
            eigsh_one(mat, size, &mut vals, &mut vecs, &mut scratch);
            (vals, vecs)
        })
        .collect()
}

/// Return the bounds of the eigenspaces of X of step 2.
///
/// Counterpart of `_get_eigenspaces_of_x`, which returns the bases U_k
/// themselves.  Here, columns `bounds[k]..bounds[k+1]` of the eigenvectors
/// of X span U_k.  Neighbouring eigenvalues with
/// lambda_(i+1) - lambda_i <= subspace_tolerance * max(max|lambda|, 1) are
/// put in the same subspace.  `x_vals` are in ascending order.  Each U_k is
/// invariant under the operations.  It is irreducible except by chance, and
/// this is checked by `is_irreducible`.
fn get_eigenspaces_of_x(x_vals: &[f64], subspace_tolerance: f64) -> Vec<usize> {
    let num_band = x_vals.len();
    let max_abs = x_vals.iter().fold(1.0_f64, |acc, val| acc.max(val.abs()));
    let tolerance = subspace_tolerance * max_abs;
    let mut bounds = vec![0];
    for i in 1..num_band {
        if x_vals[i] - x_vals[i - 1] > tolerance {
            bounds.push(i);
        }
    }
    bounds.push(num_band);
    bounds
}

/// Return chi_k(S) = Tr(U_k^dagger T(S) U_k) for the unitary S.
///
/// Counterpart of `_get_characters`.  The bases side by side,
/// U = (U_1, U_2, ...), are the eigenvectors `x_vecs` of X,
/// `(num_band, num_band)`, and `bounds` are those of `get_eigenspaces_of_x`.
/// Each unitary operation, `operations[..num_unitary]`, is applied once to
/// U, and chi_k(S) = Tr(U_k^dagger (T(S) U)_k), where (T(S) U)_k are the
/// columns `bounds[k]..bounds[k+1]` of T(S) U.  `characters[k][s]` is chi_k
/// of operation s.
fn get_characters(
    operations: &[LittleGroupOperation],
    num_unitary: usize,
    x_vecs: &[Cmplx],
    bounds: &[usize],
) -> Vec<Vec<Cmplx>> {
    let num_band = bounds[bounds.len() - 1];
    let mut characters = vec![vec![CMPLX_ZERO; num_unitary]; bounds.len() - 1];
    let mut transformed = vec![CMPLX_ZERO; num_band * num_band];
    for (s, op) in operations[..num_unitary].iter().enumerate() {
        op.transform_vectors(x_vecs, num_band, &mut transformed);
        for (k, chars) in characters.iter_mut().enumerate() {
            let mut acc = CMPLX_ZERO;
            for a in 0..num_band {
                for idx in a * num_band + bounds[k]..a * num_band + bounds[k + 1] {
                    acc = cmplx_add(acc, cmplx_mul(cmplx_conj(x_vecs[idx]), transformed[idx]));
                }
            }
            chars[s] = acc;
        }
    }
    characters
}

/// Return whether every invariant subspace U_k is irreducible.
///
/// Counterpart of `_is_irreducible`.  U_k is irreducible if and only if
/// n_V = 1 for V = U_k, where n_V is defined around Eq.
/// phirreps_irreducibility in doc/phonon-irreps.md.  With the number
/// |G_q| = num_unitary of unitary operations, n^G_V of Eq.
/// phirreps_irreducibility_sums is
///
/// ```text
/// n^G_V = sum over S in G_q of |chi_k(S)|^2 / |G_q|,
/// ```
///
/// and n^A_V of the same equation is given by `get_antiunitary_sum`.
///
/// - When A_q is empty, n_V = n^G_V.
/// - When A_q is not empty, n_V = (n^G_V + n^A_V) / 2
///   (Eq. phirreps_irreducibility).  n^G_V = 1 means that U_k is
///   irreducible under G_q alone, and then it is irreducible under G_q and
///   A_q together.  n^A_V is therefore computed only for the subspaces with
///   n^G_V other than 1.
///
/// n^G_V and n_V are compared with 1 by `irreducibility_tolerance`.
/// `x_vecs` and `bounds` give U_k as in `get_characters`, and `characters`
/// are those of `get_characters`.
fn is_irreducible(
    operations: &[LittleGroupOperation],
    num_unitary: usize,
    x_vecs: &[Cmplx],
    bounds: &[usize],
    characters: &[Vec<Cmplx>],
    irreducibility_tolerance: f64,
) -> bool {
    let num_band = bounds[bounds.len() - 1];
    let unitary_sums: Vec<f64> = characters
        .iter()
        .map(|chars| {
            chars.iter().map(|z| z[0] * z[0] + z[1] * z[1]).sum::<f64>() / num_unitary as f64
        })
        .collect();
    if num_unitary == operations.len() {
        unitary_sums
            .iter()
            .all(|n_g| (n_g - 1.0).abs() < irreducibility_tolerance)
    } else {
        unitary_sums.iter().enumerate().all(|(k, &n_g)| {
            (n_g - 1.0).abs() < irreducibility_tolerance || {
                let columns: Vec<usize> = (bounds[k]..bounds[k + 1]).collect();
                let basis = select_columns(x_vecs, num_band, &columns);
                let n_a = get_antiunitary_sum(operations, num_unitary, &basis, columns.len());
                ((n_g + n_a) / 2.0 - 1.0).abs() < irreducibility_tolerance
            }
        })
    }
}

/// Return n^A_V of Eq. phirreps_irreducibility_sums for V = basis.
///
/// Counterpart of `_get_antiunitary_sum`:
///
/// ```text
/// n^A_V = sum over S Theta in A_q of
///         tr(Gamma_V(S Theta) conj(Gamma_V(S Theta))) / |G_q|
/// ```
///
/// with Gamma_V(S Theta) = V^dagger T(S Theta) conj(V) (Eq.
/// phirreps_gamma_u_anti in doc/phonon-irreps.md), where
/// `transform_vectors` of an antiunitary operation gives T(S Theta) conj(V).
/// The antiunitary operations are `operations[num_unitary..]`, and |G_q| is
/// num_unitary.  `basis` is an orthonormal basis V of an invariant subspace,
/// `(num_band, dim)`.
fn get_antiunitary_sum(
    operations: &[LittleGroupOperation],
    num_unitary: usize,
    basis: &[Cmplx],
    dim: usize,
) -> f64 {
    let num_band = basis.len() / dim;
    let mut transformed = vec![CMPLX_ZERO; basis.len()];
    let mut antiunitary_sum = 0.0;
    for op in &operations[num_unitary..] {
        op.transform_vectors(basis, dim, &mut transformed);
        let gamma = mat_mul(
            mat_ref(basis, num_band, dim).adjoint(),
            mat_ref(&transformed, num_band, dim),
        );
        for i in 0..dim {
            for j in 0..dim {
                // Re(gamma[i, j] * conj(gamma[j, i]))
                let (z, w) = (gamma[i * dim + j], gamma[j * dim + i]);
                antiunitary_sum += z[0] * w[0] + z[1] * w[1];
            }
        }
    }
    antiunitary_sum / num_unitary as f64
}

/// Group the subspaces by their characters of the unitary operations.
///
/// Counterpart of `_group_by_characters` (step 3).  Subspaces k and k'
/// belong to the same type when max over the unitary S of
/// |chi_k(S) - chi_k'(S)| < character_tolerance.  The identity E is one of
/// the unitary operations, and chi_k(E) = d_k, so subspaces of the same type
/// have the same dimension.  `characters` are those of `get_characters`.
///
/// Every pair of subspaces is compared first.  The first subspace of each
/// type is one that no earlier subspace has the same characters as, and the
/// members of the type are the subspaces with its characters.  When "the
/// same characters" is not transitive within the tolerance, a subspace can
/// be counted in two types or in none, and this is returned as the error,
/// whose message has no full stop so that the caller can append the
/// q-point.
///
/// One list of members k is returned for each type mu, in increasing order
/// of k, and the types are in the order in which their first subspace
/// appears.  The characters of each type, which the Python function also
/// returns, are not returned, because `get_modes` does not need them.
fn group_by_characters(
    characters: &[Vec<Cmplx>],
    character_tolerance: f64,
) -> Result<Vec<Vec<usize>>, String> {
    let num_subspaces = characters.len();
    let is_same: Vec<Vec<bool>> = characters
        .iter()
        .map(|chars| {
            characters
                .iter()
                .map(|other| {
                    let max_diff = chars
                        .iter()
                        .zip(other)
                        .map(|(a, b)| (a[0] - b[0]).hypot(a[1] - b[1]))
                        .fold(0.0_f64, f64::max);
                    max_diff < character_tolerance
                })
                .collect()
        })
        .collect();
    let irrep_types: Vec<Vec<usize>> = (0..num_subspaces)
        .filter(|&k| !is_same[k][..k].iter().any(|&same| same))
        .map(|first| (0..num_subspaces).filter(|&k| is_same[first][k]).collect())
        .collect();
    let mut counted: Vec<usize> = irrep_types.iter().flatten().copied().collect();
    counted.sort_unstable();
    if counted.iter().copied().eq(0..num_subspaces) {
        Ok(irrep_types)
    } else {
        Err(format!(
            "Subspaces could not be grouped by their characters within \
             CHARACTER_TOLERANCE={character_tolerance:e}"
        ))
    }
}

/// Subspaces U_k of step 2 and their types of step 3.
struct IrreducibleDecomposition {
    /// Columns `bounds[k]..bounds[k+1]` of the eigenvectors of X span U_k.
    bounds: Vec<usize>,
    /// Members k of each type, from `group_by_characters`.
    irrep_types: Vec<Vec<usize>>,
}

/// Run steps 2 and 3.
///
/// Counterpart of `_get_irreducible_decomposition`.  The subspaces U_k of
/// `get_eigenspaces_of_x` are grouped into types by `group_by_characters`
/// only when every U_k is irreducible by `is_irreducible`, and `Ok(None)` is
/// returned when a subspace is not.  `x_vals` and `x_vecs` are the
/// eigenvalues and eigenvectors of X.  The error is that of
/// `group_by_characters`.
fn get_irreducible_decomposition(
    operations: &[LittleGroupOperation],
    num_unitary: usize,
    x_vals: &[f64],
    x_vecs: &[Cmplx],
    tolerances: &Tolerances,
) -> Result<Option<IrreducibleDecomposition>, String> {
    let bounds = get_eigenspaces_of_x(x_vals, tolerances.subspace);
    let characters = get_characters(operations, num_unitary, x_vecs, &bounds);
    let decomposition = if is_irreducible(
        operations,
        num_unitary,
        x_vecs,
        &bounds,
        &characters,
        tolerances.irreducibility,
    ) {
        Some(IrreducibleDecomposition {
            irrep_types: group_by_characters(&characters, tolerances.character)?,
            bounds,
        })
    } else {
        None
    };
    Ok(decomposition)
}

/// Eigenvalues, eigenvectors and degenerate sets of `SymmetryAdaptedModes`.
///
/// Counterpart of `_Modes` without the characters, which are not needed
/// here.
struct Modes {
    /// Eigenvalues of D_sym of the bands, in ascending order, `(num_band,)`.
    eigenvalues: Vec<f64>,
    /// Column i is the eigenvector of band i, `(num_band, num_band)`.
    eigenvectors: Vec<Cmplx>,
    /// Band indices of each degenerate set.
    degenerate_sets: Vec<Vec<usize>>,
}

/// Run the rest of step 4 and step 6.
///
/// Counterpart of `_get_modes` with align=False.  `irrep_types` are those
/// of `get_irreducible_decomposition`, `bases` are B_mu of step 4,
/// `(num_band, m_mu d_mu)`, and `eigenpairs` are the eigenvalues and
/// eigenvectors of B_mu^dagger D_sym B_mu, for each type mu.  Within a type
/// mu, the eigenvalues are taken in consecutive chunks of d_mu, where d_mu
/// is the number of columns of B_mu divided by the number m_mu of subspaces
/// of the type, and the eigenvalue of a set is the mean of its chunk.  In
/// step 6 the sets are sorted by their eigenvalues with a stable sort, as
/// `np.argsort(kind="stable")`, and each band of a set gets the eigenvalue
/// of the set.
fn get_modes(
    irrep_types: &[Vec<usize>],
    bases: &[Vec<Cmplx>],
    eigenpairs: &[(Vec<f64>, Vec<Cmplx>)],
    num_band: usize,
) -> Modes {
    let mut eigvals: Vec<f64> = Vec::new();
    // Eigenvectors of each set, (num_band, dim)
    let mut eigvecs: Vec<Vec<Cmplx>> = Vec::new();
    for ((members, basis), (vals, vecs_in_basis)) in irrep_types.iter().zip(bases).zip(eigenpairs) {
        let width = vals.len();
        let dim = width / members.len();
        let vecs = mat_mul(
            mat_ref(basis, num_band, width),
            mat_ref(vecs_in_basis, width, width),
        );
        for k in 0..members.len() {
            let chunk = k * dim..(k + 1) * dim;
            eigvals.push(vals[chunk.clone()].iter().sum::<f64>() / dim as f64);
            let mut set_vecs = Vec::with_capacity(num_band * dim);
            for a in 0..num_band {
                set_vecs.extend_from_slice(&vecs[a * width + chunk.start..a * width + chunk.end]);
            }
            eigvecs.push(set_vecs);
        }
    }

    // Step 6
    let mut order: Vec<usize> = (0..eigvals.len()).collect();
    order.sort_by(|&i, &j| eigvals[i].total_cmp(&eigvals[j]));
    let mut eigenvalues = Vec::with_capacity(num_band);
    let mut eigenvectors = vec![CMPLX_ZERO; num_band * num_band];
    let mut degenerate_sets = Vec::with_capacity(order.len());
    let mut start = 0;
    for &k in &order {
        let dim = eigvecs[k].len() / num_band;
        for a in 0..num_band {
            eigenvectors[a * num_band + start..a * num_band + start + dim]
                .copy_from_slice(&eigvecs[k][a * dim..(a + 1) * dim]);
        }
        eigenvalues.resize(start + dim, eigvals[k]);
        degenerate_sets.push((start..start + dim).collect());
        start += dim;
    }
    Modes {
        eigenvalues,
        eigenvectors,
        degenerate_sets,
    }
}

/// Run steps 1-4 and 6 for one q-point and one matrix Y.
///
/// Counterpart of `_run_modes` with align=False, for one q-point and one of
/// its attempts.  `operations` are those of `get_little_group_operations`,
/// `dynamical_matrix` is `(num_band, num_band)`, and `random_matrix` is that
/// of `_get_random_hermitian_matrix` for the seed of the attempt.
/// `Ok(None)` is returned when a subspace is not irreducible, and then
/// `_run_modes` would try the next Y, which is left to the caller.  The
/// error is that of `group_by_characters`.
fn run_modes(
    operations: &[LittleGroupOperation],
    dynamical_matrix: &[Cmplx],
    random_matrix: &[Cmplx],
    num_band: usize,
    tolerances: &Tolerances,
) -> Result<Option<Modes>, String> {
    let num_unitary = operations.iter().filter(|op| !op.is_antiunitary).count();

    // Steps 1-3
    let x = symmetrize(operations, random_matrix, num_band);
    let dm_sym = symmetrize(operations, dynamical_matrix, num_band);
    let mut x_vals = vec![0.0; num_band];
    let mut x_vecs = vec![CMPLX_ZERO; num_band * num_band];
    eigsh_one(
        &x,
        num_band,
        &mut x_vals,
        &mut x_vecs,
        &mut EvdScratch::new(num_band),
    );
    let decomposition =
        get_irreducible_decomposition(operations, num_unitary, &x_vals, &x_vecs, tolerances)?;

    // Step 4
    let modes = decomposition.map(
        |IrreducibleDecomposition {
             bounds,
             irrep_types,
         }| {
            let bases: Vec<Vec<Cmplx>> = irrep_types
                .iter()
                .map(|members| {
                    let columns: Vec<usize> = members
                        .iter()
                        .flat_map(|&k| bounds[k]..bounds[k + 1])
                        .collect();
                    select_columns(&x_vecs, num_band, &columns)
                })
                .collect();
            let blocks: Vec<Vec<Cmplx>> = bases
                .iter()
                .map(|basis| {
                    let width = basis.len() / num_band;
                    let basis_ref = mat_ref(basis, num_band, width);
                    let dm_basis = mat_mul(mat_ref(&dm_sym, num_band, num_band), basis_ref);
                    mat_mul(basis_ref.adjoint(), mat_ref(&dm_basis, num_band, width))
                })
                .collect();
            // Rest of step 4 and step 6
            get_modes(&irrep_types, &bases, &eigh(&blocks), num_band)
        },
    );
    Ok(modes)
}

/// Write the modes of the bands at one q-point.
///
/// Runs `run_modes` with the operations of `get_little_group_operations`,
/// and writes its result as `diagonalize_dynamical_matrices_by_symmetry`
/// does for each q-point: the eigenvalues, the eigenvectors in columns, and
/// `degenerate_ids[band_set] = band_set[0]` for each degenerate set.
/// `dynamical_matrix` and `eigenvectors` are `(num_band, num_band)`,
/// `random_matrix` is that of `_get_random_hermitian_matrix`, and
/// `is_unitary` and `is_antiunitary` are the rows of
/// `get_little_groups_of_qpoints` for `qpoint`.  Returns whether the subspaces
/// were irreducible; when they were not, nothing is written.  The error is
/// that of `group_by_characters` with `qpoint` appended.
fn run_modes_at_qpoint(
    qpoint: &Vec3D,
    dynamical_matrix: &[Cmplx],
    random_matrix: &[Cmplx],
    is_unitary: &[bool],
    is_antiunitary: &[bool],
    data: &SpaceGroupData,
    tolerances: &Tolerances,
    eigenvalues: &mut [f64],
    eigenvectors: &mut [Cmplx],
    degenerate_ids: &mut [i64],
) -> Result<bool, String> {
    let num_band = eigenvalues.len();
    let operations = get_little_group_operations(qpoint, data, is_unitary, is_antiunitary);
    let modes = run_modes(
        &operations,
        dynamical_matrix,
        random_matrix,
        num_band,
        tolerances,
    )
    .map_err(|message| format!("{message} at q-point {qpoint:?}."))?;
    let is_irreducible = match modes {
        Some(modes) => {
            eigenvalues.copy_from_slice(&modes.eigenvalues);
            eigenvectors.copy_from_slice(&modes.eigenvectors);
            for band_set in &modes.degenerate_sets {
                for &band in band_set {
                    degenerate_ids[band] = band_set[0] as i64;
                }
            }
            true
        }
        None => false,
    };
    Ok(is_irreducible)
}

/// Write the modes at q-points, parallel over them.
///
/// The core of `_run_modes` with align=False, for the q-points whose little
/// group is not trivial, with one matrix Y.  With nq q-points, num_ops
/// operations and nb bands:
///
/// - `qpoints`: `(nq, 3)`.
/// - `dynamical_matrices`: `(nq, nb, nb)`, the C-type dynamical matrices.
/// - `random_matrix`: `(nb, nb)`, shared by all the q-points.
/// - `is_unitary`, `is_antiunitary`: `(nq, num_ops)`.
/// - `eigenvalues`: `(nq, nb)`, receives the eigenvalues of D_sym of the
///   bands in ascending order.
/// - `eigenvectors`: `(nq, nb, nb)`, receives the eigenvectors of the bands
///   in columns.
/// - `degenerate_ids`: `(nq, nb)`, receives the smallest band index in the
///   degenerate set of each band.
/// - `is_irreducible`: `(nq,)`, receives whether the subspaces of each
///   q-point were irreducible.  Where it is false, the rows of
///   `eigenvalues`, `eigenvectors` and `degenerate_ids` are not written,
///   and the caller runs the q-point again with another Y.
///
/// The error is that of `run_modes_at_qpoint` at one of the q-points.
pub fn run_symmetry_adapted_modes(
    qpoints: &[Vec3D],
    dynamical_matrices: &[Cmplx],
    random_matrix: &[Cmplx],
    is_unitary: &[bool],
    is_antiunitary: &[bool],
    data: &SpaceGroupData,
    tolerances: &Tolerances,
    num_band: usize,
    eigenvalues: &mut [f64],
    eigenvectors: &mut [Cmplx],
    degenerate_ids: &mut [i64],
    is_irreducible: &mut [bool],
) -> Result<(), String> {
    if num_band == 0 {
        is_irreducible.fill(true);
        return Ok(());
    }
    let num_ops = data.rotations_cartesian.len();
    let mat_size = num_band * num_band;
    eigenvalues
        .par_chunks_mut(num_band)
        .zip(eigenvectors.par_chunks_mut(mat_size))
        .zip(degenerate_ids.par_chunks_mut(num_band))
        .zip(is_irreducible.par_iter_mut())
        .enumerate()
        .try_for_each(|(iq, (((vals, vecs), ids), irreducible))| {
            *irreducible = run_modes_at_qpoint(
                &qpoints[iq],
                &dynamical_matrices[iq * mat_size..(iq + 1) * mat_size],
                random_matrix,
                &is_unitary[iq * num_ops..(iq + 1) * num_ops],
                &is_antiunitary[iq * num_ops..(iq + 1) * num_ops],
                data,
                tolerances,
                vals,
                vecs,
                ids,
            )?;
            Ok(())
        })
}

/// Return the given columns of a row-major `(nrows, ncols)` matrix.
///
/// The result is row-major `(nrows, columns.len())`, the columns in the
/// order of `columns`.
fn select_columns(mat: &[Cmplx], ncols: usize, columns: &[usize]) -> Vec<Cmplx> {
    let nrows = mat.len() / ncols;
    let mut out = Vec::with_capacity(nrows * columns.len());
    for a in 0..nrows {
        out.extend(columns.iter().map(|&col| mat[a * ncols + col]));
    }
    out
}

/// View a row-major `(nrows, ncols)` slice as a faer matrix.
fn mat_ref(s: &[Cmplx], nrows: usize, ncols: usize) -> MatRef<'_, c64> {
    MatRef::from_row_major_slice(cmplx_as_c64(s), nrows, ncols)
}

/// Return lhs rhs as a row-major slice, computed by faer with `Par::Seq`.
fn mat_mul<L, R>(lhs: MatRef<'_, L>, rhs: MatRef<'_, R>) -> Vec<Cmplx>
where
    L: faer::traits::Conjugate<Canonical = c64>,
    R: faer::traits::Conjugate<Canonical = c64>,
{
    let mut product: Mat<c64> = Mat::zeros(lhs.nrows(), rhs.ncols());
    matmul(
        product.as_mut(),
        Accum::Replace,
        lhs,
        rhs,
        c64::new(1.0, 0.0),
        Par::Seq,
    );
    let mut out = Vec::with_capacity(lhs.nrows() * rhs.ncols());
    for i in 0..lhs.nrows() {
        for j in 0..rhs.ncols() {
            let z = product[(i, j)];
            out.push([z.re, z.im]);
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::common::{mat_i_to_d, transpose_i};

    /// Deterministic complex values for tests, without an RNG dependency.
    fn fixture_values(len: usize, seed: usize) -> Vec<Cmplx> {
        (0..len)
            .map(|i| {
                let re = ((i * 7 + seed * 3) % 11) as f64 - 5.0;
                let im = ((i * 5 + seed * 2) % 9) as f64 - 4.0;
                [re, im]
            })
            .collect()
    }

    /// An operation on three atoms with a permutation, non-trivial phases
    /// and an orthogonal Cartesian rotation (four-fold about z).
    fn fixture_operation(permutation: &[usize], is_antiunitary: bool) -> LittleGroupOperation<'_> {
        LittleGroupOperation {
            rotation_cartesian: [[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]],
            permutation,
            phases: (0..permutation.len())
                .map(|j| {
                    let angle = 0.7 * (j as f64 + 1.0);
                    [angle.cos(), angle.sin()]
                })
                .collect(),
            is_antiunitary,
        }
    }

    /// Dense T of the definition in the docstring of LittleGroupOperation.
    fn dense_matrix(op: &LittleGroupOperation) -> Vec<Cmplx> {
        let num_band = 3 * op.permutation.len();
        let mut dense = vec![CMPLX_ZERO; num_band * num_band];
        for (atom_src, &atom_dst) in op.permutation.iter().enumerate() {
            for a in 0..3 {
                for b in 0..3 {
                    dense[(3 * atom_dst + a) * num_band + 3 * atom_src + b] =
                        cmplx_scale(op.rotation_cartesian[a][b], op.phases[atom_src]);
                }
            }
        }
        dense
    }

    fn conj_all(s: &[Cmplx]) -> Vec<Cmplx> {
        s.iter().map(|&z| cmplx_conj(z)).collect()
    }

    fn assert_close(a: &[Cmplx], b: &[Cmplx]) {
        assert_eq!(a.len(), b.len());
        for (i, (x, y)) in a.iter().zip(b).enumerate() {
            assert!(
                (x[0] - y[0]).abs() < 1e-12 && (x[1] - y[1]).abs() < 1e-12,
                "element {i}: {x:?} vs {y:?}"
            );
        }
    }

    #[test]
    fn transform_vectors_matches_dense_matrix() {
        let permutation = [2, 0, 1];
        let num_band = 9;
        let num_vecs = 4;
        let vecs = fixture_values(num_band * num_vecs, 1);
        for is_antiunitary in [false, true] {
            let op = fixture_operation(&permutation, is_antiunitary);
            let mut out = vec![CMPLX_ZERO; num_band * num_vecs];
            op.transform_vectors(&vecs, num_vecs, &mut out);
            let input = if is_antiunitary {
                conj_all(&vecs)
            } else {
                vecs.clone()
            };
            let expected = mat_mul(
                mat_ref(&dense_matrix(&op), num_band, num_band),
                mat_ref(&input, num_band, num_vecs),
            );
            assert_close(&out, &expected);
        }
    }

    #[test]
    fn transform_matrix_matches_dense_matrix() {
        let permutation = [1, 2, 0];
        let num_band = 9;
        let mat = fixture_values(num_band * num_band, 2);
        for is_antiunitary in [false, true] {
            let op = fixture_operation(&permutation, is_antiunitary);
            let mut out = vec![CMPLX_ZERO; num_band * num_band];
            op.transform_matrix(&mat, &mut out);
            let input = if is_antiunitary {
                conj_all(&mat)
            } else {
                mat.clone()
            };
            let dense = dense_matrix(&op);
            let left = mat_mul(
                mat_ref(&dense, num_band, num_band),
                mat_ref(&input, num_band, num_band),
            );
            let expected = mat_mul(
                mat_ref(&left, num_band, num_band),
                mat_ref(&dense, num_band, num_band).adjoint(),
            );
            assert_close(&out, &expected);
        }
    }

    fn identity(num_band: usize) -> Vec<Cmplx> {
        let mut mat = vec![CMPLX_ZERO; num_band * num_band];
        for i in 0..num_band {
            mat[i * num_band + i] = [1.0, 0.0];
        }
        mat
    }

    const TOLERANCES: Tolerances = Tolerances {
        subspace: 1e-8,
        character: 1e-5,
        irreducibility: 1e-5,
    };

    #[test]
    fn eigenspaces_of_x_split_at_gaps() {
        let bounds = get_eigenspaces_of_x(&[-2.0, -2.0, 0.5, 3.0, 3.0, 3.0], 1e-8);
        assert_eq!(bounds, vec![0, 2, 3, 6]);
    }

    /// One atom at the origin with the operations {E, C4z, C2z, C4z^3}.
    ///
    /// The unitary group is abelian, so x + iy and x - iy are separate
    /// one-dimensional irreps at q = 0.  With time reversal they are joined
    /// into one irreducible subspace of two bands, and z is one of its own.
    struct C4zFixture {
        rotations: Vec<MatD>,
        inverse_rotations: Vec<MatI>,
        translations: Vec<Vec3D>,
        permutations: Vec<usize>,
        positions: Vec<Vec3D>,
    }

    impl C4zFixture {
        fn new() -> Self {
            let rotations: [MatI; 4] = [
                [[1, 0, 0], [0, 1, 0], [0, 0, 1]],
                [[0, -1, 0], [1, 0, 0], [0, 0, 1]],
                [[-1, 0, 0], [0, -1, 0], [0, 0, 1]],
                [[0, 1, 0], [-1, 0, 0], [0, 0, 1]],
            ];
            Self {
                rotations: rotations.iter().map(mat_i_to_d).collect(),
                // Inverse of an orthogonal matrix is its transpose
                inverse_rotations: rotations.iter().map(transpose_i).collect(),
                translations: vec![[0.0; 3]; 4],
                permutations: vec![0; 4],
                positions: vec![[0.0; 3]],
            }
        }

        fn data(&self) -> SpaceGroupData<'_> {
            SpaceGroupData {
                rotations_cartesian: &self.rotations,
                inverse_rotations: &self.inverse_rotations,
                translations: &self.translations,
                permutations: &self.permutations,
                positions: &self.positions,
            }
        }

        /// Return the little-group operations at q = 0.
        fn operations(&self, with_time_reversal: bool) -> Vec<LittleGroupOperation<'_>> {
            get_little_group_operations(
                &[0.0; 3],
                &self.data(),
                &[true; 4],
                &[with_time_reversal; 4],
            )
        }
    }

    /// Run `get_little_groups_of_qpoints` for one q-point.
    ///
    /// The outputs are filled beforehand with the opposite values in turn,
    /// so that an element that is not written is found.
    fn little_group(
        qpoint: Vec3D,
        inverse_rotations: &[MatI],
        with_time_reversal: bool,
    ) -> (Vec<bool>, Vec<bool>) {
        let num_ops = inverse_rotations.len();
        let [from_false, from_true] = [false, true].map(|initial| {
            let mut is_unitary = vec![initial; num_ops];
            let mut is_antiunitary = vec![initial; num_ops];
            get_little_groups_of_qpoints(
                &[qpoint],
                inverse_rotations,
                with_time_reversal,
                1e-5,
                &mut is_unitary,
                &mut is_antiunitary,
            );
            (is_unitary, is_antiunitary)
        });
        assert_eq!(from_false, from_true);
        from_false
    }

    #[test]
    fn little_groups_of_c4z() {
        // Operations E, C4z, C2z, C4z^3
        let fixture = C4zFixture::new();
        let all = [true; 4];
        let none = [false; 4];
        let e = [true, false, false, false];
        let c2 = [false, false, true, false];
        let e_c2 = [true, false, true, false];
        for (qpoint, unitary, antiunitary) in [
            ([0.0, 0.0, 0.0], all, all),
            ([0.5, 0.5, 0.0], all, all),
            ([0.5, 0.0, 0.0], e_c2, e_c2),
            ([0.0, 0.0, 0.3], all, none),
            ([0.1, 0.2, 0.0], e, c2),
            ([0.1, 0.2, 0.5], e, c2),
            ([0.1, 0.2, 0.3], e, none),
            // -2 q_x is apart from -1 by 0.8e-5 and by 1.2e-5
            ([0.5 + 0.4e-5, 0.0, 0.0], e_c2, e_c2),
            ([0.5 + 0.6e-5, 0.0, 0.0], e, c2),
        ] {
            let result = little_group(qpoint, &fixture.inverse_rotations, true);
            assert_eq!(
                result,
                (unitary.to_vec(), antiunitary.to_vec()),
                "{qpoint:?}"
            );
            let result = little_group(qpoint, &fixture.inverse_rotations, false);
            assert_eq!(result, (unitary.to_vec(), none.to_vec()), "{qpoint:?}");
        }
    }

    #[test]
    fn little_groups_take_q_as_row_vector() {
        // q R^-1 = (q_x, q_x - q_y, q_z) is q for q_x = 2 q_y, while
        // R^-1 q = (q_x + q_y, -q_y, q_z) is not.
        let inverse_rotations = [[[1, 1, 0], [0, -1, 0], [0, 0, 1]]];
        let result = little_group([0.2, 0.1, 0.3], &inverse_rotations, true);
        assert_eq!(result, (vec![true], vec![false]));
    }

    #[test]
    fn little_groups_of_many_qpoints_are_in_their_rows() {
        let fixture = C4zFixture::new();
        let qpoints: Vec<Vec3D> = (0..1000)
            .map(|i| {
                [
                    (i % 4) as f64 / 4.0,
                    (i % 6) as f64 / 6.0,
                    (i % 5) as f64 / 10.0,
                ]
            })
            .collect();
        let mut is_unitary = vec![false; qpoints.len() * 4];
        let mut is_antiunitary = vec![false; qpoints.len() * 4];
        get_little_groups_of_qpoints(
            &qpoints,
            &fixture.inverse_rotations,
            true,
            1e-5,
            &mut is_unitary,
            &mut is_antiunitary,
        );
        for (i, &qpoint) in qpoints.iter().enumerate() {
            let row = i * 4..(i + 1) * 4;
            let result = (
                is_unitary[row.clone()].to_vec(),
                is_antiunitary[row].to_vec(),
            );
            assert_eq!(
                result,
                little_group(qpoint, &fixture.inverse_rotations, true)
            );
        }
    }

    /// (Y + Y^dagger) / 2 of fixed values Y, as a generic random matrix.
    fn fixture_random_matrix(num_band: usize) -> Vec<Cmplx> {
        fixture_hermitian(num_band, 3)
    }

    /// (Y + Y^dagger) / 2 of the values Y of `fixture_values` for `seed`.
    fn fixture_hermitian(num_band: usize, seed: usize) -> Vec<Cmplx> {
        let y = fixture_values(num_band * num_band, seed);
        let mut h = vec![CMPLX_ZERO; num_band * num_band];
        for i in 0..num_band {
            for j in 0..num_band {
                h[i * num_band + j] = cmplx_scale(
                    0.5,
                    cmplx_add(y[i * num_band + j], cmplx_conj(y[j * num_band + i])),
                );
            }
        }
        h
    }

    /// Run `run_modes` for `C4zFixture` with the dynamical matrix a * I.
    ///
    /// The frequencies of the three bands are equal, so only symmetry
    /// tells the sets apart.
    fn run_c4z_modes(with_time_reversal: bool, random_matrix: &[Cmplx]) -> Option<Modes> {
        let fixture = C4zFixture::new();
        let operations = fixture.operations(with_time_reversal);
        let num_band = 3;
        let dynamical_matrix: Vec<Cmplx> = identity(num_band)
            .iter()
            .map(|&z| cmplx_scale(2.0, z))
            .collect();
        run_modes(
            &operations,
            &dynamical_matrix,
            random_matrix,
            num_band,
            &TOLERANCES,
        )
        .unwrap()
    }

    #[test]
    fn c4z_sets_with_time_reversal() {
        let modes = run_c4z_modes(true, &fixture_random_matrix(3)).unwrap();
        let mut dims: Vec<usize> = modes.degenerate_sets.iter().map(|s| s.len()).collect();
        dims.sort();
        assert_eq!(dims, vec![1, 2]);
    }

    #[test]
    fn c4z_sets_without_time_reversal() {
        let modes = run_c4z_modes(false, &fixture_random_matrix(3)).unwrap();
        let dims: Vec<usize> = modes.degenerate_sets.iter().map(|s| s.len()).collect();
        assert_eq!(dims, vec![1, 1, 1]);
    }

    #[test]
    fn c4z_identity_random_matrix_gives_no_modes() {
        // X of the identity is the identity, whose only eigenspace is the
        // whole space of the bands, which is reducible.
        for with_time_reversal in [false, true] {
            assert!(run_c4z_modes(with_time_reversal, &identity(3)).is_none());
        }
    }

    #[test]
    fn is_irreducible_rejects_reducible_subspace() {
        // The whole space has n^G_V = 3 and, with time reversal, n_V = 2.
        let fixture = C4zFixture::new();
        let whole = identity(3);
        let bounds = [0, 3];
        for with_time_reversal in [false, true] {
            let operations = fixture.operations(with_time_reversal);
            let characters = get_characters(&operations, 4, &whole, &bounds);
            assert!(!is_irreducible(
                &operations,
                4,
                &whole,
                &bounds,
                &characters,
                TOLERANCES.irreducibility,
            ));
        }
    }

    #[test]
    fn is_irreducible_accepts_irreducible_subspaces() {
        // Without time reversal: x + iy, x - iy and z, each of n^G_V = 1.
        // With time reversal: {x, y} of n^G_V = 2 and n^A_V = 0, and z.
        let fixture = C4zFixture::new();
        let c = std::f64::consts::FRAC_1_SQRT_2;
        let circular: Vec<Cmplx> = vec![
            [c, 0.0],
            [c, 0.0],
            CMPLX_ZERO,
            [0.0, c],
            [0.0, -c],
            CMPLX_ZERO,
            CMPLX_ZERO,
            CMPLX_ZERO,
            [1.0, 0.0],
        ];
        let cartesian = identity(3);
        for (with_time_reversal, x_vecs, bounds) in [
            (false, &circular, vec![0, 1, 2, 3]),
            (true, &cartesian, vec![0, 2, 3]),
        ] {
            let operations = fixture.operations(with_time_reversal);
            let characters = get_characters(&operations, 4, x_vecs, &bounds);
            assert!(is_irreducible(
                &operations,
                4,
                x_vecs,
                &bounds,
                &characters,
                TOLERANCES.irreducibility,
            ));
        }
    }

    #[test]
    fn antiunitary_sum_of_c4z_subspaces() {
        // Gamma_V(S Theta) = V^T R V for the real rotations R, so
        // n^A_V = sum over S of tr((V^T R V)^2) / 4: 1 for z, 0 for {x, y}
        // and 1 for the whole space.
        let fixture = C4zFixture::new();
        let operations = fixture.operations(true);
        let cartesian = identity(3);
        for (columns, expected) in [(vec![2], 1.0), (vec![0, 1], 0.0), (vec![0, 1, 2], 1.0)] {
            let basis = select_columns(&cartesian, 3, &columns);
            let n_a = get_antiunitary_sum(&operations, 4, &basis, columns.len());
            assert!((n_a - expected).abs() < 1e-12, "{columns:?}: {n_a}");
        }
    }

    #[test]
    fn group_by_characters_groups_equal_characters() {
        let characters = vec![vec![[1.0, 0.0]], vec![[2.0, 0.0]], vec![[1.0, 0.0]]];
        let irrep_types = group_by_characters(&characters, 1e-5).unwrap();
        assert_eq!(irrep_types, vec![vec![0, 2], vec![1]]);
    }

    #[test]
    fn group_by_characters_rejects_non_transitive_closeness() {
        // 0 and 1 are close, 1 and 2 are close, 0 and 2 are not, so
        // subspace 2 is counted in no type.
        let characters = vec![vec![[0.0, 0.0]], vec![[0.6e-5, 0.0]], vec![[1.2e-5, 0.0]]];
        assert_eq!(
            group_by_characters(&characters, 1e-5).unwrap_err(),
            "Subspaces could not be grouped by their characters within \
             CHARACTER_TOLERANCE=1e-5"
        );
    }

    #[test]
    fn c4z_modes_diagonalize_symmetrized_dynamical_matrix() {
        // D_sym of a generic D is diag(a, a, c) in x, y, z with time
        // reversal, so the sets are {x, y} and {z}.  The eigenvalues are
        // those of D_sym, and D_sym E = E diag(eigenvalues).
        let fixture = C4zFixture::new();
        let operations = fixture.operations(true);
        let num_band = 3;
        let dynamical_matrix = fixture_hermitian(num_band, 5);
        let modes = run_modes(
            &operations,
            &dynamical_matrix,
            &fixture_random_matrix(num_band),
            num_band,
            &TOLERANCES,
        )
        .unwrap()
        .unwrap();
        let dm_sym = symmetrize(&operations, &dynamical_matrix, num_band);
        let (dm_sym_vals, _) = &eigh(std::slice::from_ref(&dm_sym))[0];
        for (val, expected) in modes.eigenvalues.iter().zip(dm_sym_vals) {
            assert!((val - expected).abs() < 1e-12, "{val} vs {expected}");
        }
        let product = mat_mul(
            mat_ref(&dm_sym, num_band, num_band),
            mat_ref(&modes.eigenvectors, num_band, num_band),
        );
        let expected: Vec<Cmplx> = (0..num_band * num_band)
            .map(|idx| cmplx_scale(modes.eigenvalues[idx % num_band], modes.eigenvectors[idx]))
            .collect();
        assert_close(&product, &expected);
        let mut dims: Vec<usize> = modes.degenerate_sets.iter().map(|s| s.len()).collect();
        dims.sort();
        assert_eq!(dims, vec![1, 2]);
    }

    #[test]
    fn run_symmetry_adapted_modes_writes_irreducible_rows() {
        // With a generic Y every row receives the result of run_modes.
        // With Y = identity no row is irreducible, and none is written.
        let fixture = C4zFixture::new();
        let data = fixture.data();
        let num_band = 3;
        let num_qpoints = 2;
        let dynamical_matrix = fixture_hermitian(num_band, 5);
        let dynamical_matrices = dynamical_matrix.repeat(num_qpoints);
        let random_matrix = fixture_random_matrix(num_band);
        let expected = run_modes(
            &fixture.operations(true),
            &dynamical_matrix,
            &random_matrix,
            num_band,
            &TOLERANCES,
        )
        .unwrap()
        .unwrap();
        let mut expected_ids = vec![0i64; num_band];
        for band_set in &expected.degenerate_sets {
            for &band in band_set {
                expected_ids[band] = band_set[0] as i64;
            }
        }
        // {x, y} and {z} in either order of their eigenvalues
        assert!(expected_ids == [0, 0, 2] || expected_ids == [0, 1, 1]);
        for (y, is_written) in [(random_matrix, true), (identity(num_band), false)] {
            let mut eigenvalues = vec![-1.0; num_qpoints * num_band];
            let mut eigenvectors = vec![[-1.0, -1.0]; num_qpoints * num_band * num_band];
            let mut degenerate_ids = vec![-1i64; num_qpoints * num_band];
            let mut is_irreducible = vec![!is_written; num_qpoints];
            run_symmetry_adapted_modes(
                &[[0.0; 3]; 2],
                &dynamical_matrices,
                &y,
                &[true; 8],
                &[true; 8],
                &data,
                &TOLERANCES,
                num_band,
                &mut eigenvalues,
                &mut eigenvectors,
                &mut degenerate_ids,
                &mut is_irreducible,
            )
            .unwrap();
            assert_eq!(is_irreducible, vec![is_written; num_qpoints]);
            if is_written {
                assert_eq!(eigenvalues, expected.eigenvalues.repeat(num_qpoints));
                assert_eq!(eigenvectors, expected.eigenvectors.repeat(num_qpoints));
                assert_eq!(degenerate_ids, expected_ids.repeat(num_qpoints));
            } else {
                assert!(eigenvalues.iter().all(|&val| val == -1.0));
                assert!(eigenvectors.iter().all(|&z| z == [-1.0, -1.0]));
                assert!(degenerate_ids.iter().all(|&id| id == -1));
            }
        }
    }
}
