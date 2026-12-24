//! Dipole-dipole part of the dynamical matrix in the Gonze-Lee NAC:
//! definition, and selection of the terms of its two sums.
//!
//! This is the reference for the implementations in other languages.
//!
//! # Notation
//!
//! The atoms j of the primitive cell are at r_j and have the Born
//! effective charges Z_j, where Z_j[b][a] is the dipole moment along b by
//! the displacement along a.  a_k and b_k are the basis vectors of the
//! primitive cell and of its reciprocal lattice, with a_k.b_k' = 1 for
//! k = k' and 0 otherwise.  q and G do not include the factor 2 pi.
//! eps is the symmetric part of the dielectric constant, and Omega is the
//! volume of the primitive cell.  lambda is the parameter that divides
//! the interaction into the two sums, and L = 2 pi lambda.
//!
//! # Definition
//!
//! The block of the atoms (j, j') is
//!
//! ```text
//! dd[j][a][j'][a'](q) = factor * (S(q) - delta_jj' * dd_q0[j][a][a'])
//! S(q) = sum_bb' Z_j[b][a] * (sum_G F_bb'(q + G) exp(2 pi i G.(r_j - r_j')))
//!                * Z_j'[b'][a']
//!        + sum_l M(r) exp(2 pi i q.r),    r = r_j' + l - r_j
//! ```
//!
//! where factor is 4 pi / Omega times a unit conversion.  The first term
//! is the sum over the reciprocal lattice vectors G, with
//!
//! ```text
//! F_bb'(Q) = Q_b Q_b' / B * exp(-B / (4 lambda^2)),    B = Q.eps.Q
//! ```
//!
//! The second term is the sum over the lattice vectors l, with
//!
//! ```text
//! M_aa'(r) = -Omega / (4 pi) * L^3 / sqrt(det eps)
//!            * sum_bb' Z_j[b][a] H_bb'(r) Z_j'[b'][a']
//! H_bb'(r) = x_b x_b' / y^2 * (3 erfc(y) / y^3
//!                              + 2 / sqrt(pi) * exp(-y^2) * (3 / y^2 + 2))
//!            - (eps^-1)_bb' * (erfc(y) / y^3
//!                              + 2 / sqrt(pi) * exp(-y^2) / y^2)
//! y = L sqrt(r.eps^-1.r),    x = L eps^-1.r
//! ```
//!
//! M(r) does not depend on q.
//!
//! # Terms that are included
//!
//! - G is included when exp(-B(q + G) / (4 lambda^2)) > 1e-16, that is,
//!   B(q + G) < 4 lambda^2 ln(10^16).  The vectors are selected for each
//!   q, which may be outside the first Brillouin zone.
//! - l is included when exp(-y^2) > 1e-16, that is,
//!   r.eps^-1.r < ln(10^16) / L^2.  The vectors are selected for each
//!   pair of atoms.
//! - The term with q + G = 0 (|q + G|^2 < 1e-10) is left out.  When a
//!   direction n of the limit q -> 0 is given, n_b n_b' / (n.eps.n) is
//!   used for it.
//! - The term with r = 0, which is j = j' and l = 0, is left out.  In S(q)
//!   it would be a constant of the diagonal blocks, symmetric in (a, a'),
//!   and it would be subtracted by dd_q0.
//!
//! # Correction at q = 0
//!
//! dd_q0[j] is the sum over j' of the blocks (j, j') of S(q = 0), with
//! both sums and without a direction.  The Hermitian part of this 3x3
//! matrix is taken after the two sums are added.  The Hermitian part of
//! one of the two sums only would leave a constant that depends on lambda
//! when the total is not symmetric.
//!
//! # Dependence on lambda
//!
//! dd(q) does not depend on lambda beyond the rounding errors.  lambda
//! determines only the numbers of the terms of the two sums.  The same
//! lambda must be used for dd_q0 and dd(q), because the terms that are
//! left out in S(q) and in dd_q0 must be the same.
//!
//! # Derivative
//!
//! The derivative with respect to the cartesian component mu of q is the
//! sum of the derivatives of the terms.  In the sum over l, it is
//! 2 pi i r_mu M(r) exp(2 pi i q.r).  dd_q0 does not contribute.
//!
//! The derivative of the term with q + G = 0 has no limit for q -> 0: it
//! diverges as 1 / |q|.  It is left out without a direction.  When a
//! direction n is given, the derivative of F at Q = n, including the
//! exponential function, is used.  The value depends on the length of n
//! and on lambda.  `derivative_dynmats_at_qpoints_gonze` normalizes n to
//! |n| = 1 and uses it only at q = 0, not at the other q-points with
//! q + G = 0.

use std::f64::consts::PI;

use crate::common::{
    cmplx_add, cmplx_conj, cmplx_mul, cmplx_scale, det_d, inverse_d, matvec_dd, matvec_di,
    transpose_d, Cmplx, MatD, Vec3D,
};

/// The terms of the two sums are included when their exponential function
/// is larger than this.  It is about the relative rounding error of f64.
const DAMPING_AT_SURFACE: f64 = 1e-16;

/// Selection of lattice vectors inside an ellipsoid.
///
/// For a lattice with the basis vectors c_k and a symmetric positive
/// definite matrix A, the lattice vectors t that satisfy
/// (v + t).A.(v + t) < `cutoff` are selected for a given vector v.  Since
/// the condition depends only on v + t, the same vectors v + t are
/// selected for v and for v + t0, where t0 is a lattice vector.
#[derive(Debug, Clone, Copy)]
pub struct LatticeEllipsoid {
    basis: MatD,
    inverse_basis: MatD,
    matrix: MatD,
    cutoff: f64,
    half_widths: Vec3D,
}

impl LatticeEllipsoid {
    /// `basis` has the basis vectors c_k in columns.  The symmetric part
    /// of `matrix` is used for A.
    ///
    /// Returns `None` when `cutoff` is not positive and finite, when A is
    /// not positive definite, or when `basis` is singular.
    ///
    /// In the reduced coordinates x of v + t, the condition is
    /// x.M.x < cutoff, where M_kl = c_k.A.c_l.  The points that satisfy it
    /// are in the range |x_k| < sqrt(cutoff * (M^-1)_kk), which is
    /// `half_widths`.  Here (M^-1)_kk = d_k.A^-1.d_k for the basis
    /// vectors d_k of the reciprocal lattice of c_k.
    pub fn new(basis: &MatD, matrix: &MatD, cutoff: f64) -> Option<Self> {
        let matrix = symmetric_part(matrix);
        let mut metric = [[0.0f64; 3]; 3];
        for k in 0..3 {
            for l in 0..3 {
                for i in 0..3 {
                    for j in 0..3 {
                        metric[k][l] += basis[i][k] * matrix[i][j] * basis[j][l];
                    }
                }
            }
        }
        let cofactor = |k: usize| {
            let (l, m) = ((k + 1) % 3, (k + 2) % 3);
            metric[l][l] * metric[m][m] - metric[l][m] * metric[m][l]
        };
        let det = det_d(&metric);
        let is_positive_definite = metric[0][0] > 0.0 && cofactor(2) > 0.0 && det > 0.0;
        if !(is_positive_definite && cutoff > 0.0 && cutoff.is_finite()) {
            return None;
        }
        Some(Self {
            basis: *basis,
            inverse_basis: inverse_d(basis)?,
            matrix,
            cutoff,
            half_widths: [0, 1, 2].map(|k| (cutoff * cofactor(k) / det).sqrt()),
        })
    }

    /// Cartesian lattice vectors t selected for the cartesian `v`.
    pub fn lattice_vectors(&self, v: Vec3D) -> Vec<Vec3D> {
        let x = matvec_dd(&self.inverse_basis, v);
        let range = |k: usize| {
            let first = (-self.half_widths[k] - x[k]).ceil() as i64;
            let last = (self.half_widths[k] - x[k]).floor() as i64;
            first..=last
        };
        let mut lattice_vectors = Vec::new();
        for n0 in range(0) {
            for n1 in range(1) {
                for n2 in range(2) {
                    let t = matvec_di(&self.basis, [n0, n1, n2]);
                    let sum = [t[0] + v[0], t[1] + v[1], t[2] + v[2]];
                    if quadratic_form(sum, &self.matrix) < self.cutoff {
                        lattice_vectors.push(t);
                    }
                }
            }
        }
        lattice_vectors
    }
}

/// `v.matrix.v`.
pub fn quadratic_form(v: Vec3D, matrix: &MatD) -> f64 {
    let mut s = 0.0;
    for i in 0..3 {
        for j in 0..3 {
            s += v[i] * matrix[i][j] * v[j];
        }
    }
    s
}

pub fn symmetric_part(matrix: &MatD) -> MatD {
    let mut out = [[0.0; 3]; 3];
    for i in 0..3 {
        for j in 0..3 {
            out[i][j] = (matrix[i][j] + matrix[j][i]) * 0.5;
        }
    }
    out
}

/// Squared norm of the cartesian wave vector below which it is taken as
/// zero.  Used for q + G in the sum over G, and for q at the Gamma point.
pub const Q2_ZERO_TOLERANCE: f64 = 1e-10;

/// Pairs (b, b') with b <= b' in the order of `SymmetricTensor`.
const TENSOR_INDICES: [(usize, usize); 6] = [(0, 0), (0, 1), (0, 2), (1, 1), (1, 2), (2, 2)];

/// Independent elements of a symmetric 3x3 matrix.
type SymmetricTensor = [f64; 6];

/// Sum over the reciprocal lattice vectors G in `g_list`.
///
/// `dielectric` must be symmetric.  `pos` are the cartesian positions
/// r_j.  `q_direction_cart` is the direction n for the term with
/// q + G = 0.
///
/// F(q + G) and its derivative are real and symmetric in (b, b'), and the
/// phase factor of the pair (j, j') is p_j * conj(p_j') with
/// p_j = exp(2 pi i G.r_j).  The exponential functions are therefore
/// calculated for each atom, and the sum over G only for the pairs
/// j <= j' and the six elements b <= b'.  The Born effective charges are
/// multiplied after the sum.  The blocks (j', j) are the conjugate
/// transposes of the blocks (j, j').
pub struct ReciprocalSum<'a> {
    pub g_list: &'a [Vec3D],
    pub q_direction_cart: Option<Vec3D>,
    pub born: &'a [[[f64; 3]; 3]],
    pub dielectric: MatD,
    pub pos: &'a [Vec3D],
    pub lambda: f64,
}

impl ReciprocalSum<'_> {
    /// Add the sum at the cartesian `q_cart` to `dd`, whose shape is
    /// `[num_patom, 3, num_patom, 3]`.
    pub fn add_to(&self, dd: &mut [Cmplx], q_cart: Vec3D) {
        let l2 = 4.0 * self.lambda * self.lambda;
        self.add_slabs(dd, q_cart, |q_k, is_limit| {
            let b = quadratic_form(q_k, &self.dielectric);
            let damping = if is_limit { 1.0 } else { (-b / l2).exp() };
            let scaled = q_k.map(|x| x * (damping / b));
            [TENSOR_INDICES.map(|(i, j)| scaled[i] * q_k[j])]
        });
    }

    /// Add the derivative of the sum with respect to the cartesian
    /// components of q to `dd`, whose shape is
    /// `[3, num_patom, 3, num_patom, 3]`.
    ///
    /// ```text
    /// dF_bb'/dQ_mu = exp(-B / (4 lambda^2))
    ///     * ((delta_mu,b Q_b' + Q_b delta_mu,b') / B
    ///        - Q_b Q_b' (eps.Q)_mu (2 / B^2 + 1 / (2 lambda^2 B)))
    /// ```
    pub fn add_derivative_to(&self, dd: &mut [Cmplx], q_cart: Vec3D) {
        let l2 = 4.0 * self.lambda * self.lambda;
        self.add_slabs(dd, q_cart, |q_k, _| {
            let eps_q = matvec_dd(&self.dielectric, q_k);
            let b = q_k[0] * eps_q[0] + q_k[1] * eps_q[1] + q_k[2] * eps_q[2];
            let damping = (-b / l2).exp();
            let linear_coef = damping / b;
            let coef = linear_coef * (2.0 / b + 2.0 / l2);
            [0, 1, 2].map(|mu| {
                TENSOR_INDICES.map(|(i, j)| {
                    let mut linear = 0.0;
                    if mu == i {
                        linear += q_k[j];
                    }
                    if mu == j {
                        linear += q_k[i];
                    }
                    linear * linear_coef - q_k[i] * q_k[j] * eps_q[mu] * coef
                })
            })
        });
    }

    /// Add sum_j' of the blocks (j, j') of the sum at q = 0 to `dd_q0`,
    /// whose shape is `[num_patom, 3, 3]`.  `q_direction_cart` is not
    /// used.
    ///
    /// The sum over j' is taken before the product of the factors of the
    /// two atoms, so that the number of operations is proportional to the
    /// number of atoms:
    ///
    /// ```text
    /// sum_j' block(j, j')[a][a'] = sum_G w_j[a] conj(sum_j' w_j'[a'])
    /// w_j[a] = sqrt(exp(-B / (4 lambda^2)) / B) sum_b G_b Z_j[b][a] p_j
    /// ```
    pub fn add_sum_over_atoms_at_gamma_to(&self, dd_q0: &mut [Cmplx]) {
        let l2 = 4.0 * self.lambda * self.lambda;
        let num_patom = self.pos.len();
        debug_assert_eq!(dd_q0.len(), num_patom * 9);
        let mut phases = AtomPhases::new(self.pos);
        let mut w = vec![[[0.0f64; 2]; 3]; num_patom];
        for &g in self.g_list {
            if g[0] * g[0] + g[1] * g[1] + g[2] * g[2] < Q2_ZERO_TOLERANCE {
                continue;
            }
            let b = quadratic_form(g, &self.dielectric);
            let scale = ((-b / l2).exp() / b).sqrt();
            phases.set(g);
            let mut w_sum = [[0.0f64; 2]; 3];
            for j in 0..num_patom {
                for a in 0..3 {
                    let g_born = g[0] * self.born[j][0][a]
                        + g[1] * self.born[j][1][a]
                        + g[2] * self.born[j][2][a];
                    w[j][a] = cmplx_scale(scale * g_born, [phases.cos[j], phases.sin[j]]);
                    w_sum[a] = cmplx_add(w_sum[a], w[j][a]);
                }
            }
            for (block, w_j) in dd_q0.chunks_mut(9).zip(&w) {
                for a in 0..3 {
                    for ap in 0..3 {
                        let elem = cmplx_mul(w_j[a], cmplx_conj(w_sum[ap]));
                        block[a * 3 + ap] = cmplx_add(block[a * 3 + ap], elem);
                    }
                }
            }
        }
    }

    /// Add sum_G tensor(q + G)[slab] exp(2 pi i G.(r_j - r_j')) with the
    /// Born effective charges multiplied to each of the `N` slabs of
    /// `dd`.
    ///
    /// The second argument of `tensor` is true for the term with
    /// q + G = 0, for which the first argument is the direction.
    fn add_slabs<const N: usize>(
        &self,
        dd: &mut [Cmplx],
        q_cart: Vec3D,
        tensor: impl Fn(Vec3D, bool) -> [SymmetricTensor; N],
    ) {
        let num_patom = self.pos.len();
        let num_pairs = num_patom * (num_patom + 1) / 2;
        let mut real = vec![[[0.0f64; 6]; N]; num_pairs];
        let mut imag = vec![[[0.0f64; 6]; N]; num_pairs];
        let mut phases = AtomPhases::new(self.pos);
        for &g in self.g_list {
            let q_k = [g[0] + q_cart[0], g[1] + q_cart[1], g[2] + q_cart[2]];
            let norm2 = q_k[0] * q_k[0] + q_k[1] * q_k[1] + q_k[2] * q_k[2];
            let t = if norm2 >= Q2_ZERO_TOLERANCE {
                tensor(q_k, false)
            } else if let Some(direction) = self.q_direction_cart {
                tensor(direction, true)
            } else {
                continue;
            };
            phases.set(g);
            let mut start = 0;
            for j in 0..num_patom {
                let (cos_j, sin_j) = (phases.cos[j], phases.sin[j]);
                let end = start + num_patom - j;
                let pairs = real[start..end].iter_mut().zip(&mut imag[start..end]);
                let atoms = phases.cos[j..].iter().zip(&phases.sin[j..]);
                for ((re, im), (cos_jp, sin_jp)) in pairs.zip(atoms) {
                    let cos = cos_j * cos_jp + sin_j * sin_jp;
                    let sin = sin_j * cos_jp - cos_j * sin_jp;
                    for slab in 0..N {
                        for k in 0..6 {
                            re[slab][k] += t[slab][k] * cos;
                            im[slab][k] += t[slab][k] * sin;
                        }
                    }
                }
                start = end;
            }
        }

        let mut pair = 0;
        for j in 0..num_patom {
            for jp in j..num_patom {
                let blocks: [_; N] = std::array::from_fn(|slab| {
                    [real[pair][slab], imag[pair][slab]].map(|elems| {
                        multiply_borns(&self.born[j], &full_matrix(&elems), &self.born[jp], 1.0)
                    })
                });
                add_block_and_conjugate_transpose(dd, num_patom, j, jp, &blocks);
                pair += 1;
            }
        }
    }
}

/// exp(2 pi i G.(r_j - r_0)) of all the atoms j for one G.
///
/// Only the products p_j * conj(p_j') are used, so that the origin can be
/// taken at the first atom, for which the factor is 1.
struct AtomPhases {
    relative_pos: Vec<Vec3D>,
    cos: Vec<f64>,
    sin: Vec<f64>,
}

impl AtomPhases {
    fn new(pos: &[Vec3D]) -> Self {
        let relative = |r: &Vec3D| [0, 1, 2].map(|k| r[k] - pos[0][k]);
        Self {
            relative_pos: pos.iter().map(relative).collect(),
            cos: vec![1.0; pos.len()],
            sin: vec![0.0; pos.len()],
        }
    }

    fn set(&mut self, g: Vec3D) {
        for j in 1..self.relative_pos.len() {
            let r = self.relative_pos[j];
            let phase = 2.0 * PI * (r[0] * g[0] + r[1] * g[1] + r[2] * g[2]);
            (self.sin[j], self.cos[j]) = phase.sin_cos();
        }
    }
}

fn full_matrix(tensor: &SymmetricTensor) -> MatD {
    let mut matrix = [[0.0; 3]; 3];
    for (elem, (i, j)) in tensor.iter().zip(TENSOR_INDICES) {
        matrix[i][j] = *elem;
        matrix[j][i] = *elem;
    }
    matrix
}

/// Add the blocks (`j`, `jp`) of the `N` slabs to `dd`, and their
/// conjugate transposes to the blocks (`jp`, `j`) when the atoms are
/// different.  `blocks[slab]` has the real and imaginary parts.
fn add_block_and_conjugate_transpose<const N: usize>(
    dd: &mut [Cmplx],
    num_patom: usize,
    j: usize,
    jp: usize,
    blocks: &[[MatD; 2]; N],
) {
    let num_band = num_patom * 3;
    let slab_size = num_band * num_band;
    debug_assert_eq!(dd.len(), N * slab_size);
    for (slab, [real, imag]) in dd.chunks_mut(slab_size).zip(blocks) {
        for a in 0..3 {
            for ap in 0..3 {
                let (row, column) = (j * 3 + a, jp * 3 + ap);
                slab[row * num_band + column][0] += real[a][ap];
                slab[row * num_band + column][1] += imag[a][ap];
                if j != jp {
                    slab[column * num_band + row][0] += real[a][ap];
                    slab[column * num_band + row][1] -= imag[a][ap];
                }
            }
        }
    }
}

/// Terms of the sum over l for all the pairs of atoms.
///
/// The terms do not depend on q, and one object is used for many
/// q-points.  Only the pairs j <= j' are stored.  The blocks (j', j) are
/// the conjugate transposes of the blocks (j, j'), because
/// M(r) of (j', j) is the transpose of M(-r) of (j, j').
#[derive(Debug, Clone)]
pub struct RealSpaceSum {
    num_patom: usize,
    pairs: Vec<PairTerms>,
}

/// Vectors r and matrices M(r) of the pair of atoms (`j`, `jp`).
#[derive(Debug, Clone)]
struct PairTerms {
    j: usize,
    jp: usize,
    terms: Vec<(Vec3D, MatD)>,
}

impl RealSpaceSum {
    /// `reciprocal_lattice` has the basis vectors b_k in columns, and
    /// `pos` are the cartesian positions r_j.  Returns `None` for the
    /// input that `DipoleDipoleSums::new` rejects.
    fn new(
        reciprocal_lattice: &MatD,
        dielectric: &MatD,
        born: &[[[f64; 3]; 3]],
        pos: &[Vec3D],
        lambda: f64,
    ) -> Option<Self> {
        let eps = symmetric_part(dielectric);
        let eps_inv = inverse_d(&eps)?;
        let lattice = transpose_d(&inverse_d(reciprocal_lattice)?);
        let l = 2.0 * PI * lambda.abs();
        let cutoff = -DAMPING_AT_SURFACE.ln() / (l * l);
        let ellipsoid = LatticeEllipsoid::new(&lattice, &eps_inv, cutoff)?;
        let volume = det_d(&lattice).abs();
        let prefactor = -volume / (4.0 * PI) * l * l * l / det_d(&eps).sqrt();

        let num_patom = pos.len();
        let mut pairs = Vec::with_capacity(num_patom * (num_patom + 1) / 2);
        for j in 0..num_patom {
            for jp in j..num_patom {
                let diff = [0, 1, 2].map(|k| pos[jp][k] - pos[j][k]);
                let terms = ellipsoid
                    .lattice_vectors(diff)
                    .into_iter()
                    .filter(|t| j != jp || *t != [0.0; 3])
                    .map(|t| {
                        let r = [0, 1, 2].map(|k| diff[k] + t[k]);
                        let h = interaction(r, &eps_inv, l);
                        (r, multiply_borns(&born[j], &h, &born[jp], prefactor))
                    })
                    .collect();
                pairs.push(PairTerms { j, jp, terms });
            }
        }
        Some(Self { num_patom, pairs })
    }

    #[cfg(test)]
    pub fn without_terms(num_patom: usize) -> Self {
        Self {
            num_patom,
            pairs: Vec::new(),
        }
    }

    /// Add the sum at the cartesian `q_cart` to `dd`, whose shape is
    /// `[num_patom, 3, num_patom, 3]`.
    pub fn add_to(&self, dd: &mut [Cmplx], q_cart: Vec3D) {
        self.add_slabs(dd, q_cart, |_, phase| [phase]);
    }

    /// Add the derivative of the sum with respect to the cartesian
    /// components of q to `dd`, whose shape is
    /// `[3, num_patom, 3, num_patom, 3]`.
    pub fn add_derivative_to(&self, dd: &mut [Cmplx], q_cart: Vec3D) {
        self.add_slabs(dd, q_cart, |r, phase| {
            let i_phase = [-phase[1], phase[0]];
            r.map(|r_mu| cmplx_scale(2.0 * PI * r_mu, i_phase))
        });
    }

    /// Add sum_l M(r) * weight(r, exp(2 pi i q.r))[slab] to each of the
    /// `N` slabs of `dd`.
    fn add_slabs<const N: usize>(
        &self,
        dd: &mut [Cmplx],
        q_cart: Vec3D,
        weight: impl Fn(Vec3D, Cmplx) -> [Cmplx; N],
    ) {
        for pair in &self.pairs {
            let mut blocks = [[[[0.0f64; 3]; 3]; 2]; N];
            for (r, m) in &pair.terms {
                let phase = 2.0 * PI * (q_cart[0] * r[0] + q_cart[1] * r[1] + q_cart[2] * r[2]);
                let (sin, cos) = phase.sin_cos();
                let weights = weight(*r, [cos, sin]);
                for (block, w) in blocks.iter_mut().zip(weights) {
                    for a in 0..3 {
                        for ap in 0..3 {
                            block[0][a][ap] += m[a][ap] * w[0];
                            block[1][a][ap] += m[a][ap] * w[1];
                        }
                    }
                }
            }
            add_block_and_conjugate_transpose(dd, self.num_patom, pair.j, pair.jp, &blocks);
        }
    }
}

/// H(r) of the module documentation, with `l` = L.
fn interaction(r: Vec3D, eps_inv: &MatD, l: f64) -> MatD {
    let x = matvec_dd(eps_inv, r).map(|elem| l * elem);
    let y2 = l * l * quadratic_form(r, eps_inv);
    let y = y2.sqrt();
    let gauss = 2.0 / PI.sqrt() * (-y2).exp();
    let erfc_y3 = libm::erfc(y) / (y2 * y);
    let xx_coef = (3.0 * erfc_y3 + gauss * (3.0 / y2 + 2.0)) / y2;
    let eps_coef = erfc_y3 + gauss / y2;
    let mut h = [[0.0; 3]; 3];
    for b in 0..3 {
        for bp in 0..3 {
            h[b][bp] = x[b] * x[bp] * xx_coef - eps_inv[b][bp] * eps_coef;
        }
    }
    h
}

/// `prefactor * sum_bb' born_j[b][a] h[b][b'] born_jp[b'][a']`.
fn multiply_borns(born_j: &MatD, h: &MatD, born_jp: &MatD, prefactor: f64) -> MatD {
    let mut m = [[0.0; 3]; 3];
    for a in 0..3 {
        for ap in 0..3 {
            let mut s = 0.0;
            for b in 0..3 {
                for bp in 0..3 {
                    s += born_j[b][a] * h[b][bp] * born_jp[bp][ap];
                }
            }
            m[a][ap] = prefactor * s;
        }
    }
    m
}

/// Terms of the two sums of the dipole-dipole part for one `lambda`.
///
/// `reciprocal` selects the vectors G for the cartesian q.  `real` has
/// the terms of the sum over l.
#[derive(Debug, Clone)]
pub struct DipoleDipoleSums {
    pub reciprocal: LatticeEllipsoid,
    pub real: RealSpaceSum,
}

impl DipoleDipoleSums {
    /// `reciprocal_lattice` has the basis vectors b_k in columns, and
    /// `pos` are the cartesian positions r_j.
    ///
    /// Returns `None` when `lambda` is zero or not finite, when the
    /// symmetric part of `dielectric` is not positive definite, or when
    /// `reciprocal_lattice` is singular.
    pub fn new(
        reciprocal_lattice: &MatD,
        dielectric: &MatD,
        born: &[[[f64; 3]; 3]],
        pos: &[Vec3D],
        lambda: f64,
    ) -> Option<Self> {
        let cutoff = -4.0 * lambda * lambda * DAMPING_AT_SURFACE.ln();
        Some(Self {
            reciprocal: LatticeEllipsoid::new(reciprocal_lattice, dielectric, cutoff)?,
            real: RealSpaceSum::new(reciprocal_lattice, dielectric, born, pos, lambda)?,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Reciprocal basis vectors in columns of an oblique lattice.
    const RECLAT: MatD = [[0.5, 0.1, -0.05], [-0.125, 0.25, 0.02], [0.03, 0.0, 0.2]];
    const DIELECTRIC: MatD = [[2.5, 0.2, -0.1], [0.2, 3.0, 0.05], [-0.1, 0.05, 2.0]];

    #[test]
    fn ellipsoid_selects_same_vectors_as_brute_force() {
        // The lattices are nearly orthogonal and strongly oblique.  The
        // dielectric constants are nearly isotropic, strongly
        // anisotropic along oblique axes, and not symmetric.
        let lattices = [
            RECLAT,
            [[0.3, 0.27, 0.25], [0.0, 0.12, 0.1], [0.0, 0.0, 0.11]],
        ];
        let dielectrics = [
            DIELECTRIC,
            [[6.0, 2.0, 0.5], [2.0, 1.5, 0.2], [0.5, 0.2, 0.9]],
            [[3.0, 1.5, 0.0], [-0.5, 2.0, 0.4], [0.2, -0.4, 4.0]],
        ];
        let qpoints = [
            [0.0, 0.0, 0.0],
            [0.13, -0.42, 0.37],
            [3.2, -2.7, 1.45],
            [-4.0, 1.0, 2.0],
        ];
        let cutoff = 2.0;
        let box_radius = 25i64;
        for reclat in &lattices {
            for dielectric in &dielectrics {
                let ellipsoid = LatticeEllipsoid::new(reclat, dielectric, cutoff).unwrap();
                for q in qpoints {
                    let mut expected = Vec::new();
                    let mut largest = 0;
                    for g0 in -box_radius..=box_radius {
                        for g1 in -box_radius..=box_radius {
                            for g2 in -box_radius..=box_radius {
                                let x = [q[0] + g0 as f64, q[1] + g1 as f64, q[2] + g2 as f64];
                                if quadratic_form(matvec_dd(reclat, x), dielectric) < cutoff {
                                    expected.push(matvec_di(reclat, [g0, g1, g2]));
                                    largest = largest.max(g0.abs()).max(g1.abs()).max(g2.abs());
                                }
                            }
                        }
                    }
                    // The box of the brute force must contain the ellipsoid.
                    assert!(largest < box_radius);
                    assert!(expected.len() > 20);
                    assert_eq!(ellipsoid.lattice_vectors(matvec_dd(reclat, q)), expected);
                }
            }
        }
    }

    #[test]
    fn ellipsoid_rejects_invalid_input() {
        assert!(LatticeEllipsoid::new(&RECLAT, &DIELECTRIC, 1.0).is_some());
        for cutoff in [0.0, -1.0, f64::INFINITY, f64::NAN] {
            assert!(LatticeEllipsoid::new(&RECLAT, &DIELECTRIC, cutoff).is_none());
        }
        for axis in 0..3 {
            let mut dielectric = DIELECTRIC;
            dielectric[axis][axis] *= -1.0;
            assert!(LatticeEllipsoid::new(&RECLAT, &dielectric, 1.0).is_none());
        }
        let singular = [[1.0, 1.0, 0.0], [1.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
        assert!(LatticeEllipsoid::new(&singular, &DIELECTRIC, 1.0).is_none());
    }

    #[test]
    fn reciprocal_sum_contains_terms_that_are_not_negligible() {
        let sums = DipoleDipoleSums::new(&RECLAT, &DIELECTRIC, &[], &[], 0.1).unwrap();
        let q_cart = matvec_dd(&RECLAT, [0.6, -0.2, 0.3]);
        let mut expected = Vec::new();
        for g0 in -20..=20 {
            for g1 in -20..=20 {
                for g2 in -20..=20 {
                    let g = matvec_di(&RECLAT, [g0, g1, g2]);
                    let q_k = [0, 1, 2].map(|i| q_cart[i] + g[i]);
                    let damp = (-quadratic_form(q_k, &DIELECTRIC) / (4.0 * 0.1 * 0.1)).exp();
                    if damp > 1e-16 {
                        assert!(g0.abs().max(g1.abs()).max(g2.abs()) < 20);
                        expected.push(g);
                    }
                }
            }
        }
        assert!(expected.len() > 20);
        assert_eq!(sums.reciprocal.lattice_vectors(q_cart), expected);
    }

    /// The sum over G as written in the module documentation, for each
    /// pair of atoms and all the elements.  The first slab is the sum and
    /// the other three are its derivatives, for which the exponential
    /// function is included also in the term with q + G = 0.
    fn sum_over_pairs(sum: &ReciprocalSum, q_cart: Vec3D) -> Vec<Cmplx> {
        let num_band = sum.pos.len() * 3;
        let mut out = vec![[0.0; 2]; 4 * num_band * num_band];
        for g in sum.g_list {
            let mut q_k = [0, 1, 2].map(|k| q_cart[k] + g[k]);
            let is_limit = q_k.iter().map(|x| x * x).sum::<f64>() < 1e-10;
            if is_limit {
                match sum.q_direction_cart {
                    Some(direction) => q_k = direction,
                    None => continue,
                }
            }
            let form = quadratic_form(q_k, &sum.dielectric);
            let damping = (-form / (4.0 * sum.lambda * sum.lambda)).exp();
            let eps_q = matvec_dd(&sum.dielectric, q_k);
            for adrs in 0..out.len() {
                let (slab, row, column) = (
                    adrs / (num_band * num_band),
                    adrs / num_band % num_band,
                    adrs % num_band,
                );
                let (j, a, jp, ap) = (row / 3, row % 3, column / 3, column % 3);
                let phase: f64 = (0..3)
                    .map(|k| g[k] * (sum.pos[j][k] - sum.pos[jp][k]))
                    .sum();
                let (sin, cos) = (2.0 * PI * phase).sin_cos();
                for b in 0..3 {
                    for bp in 0..3 {
                        let f = if slab == 0 {
                            q_k[b] * q_k[bp] / form * if is_limit { 1.0 } else { damping }
                        } else {
                            let mu = slab - 1;
                            let delta = |k: usize| if k == mu { 1.0 } else { 0.0 };
                            let linear = delta(b) * q_k[bp] + q_k[b] * delta(bp);
                            let coef =
                                2.0 / (form * form) + 1.0 / (2.0 * sum.lambda * sum.lambda * form);
                            (linear / form - q_k[b] * q_k[bp] * eps_q[mu] * coef) * damping
                        };
                        let elem = sum.born[j][b][a] * f * sum.born[jp][bp][ap];
                        out[adrs][0] += elem * cos;
                        out[adrs][1] += elem * sin;
                    }
                }
            }
        }
        out
    }

    fn assert_close(actual: &[Cmplx], expected: &[Cmplx]) {
        assert_eq!(actual.len(), expected.len());
        let largest = expected
            .iter()
            .flatten()
            .fold(0.0, |m: f64, x| m.max(x.abs()));
        // Guard against a comparison of zeros with zeros.
        assert!(largest > 1e-4);
        for (x, y) in actual.iter().flatten().zip(expected.iter().flatten()) {
            assert!((x - y).abs() < 1e-13 * largest.max(1.0), "{x} {y}");
        }
    }

    #[test]
    fn reciprocal_sum_matches_sum_over_pairs() {
        // Atoms without site symmetry, Born effective charges that are
        // not symmetric, and an anisotropic dielectric constant.
        let dielectric = [[6.0, 0.6, 0.1], [0.6, 4.0, 0.2], [0.1, 0.2, 1.2]];
        let born = [
            [[2.0, -2.5, 0.4], [-0.5, -0.4, -0.2], [-2.0, -0.2, -0.8]],
            [[3.3, -0.6, -0.4], [0.2, -1.8, 0.0], [-0.8, 0.4, -0.4]],
            [[-0.5, 0.9, 0.3], [0.4, -0.2, 2.1], [-0.8, -1.0, 0.7]],
        ];
        let pos = [[0.4, 0.3, 0.2], [2.9, 1.7, 1.1], [1.5, 3.4, 3.9]];
        let lambda = 0.15;
        let sums = DipoleDipoleSums::new(&RECLAT, &dielectric, &born, &pos, lambda).unwrap();
        let direction = Some([0.3, -0.1, 0.2]);
        let cases = [
            ([0.13, -0.42, 0.37], None),
            ([3.2, -2.7, 1.45], direction),
            ([0.0, 0.0, 0.0], None),
            ([0.0, 0.0, 0.0], direction),
            ([1.0, 0.0, -1.0], direction),
        ];
        // The number of atoms is changed to include the case of one atom.
        for num_patom in 1..=3 {
            for (q, q_direction_cart) in cases {
                let q_cart = matvec_dd(&RECLAT, q);
                let g_list = sums.reciprocal.lattice_vectors(q_cart);
                let sum = ReciprocalSum {
                    g_list: &g_list,
                    q_direction_cart,
                    born: &born[..num_patom],
                    dielectric,
                    pos: &pos[..num_patom],
                    lambda,
                };
                let expected = sum_over_pairs(&sum, q_cart);
                let (expected_dd, expected_derivative) =
                    expected.split_at(num_patom * num_patom * 9);

                let mut dd = vec![[0.0; 2]; expected_dd.len()];
                sum.add_to(&mut dd, q_cart);
                assert_close(&dd, expected_dd);

                // The derivative is zero at q = 0 for one atom without
                // the direction.
                let mut derivative = vec![[0.0; 2]; expected_derivative.len()];
                sum.add_derivative_to(&mut derivative, q_cart);
                if num_patom > 1 || q != [0.0; 3] || q_direction_cart.is_some() {
                    assert_close(&derivative, expected_derivative);
                } else {
                    assert!(derivative.iter().flatten().all(|x| x.abs() < 1e-12));
                }

                // With all the vectors, G and -G are both included and the
                // sum is real.  The first half of them, which has only one
                // of G and -G, is used so that the imaginary part is also
                // compared.
                if q == [0.0; 3] && q_direction_cart.is_none() {
                    let sum = ReciprocalSum {
                        g_list: &g_list[..g_list.len() / 2],
                        ..sum
                    };
                    let mut dd_q0 = vec![[0.0; 2]; num_patom * 9];
                    sum.add_sum_over_atoms_at_gamma_to(&mut dd_q0);
                    let mut expected_q0 = vec![[0.0; 2]; num_patom * 9];
                    let blocks = &sum_over_pairs(&sum, q_cart)[..num_patom * num_patom * 9];
                    for (adrs, elem) in blocks.iter().enumerate() {
                        let (row, column) = (adrs / (num_patom * 3), adrs % (num_patom * 3));
                        let total = &mut expected_q0[row * 3 + column % 3];
                        *total = cmplx_add(*total, *elem);
                    }
                    assert_close(&dd_q0, &expected_q0);
                }
            }
        }
    }

    #[test]
    fn erfc_matches_reference_values() {
        // The reference values were calculated from the power series with
        // 60 digits and rounded to f64.
        let references = [
            (0.0625, 0.9295680222776129),
            (0.5, 0.4795001221869535),
            (0.84375, 0.23277433876765838),
            (1.25, 0.07709987174354177),
            (2.0, 0.004677734981047266),
            (2.875, 4.785483974377341e-05),
            (4.0, 1.541725790028002e-08),
            (5.0, 1.537459794428035e-12),
            (6.0625, 1.0023862905439418e-17),
        ];
        for (x, expected) in references {
            let error = libm::erfc(x) / expected - 1.0;
            assert!(error.abs() < 1e-15, "x={x} error={error}");
        }
    }

    #[test]
    fn interaction_is_second_derivative_of_potential() {
        // H_bb' = d^2 (erfc(y) / y) / (dr_b dr_b') / L^2 with
        // y = L sqrt(r.eps^-1.r).
        let eps_inv = inverse_d(&DIELECTRIC).unwrap();
        let l = 0.7;
        let potential = |r: Vec3D| {
            let y = l * quadratic_form(r, &eps_inv).sqrt();
            libm::erfc(y) / y
        };
        let r = [1.1, -0.6, 1.4];
        let h = interaction(r, &eps_inv, l);
        let step = 1e-3;
        for b in 0..3 {
            for bp in 0..3 {
                let shifted = |s: f64, sp: f64| {
                    let mut out = r;
                    out[b] += s * step;
                    out[bp] += sp * step;
                    potential(out)
                };
                let difference = shifted(1.0, 1.0) - shifted(1.0, -1.0) - shifted(-1.0, 1.0)
                    + shifted(-1.0, -1.0);
                let expected = difference / (4.0 * step * step) / (l * l);
                assert!(
                    (h[b][bp] - expected).abs() < 1e-5,
                    "{} {expected}",
                    h[b][bp]
                );
            }
        }
    }

    #[test]
    fn real_space_terms_match_brute_force() {
        let dielectric = [[6.0, 2.0, 0.5], [2.0, 1.5, 0.2], [0.5, 0.2, 0.9]];
        let eps_inv = inverse_d(&dielectric).unwrap();
        let born = [[[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]; 2];
        // The second atom is outside the primitive cell.
        let pos = [[0.1, 0.2, 0.3], [9.3, -12.1, 7.6]];
        let lambda = 0.1;
        let sum = RealSpaceSum::new(&RECLAT, &dielectric, &born, &pos, lambda).unwrap();
        let lattice = transpose_d(&inverse_d(&RECLAT).unwrap());
        assert_eq!(sum.pairs.len(), 3);
        for pair in &sum.pairs {
            let mut expected = Vec::new();
            for n0 in -25..=25 {
                for n1 in -25..=25 {
                    for n2 in -25..=25 {
                        let t = matvec_di(&lattice, [n0, n1, n2]);
                        let r = [0, 1, 2].map(|k| pos[pair.jp][k] - pos[pair.j][k] + t[k]);
                        let y2 = (2.0 * PI * lambda).powi(2) * quadratic_form(r, &eps_inv);
                        if (-y2).exp() > 1e-16 && y2 > 1e-10 {
                            assert!([n0, n1, n2].iter().all(|n: &i64| n.abs() < 25));
                            expected.push(r);
                        }
                    }
                }
            }
            let actual: Vec<Vec3D> = pair.terms.iter().map(|(r, _)| *r).collect();
            assert!(actual.len() > 20);
            assert_eq!(actual, expected);
        }
    }

    #[test]
    fn sums_reject_invalid_lambda() {
        let sums = |lambda| DipoleDipoleSums::new(&RECLAT, &DIELECTRIC, &[], &[], lambda);
        assert!(sums(0.5).is_some());
        for lambda in [0.0, f64::INFINITY, f64::NAN] {
            assert!(sums(lambda).is_none());
        }
    }
}
