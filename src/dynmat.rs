//! Dynamical matrix construction at a single q-point.
//!
//! Port of `dym_*` functions from `c/dynmat.c`.  No LAPACK calls
//! live here; diagonalization is performed in Python with
//! `numpy.linalg.eigh`.  This module currently provides the
//! single-q dynamical-matrix builder; batched-over-q-points and
//! NAC dipole-dipole helpers will follow.

#![allow(dead_code)]

use std::f64::consts::PI;

use rayon::prelude::*;

use crate::common::{matvec_dd, matvec_di, Cmplx, MatD, Vec3D, Vec3I};
use crate::dipole_dipole::{
    quadratic_form, symmetric_part, DipoleDipoleSums, RealSpaceSum, ReciprocalSum,
    Q2_ZERO_TOLERANCE,
};

/// Build the dynamical matrix at a single q-point.
///
/// Mirrors `dym_get_dynamical_matrix_at_q` in `c/dynmat.c`.  Fills
/// the `[num_patom*3, num_patom*3]` row-major output buffer in
/// place and then symmetrizes it to be Hermitian.
///
/// `fc` first axis may be either `num_satom` (full fc) or
/// `num_patom` (compact fc); `p2s_map[i]` is the row index used
/// into `fc`, so callers must pass the appropriate mapping for
/// their fc layout.  `s2p_map[k]` and `p2s_map[j]` are compared to
/// gate the inner loop, so they must come from the same atom
/// numbering scheme (full satom indices for full fc, or primitive
/// indices for compact fc).
///
/// `charge_sum` carries the Wang-NAC correction; pass `None` for
/// the no-NAC and Gonze-Lee-NAC paths.
#[allow(clippy::too_many_arguments)]
pub fn get_dynamical_matrix_at_q(
    dynamical_matrix: &mut [Cmplx],
    fc: &[f64],
    q: Vec3D,
    svecs: &[Vec3D],
    multi: &[[i64; 2]],
    mass: &[f64],
    s2p_map: &[i64],
    p2s_map: &[i64],
    charge_sum: Option<&[[[f64; 3]; 3]]>,
    num_patom: usize,
    num_satom: usize,
    hermitianize: bool,
) {
    let num_band = num_patom * 3;
    debug_assert_eq!(dynamical_matrix.len(), num_band * num_band);
    debug_assert_eq!(mass.len(), num_patom);
    debug_assert_eq!(s2p_map.len(), num_satom);
    debug_assert_eq!(p2s_map.len(), num_patom);
    debug_assert_eq!(multi.len(), num_satom * num_patom);
    if let Some(cs) = charge_sum {
        debug_assert_eq!(cs.len(), num_patom * num_patom);
    }

    for i in 0..num_patom {
        for j in 0..num_patom {
            fill_dynmat_block_ij(
                dynamical_matrix,
                fc,
                q,
                svecs,
                multi,
                mass,
                s2p_map,
                p2s_map,
                charge_sum,
                num_patom,
                num_satom,
                i,
                j,
            );
        }
    }

    if hermitianize {
        make_hermitian(dynamical_matrix, num_band);
    }
}

/// Fill the 3x3 block at primitive-atom pair `(i, j)`.  Mirrors
/// the static `get_dynmat_ij` in `c/dynmat.c`.
#[allow(clippy::too_many_arguments)]
fn fill_dynmat_block_ij(
    dynamical_matrix: &mut [Cmplx],
    fc: &[f64],
    q: Vec3D,
    svecs: &[Vec3D],
    multi: &[[i64; 2]],
    mass: &[f64],
    s2p_map: &[i64],
    p2s_map: &[i64],
    charge_sum: Option<&[[[f64; 3]; 3]]>,
    num_patom: usize,
    num_satom: usize,
    i: usize,
    j: usize,
) {
    let mass_sqrt = (mass[i] * mass[j]).sqrt();
    let mut block = [[[0.0f64; 2]; 3]; 3]; // block[k][l][(real, imag)]

    for k in 0..num_satom {
        if s2p_map[k] != p2s_map[j] {
            continue;
        }
        accumulate_block(
            &mut block, fc, q, svecs, multi, p2s_map, charge_sum, num_patom, num_satom, i, j, k,
        );
    }

    let stride = num_patom * 3;
    for k in 0..3 {
        for l in 0..3 {
            let adrs = (i * 3 + k) * stride + j * 3 + l;
            dynamical_matrix[adrs][0] = block[k][l][0] / mass_sqrt;
            dynamical_matrix[adrs][1] = block[k][l][1] / mass_sqrt;
        }
    }
}

/// Phase-summation kernel for a single satom `k` mapped to
/// primitive atom `j`.  Mirrors the static `get_dm` in
/// `c/dynmat.c`.
#[allow(clippy::too_many_arguments)]
fn accumulate_block(
    block: &mut [[[f64; 2]; 3]; 3],
    fc: &[f64],
    q: Vec3D,
    svecs: &[Vec3D],
    multi: &[[i64; 2]],
    p2s_map: &[i64],
    charge_sum: Option<&[[[f64; 3]; 3]]>,
    num_patom: usize,
    num_satom: usize,
    i: usize,
    j: usize,
    k: usize,
) {
    let pair_index = k * num_patom + i;
    let m_pair = multi[pair_index][0];
    let svec_base = multi[pair_index][1] as usize;

    let mut cos_phase = 0.0;
    let mut sin_phase = 0.0;
    let inv_m_pair = 1.0 / m_pair as f64;
    for l in 0..m_pair as usize {
        let s = svecs[svec_base + l];
        let phase = (q[0] * s[0] + q[1] * s[1] + q[2] * s[2]) * 2.0 * PI;
        cos_phase += phase.cos() * inv_m_pair;
        sin_phase += phase.sin() * inv_m_pair;
    }

    let fc_row = p2s_map[i] as usize;
    let fc_block_base = fc_row * num_satom * 9 + k * 9;
    let cs_block = charge_sum.map(|cs| &cs[i * num_patom + j]);
    for l in 0..3 {
        for m in 0..3 {
            let fc_elem = match cs_block {
                Some(b) => fc[fc_block_base + l * 3 + m] + b[l][m],
                None => fc[fc_block_base + l * 3 + m],
            };
            block[l][m][0] += fc_elem * cos_phase;
            block[l][m][1] += fc_elem * sin_phase;
        }
    }
}

/// Build the Wang-NAC charge sum.
///
/// Mirrors `dym_get_charge_sum` in `c/dynmat.c`.  Computes
///   q_born[i][a]            = sum_k q_cart[k] * born[i][k][a]
///   charge_sum[i*np+j][a][b] = q_born[i][a] * q_born[j][b] * factor
///
/// `factor` is the 4*pi/V * unit-conversion / denominator
/// prefactor assembled on the Python side.  The output buffer must
/// be `num_patom * num_patom` blocks of 3x3.
pub fn get_charge_sum(
    charge_sum: &mut [[[f64; 3]; 3]],
    factor: f64,
    q_cart: Vec3D,
    born: &[[[f64; 3]; 3]],
) {
    let num_patom = born.len();
    debug_assert_eq!(charge_sum.len(), num_patom * num_patom);

    let mut q_born = vec![[0.0f64; 3]; num_patom];
    for i in 0..num_patom {
        for a in 0..3 {
            let mut s = 0.0;
            for k in 0..3 {
                s += q_cart[k] * born[i][k][a];
            }
            q_born[i][a] = s;
        }
    }

    for i in 0..num_patom {
        for j in 0..num_patom {
            let block = &mut charge_sum[i * num_patom + j];
            for a in 0..3 {
                for b in 0..3 {
                    block[a][b] = q_born[i][a] * q_born[j][b] * factor;
                }
            }
        }
    }
}

/// Build the q=0 dipole-dipole correction `dd_q0` used by the
/// Gonze-Lee NAC.  Mirrors `dym_get_recip_dipole_dipole_q0`.
///
/// `dd_q0` has shape `[num_patom, 3, 3]` complex (flat
/// `num_patom * 9`).  `g_list` is the reciprocal lattice vectors
/// to sum over (already cartesian), and `real_space` is the sum over the
/// lattice vectors.  See `dipole_dipole` for the definition.  `pos` is
/// the primitive-atom positions (cartesian).  `lambda` is the Ewald
/// parameter.
///
/// Output is symmetrized (real part) and antisymmetrized (imag
/// part) over (alpha, beta) per atom.
#[allow(clippy::too_many_arguments)]
pub fn get_recip_dipole_dipole_q0(
    dd_q0: &mut [Cmplx],
    g_list: &[Vec3D],
    real_space: &RealSpaceSum,
    num_patom: usize,
    born: &[[[f64; 3]; 3]],
    dielectric: &MatD,
    pos: &[Vec3D],
    lambda: f64,
) {
    debug_assert_eq!(dd_q0.len(), num_patom * 9);
    debug_assert_eq!(born.len(), num_patom);
    debug_assert_eq!(pos.len(), num_patom);

    for c in dd_q0.iter_mut() {
        *c = [0.0, 0.0];
    }
    ReciprocalSum {
        g_list,
        q_direction_cart: None,
        born,
        dielectric: symmetric_part(dielectric),
        pos,
        lambda,
    }
    .add_sum_over_atoms_at_gamma_to(dd_q0);

    let num_band = num_patom * 3;
    let mut dd_real: Vec<Cmplx> = vec![[0.0; 2]; num_band * num_band];
    real_space.add_to(&mut dd_real, [0.0; 3]);
    for (adrs, elem) in dd_real.iter().enumerate() {
        let (row, column) = (adrs / num_band, adrs % num_band);
        let sum = &mut dd_q0[row * 3 + column % 3];
        sum[0] += elem[0];
        sum[1] += elem[1];
    }

    // Per-atom (alpha, beta) Hermitian symmetrization of the 3x3 block.
    for i in 0..num_patom {
        for k in 0..3 {
            for l in k..3 {
                let adrs = i * 9 + k * 3 + l;
                let adrs_t = i * 9 + l * 3 + k;
                let re = (dd_q0[adrs][0] + dd_q0[adrs_t][0]) * 0.5;
                let im = (dd_q0[adrs][1] - dd_q0[adrs_t][1]) * 0.5;
                dd_q0[adrs][0] = re;
                dd_q0[adrs][1] = im;
                dd_q0[adrs_t][0] = re;
                dd_q0[adrs_t][1] = -im;
            }
        }
    }
}

/// Build the dipole-dipole part of the Gonze-Lee NAC at a single
/// q-point.  See `dipole_dipole` for the definition.
///
/// `g_list` are the reciprocal lattice vectors selected at `q_cart`, and
/// `real_space` is the sum over the lattice vectors.
/// `dd` (output) has shape `[num_patom, 3, num_patom, 3]` complex
/// (flat `num_patom^2 * 9`).  `dd_q0` is the q=0 correction from
/// `get_recip_dipole_dipole_q0` and is subtracted on the diagonal
/// (i, i) blocks.  `factor` is `4*pi/V * unit_conversion` applied
/// to the entire output.  `q_direction_cart` is used only when the
/// K=0 term is reached at q=0.
#[allow(clippy::too_many_arguments)]
pub fn get_recip_dipole_dipole(
    dd: &mut [Cmplx],
    dd_q0: &[Cmplx],
    g_list: &[Vec3D],
    real_space: &RealSpaceSum,
    num_patom: usize,
    q_cart: Vec3D,
    q_direction_cart: Option<Vec3D>,
    born: &[[[f64; 3]; 3]],
    dielectric: &MatD,
    pos: &[Vec3D],
    factor: f64,
    lambda: f64,
) {
    let n2 = num_patom * num_patom * 9;
    debug_assert_eq!(dd.len(), n2);
    debug_assert_eq!(dd_q0.len(), num_patom * 9);
    debug_assert_eq!(born.len(), num_patom);
    debug_assert_eq!(pos.len(), num_patom);

    for c in dd.iter_mut() {
        *c = [0.0, 0.0];
    }
    ReciprocalSum {
        g_list,
        q_direction_cart,
        born,
        dielectric: symmetric_part(dielectric),
        pos,
        lambda,
    }
    .add_to(dd, q_cart);
    real_space.add_to(dd, q_cart);

    for i in 0..num_patom {
        for k in 0..3 {
            for l in 0..3 {
                let adrs = i * num_patom * 9 + k * num_patom * 3 + i * 3 + l;
                let adrs_sum = i * 9 + k * 3 + l;
                dd[adrs][0] -= dd_q0[adrs_sum][0];
                dd[adrs][1] -= dd_q0[adrs_sum][1];
            }
        }
    }

    for c in dd.iter_mut() {
        c[0] *= factor;
        c[1] *= factor;
    }
}

/// Build the analytic derivative of the dipole-dipole part
/// (d D_DD / d q_cart) at a single q-point for Gonze-Lee NAC.  See
/// `dipole_dipole` for the definition, and `dDdq/main.tex` in the
/// phonopy tree for the derivation of the reciprocal sum.
///
/// `dd` (output) has shape `[3, num_patom, 3, num_patom, 3]` complex
/// (flat `3 * num_patom^2 * 9`); the leading axis is the cartesian
/// derivative direction.  `factor` is `4*pi/V * unit_conversion` and
/// is applied to the entire output.  `q_direction_cart` is used only
/// for the term with q + G = 0.  No
/// `dd_q0` argument: the translational-invariance correction
/// (Eq. (52) of the JPCM review) is q-independent and contributes
/// zero to the derivative.
#[allow(clippy::too_many_arguments)]
pub fn get_derivative_recip_dipole_dipole(
    dd: &mut [Cmplx],
    g_list: &[Vec3D],
    real_space: &RealSpaceSum,
    num_patom: usize,
    q_cart: Vec3D,
    q_direction_cart: Option<Vec3D>,
    born: &[[[f64; 3]; 3]],
    dielectric: &MatD,
    pos: &[Vec3D],
    factor: f64,
    lambda: f64,
) {
    let n_per_mu = num_patom * num_patom * 9;
    debug_assert_eq!(dd.len(), 3 * n_per_mu);
    debug_assert_eq!(born.len(), num_patom);
    debug_assert_eq!(pos.len(), num_patom);

    for c in dd.iter_mut() {
        *c = [0.0, 0.0];
    }

    ReciprocalSum {
        g_list,
        q_direction_cart,
        born,
        dielectric: symmetric_part(dielectric),
        pos,
        lambda,
    }
    .add_derivative_to(dd, q_cart);
    real_space.add_derivative_to(dd, q_cart);

    for c in dd.iter_mut() {
        c[0] *= factor;
        c[1] *= factor;
    }
}

/// In-place Hermitian symmetrization: `mat <- (mat + mat^H) / 2`.
/// Mirrors `make_Hermitian` in `c/dynmat.c`.  Diagonal entries lose
/// their imaginary part (as they should for a Hermitian matrix).
pub(crate) fn make_hermitian(mat: &mut [Cmplx], num_band: usize) {
    debug_assert_eq!(mat.len(), num_band * num_band);
    for i in 0..num_band {
        for j in i..num_band {
            let adrs = i * num_band + j;
            let adrs_t = j * num_band + i;
            let re = (mat[adrs][0] + mat[adrs_t][0]) * 0.5;
            let im = (mat[adrs][1] - mat[adrs_t][1]) * 0.5;
            mat[adrs][0] = re;
            mat[adrs][1] = im;
            mat[adrs_t][0] = re;
            mat[adrs_t][1] = -im;
        }
    }
}

/// Wang-NAC inputs shared across q-points.
///
/// `q_direction` (fractional) is the direction of the limit q -> 0 and
/// is used only at the Gamma point.  `nac_factor` is the raw
/// unit-conversion prefactor; the dielectric and `num_satom /
/// num_patom` divisions are applied internally.
pub struct WangNacParams<'a> {
    pub born: &'a [[[f64; 3]; 3]],
    pub dielectric: MatD,
    pub reciprocal_lattice: MatD,
    pub q_direction: Option<Vec3D>,
    pub nac_factor: f64,
}

/// Gonze-Lee inputs shared across q-points.  `pos` is the primitive
/// cell positions in cartesian coordinates, matching the convention
/// used in `get_recip_dipole_dipole`.  `dd_q0` must be calculated
/// with the same `sums`.
pub struct GonzeNacParams<'a> {
    pub born: &'a [[[f64; 3]; 3]],
    pub dielectric: MatD,
    pub reciprocal_lattice: MatD,
    pub q_direction: Option<Vec3D>,
    pub nac_factor: f64,
    pub pos: &'a [Vec3D],
    pub dd_q0: &'a [Cmplx],
    pub sums: DipoleDipoleSums,
    pub lambda: f64,
}

/// Wave vector (fractional) from which the Wang-NAC terms are
/// calculated at the q-point `q`, or `None` when they are left out.
///
/// It is `q` itself away from the Gamma point.  At the Gamma point, it is
/// the direction of the limit q -> 0, and without the direction the terms
/// are left out.  `at_gamma` is true when the q-point coincides with the
/// Gamma point (exact integer grid address [0, 0, 0] or a continuous q
/// within tolerance of zero, depending on the caller).
pub(crate) fn wang_nac_wave_vector(
    q: Vec3D,
    at_gamma: bool,
    q_direction: Option<Vec3D>,
) -> Option<Vec3D> {
    if at_gamma {
        q_direction
    } else {
        Some(q)
    }
}

/// True when the squared cartesian norm of the q-point is below
/// `Q2_ZERO_TOLERANCE` (i.e. the q-point coincides with Gamma to
/// within the algorithmic guard).
fn at_gamma_continuous(q_cart: Vec3D) -> bool {
    let n2 = q_cart[0] * q_cart[0] + q_cart[1] * q_cart[1] + q_cart[2] * q_cart[2];
    n2 < Q2_ZERO_TOLERANCE
}

/// Wang-NAC charge-sum with the dielectric/supercell-ratio factor
/// assembled.  Mirrors the static `get_charge_sum` in `c/phonon.c`.
/// `wave_vector` is that given by `wang_nac_wave_vector`.
fn wang_charge_sum_with_factor(
    charge_sum: &mut [[[f64; 3]; 3]],
    num_patom: usize,
    num_satom: usize,
    wave_vector: Vec3D,
    params: &WangNacParams,
) {
    let q_cart = matvec_dd(&params.reciprocal_lattice, wave_vector);
    let eps_q_q = quadratic_form(q_cart, &params.dielectric);
    let factor = params.nac_factor / eps_q_q / (num_satom as f64) * (num_patom as f64);
    get_charge_sum(charge_sum, factor, q_cart, params.born);
}

/// Build the Wang- or no-NAC dynamical matrix at a single q-point.
/// Mirrors `get_dynamical_matrix` (static) in `c/phonon.c`, except that
/// the q-direction is used only at the Gamma point.
///
/// `at_gamma` is the flag given to `wang_nac_wave_vector`; the caller
/// chooses how to derive it (exact integer grid-address comparison for
/// the mesh path, tolerance-based check for the continuous-q path).
/// `hermitianize` controls the final Hermitization pass.
#[allow(clippy::too_many_arguments)]
fn build_dm_with_wang_nac_at_q(
    dm: &mut [Cmplx],
    q: Vec3D,
    at_gamma: bool,
    fc: &[f64],
    svecs: &[Vec3D],
    multi: &[[i64; 2]],
    mass: &[f64],
    s2p_map: &[i64],
    p2s_map: &[i64],
    num_patom: usize,
    num_satom: usize,
    wang: Option<&WangNacParams>,
    hermitianize: bool,
) {
    let charge_sum = wang.and_then(|params| {
        let wave_vector = wang_nac_wave_vector(q, at_gamma, params.q_direction)?;
        let mut charge_sum = vec![[[0.0f64; 3]; 3]; num_patom * num_patom];
        wang_charge_sum_with_factor(&mut charge_sum, num_patom, num_satom, wave_vector, params);
        Some(charge_sum)
    });
    get_dynamical_matrix_at_q(
        dm,
        fc,
        q,
        svecs,
        multi,
        mass,
        s2p_map,
        p2s_map,
        charge_sum.as_deref(),
        num_patom,
        num_satom,
        hermitianize,
    );
}

/// Build the Gonze-Lee NAC dynamical matrix at a single q-point.
/// Mirrors the static `get_gonze_phonons` in `c/phonon.c`: build
/// the no-NAC dynamical matrix, compute the reciprocal dipole-dipole
/// correction, add it divided by sqrt(m_i m_j) to each 3x3 block.
#[allow(clippy::too_many_arguments)]
fn build_dm_with_gonze_nac_at_q(
    dm: &mut [Cmplx],
    q: Vec3D,
    fc: &[f64],
    svecs: &[Vec3D],
    multi: &[[i64; 2]],
    mass: &[f64],
    s2p_map: &[i64],
    p2s_map: &[i64],
    num_patom: usize,
    num_satom: usize,
    gonze: &GonzeNacParams,
    hermitianize: bool,
) {
    get_dynamical_matrix_at_q(
        dm,
        fc,
        q,
        svecs,
        multi,
        mass,
        s2p_map,
        p2s_map,
        None,
        num_patom,
        num_satom,
        hermitianize,
    );

    let q_cart = matvec_dd(&gonze.reciprocal_lattice, q);
    let q_dir_cart = gonze
        .q_direction
        .map(|qd| matvec_dd(&gonze.reciprocal_lattice, qd));

    let mut dd: Vec<Cmplx> = vec![[0.0; 2]; num_patom * num_patom * 9];
    get_recip_dipole_dipole(
        &mut dd,
        gonze.dd_q0,
        &gonze.sums.reciprocal.lattice_vectors(q_cart),
        &gonze.sums.real,
        num_patom,
        q_cart,
        q_dir_cart,
        gonze.born,
        &gonze.dielectric,
        gonze.pos,
        gonze.nac_factor,
        gonze.lambda,
    );

    let stride = num_patom * 3;
    for i in 0..num_patom {
        for j in 0..num_patom {
            let mm = (mass[i] * mass[j]).sqrt();
            for k in 0..3 {
                for l in 0..3 {
                    let dm_adrs = (i * 3 + k) * stride + j * 3 + l;
                    let dd_adrs = i * num_patom * 9 + k * num_patom * 3 + j * 3 + l;
                    dm[dm_adrs][0] += dd[dd_adrs][0] / mm;
                    dm[dm_adrs][1] += dd[dd_adrs][1] / mm;
                }
            }
        }
    }
}

/// Peel off disjoint `num_band^2` slices of `dynmats` at the gp
/// positions listed in `undone_grid_points`.
///
/// `undone_grid_points` must be strictly ascending (sorted and
/// unique) and every entry must be in `0..num_phonons`.  The caller
/// is responsible for enforcing this; we only check it under
/// `debug_assertions`.  Returns pairs in gp order.
fn split_dynmats_per_gp<'a>(
    dynmats: &'a mut [Cmplx],
    undone_grid_points: &[i64],
    num_band: usize,
    num_phonons: usize,
) -> Vec<(usize, &'a mut [Cmplx])> {
    let stride = num_band * num_band;
    assert_eq!(dynmats.len(), num_phonons * stride);

    debug_assert!(
        undone_grid_points.windows(2).all(|w| w[0] < w[1]),
        "undone_grid_points must be strictly ascending (sorted and unique)"
    );
    if let Some(&last) = undone_grid_points.last() {
        debug_assert!(last >= 0, "undone_grid_points must be non-negative");
        debug_assert!(
            (last as usize) < num_phonons,
            "undone_grid_points must be < num_phonons"
        );
    }

    let mut out: Vec<(usize, &mut [Cmplx])> = Vec::with_capacity(undone_grid_points.len());
    let mut rest: &mut [Cmplx] = dynmats;
    let mut consumed = 0usize;
    for &gp_i64 in undone_grid_points {
        let gp = gp_i64 as usize;
        let skip = (gp - consumed) * stride;
        let (_head, tail) = rest.split_at_mut(skip);
        let (chunk, tail2) = tail.split_at_mut(stride);
        out.push((gp, chunk));
        consumed = gp + 1;
        rest = tail2;
    }
    out
}

/// Build dynamical matrices at the listed grid points (Wang- or
/// no-NAC path).  Parallel over grid points with rayon.
///
/// `dynmats` is a `[num_phonons, num_band, num_band]` complex
/// buffer; only blocks at `undone_grid_points` are touched.  The
/// q-point at grid point `gp` is `QDinv * grid_address[gp]`.
/// `undone_grid_points` must be strictly ascending (sorted and
/// unique) with every entry in `0..num_phonons`.
#[allow(clippy::too_many_arguments)]
pub fn dynamical_matrices_at_gridpoints(
    dynmats: &mut [Cmplx],
    undone_grid_points: &[i64],
    grid_addresses: &[Vec3I],
    qd_inv: &MatD,
    fc: &[f64],
    svecs: &[Vec3D],
    multi: &[[i64; 2]],
    mass: &[f64],
    p2s_map: &[i64],
    s2p_map: &[i64],
    num_patom: usize,
    num_satom: usize,
    wang: Option<&WangNacParams>,
) {
    let num_band = num_patom * 3;
    let num_phonons = grid_addresses.len();
    let chunks = split_dynmats_per_gp(dynmats, undone_grid_points, num_band, num_phonons);

    chunks.into_par_iter().for_each(|(gp, dm)| {
        let grid_address = grid_addresses[gp];
        let q = matvec_di(qd_inv, grid_address);
        build_dm_with_wang_nac_at_q(
            dm,
            q,
            grid_address == [0, 0, 0],
            fc,
            svecs,
            multi,
            mass,
            s2p_map,
            p2s_map,
            num_patom,
            num_satom,
            wang,
            true,
        );
    });
}

/// Build dynamical matrices at the listed grid points (Gonze-Lee
/// NAC path).  Parallel over grid points with rayon.
/// `undone_grid_points` must be strictly ascending (sorted and
/// unique) with every entry in `0..num_phonons`.
#[allow(clippy::too_many_arguments)]
pub fn dynamical_matrices_at_gridpoints_gonze(
    dynmats: &mut [Cmplx],
    undone_grid_points: &[i64],
    grid_addresses: &[Vec3I],
    qd_inv: &MatD,
    fc: &[f64],
    svecs: &[Vec3D],
    multi: &[[i64; 2]],
    mass: &[f64],
    p2s_map: &[i64],
    s2p_map: &[i64],
    num_patom: usize,
    num_satom: usize,
    gonze: &GonzeNacParams,
) {
    let num_band = num_patom * 3;
    let num_phonons = grid_addresses.len();
    let chunks = split_dynmats_per_gp(dynmats, undone_grid_points, num_band, num_phonons);

    chunks.into_par_iter().for_each(|(gp, dm)| {
        let q = matvec_di(qd_inv, grid_addresses[gp]);
        build_dm_with_gonze_nac_at_q(
            dm, q, fc, svecs, multi, mass, s2p_map, p2s_map, num_patom, num_satom, gonze, true,
        );
    });
}

/// Build dynamical matrices at the listed arbitrary q-points (Wang
/// or no-NAC path).  Parallel over q-points with rayon.  Mirrors the
/// `use_Wang_NAC` and `dd_q0 == NULL` branches of
/// `dym_dynamical_matrices_with_dd_openmp_over_qpoints` in
/// `c/dynmat.c`.
///
/// `dynmats` has length `n_qpoints * num_band^2` packed in C order.
/// Pass `wang = Some(...)` for Wang NAC, `wang = None` for no NAC.
/// Set `hermitianize = true` to apply the per-qpoint Hermitization
/// pass (matches the C `hermitianize` flag).
#[allow(clippy::too_many_arguments)]
pub fn dynamical_matrices_at_qpoints(
    dynmats: &mut [Cmplx],
    qpoints: &[Vec3D],
    fc: &[f64],
    svecs: &[Vec3D],
    multi: &[[i64; 2]],
    mass: &[f64],
    p2s_map: &[i64],
    s2p_map: &[i64],
    num_patom: usize,
    num_satom: usize,
    wang: Option<&WangNacParams>,
    hermitianize: bool,
) {
    let num_band = num_patom * 3;
    let stride = num_band * num_band;
    debug_assert_eq!(dynmats.len(), qpoints.len() * stride);
    dynmats
        .par_chunks_mut(stride)
        .zip(qpoints.par_iter())
        .for_each(|(dm, &q)| {
            let q_cart = wang
                .map(|w| matvec_dd(&w.reciprocal_lattice, q))
                .unwrap_or([0.0; 3]);
            let at_gamma = at_gamma_continuous(q_cart);
            build_dm_with_wang_nac_at_q(
                dm,
                q,
                at_gamma,
                fc,
                svecs,
                multi,
                mass,
                s2p_map,
                p2s_map,
                num_patom,
                num_satom,
                wang,
                hermitianize,
            );
        });
}

/// Build dynamical matrices at the listed arbitrary q-points (Gonze-
/// Lee NAC path).  Parallel over q-points with rayon.  Mirrors the
/// `dd_q0 != NULL` branch of
/// `dym_dynamical_matrices_with_dd_openmp_over_qpoints`.
#[allow(clippy::too_many_arguments)]
pub fn dynamical_matrices_at_qpoints_gonze(
    dynmats: &mut [Cmplx],
    qpoints: &[Vec3D],
    fc: &[f64],
    svecs: &[Vec3D],
    multi: &[[i64; 2]],
    mass: &[f64],
    p2s_map: &[i64],
    s2p_map: &[i64],
    num_patom: usize,
    num_satom: usize,
    gonze: &GonzeNacParams,
    hermitianize: bool,
) {
    let num_band = num_patom * 3;
    let stride = num_band * num_band;
    debug_assert_eq!(dynmats.len(), qpoints.len() * stride);
    dynmats
        .par_chunks_mut(stride)
        .zip(qpoints.par_iter())
        .for_each(|(dm, &q)| {
            build_dm_with_gonze_nac_at_q(
                dm,
                q,
                fc,
                svecs,
                multi,
                mass,
                s2p_map,
                p2s_map,
                num_patom,
                num_satom,
                gonze,
                hermitianize,
            );
        });
}

/// `*mut T` wrapper opting into Send + Sync for rayon.  Only used in
/// `transform_dynmat_to_fc` where each (i, j) task touches a disjoint
/// 9-element output block, so the writes never race.
#[derive(Clone, Copy)]
struct SyncMutPtr<T>(*mut T);
unsafe impl<T> Send for SyncMutPtr<T> {}
unsafe impl<T> Sync for SyncMutPtr<T> {}

impl<T> SyncMutPtr<T> {
    fn ptr(self) -> *mut T {
        self.0
    }
}

/// Transform dynamical matrices at commensurate q-points back to real-
/// space force constants.  Mirrors `dym_transform_dynmat_to_fc` in
/// `c/dynmat.c`.
///
/// `fc` has length `n_fc_dim0 * num_satom * 9` (`n_fc_dim0` is
/// `num_patom` for compact fc or `num_satom` for full fc).  `dm` has
/// length `n_q * num_band^2` (commensurate q-points stacked, with
/// `num_band = num_patom * 3`).  `comm_points` are the `n_q`
/// commensurate q-points in fractional coordinates;
/// `n_q = num_satom / num_patom` is the number of primitive cells in
/// the supercell.
///
/// `fc_index_map[i]` is the row index into `fc` for primitive-cell
/// atom `i`; it is `p2s_map[i]` for full fc and `i` for compact fc.
/// The map must be injective so the per-(i, j) output blocks are
/// disjoint, allowing the parallel kernel to write without races.
///
/// `multi` has shape `[num_satom, num_patom, 2]` (sparse-svecs encoding
/// of nearest-neighbour pair vectors); `svecs` is the flat shortest-
/// vector table indexed by `multi[*][1]`.
#[allow(clippy::too_many_arguments)]
pub fn transform_dynmat_to_fc(
    fc: &mut [f64],
    dm: &[Cmplx],
    comm_points: &[Vec3D],
    svecs: &[Vec3D],
    multi: &[[i64; 2]],
    masses: &[f64],
    s2pp_map: &[i64],
    fc_index_map: &[i64],
    num_patom: usize,
    num_satom: usize,
) {
    let n_band = num_patom * 3;
    let n_q = num_satom / num_patom;
    debug_assert_eq!(comm_points.len(), n_q);
    debug_assert_eq!(dm.len(), n_q * n_band * n_band);
    debug_assert_eq!(masses.len(), num_patom);
    debug_assert_eq!(s2pp_map.len(), num_satom);
    debug_assert_eq!(multi.len(), num_satom * num_patom);
    debug_assert_eq!(fc_index_map.len(), num_patom);

    for slot in fc.iter_mut() {
        *slot = 0.0;
    }

    let n_pair = num_patom * num_satom;
    let fc_ptr = SyncMutPtr(fc.as_mut_ptr());
    let dm_per_q_stride = n_band * n_band;
    let inv_n_q = 1.0 / (n_q as f64);

    (0..n_pair).into_par_iter().for_each(|ij| {
        let i = ij / num_satom;
        let j = ij % num_satom;
        let i_pair = j * num_patom + i;
        let m_pair = multi[i_pair][0] as usize;
        let svecs_adrs = multi[i_pair][1] as usize;
        let s2pp_j = s2pp_map[j] as usize;
        let coef = (masses[i] * masses[s2pp_j]).sqrt() * inv_n_q;
        let inv_m_pair = 1.0 / (m_pair as f64);
        let row = fc_index_map[i] as usize;
        // Local 3x3 accumulator for this (i, j) pair; written back at
        // the end so the inner loop touches stack-resident memory.
        let mut block = [0.0f64; 9];
        for (k, comm_q) in comm_points.iter().enumerate() {
            let mut cos_phase = 0.0;
            let mut sin_phase = 0.0;
            for l in 0..m_pair {
                let svec = svecs[svecs_adrs + l];
                let phase = -(comm_q[0] * svec[0] + comm_q[1] * svec[1] + comm_q[2] * svec[2]);
                let arg = phase * 2.0 * PI;
                cos_phase += arg.cos();
                sin_phase += arg.sin();
            }
            cos_phase *= inv_m_pair;
            sin_phase *= inv_m_pair;
            // dm layout: [n_q, num_patom, 3, num_patom, 3] flattened
            // with the (real, imag) pair packed by Cmplx.
            let dm_q_base = k * dm_per_q_stride;
            for l in 0..3 {
                for m in 0..3 {
                    let adrs = dm_q_base + i * num_patom * 9 + l * num_patom * 3 + s2pp_j * 3 + m;
                    let dm_re = dm[adrs][0];
                    let dm_im = dm[adrs][1];
                    block[l * 3 + m] += (dm_re * cos_phase - dm_im * sin_phase) * coef;
                }
            }
        }
        // Disjoint write: (i, j) maps to a unique 9-element offset
        // because `fc_index_map` is injective on `0..num_patom` and
        // (i, j) iterates each pair exactly once.
        let out_base = row * num_satom * 9 + j * 9;
        unsafe {
            let p = fc_ptr.ptr();
            for n in 0..9 {
                *p.add(out_base + n) = block[n];
            }
        }
    });
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::dipole_dipole::LatticeEllipsoid;

    #[test]
    fn wang_nac_uses_q_direction_only_at_gamma() {
        const NUM_PATOM: usize = 2;
        const SIZE: usize = 9 * NUM_PATOM * NUM_PATOM;
        // The shortest vectors are zero, so that the dynamical matrix
        // depends on q only by the NAC terms.
        let fc: Vec<f64> = (0..SIZE).map(|i| 0.1 * i as f64).collect();
        let svecs = [[0.0; 3]];
        let multi = [[1, 0]; NUM_PATOM * NUM_PATOM];
        let mass = [1.5, 3.0];
        let atoms = [0, 1];
        let born = [
            [[1.0, 0.2, 0.0], [0.1, 1.5, -0.1], [0.0, -0.3, 0.8]],
            [[-1.1, -0.2, 0.3], [-0.2, -1.4, 0.1], [0.05, 0.1, -0.8]],
        ];
        let direction = [0.3, -0.1, 0.2];
        let wang = |q_direction| WangNacParams {
            born: &born,
            dielectric: [[2.5, 0.2, -0.1], [0.2, 3.0, 0.05], [-0.1, 0.05, 2.0]],
            reciprocal_lattice: [[0.5, 0.0, 0.0], [-0.125, 0.25, 0.0], [0.0, 0.0, 0.2]],
            q_direction,
            nac_factor: 0.7,
        };
        let at_qpoints = |qpoints: &[Vec3D], wang: Option<&WangNacParams>| {
            let mut dynmats = vec![[0.0, 0.0]; qpoints.len() * SIZE];
            dynamical_matrices_at_qpoints(
                &mut dynmats,
                qpoints,
                &fc,
                &svecs,
                &multi,
                &mass,
                &atoms,
                &atoms,
                NUM_PATOM,
                NUM_PATOM,
                wang,
                true,
            );
            dynmats
        };
        let addresses = [[0, 0, 0], [1, 0, 0], [-1, 2, 1]];
        let qd_inv = [[0.25, 0.0, 0.0], [0.0, 0.25, 0.0], [0.0, 0.0, 0.25]];
        let at_gridpoints = |wang: Option<&WangNacParams>| {
            let mut dynmats = vec![[0.0, 0.0]; addresses.len() * SIZE];
            dynamical_matrices_at_gridpoints(
                &mut dynmats,
                &[0, 1, 2],
                &addresses,
                &qd_inv,
                &fc,
                &svecs,
                &multi,
                &mass,
                &atoms,
                &atoms,
                NUM_PATOM,
                NUM_PATOM,
                wang,
            );
            dynmats
        };

        let qpoints = addresses.map(|address| matvec_di(&qd_inv, address));
        let without_direction = wang(None);
        let with_direction = wang(Some(direction));
        let no_nac = at_qpoints(&qpoints, None);
        let limit = at_qpoints(&[direction], Some(&without_direction));
        assert_ne!(limit[..], no_nac[..SIZE]);
        for (without, with) in [
            (
                at_qpoints(&qpoints, Some(&without_direction)),
                at_qpoints(&qpoints, Some(&with_direction)),
            ),
            (
                at_gridpoints(Some(&without_direction)),
                at_gridpoints(Some(&with_direction)),
            ),
        ] {
            // At Gamma.
            assert_eq!(without[..SIZE], no_nac[..SIZE]);
            assert_eq!(with[..SIZE], limit[..]);
            // At the other q-points.
            assert_ne!(without[SIZE..], no_nac[SIZE..]);
            assert_eq!(with[SIZE..], without[SIZE..]);
        }
    }

    #[test]
    fn make_hermitian_zeroes_diagonal_imaginary() {
        let mut mat: Vec<Cmplx> = vec![[1.0, 0.5], [2.0, 1.0], [4.0, -1.0], [5.0, -0.5]];
        make_hermitian(&mut mat, 2);
        assert_eq!(mat[0], [1.0, 0.0]);
        assert_eq!(mat[3], [5.0, 0.0]);
        // Off-diagonal: (2 + 4)/2 + i(1 - (-1))/2 = 3 + 1 i for [0][1],
        // and conjugate for [1][0].
        assert_eq!(mat[1], [3.0, 1.0]);
        assert_eq!(mat[2], [3.0, -1.0]);
    }

    #[test]
    fn charge_sum_matches_explicit_outer_product() {
        let q_cart = [0.1, -0.2, 0.3];
        let born = vec![
            [[1.0, 0.2, 0.0], [0.2, 1.5, -0.1], [0.0, -0.1, 0.8]],
            [[-1.0, -0.2, 0.0], [-0.2, -1.5, 0.1], [0.0, 0.1, -0.8]],
        ];
        let factor = 0.7;
        let mut cs = vec![[[0.0f64; 3]; 3]; born.len() * born.len()];
        get_charge_sum(&mut cs, factor, q_cart, &born);

        let np = born.len();
        for i in 0..np {
            let mut qb_i = [0.0; 3];
            for a in 0..3 {
                for k in 0..3 {
                    qb_i[a] += q_cart[k] * born[i][k][a];
                }
            }
            for j in 0..np {
                let mut qb_j = [0.0; 3];
                for b in 0..3 {
                    for k in 0..3 {
                        qb_j[b] += q_cart[k] * born[j][k][b];
                    }
                }
                for a in 0..3 {
                    for b in 0..3 {
                        let expected = qb_i[a] * qb_j[b] * factor;
                        assert!((cs[i * np + j][a][b] - expected).abs() < 1e-15);
                    }
                }
            }
        }
    }

    #[test]
    fn single_atom_gamma_point_no_nac_matches_fc_sum() {
        // num_patom = num_satom = 1, q = 0, single multiplicity.
        // Then dynamical_matrix[k][l] == fc[0,0,k,l] / mass.
        let num_patom = 1usize;
        let num_satom = 1usize;
        let mass = vec![2.0];
        let s2p = vec![0i64];
        let p2s = vec![0i64];
        let multi = vec![[1i64, 0]];
        let svecs = vec![[0.0, 0.0, 0.0]];
        let mut fc = vec![0.0f64; 9];
        // Build a Hermitian-friendly fc: symmetric 3x3.
        fc[0] = 1.0;
        fc[4] = 2.0;
        fc[8] = 3.0;
        fc[1] = 0.5;
        fc[3] = 0.5;
        fc[2] = -0.25;
        fc[6] = -0.25;
        fc[5] = 0.1;
        fc[7] = 0.1;

        let mut dm: Vec<Cmplx> = vec![[0.0, 0.0]; 9];
        get_dynamical_matrix_at_q(
            &mut dm,
            &fc,
            [0.0, 0.0, 0.0],
            &svecs,
            &multi,
            &mass,
            &s2p,
            &p2s,
            None,
            num_patom,
            num_satom,
            true,
        );

        for k in 0..3 {
            for l in 0..3 {
                let adrs = k * 3 + l;
                assert!((dm[adrs][0] - fc[k * 3 + l] / mass[0]).abs() < 1e-12);
                assert!(dm[adrs][1].abs() < 1e-12);
            }
        }
    }

    /// Reciprocal basis vectors in columns of an oblique lattice.
    const RECLAT: MatD = [[0.5, 0.1, -0.05], [-0.125, 0.25, 0.02], [0.03, 0.0, 0.2]];
    const DIELECTRIC: MatD = [[2.5, 0.2, -0.1], [0.2, 3.0, 0.05], [-0.1, 0.05, 2.0]];
    const BORN: [[[f64; 3]; 3]; 2] = [
        [[1.0, 0.2, 0.0], [0.1, 1.5, -0.1], [0.0, -0.3, 0.8]],
        [[-1.1, -0.2, 0.3], [-0.2, -1.4, 0.1], [0.05, 0.1, -0.8]],
    ];
    const POS: [Vec3D; 2] = [[0.1, 0.2, 0.3], [1.3, 2.1, 2.6]];
    const MASS: [f64; 2] = [1.5, 3.0];
    const LAMBDA: f64 = 0.5;

    /// Grid addresses are divided by 4 to give the q-points.
    const QD_INV: MatD = [[0.25, 0.0, 0.0], [0.0, 0.25, 0.0], [0.0, 0.0, 0.25]];
    const NAC_FACTOR: f64 = 0.7;

    fn test_sums() -> DipoleDipoleSums {
        let mut sums = DipoleDipoleSums::new(&RECLAT, &DIELECTRIC, &BORN, &POS, LAMBDA).unwrap();
        // The exponential function at the surface of this ellipsoid is
        // exp(-1.5), so that a wrong selection of a vector is seen.
        sums.reciprocal = LatticeEllipsoid::new(&RECLAT, &DIELECTRIC, 1.5).unwrap();
        sums
    }

    fn dd_q0_of(g_list: &[Vec3D]) -> Vec<Cmplx> {
        let mut dd_q0 = vec![[0.0; 2]; 18];
        let real_space = test_sums().real;
        get_recip_dipole_dipole_q0(
            &mut dd_q0,
            g_list,
            &real_space,
            2,
            &BORN,
            &DIELECTRIC,
            &POS,
            LAMBDA,
        );
        dd_q0
    }

    /// Dipole-dipole parts of the dynamical matrices from the function
    /// for q-points and that for grid points.  The force constants are
    /// zero.
    fn dynmats_of_batches(addresses: &[Vec3I]) -> [Vec<Cmplx>; 2] {
        let sums = test_sums();
        let dd_q0 = dd_q0_of(&sums.reciprocal.lattice_vectors([0.0; 3]));
        let gonze = GonzeNacParams {
            born: &BORN,
            dielectric: DIELECTRIC,
            reciprocal_lattice: RECLAT,
            q_direction: None,
            nac_factor: NAC_FACTOR,
            pos: &POS,
            dd_q0: &dd_q0,
            sums,
            lambda: LAMBDA,
        };
        let fc = vec![0.0; 36];
        let svecs = [[0.0; 3]];
        let multi = [[1, 0]; 4];
        let atom_map = [0, 1];
        let qpoints: Vec<Vec3D> = addresses.iter().map(|&a| matvec_di(&QD_INV, a)).collect();
        let grid_points: Vec<i64> = (0..addresses.len() as i64).collect();

        let mut at_qpoints = vec![[0.0; 2]; addresses.len() * 36];
        dynamical_matrices_at_qpoints_gonze(
            &mut at_qpoints,
            &qpoints,
            &fc,
            &svecs,
            &multi,
            &MASS,
            &atom_map,
            &atom_map,
            2,
            2,
            &gonze,
            true,
        );
        let mut at_gridpoints = vec![[0.0; 2]; addresses.len() * 36];
        dynamical_matrices_at_gridpoints_gonze(
            &mut at_gridpoints,
            &grid_points,
            addresses,
            &QD_INV,
            &fc,
            &svecs,
            &multi,
            &MASS,
            &atom_map,
            &atom_map,
            2,
            2,
            &gonze,
        );
        [at_qpoints, at_gridpoints]
    }

    /// The same matrices from the function for one q-point with the
    /// vectors G given by `g_vectors_at` for the cartesian q.
    fn dynmats_of_single_q(
        addresses: &[Vec3I],
        g_vectors_at: impl Fn(Vec3D) -> Vec<Vec3D>,
    ) -> Vec<Cmplx> {
        let dd_q0 = dd_q0_of(&g_vectors_at([0.0; 3]));
        let real_space = test_sums().real;
        let mut dynmats = vec![[0.0; 2]; addresses.len() * 36];
        for (dynmat, &address) in dynmats.chunks_mut(36).zip(addresses) {
            let q_cart = matvec_dd(&RECLAT, matvec_di(&QD_INV, address));
            get_recip_dipole_dipole(
                dynmat,
                &dd_q0,
                &g_vectors_at(q_cart),
                &real_space,
                2,
                q_cart,
                None,
                &BORN,
                &DIELECTRIC,
                &POS,
                NAC_FACTOR,
                LAMBDA,
            );
            for (adrs, elem) in dynmat.iter_mut().enumerate() {
                let mass_sqrt = (MASS[adrs / 18] * MASS[adrs % 6 / 3]).sqrt();
                *elem = [elem[0] / mass_sqrt, elem[1] / mass_sqrt];
            }
        }
        dynmats
    }

    fn max_difference(a: &[Cmplx], b: &[Cmplx]) -> f64 {
        assert_eq!(a.len(), b.len());
        a.iter()
            .zip(b.iter())
            .map(|(x, y)| (x[0] - y[0]).abs().max((x[1] - y[1]).abs()))
            .fold(0.0, f64::max)
    }

    #[test]
    fn dipole_dipole_is_periodic_with_ellipsoid_only() {
        let address = [1, -1, 2];
        let shifts = [[1, 0, 0], [0, -1, 1], [2, 1, -3]];
        let mut addresses = vec![address];
        for shift in shifts {
            addresses.push([0, 1, 2].map(|k| address[k] + 4 * shift[k]));
        }
        // Largest violation of
        // D(q + G0) = exp(-2 pi i G0.(r_j - r_j')) D(q).
        let shift_error = |dynmats: &[Cmplx]| {
            let (at_q, at_shifted) = dynmats.split_at(36);
            let mut error = 0.0f64;
            for (shift, actual) in shifts.iter().zip(at_shifted.chunks(36)) {
                let g0 = matvec_di(&RECLAT, *shift);
                let mut expected = at_q.to_vec();
                for (adrs, elem) in expected.iter_mut().enumerate() {
                    let (i, j) = (adrs / 18, adrs % 6 / 3);
                    let phase: f64 = (0..3).map(|k| g0[k] * (POS[i][k] - POS[j][k])).sum();
                    let (sin, cos) = (-2.0 * PI * phase).sin_cos();
                    *elem = [elem[0] * cos - elem[1] * sin, elem[0] * sin + elem[1] * cos];
                }
                error = error.max(max_difference(actual, &expected));
            }
            error
        };

        for dynmats in dynmats_of_batches(&addresses) {
            let error = shift_error(&dynmats);
            assert!(error < 1e-12, "error={error}");
        }
        // The vectors selected at q = 0 used at all the q-points.
        let fixed_list = test_sums().reciprocal.lattice_vectors([0.0; 3]);
        let error = shift_error(&dynmats_of_single_q(&addresses, |_| fixed_list.clone()));
        assert!(error > 1e-2, "error={error}");
    }

    #[test]
    fn gonze_batches_match_single_q_kernel() {
        let addresses = [[0, 0, 0], [1, -1, 2], [5, -9, 2]];
        let ellipsoid = test_sums().reciprocal;
        let expected = dynmats_of_single_q(&addresses, |q_cart| ellipsoid.lattice_vectors(q_cart));
        for (dynmat, _) in expected.chunks(36).zip(addresses) {
            assert!(max_difference(dynmat, &[[0.0; 2]; 36]) > 1e-2);
        }
        for actual in dynmats_of_batches(&addresses) {
            assert!(max_difference(&actual, &expected) < 1e-14);
        }
    }

    /// Three atoms without site symmetry.  The Born effective charges are
    /// not symmetric and their sum is not zero, and the dielectric
    /// constant is anisotropic and not symmetric.
    struct LowSymmetry {
        reclat: MatD,
        dielectric: MatD,
        born: [[[f64; 3]; 3]; 3],
        pos: [Vec3D; 3],
    }

    const LOW_SYMMETRY: LowSymmetry = LowSymmetry {
        reclat: [
            [0.25, 0.02, -0.06],
            [-0.17, 0.29, -0.05],
            [0.01, -0.03, 0.2],
        ],
        dielectric: [[6.0, 0.9, 0.1], [0.3, 4.0, 0.0], [0.1, 0.4, 1.2]],
        born: [
            [[2.0, -2.5, 0.4], [-0.5, -0.4, -0.2], [-2.0, -0.2, -0.8]],
            [[3.3, -0.6, -0.4], [0.2, -1.8, 0.0], [-0.8, 0.4, -0.4]],
            [[-0.5, 0.9, 0.3], [0.4, -0.2, 2.1], [-0.8, -1.0, 0.7]],
        ],
        pos: [[0.4, 0.3, 0.2], [2.9, 1.7, 1.1], [1.5, 3.4, 3.9]],
    };

    impl LowSymmetry {
        fn sums(&self, lambda: f64) -> DipoleDipoleSums {
            DipoleDipoleSums::new(
                &self.reclat,
                &self.dielectric,
                &self.born,
                &self.pos,
                lambda,
            )
            .unwrap()
        }

        /// `[dd, d dd / d q_x, d dd / d q_y, d dd / d q_z]` at `q_cart`.
        fn dipole_dipole(
            &self,
            sums: &DipoleDipoleSums,
            q_cart: Vec3D,
            q_direction_cart: Option<Vec3D>,
            lambda: f64,
        ) -> Vec<Cmplx> {
            let (born, dielectric, pos) = (&self.born, &self.dielectric, &self.pos);
            let mut dd_q0 = vec![[0.0; 2]; 27];
            get_recip_dipole_dipole_q0(
                &mut dd_q0,
                &sums.reciprocal.lattice_vectors([0.0; 3]),
                &sums.real,
                3,
                born,
                dielectric,
                pos,
                lambda,
            );
            let g_list = sums.reciprocal.lattice_vectors(q_cart);
            let mut out = vec![[0.0; 2]; 4 * 81];
            let (dd, derivative) = out.split_at_mut(81);
            get_recip_dipole_dipole(
                dd,
                &dd_q0,
                &g_list,
                &sums.real,
                3,
                q_cart,
                q_direction_cart,
                born,
                dielectric,
                pos,
                1.0,
                lambda,
            );
            get_derivative_recip_dipole_dipole(
                derivative, &g_list, &sums.real, 3, q_cart, None, born, dielectric, pos, 1.0,
                lambda,
            );
            out
        }
    }

    #[test]
    fn dipole_dipole_does_not_depend_on_lambda() {
        let crystal = LOW_SYMMETRY;
        let direction = Some([0.3, -0.1, 0.2]);
        let cases = [
            ([0.13, -0.42, 0.37], None),
            ([3.2, -2.7, 1.45], None),
            ([0.0, 0.0, 0.0], None),
            ([0.0, 0.0, 0.0], direction),
            ([1.0, 0.0, -1.0], direction),
        ];
        let lambdas = [0.12, 0.2, 0.3];
        for (q, q_direction) in cases {
            let q_cart = matvec_dd(&crystal.reclat, q);
            let results = lambdas.map(|lambda| {
                let mut sums = crystal.sums(lambda);
                let with_real = crystal.dipole_dipole(&sums, q_cart, q_direction, lambda);
                sums.real = RealSpaceSum::without_terms(3);
                let without_real = crystal.dipole_dipole(&sums, q_cart, q_direction, lambda);
                (with_real, without_real)
            });
            for k in 1..lambdas.len() {
                // The derivative is compared separately, since the values
                // are larger.
                let error = max_difference(&results[k].0[..81], &results[0].0[..81]);
                assert!(error < 1e-12, "error={error}");
                let error = max_difference(&results[k].0[81..], &results[0].0[81..]);
                assert!(error < 1e-11, "error={error}");
                // Both change with lambda without the sum in real space.
                assert!(max_difference(&results[k].1[..81], &results[0].1[..81]) > 1e-1);
                assert!(max_difference(&results[k].1[81..], &results[0].1[81..]) > 1e-1);
            }
        }
    }

    #[test]
    fn real_space_sum_at_gamma_is_not_symmetric_in_low_symmetry() {
        // The test of the dependence on lambda sees a missing
        // symmetrization of dd_q0 only in this case.
        let mut dd = vec![[0.0; 2]; 81];
        LOW_SYMMETRY.sums(0.12).real.add_to(&mut dd, [0.0; 3]);
        let sum_over_jp =
            |a: usize, ap: usize| -> f64 { (0..3).map(|j| dd[a * 9 + j * 3 + ap][0]).sum() };
        assert!((sum_over_jp(0, 1) - sum_over_jp(1, 0)).abs() > 1e-2);
    }

    #[test]
    fn q_on_nonzero_reciprocal_lattice_vector_gives_finite_sum() {
        // q + G = 0 is reached at G = -b_1.
        let address = [4, 0, 0];
        let q_cart = matvec_di(&RECLAT, [1, 0, 0]);
        assert!(test_sums()
            .reciprocal
            .lattice_vectors(q_cart)
            .contains(&matvec_di(&RECLAT, [-1, 0, 0])));
        for dynmat in dynmats_of_batches(&[address]) {
            assert!(dynmat.iter().flatten().all(|x| x.is_finite()));
        }
    }
}
