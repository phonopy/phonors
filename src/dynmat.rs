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

use crate::common::{det_d, inverse_d, matvec_dd, matvec_di, Cmplx, MatD, Vec3D, Vec3I};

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

/// q^T eps q.  Mirrors `get_dielectric_part` in `c/dynmat.c`.
fn dielectric_part(q_cart: Vec3D, dielectric: &MatD) -> f64 {
    let mut s = 0.0;
    for i in 0..3 {
        for j in 0..3 {
            s += q_cart[i] * dielectric[i][j] * q_cart[j];
        }
    }
    s
}

/// Per-G accumulation into the [i, alpha, j, beta] dipole-dipole
/// buffer.  Mirrors `get_dd_at_g` in `c/dynmat.c`.  The phase uses
/// G (not G+q) to give the C-type dynamical matrix.
fn dd_at_g(
    dd_part: &mut [Cmplx],
    i: usize,
    j: usize,
    g_vec: Vec3D,
    num_patom: usize,
    pos: &[Vec3D],
    kk: &MatD,
) {
    let mut phase = 0.0;
    for k in 0..3 {
        phase += (pos[i][k] - pos[j][k]) * g_vec[k];
    }
    phase *= 2.0 * PI;
    let cos_phase = phase.cos();
    let sin_phase = phase.sin();
    for k in 0..3 {
        for l in 0..3 {
            let adrs = i * num_patom * 9 + k * num_patom * 3 + j * 3 + l;
            dd_part[adrs][0] += kk[k][l] * cos_phase;
            dd_part[adrs][1] += kk[k][l] * sin_phase;
        }
    }
}

/// Build the dipole-dipole reciprocal sum into the
/// [i, alpha, j, beta] (real, imag) flat buffer.  Mirrors `get_dd`
/// in `c/dynmat.c`.
///
/// The term with K = q + G = 0 is looked for at every G, so `q_cart`
/// may be any q-point, inside or outside the first Brillouin zone.
/// This term contributes zero when `q_direction_cart` is `None` (used
/// for the q0 path here); otherwise it is the limit along the
/// q-direction.
#[allow(clippy::too_many_arguments)]
fn get_dd(
    dd_part: &mut [Cmplx],
    g_list: &[Vec3D],
    num_patom: usize,
    q_cart: Vec3D,
    q_direction_cart: Option<Vec3D>,
    dielectric: &MatD,
    pos: &[Vec3D],
    lambda: f64,
) {
    let l2 = 4.0 * lambda * lambda;
    let mut kk: Vec<MatD> = vec![[[0.0; 3]; 3]; g_list.len()];
    for (g, kk_g) in g_list.iter().zip(kk.iter_mut()) {
        let q_k = [g[0] + q_cart[0], g[1] + q_cart[1], g[2] + q_cart[2]];
        let norm = q_k[0] * q_k[0] + q_k[1] * q_k[1] + q_k[2] * q_k[2];
        if norm < Q2_ZERO_TOLERANCE {
            if let Some(qd) = q_direction_cart {
                let dpart = dielectric_part(qd, dielectric);
                for i in 0..3 {
                    for j in 0..3 {
                        kk_g[i][j] = qd[i] * qd[j] / dpart;
                    }
                }
            }
            // q_direction_cart == None leaves kk_g at zero.
            continue;
        }
        let dpart = dielectric_part(q_k, dielectric);
        let damp = (-dpart / l2).exp();
        for i in 0..3 {
            for j in 0..3 {
                kk_g[i][j] = q_k[i] * q_k[j] / dpart * damp;
            }
        }
    }

    // Sequential to avoid races on dd_part (matches the C comment).
    for (g, kk_g) in g_list.iter().zip(kk.iter()) {
        for i in 0..num_patom {
            for j in 0..num_patom {
                dd_at_g(dd_part, i, j, *g, num_patom, pos, kk_g);
            }
        }
    }
}

/// Per-(i, j) Born-charge multiplication for the reciprocal
/// dipole-dipole sum.  Mirrors `multiply_borns_at_ij`.
fn multiply_borns_at_ij(
    dd: &mut [Cmplx],
    i: usize,
    j: usize,
    dd_in: &[Cmplx],
    num_patom: usize,
    born: &[[[f64; 3]; 3]],
) {
    for k in 0..3 {
        for l in 0..3 {
            let adrs = i * num_patom * 9 + k * num_patom * 3 + j * 3 + l;
            let mut acc = [0.0f64; 2];
            for m in 0..3 {
                for n in 0..3 {
                    let adrs_in = i * num_patom * 9 + m * num_patom * 3 + j * 3 + n;
                    let zz = born[i][m][k] * born[j][n][l];
                    acc[0] += dd_in[adrs_in][0] * zz;
                    acc[1] += dd_in[adrs_in][1] * zz;
                }
            }
            dd[adrs][0] += acc[0];
            dd[adrs][1] += acc[1];
        }
    }
}

/// Apply Born charges to the [i, alpha, j, beta] buffer.  Mirrors
/// `multiply_borns` in `c/dynmat.c`.  Each (i, j) entry of `dd` is
/// independent so this is naturally parallel; we keep it
/// sequential here to match the existing scalar path.
fn multiply_borns(dd: &mut [Cmplx], dd_in: &[Cmplx], num_patom: usize, born: &[[[f64; 3]; 3]]) {
    for i in 0..num_patom {
        for j in 0..num_patom {
            multiply_borns_at_ij(dd, i, j, dd_in, num_patom, born);
        }
    }
}

/// Build the q=0 dipole-dipole correction `dd_q0` used by the
/// Gonze-Lee NAC.  Mirrors `dym_get_recip_dipole_dipole_q0`.
///
/// `dd_q0` has shape `[num_patom, 3, 3]` complex (flat
/// `num_patom * 9`).  `g_list` is the reciprocal lattice vectors
/// to sum over (already cartesian).  `pos` is the primitive-atom
/// positions (cartesian).  `lambda` is the Ewald parameter.
///
/// Output is symmetrized (real part) and antisymmetrized (imag
/// part) over (alpha, beta) per atom.
#[allow(clippy::too_many_arguments)]
pub fn get_recip_dipole_dipole_q0(
    dd_q0: &mut [Cmplx],
    g_list: &[Vec3D],
    num_patom: usize,
    born: &[[[f64; 3]; 3]],
    dielectric: &MatD,
    pos: &[Vec3D],
    lambda: f64,
) {
    debug_assert_eq!(dd_q0.len(), num_patom * 9);
    debug_assert_eq!(born.len(), num_patom);
    debug_assert_eq!(pos.len(), num_patom);

    let n2 = num_patom * num_patom * 9;
    let mut dd_tmp1: Vec<Cmplx> = vec![[0.0; 2]; n2];
    let mut dd_tmp2: Vec<Cmplx> = vec![[0.0; 2]; n2];

    let zero_vec = [0.0, 0.0, 0.0];
    get_dd(
        &mut dd_tmp1,
        g_list,
        num_patom,
        zero_vec,
        None,
        dielectric,
        pos,
        lambda,
    );

    multiply_borns(&mut dd_tmp2, &dd_tmp1, num_patom, born);

    for c in dd_q0.iter_mut() {
        *c = [0.0, 0.0];
    }

    for i in 0..num_patom {
        for k in 0..3 {
            for l in 0..3 {
                let adrs = i * 9 + k * 3 + l;
                for j in 0..num_patom {
                    let adrs_tmp = i * num_patom * 9 + k * num_patom * 3 + j * 3 + l;
                    dd_q0[adrs][0] += dd_tmp2[adrs_tmp][0];
                    dd_q0[adrs][1] += dd_tmp2[adrs_tmp][1];
                }
            }
        }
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

/// Build the Gonze-Lee reciprocal dipole-dipole correction at a
/// single q-point.  Mirrors `dym_get_recip_dipole_dipole`.
///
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
    let mut dd_tmp: Vec<Cmplx> = vec![[0.0; 2]; n2];

    get_dd(
        &mut dd_tmp,
        g_list,
        num_patom,
        q_cart,
        q_direction_cart,
        dielectric,
        pos,
        lambda,
    );

    multiply_borns(dd, &dd_tmp, num_patom, born);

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

/// Build the analytic derivative of the dipole-dipole reciprocal sum
/// (d D_DD / d q_cart) at a single q-point for Gonze-Lee NAC.  See
/// `dDdq/main.tex` in the phonopy tree for the derivation.
///
/// `dd` (output) has shape `[3, num_patom, 3, num_patom, 3]` complex
/// (flat `3 * num_patom^2 * 9`); the leading axis is the cartesian
/// derivative direction.  `factor` is `4*pi/V * unit_conversion` and
/// is applied to the entire output.  `q_direction_cart` is used only
/// when the G=0 term is reached at q=0 (matching `get_dd`).  No
/// `dd_q0` argument: the translational-invariance correction
/// (Eq. (52) of the JPCM review) is q-independent and contributes
/// zero to the derivative.
#[allow(clippy::too_many_arguments)]
pub fn get_derivative_recip_dipole_dipole(
    dd: &mut [Cmplx],
    g_list: &[Vec3D],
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

    // Pre-compute T_mu(Q) * exp(-B/(4 Lambda^2)) per G.  See
    // `dDdq/main.tex`: T_mu has shape (3, 3, 3) over (mu, beta, beta').
    let lambda_sq = lambda * lambda;
    let mut kk: Vec<[MatD; 3]> = vec![[[[0.0; 3]; 3]; 3]; g_list.len()];
    for (g, kk_g) in g_list.iter().zip(kk.iter_mut()) {
        let q_k = [g[0] + q_cart[0], g[1] + q_cart[1], g[2] + q_cart[2]];
        let norm = q_k[0] * q_k[0] + q_k[1] * q_k[1] + q_k[2] * q_k[2];
        if norm < Q2_ZERO_TOLERANCE {
            if let Some(qd) = q_direction_cart {
                fill_t_mu_slab(kk_g, qd, dielectric, lambda_sq);
            }
            // q_direction_cart == None leaves kk_g at zero.
            continue;
        }
        fill_t_mu_slab(kk_g, q_k, dielectric, lambda_sq);
    }

    // Accumulate the phased sum into a "pre-Born" buffer.
    let mut dd_tmp: Vec<Cmplx> = vec![[0.0; 2]; 3 * n_per_mu];
    for (g, kk_g) in g_list.iter().zip(kk.iter()) {
        for i in 0..num_patom {
            for j in 0..num_patom {
                d_dd_at_g(&mut dd_tmp, i, j, *g, num_patom, pos, kk_g);
            }
        }
    }

    // Apply Born charges per mu slab.  Each slab has the same
    // [num_patom, 3, num_patom, 3] layout as `get_recip_dipole_dipole`.
    for mu in 0..3 {
        let offset = mu * n_per_mu;
        multiply_borns(
            &mut dd[offset..offset + n_per_mu],
            &dd_tmp[offset..offset + n_per_mu],
            num_patom,
            born,
        );
    }

    for c in dd.iter_mut() {
        c[0] *= factor;
        c[1] *= factor;
    }
}

/// Fill `out[mu][beta][beta']` with T_mu(Q; beta, beta') * exp(-B/(4
/// Lambda^2)) at a single Q.  Used by
/// `get_derivative_recip_dipole_dipole`.  B is assumed non-zero (the
/// caller short-circuits the Q=0 case).
fn fill_t_mu_slab(out: &mut [MatD; 3], q_k: Vec3D, dielectric: &MatD, lambda_sq: f64) {
    let mut v = [0.0f64; 3];
    for i in 0..3 {
        let mut s = 0.0;
        for j in 0..3 {
            s += dielectric[i][j] * q_k[j];
        }
        v[i] = s;
    }
    let b = q_k[0] * v[0] + q_k[1] * v[1] + q_k[2] * v[2];
    let inv_b = 1.0 / b;
    let damp = (-b / (4.0 * lambda_sq)).exp();
    let k_coef = 2.0 / (b * b) + 1.0 / (2.0 * lambda_sq * b);
    for mu in 0..3 {
        let k_mu = v[mu] * k_coef;
        for beta in 0..3 {
            let dmb = if mu == beta { 1.0 } else { 0.0 };
            for betap in 0..3 {
                let dmbp = if mu == betap { 1.0 } else { 0.0 };
                let t =
                    (dmb * q_k[betap] + q_k[beta] * dmbp) * inv_b - q_k[beta] * q_k[betap] * k_mu;
                out[mu][beta][betap] = t * damp;
            }
        }
    }
}

/// Per-G accumulation into the derivative `[mu, i, alpha, j, beta]`
/// buffer.  Same phase convention as `dd_at_g`; just adds a leading
/// `mu` slab dimension.
fn d_dd_at_g(
    dd_part: &mut [Cmplx],
    i: usize,
    j: usize,
    g_vec: Vec3D,
    num_patom: usize,
    pos: &[Vec3D],
    kk: &[MatD; 3],
) {
    let mut phase = 0.0;
    for k in 0..3 {
        phase += (pos[i][k] - pos[j][k]) * g_vec[k];
    }
    phase *= 2.0 * PI;
    let cos_phase = phase.cos();
    let sin_phase = phase.sin();
    let n_per_mu = num_patom * num_patom * 9;
    for mu in 0..3 {
        let mu_offset = mu * n_per_mu;
        for k in 0..3 {
            for l in 0..3 {
                let adrs = mu_offset + i * num_patom * 9 + k * num_patom * 3 + j * 3 + l;
                dd_part[adrs][0] += kk[mu][k][l] * cos_phase;
                dd_part[adrs][1] += kk[mu][k][l] * sin_phase;
            }
        }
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
/// `q_direction` (fractional) is applied when a non-None direction
/// is needed for the Gamma-limit.  `nac_factor` is the raw
/// unit-conversion prefactor; the dielectric and `num_satom /
/// num_patom` divisions are applied internally.
pub struct WangNacParams<'a> {
    pub born: &'a [[[f64; 3]; 3]],
    pub dielectric: MatD,
    pub reciprocal_lattice: MatD,
    pub q_direction: Option<Vec3D>,
    pub nac_factor: f64,
}

/// Selection of the reciprocal lattice vectors G inside an ellipsoid.
///
/// With B(Q) = Q.eps.Q, the vectors that satisfy B(q + G) < `cutoff`
/// are selected for each q-point.  The exponential function
/// exp(-B(q + G) / (4 lambda^2)) of the dipole-dipole sum has the same
/// value at all the points on the surface of the ellipsoid.  The wave
/// vectors do not include the factor 2 pi.  Since the condition depends
/// only on q + G, the same wave vectors q + G are selected at q and at
/// q + G0 for a reciprocal lattice vector G0.
#[derive(Debug, Clone, Copy)]
pub struct GVectorEllipsoid {
    lattice: MatD,
    reciprocal_lattice: MatD,
    dielectric: MatD,
    cutoff: f64,
    half_widths: Vec3D,
}

/// Value of the exponential function of the dipole-dipole sum on the
/// surface of the ellipsoid.  It is about the relative rounding error of
/// f64, so that the omitted terms do not change the sum.
const DAMPING_AT_SURFACE: f64 = 1e-16;

impl GVectorEllipsoid {
    /// Ellipsoid outside which the exponential function of the
    /// dipole-dipole sum with `lambda` is `DAMPING_AT_SURFACE` or
    /// smaller.
    ///
    /// `reciprocal_lattice` has the basis vectors b_k in columns.
    /// Returns `None` when `lambda` is zero or not finite, when the
    /// symmetric part of `dielectric` is not positive definite, or when
    /// `reciprocal_lattice` is singular.
    pub fn new(reciprocal_lattice: &MatD, dielectric: &MatD, lambda: f64) -> Option<Self> {
        let cutoff = -4.0 * lambda * lambda * DAMPING_AT_SURFACE.ln();
        Self::with_cutoff(reciprocal_lattice, dielectric, cutoff)
    }

    /// Ellipsoid B(Q) < `cutoff`.  Returns `None` when `cutoff` is not
    /// positive and finite, and in the other cases of `new`.
    ///
    /// In the reduced coordinates x_k = q_k + g_k, B(Q) is x.M.x, where
    /// M_kl = b_k.eps.b_l with the symmetric part of eps.  The points
    /// with x.M.x < cutoff are in the range
    /// |x_k| < sqrt(cutoff * (M^-1)_kk), which is `half_widths`.  Here
    /// (M^-1)_kk = a_k.eps^-1.a_k for the basis vectors a_k of the
    /// primitive cell.
    fn with_cutoff(reciprocal_lattice: &MatD, dielectric: &MatD, cutoff: f64) -> Option<Self> {
        let mut metric = [[0.0f64; 3]; 3];
        for (k, row) in metric.iter_mut().enumerate() {
            for (l, elem) in row.iter_mut().enumerate() {
                for i in 0..3 {
                    for j in 0..3 {
                        let eps = (dielectric[i][j] + dielectric[j][i]) * 0.5;
                        *elem += reciprocal_lattice[i][k] * eps * reciprocal_lattice[j][l];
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
            lattice: inverse_d(reciprocal_lattice)?,
            reciprocal_lattice: *reciprocal_lattice,
            dielectric: *dielectric,
            cutoff,
            half_widths: [0, 1, 2].map(|k| (cutoff * cofactor(k) / det).sqrt()),
        })
    }

    /// Cartesian vectors G selected at the cartesian `q_cart`, which may
    /// be outside the first Brillouin zone.
    pub fn g_vectors(&self, q_cart: Vec3D) -> Vec<Vec3D> {
        let q = matvec_dd(&self.lattice, q_cart);
        let range = |k: usize| {
            let first = (-self.half_widths[k] - q[k]).ceil() as i64;
            let last = (self.half_widths[k] - q[k]).floor() as i64;
            first..=last
        };
        let mut g_vectors = Vec::new();
        for g0 in range(0) {
            for g1 in range(1) {
                for g2 in range(2) {
                    let g = matvec_di(&self.reciprocal_lattice, [g0, g1, g2]);
                    let q_k = [g[0] + q_cart[0], g[1] + q_cart[1], g[2] + q_cart[2]];
                    if dielectric_part(q_k, &self.dielectric) < self.cutoff {
                        g_vectors.push(g);
                    }
                }
            }
        }
        g_vectors
    }
}

/// Gonze-Lee inputs shared across q-points.  `pos` is the primitive
/// cell positions in cartesian coordinates, matching the convention
/// used in `get_recip_dipole_dipole`.  `dd_q0` must be calculated
/// with the vectors that `ellipsoid` selects at q = 0.
pub struct GonzeNacParams<'a> {
    pub born: &'a [[[f64; 3]; 3]],
    pub dielectric: MatD,
    pub reciprocal_lattice: MatD,
    pub q_direction: Option<Vec3D>,
    pub nac_factor: f64,
    pub pos: &'a [Vec3D],
    pub dd_q0: &'a [Cmplx],
    pub ellipsoid: GVectorEllipsoid,
    pub lambda: f64,
}

/// Decide whether the NAC contribution must be applied at this
/// q-point.  Mirrors `needs_nac` in `c/phonon.c`: no `born` means no
/// NAC; otherwise NAC is applied unless the q-point is at Gamma with
/// no q-direction set.  `at_gamma` is true when the q-point coincides
/// with the Gamma point (exact integer grid address [0, 0, 0] or a
/// continuous q within tolerance of zero, depending on the caller).
fn needs_nac(has_born: bool, at_gamma: bool, has_q_direction: bool) -> bool {
    if !has_born {
        return false;
    }
    if !has_q_direction && at_gamma {
        return false;
    }
    true
}

/// Squared-norm tolerance on the cartesian q-vector used to decide
/// whether a q-point sits at Gamma.  Equivalent to `|q_cart| < 1e-5`
/// but compared against the squared norm so the per-call `sqrt` is
/// avoided (sqrt is monotone, so the two predicates agree on every
/// non-NaN input).  Used both by `at_gamma_continuous` and inside
/// `get_dd` for the K=0 special case in the dipole-dipole sum.
const Q2_ZERO_TOLERANCE: f64 = 1e-10;

/// True when the squared cartesian norm of the q-point is below
/// `Q2_ZERO_TOLERANCE` (i.e. the q-point coincides with Gamma to
/// within the algorithmic guard).
fn at_gamma_continuous(q_cart: Vec3D) -> bool {
    let n2 = q_cart[0] * q_cart[0] + q_cart[1] * q_cart[1] + q_cart[2] * q_cart[2];
    n2 < Q2_ZERO_TOLERANCE
}

/// Wang-NAC charge-sum with the dielectric/supercell-ratio factor
/// assembled.  Mirrors the static `get_charge_sum` in `c/phonon.c`.
fn wang_charge_sum_with_factor(
    charge_sum: &mut [[[f64; 3]; 3]],
    num_patom: usize,
    num_satom: usize,
    q: Vec3D,
    params: &WangNacParams,
) {
    let q_for_cart = params.q_direction.unwrap_or(q);
    let q_cart = matvec_dd(&params.reciprocal_lattice, q_for_cart);
    let eps_q_q = dielectric_part(q_cart, &params.dielectric);
    let factor = params.nac_factor / eps_q_q / (num_satom as f64) * (num_patom as f64);
    get_charge_sum(charge_sum, factor, q_cart, params.born);
}

/// Build the Wang- or no-NAC dynamical matrix at a single q-point.
/// Mirrors `get_dynamical_matrix` (static) in `c/phonon.c`.
///
/// `at_gamma` is the Gamma-point flag used by `needs_nac`; the caller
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
    let is_nac = match wang {
        None => false,
        Some(p) => needs_nac(true, at_gamma, p.q_direction.is_some()),
    };
    if is_nac {
        let params = wang.unwrap();
        let mut charge_sum = vec![[[0.0f64; 3]; 3]; num_patom * num_patom];
        wang_charge_sum_with_factor(&mut charge_sum, num_patom, num_satom, q, params);
        get_dynamical_matrix_at_q(
            dm,
            fc,
            q,
            svecs,
            multi,
            mass,
            s2p_map,
            p2s_map,
            Some(&charge_sum),
            num_patom,
            num_satom,
            hermitianize,
        );
    } else {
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
    }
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
        &gonze.ellipsoid.g_vectors(q_cart),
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
                let ellipsoid = GVectorEllipsoid::with_cutoff(reclat, dielectric, cutoff).unwrap();
                for q in qpoints {
                    let mut expected = Vec::new();
                    let mut largest = 0;
                    for g0 in -box_radius..=box_radius {
                        for g1 in -box_radius..=box_radius {
                            for g2 in -box_radius..=box_radius {
                                let x = [q[0] + g0 as f64, q[1] + g1 as f64, q[2] + g2 as f64];
                                if dielectric_part(matvec_dd(reclat, x), dielectric) < cutoff {
                                    expected.push(matvec_di(reclat, [g0, g1, g2]));
                                    largest = largest.max(g0.abs()).max(g1.abs()).max(g2.abs());
                                }
                            }
                        }
                    }
                    // The box of the brute force must contain the ellipsoid.
                    assert!(largest < box_radius);
                    assert!(expected.len() > 20);
                    assert_eq!(ellipsoid.g_vectors(matvec_dd(reclat, q)), expected);
                }
            }
        }
    }

    #[test]
    fn ellipsoid_rejects_invalid_input() {
        assert!(GVectorEllipsoid::with_cutoff(&RECLAT, &DIELECTRIC, 1.0).is_some());
        for cutoff in [0.0, -1.0, f64::INFINITY, f64::NAN] {
            assert!(GVectorEllipsoid::with_cutoff(&RECLAT, &DIELECTRIC, cutoff).is_none());
        }
        for axis in 0..3 {
            let mut dielectric = DIELECTRIC;
            dielectric[axis][axis] *= -1.0;
            assert!(GVectorEllipsoid::with_cutoff(&RECLAT, &dielectric, 1.0).is_none());
        }
        let singular = [[1.0, 1.0, 0.0], [1.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
        assert!(GVectorEllipsoid::with_cutoff(&singular, &DIELECTRIC, 1.0).is_none());
    }

    #[test]
    fn ellipsoid_of_lambda_contains_terms_that_are_not_negligible() {
        let ellipsoid = GVectorEllipsoid::new(&RECLAT, &DIELECTRIC, 0.1).unwrap();
        let q_cart = matvec_dd(&RECLAT, [0.6, -0.2, 0.3]);
        let mut expected = Vec::new();
        for g0 in -20..=20 {
            for g1 in -20..=20 {
                for g2 in -20..=20 {
                    let g = matvec_di(&RECLAT, [g0, g1, g2]);
                    let q_k = [0, 1, 2].map(|i| q_cart[i] + g[i]);
                    let damp = (-dielectric_part(q_k, &DIELECTRIC) / (4.0 * 0.1 * 0.1)).exp();
                    if damp > 1e-16 {
                        assert!(g0.abs().max(g1.abs()).max(g2.abs()) < 20);
                        expected.push(g);
                    }
                }
            }
        }
        assert!(expected.len() > 20);
        assert_eq!(ellipsoid.g_vectors(q_cart), expected);
        for lambda in [0.0, f64::INFINITY, f64::NAN] {
            assert!(GVectorEllipsoid::new(&RECLAT, &DIELECTRIC, lambda).is_none());
        }
    }

    /// Grid addresses are divided by 4 to give the q-points.
    const QD_INV: MatD = [[0.25, 0.0, 0.0], [0.0, 0.25, 0.0], [0.0, 0.0, 0.25]];
    const NAC_FACTOR: f64 = 0.7;

    fn test_ellipsoid() -> GVectorEllipsoid {
        // The exponential function at the surface of the ellipsoid is
        // exp(-1.5), so that a wrong selection of a vector is seen.
        GVectorEllipsoid::with_cutoff(&RECLAT, &DIELECTRIC, 1.5).unwrap()
    }

    fn dd_q0_of(g_list: &[Vec3D]) -> Vec<Cmplx> {
        let mut dd_q0 = vec![[0.0; 2]; 18];
        get_recip_dipole_dipole_q0(&mut dd_q0, g_list, 2, &BORN, &DIELECTRIC, &POS, LAMBDA);
        dd_q0
    }

    /// Dipole-dipole parts of the dynamical matrices from the function
    /// for q-points and that for grid points.  The force constants are
    /// zero.
    fn dynmats_of_batches(addresses: &[Vec3I]) -> [Vec<Cmplx>; 2] {
        let ellipsoid = test_ellipsoid();
        let dd_q0 = dd_q0_of(&ellipsoid.g_vectors([0.0; 3]));
        let gonze = GonzeNacParams {
            born: &BORN,
            dielectric: DIELECTRIC,
            reciprocal_lattice: RECLAT,
            q_direction: None,
            nac_factor: NAC_FACTOR,
            pos: &POS,
            dd_q0: &dd_q0,
            ellipsoid,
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
        let mut dynmats = vec![[0.0; 2]; addresses.len() * 36];
        for (dynmat, &address) in dynmats.chunks_mut(36).zip(addresses) {
            let q_cart = matvec_dd(&RECLAT, matvec_di(&QD_INV, address));
            get_recip_dipole_dipole(
                dynmat,
                &dd_q0,
                &g_vectors_at(q_cart),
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
        let fixed_list = test_ellipsoid().g_vectors([0.0; 3]);
        let error = shift_error(&dynmats_of_single_q(&addresses, |_| fixed_list.clone()));
        assert!(error > 1e-2, "error={error}");
    }

    #[test]
    fn gonze_batches_match_single_q_kernel() {
        let addresses = [[0, 0, 0], [1, -1, 2], [5, -9, 2]];
        let ellipsoid = test_ellipsoid();
        let expected = dynmats_of_single_q(&addresses, |q_cart| ellipsoid.g_vectors(q_cart));
        for (dynmat, _) in expected.chunks(36).zip(addresses) {
            assert!(max_difference(dynmat, &[[0.0; 2]; 36]) > 1e-2);
        }
        for actual in dynmats_of_batches(&addresses) {
            assert!(max_difference(&actual, &expected) < 1e-14);
        }
    }

    #[test]
    fn q_on_nonzero_reciprocal_lattice_vector_gives_finite_sum() {
        // q + G = 0 is reached at G = -b_1.
        let address = [4, 0, 0];
        let q_cart = matvec_di(&RECLAT, [1, 0, 0]);
        assert!(test_ellipsoid()
            .g_vectors(q_cart)
            .contains(&matvec_di(&RECLAT, [-1, 0, 0])));
        for dynmat in dynmats_of_batches(&[address]) {
            assert!(dynmat.iter().flatten().all(|x| x.is_finite()));
        }
    }
}
