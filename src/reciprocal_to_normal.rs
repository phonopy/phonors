//! Transform fc3 from reciprocal space to phonon (normal) coordinates.
//!
//! The input is the atom-first layout `(num_patom, num_patom, num_patom, 3,
//! 3, 3)` flat, matching the output of `crate::real_to_reciprocal` and the
//! Python reference `ReciprocalToNormal`.
//!
//! Let x0, x1, x2 be the components of the eigenvectors e0, e1, e2 at q0, q1,
//! q2, where x = 3 * atom + Cartesian index, and let s0, s1, s2 be the bands.
//! The value to compute is
//!
//!   V[s0, s1, s2]
//!     = sum_{x0, x1, x2} F[x0, x1, x2] * e0[x0, s0] * e1[x1, s1] * e2[x2, s2],
//!
//! where F is fc3 in reciprocal space divided by sqrt(m0 * m1 * m2), and m0,
//! m1, m2 are the masses of the atoms of x0, x1, x2.
//!
//! The sums over x0, x1 and x2 are done one after another.  Each of them is a
//! matrix product, done by `contract`.  It sums over the first index, and the
//! index of the band becomes the last one:
//!
//!   F[x0, x1, x2] -> [x1, x2, s0] -> [x2, s0, s1] -> V[s0, s1, s2].

use faer::linalg::matmul::matmul;
use faer::mat::{MatMut, MatRef};
use faer::{c64, Accum, Par};
use rayon::prelude::*;

use crate::common::Cmplx;
use crate::diagonalize::{cmplx_as_c64, cmplx_as_c64_mut};

/// Per-call scratch for `reciprocal_to_normal_squared`.  Buffers are
/// resized on first use and reused on subsequent calls with the same shape.
/// Owned by the caller (typically one per rayon worker) so that allocation
/// cost is paid once per worker rather than once per triplet.
#[derive(Default)]
pub struct R2NScratch {
    /// Eigenvectors at q0 of the bands in `band_indices`, `[x0, s0]`.
    e0: Vec<Cmplx>,
    /// Array of `num_band^3` elements.  This and `fc3_reciprocal` hold in
    /// turn the input and the output of `contract`.
    work: Vec<Cmplx>,
}

impl R2NScratch {
    pub fn new() -> Self {
        Self::default()
    }
}

/// Write F[x0, x1, x2], which is fc3 divided by the square roots of the masses.
fn divide_by_sqrt_masses(out: &mut [Cmplx], fc3_reciprocal: &[Cmplx], masses: &[f64]) {
    let num_patom = masses.len();
    let num_band = num_patom * 3;
    for (ijk, block) in fc3_reciprocal.chunks_exact(27).enumerate() {
        let i = ijk / (num_patom * num_patom);
        let j = ijk / num_patom % num_patom;
        let k = ijk % num_patom;
        let factor = 1.0 / (masses[i] * masses[j] * masses[k]).sqrt();
        for l in 0..3 {
            for m in 0..3 {
                for n in 0..3 {
                    let (x0, x1, x2) = (i * 3 + l, j * 3 + m, k * 3 + n);
                    let value = block[l * 9 + m * 3 + n];
                    out[(x0 * num_band + x1) * num_band + x2] =
                        [value[0] * factor, value[1] * factor];
                }
            }
        }
    }
}

/// `out[y, s] = sum_x array[x, y] * eigvecs[x, s]`, where all the arrays are
/// row-major.
///
/// x is one of the `num_band` components, y stands for the other two indices
/// of `array`, and s is the band.
///
/// This is the matrix product of the transpose of `array` and `eigvecs`.  The
/// transpose is only a view and does not move the elements.
///
/// When `inner_par` is true, the rows of `out` are divided among the rayon
/// threads.  Otherwise they are computed at once in the calling thread.
fn contract(
    out: &mut [Cmplx],
    array: &[Cmplx],
    eigvecs: &[Cmplx],
    num_band: usize,
    inner_par: bool,
) {
    let num_y = array.len() / num_band;
    let num_s = eigvecs.len() / num_band;
    let array = MatRef::from_row_major_slice(cmplx_as_c64(array), num_band, num_y);
    let eigvecs = MatRef::from_row_major_slice(cmplx_as_c64(eigvecs), num_band, num_s);
    let max_rows = if inner_par {
        num_y.div_ceil(rayon::current_num_threads())
    } else {
        num_y
    };
    out.par_chunks_mut(max_rows * num_s)
        .enumerate()
        .for_each(|(chunk, out_rows)| {
            let num_rows_chunk = out_rows.len() / num_s;
            let rows = array.subcols(chunk * max_rows, num_rows_chunk).transpose();
            multiply(out_rows, rows, eigvecs);
        });
}

/// `out = a * b`, where `out` is row-major.
pub(crate) fn multiply(out: &mut [Cmplx], a: MatRef<'_, c64>, b: MatRef<'_, c64>) {
    matmul(
        MatMut::from_row_major_slice_mut(cmplx_as_c64_mut(out), a.nrows(), b.ncols()),
        Accum::Replace,
        a,
        b,
        c64::new(1.0, 0.0),
        Par::Seq,
    );
    clear_upper_registers();
}

/// Clear the upper halves of the vector registers of x86.
///
/// `matmul` of faer 0.24 leaves them in use when it returns.  On some CPUs,
/// the code that is not compiled for AVX is then several times slower until
/// they are cleared.
fn clear_upper_registers() {
    #[cfg(target_arch = "x86_64")]
    if std::arch::is_x86_feature_detected!("avx") {
        // SAFETY: AVX is available, and no value is kept in the upper halves
        // across this call.
        unsafe { std::arch::x86_64::_mm256_zeroupper() }
    }
}

/// Compute `|V|^2 / (f0 * f1 * f2)` for each `g_pos` entry.
///
/// Inputs:
/// - `fc3_normal_squared`: output array indexed by `g_pos[i][3]`.
/// - `g_pos`: shape `(num_g_pos, 4)` with columns
///   `(band0_index, j, k, dest)`.  `band0_index` indexes into
///   `band_indices`; `j` and `k` are band indices for the second and
///   third triplet vertices.
/// - `fc3_reciprocal`: atom-first `(num_patom, num_patom, num_patom, 3, 3, 3)`
///   flat.  It is overwritten, to save the memory of another array.
/// - `freqs0`, `freqs1`, `freqs2`: phonon frequencies at the three
///   triplet vertices, length `num_band`.
/// - `eigvecs0`, `eigvecs1`, `eigvecs2`: eigenvectors,
///   `(num_band, num_band)` row-major `[component, band]`.
/// - `masses`: atomic masses, length `num_patom`.
/// - `band_indices`: selection of target bands at the first vertex,
///   length `num_band0`.
/// - `cutoff_frequency`: entries with any of `freqs0[bi]`, `freqs1[j]`,
///   `freqs2[k]` not exceeding this are zeroed.
///
/// When `inner_par` is true, the matrix products are parallelized with
/// rayon.  This is for callers whose own loop over triplets has fewer
/// triplets than the threads.
#[allow(clippy::too_many_arguments)]
pub fn reciprocal_to_normal_squared(
    fc3_normal_squared: &mut [f64],
    g_pos: &[[i64; 4]],
    fc3_reciprocal: &mut [Cmplx],
    freqs0: &[f64],
    freqs1: &[f64],
    freqs2: &[f64],
    eigvecs0: &[Cmplx],
    eigvecs1: &[Cmplx],
    eigvecs2: &[Cmplx],
    masses: &[f64],
    band_indices: &[i64],
    num_patom: usize,
    cutoff_frequency: f64,
    inner_par: bool,
    scratch: &mut R2NScratch,
) {
    let num_band = num_patom * 3;
    let num_band0 = band_indices.len();
    debug_assert_eq!(fc3_reciprocal.len(), num_band * num_band * num_band);
    debug_assert_eq!(eigvecs0.len(), num_band * num_band);
    debug_assert_eq!(eigvecs1.len(), num_band * num_band);
    debug_assert_eq!(eigvecs2.len(), num_band * num_band);
    debug_assert_eq!(masses.len(), num_patom);
    debug_assert_eq!(freqs0.len(), num_band);
    debug_assert_eq!(freqs1.len(), num_band);
    debug_assert_eq!(freqs2.len(), num_band);

    let R2NScratch { e0, work } = scratch;
    e0.resize(num_band * num_band0, [0.0, 0.0]);
    for x0 in 0..num_band {
        for (s0, &band) in band_indices.iter().enumerate() {
            e0[x0 * num_band0 + s0] = eigvecs0[x0 * num_band + band as usize];
        }
    }

    // The arrays are named after the order of their indices.  They are in
    // `work` and `fc3_reciprocal` in turn.
    work.resize(num_band * num_band * num_band, [0.0, 0.0]);
    let size = num_band * num_band * num_band0;
    let x0_x1_x2 = &mut work[..];
    divide_by_sqrt_masses(x0_x1_x2, fc3_reciprocal, masses);
    let x1_x2_s0 = &mut fc3_reciprocal[..size];
    contract(x1_x2_s0, x0_x1_x2, e0, num_band, inner_par);
    let x2_s0_s1 = &mut work[..size];
    contract(x2_s0_s1, x1_x2_s0, eigvecs1, num_band, inner_par);
    let s0_s1_s2 = &mut fc3_reciprocal[..size];
    contract(s0_s1_s2, x2_s0_s1, eigvecs2, num_band, inner_par);

    for &[s0, s1, s2, dest] in g_pos {
        let (s0, s1, s2) = (s0 as usize, s1 as usize, s2 as usize);
        let f0 = freqs0[band_indices[s0] as usize];
        let f1 = freqs1[s1];
        let f2 = freqs2[s2];
        fc3_normal_squared[dest as usize] =
            if f0 <= cutoff_frequency || f1 <= cutoff_frequency || f2 <= cutoff_frequency {
                0.0
            } else {
                let [re, im] = s0_s1_s2[(s0 * num_band + s1) * num_band + s2];
                (re * re + im * im) / (f0 * f1 * f2)
            };
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::common::cmplx_mul;

    fn make_identity_eigvecs(num_band: usize) -> Vec<Cmplx> {
        let mut e = vec![[0.0f64; 2]; num_band * num_band];
        for i in 0..num_band {
            e[i * num_band + i] = [1.0, 0.0];
        }
        e
    }

    #[test]
    fn reciprocal_to_normal_zero_fc3_is_zero() {
        let num_patom = 1;
        let num_band = 3;
        let fc3_reciprocal = vec![[0.0f64; 2]; num_patom * num_patom * num_patom * 27];
        let freqs0 = vec![1.0; num_band];
        let freqs1 = vec![1.0; num_band];
        let freqs2 = vec![1.0; num_band];
        let eigvecs = make_identity_eigvecs(num_band);
        let masses = vec![1.0];
        let band_indices = vec![0i64, 1, 2];
        let g_pos: Vec<[i64; 4]> = (0..3)
            .flat_map(|i| {
                (0..3).flat_map(move |j| (0..3).map(move |k| [i, j, k, i * 9 + j * 3 + k]))
            })
            .collect();
        let mut out = vec![1.0f64; band_indices.len() * num_band * num_band];
        let mut scratch = R2NScratch::new();
        reciprocal_to_normal_squared(
            &mut out,
            &g_pos,
            &mut fc3_reciprocal.clone(),
            &freqs0,
            &freqs1,
            &freqs2,
            &eigvecs,
            &eigvecs,
            &eigvecs,
            &masses,
            &band_indices,
            num_patom,
            0.0,
            false,
            &mut scratch,
        );
        for v in &out {
            assert_eq!(*v, 0.0);
        }
    }

    #[test]
    fn reciprocal_to_normal_cutoff_zeros_output() {
        // Setup: single atom, identity eigvecs, fc3 non-zero only at
        // (a=0, b=0, c=0, l=0, m=0, n=0).  With identity eigvecs the
        // only non-zero raw sum comes from g_pos = [0, 0, 0, *].
        // Verify: f1[0] below cutoff zeros the output, above cutoff
        // gives a non-zero value.
        let num_patom = 1;
        let num_band = 3;
        let mut fc3_reciprocal = vec![[0.0f64; 2]; num_patom * num_patom * num_patom * 27];
        fc3_reciprocal[0] = [1.0, 0.0];
        let freqs0 = vec![1.0, 1.0, 1.0];
        let freqs1_below = vec![0.1, 1.0, 1.0]; // band 0 = 0.1 < cutoff 0.5
        let freqs1_above = vec![1.0, 1.0, 1.0];
        let freqs2 = vec![1.0, 1.0, 1.0];
        let eigvecs = make_identity_eigvecs(num_band);
        let masses = vec![1.0];
        let band_indices = vec![0i64];
        let g_pos: Vec<[i64; 4]> = vec![[0, 0, 0, 0]];

        let mut scratch = R2NScratch::new();
        let mut out = vec![-1.0f64; 1];
        reciprocal_to_normal_squared(
            &mut out,
            &g_pos,
            &mut fc3_reciprocal.clone(),
            &freqs0,
            &freqs1_below,
            &freqs2,
            &eigvecs,
            &eigvecs,
            &eigvecs,
            &masses,
            &band_indices,
            num_patom,
            0.5,
            false,
            &mut scratch,
        );
        assert_eq!(out[0], 0.0);

        let mut out = vec![-1.0f64; 1];
        reciprocal_to_normal_squared(
            &mut out,
            &g_pos,
            &mut fc3_reciprocal.clone(),
            &freqs0,
            &freqs1_above,
            &freqs2,
            &eigvecs,
            &eigvecs,
            &eigvecs,
            &masses,
            &band_indices,
            num_patom,
            0.5,
            false,
            &mut scratch,
        );
        assert!(out[0] > 0.0);
    }

    /// Compare with the direct sum over (x0, x1, x2).  The bands at q0 are
    /// not all the bands and not in ascending order, and `g_pos` does not
    /// have all the entries.
    #[test]
    fn reciprocal_to_normal_matches_direct_sum() {
        let num_patom = 2;
        let num_band = 6;
        let values = |seed: usize, len: usize| -> Vec<Cmplx> {
            (seed..seed + len)
                .map(|n| (n * n) as f64)
                .map(|x| [x.sin(), (0.7 * x).cos()])
                .collect()
        };
        let fc3_reciprocal = values(1, 8 * 27);
        let e0 = values(300, 36);
        let e1 = values(400, 36);
        let e2 = values(500, 36);
        let masses: [f64; 2] = [2.0, 3.0];
        let freqs0 = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0];
        let freqs1 = [1.5, 2.5, 3.5, 4.5, 5.5, 6.5];
        let freqs2 = [1.2, 2.2, 3.2, 4.2, 5.2, 6.2];
        let band_indices = [4i64, 1];

        let mut g_pos = Vec::new();
        let mut expected = vec![-1.0; 2 * num_band * num_band];
        for (dest, value) in expected.iter_mut().enumerate() {
            let (s0, s1, s2) = (dest / 36, dest / 6 % 6, dest % 6);
            if dest % 5 == 0 {
                continue;
            }
            g_pos.push([s0 as i64, s1 as i64, s2 as i64, dest as i64]);
            let band0 = band_indices[s0] as usize;
            let mut sum = [0.0, 0.0];
            for x0 in 0..num_band {
                for x1 in 0..num_band {
                    for x2 in 0..num_band {
                        let (i, j, k) = (x0 / 3, x1 / 3, x2 / 3);
                        let (l, m, n) = (x0 % 3, x1 % 3, x2 % 3);
                        let index = ((i * 2 + j) * 2 + k) * 27 + l * 9 + m * 3 + n;
                        let mut term = fc3_reciprocal[index];
                        term = cmplx_mul(term, e0[x0 * num_band + band0]);
                        term = cmplx_mul(term, e1[x1 * num_band + s1]);
                        term = cmplx_mul(term, e2[x2 * num_band + s2]);
                        let mass_factor = (masses[i] * masses[j] * masses[k]).sqrt();
                        sum[0] += term[0] / mass_factor;
                        sum[1] += term[1] / mass_factor;
                    }
                }
            }
            *value =
                (sum[0] * sum[0] + sum[1] * sum[1]) / (freqs0[band0] * freqs1[s1] * freqs2[s2]);
        }

        for inner_par in [false, true] {
            let mut out = vec![-1.0; expected.len()];
            reciprocal_to_normal_squared(
                &mut out,
                &g_pos,
                &mut fc3_reciprocal.clone(),
                &freqs0,
                &freqs1,
                &freqs2,
                &e0,
                &e1,
                &e2,
                &masses,
                &band_indices,
                num_patom,
                0.0,
                inner_par,
                &mut R2NScratch::new(),
            );
            for (value, reference) in out.iter().zip(&expected) {
                assert!((value - reference).abs() < 1e-12 * reference.abs().max(1.0));
            }
        }
    }
}
