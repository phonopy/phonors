//! Triplet-level wrappers.
//!
//! Port of `c/triplet.c`: small helpers (`tpl_is_N`,
//! `tpl_set_relative_grid_address`) plus the multi-triplet
//! integration-weight drivers (`tpl_get_integration_weight`,
//! `tpl_get_integration_weight_with_sigma`) that loop over triplets
//! and dispatch to the per-triplet kernels in `triplet_iw`.

#![allow(dead_code)]

use rayon::prelude::*;

use crate::bzgrid::{BzGridError, BzGridView};
use crate::common::Vec3I;
use crate::triplet_iw::{
    integration_weight_at_frequency, integration_weight_with_sigma_per_triplet,
    integration_weight_with_sigma_per_triplet_inner_par, DistinctVertices, TpType,
};

/// Test whether a triplet is a normal (N) process: the sum of the
/// three BZ grid addresses is zero in every component.
///
/// Mirrors `tpl_is_N` in `c/triplet.c`.
pub fn is_n(triplet: [i64; 3], bz_grid_addresses: &[Vec3I]) -> bool {
    for i in 0..3 {
        let mut sum_q: i64 = 0;
        for j in 0..3 {
            sum_q += bz_grid_addresses[triplet[j] as usize][i];
        }
        if sum_q != 0 {
            return false;
        }
    }
    true
}

/// Multi-triplet tetrahedron-method integration weights.
///
/// `iw` flat layout: `[channel][triplet][freq][b1][b2]` C-order,
/// length = `tp_type.num_channels() * num_triplets * num_band0 *
/// num_band1 * num_band2`.
/// `iw_zero` flat layout: `[triplet][freq][b1][b2]` C-order,
/// length = `num_triplets * num_band0 * num_band1 * num_band2`.
///
/// `frequencies` and `num_bands` are those of the bands b1 and b2.
///
/// The loop over the frequency points is divided among the threads only if
/// the triplets are fewer than the threads.
pub fn integration_weight(
    iw: &mut [f64],
    iw_zero: &mut [i8],
    frequency_points: &[f64],
    relative_grid_address: &[[Vec3I; 4]],
    triplets: &[[i64; 3]],
    bzgrid: &BzGridView,
    frequencies: [&[f64]; 2],
    num_bands: [usize; 2],
    tp_type: TpType,
) -> Result<(), BzGridError> {
    let num_points = frequency_points.len();
    let size = num_bands[0] * num_bands[1];
    let vertices = DistinctVertices::new(relative_grid_address, tp_type);
    let mut iw_blocks = split_iw(
        iw,
        tp_type.num_channels(),
        triplets.len() * num_points,
        size,
    );
    let min_points = if triplets.len() < rayon::current_num_threads() {
        1
    } else {
        num_points
    };
    iw_blocks
        .par_chunks_mut(num_points)
        .zip(iw_zero.par_chunks_mut(num_points * size))
        .zip(triplets)
        .try_for_each(|((iw_blocks, iw_zero), &triplet)| {
            let vertex_frequencies =
                vertices.read_frequencies(triplet, bzgrid, frequencies, num_bands)?;
            iw_blocks
                .par_iter_mut()
                .zip(iw_zero.par_chunks_mut(size))
                .zip(frequency_points)
                .with_min_len(min_points)
                .for_each(|((iw_ch, iw_zero), &f0)| {
                    integration_weight_at_frequency(
                        iw_ch,
                        iw_zero,
                        f0,
                        &vertices,
                        &vertex_frequencies,
                    )
                });
            Ok(())
        })
}

/// Multi-triplet Gaussian-smeared integration weights.
///
/// Mirrors `tpl_get_integration_weight_with_sigma`.  The C-side
/// `cutoff = sigma * sigma_cutoff` is computed here, so callers
/// pass the unitless `sigma_cutoff` (set negative to disable).
///
/// When `inner_par` is false the triplet loop runs in parallel via
/// rayon (outer parallelism).  When true the loop runs sequentially
/// and each per-triplet kernel uses its own inner rayon loops; use
/// this when `num_triplets < rayon::current_num_threads()` so the
/// thread pool is fully utilised.
pub fn integration_weight_with_sigma(
    iw: &mut [f64],
    iw_zero: &mut [i8],
    sigma: f64,
    sigma_cutoff: f64,
    frequency_points: &[f64],
    triplets: &[[i64; 3]],
    frequencies: &[f64],
    num_band: i64,
    tp_type: TpType,
    inner_par: bool,
) {
    let num_band0 = frequency_points.len() as i64;
    let num_triplets = triplets.len();
    let nb_per_triplet = (num_band0 * num_band * num_band) as usize;
    let cutoff = sigma * sigma_cutoff;

    let per_triplet_iw = split_iw(iw, tp_type.num_channels(), num_triplets, nb_per_triplet);
    let iwz_chunks: Vec<&mut [i8]> = iw_zero.chunks_mut(nb_per_triplet).collect();

    if !inner_par {
        per_triplet_iw
            .into_par_iter()
            .zip(iwz_chunks.into_par_iter())
            .zip(triplets.par_iter())
            .for_each(|((mut iw_blocks, iwz), triplet)| {
                integration_weight_with_sigma_per_triplet(
                    &mut iw_blocks,
                    iwz,
                    sigma,
                    cutoff,
                    frequency_points,
                    num_band0,
                    *triplet,
                    frequencies,
                    num_band,
                    tp_type,
                );
            });
    } else {
        for ((mut iw_blocks, iwz), triplet) in per_triplet_iw
            .into_iter()
            .zip(iwz_chunks)
            .zip(triplets.iter())
        {
            integration_weight_with_sigma_per_triplet_inner_par(
                &mut iw_blocks,
                iwz,
                sigma,
                cutoff,
                frequency_points,
                num_band0,
                *triplet,
                frequencies,
                num_band,
                tp_type,
            );
        }
    }
}

/// Split a flat output buffer of the layout `[channel][block][..]` into
/// disjoint mutable slices `[block][channel]` of the length `block_size`.
///
/// A block is a triplet, or a pair of a triplet and a frequency point.
fn split_iw(
    iw: &mut [f64],
    num_channels: usize,
    num_blocks: usize,
    block_size: usize,
) -> Vec<Vec<&mut [f64]>> {
    debug_assert_eq!(iw.len(), num_channels * num_blocks * block_size);
    let mut blocks: Vec<Vec<&mut [f64]>> = (0..num_blocks)
        .map(|_| Vec::with_capacity(num_channels))
        .collect();
    for (n, slice) in iw.chunks_mut(block_size).enumerate() {
        blocks[n % num_blocks].push(slice);
    }
    blocks
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tetrahedron_method::{
        integration_weight as tetrahedron_weight, relative_grid_address, WeightFunction,
    };

    #[test]
    fn is_n_true_when_addresses_sum_to_zero() {
        let bz = vec![[1, -2, 3], [-4, 5, -6], [3, -3, 3]];
        assert!(is_n([0, 1, 2], &bz));
    }

    #[test]
    fn is_n_false_when_any_component_nonzero() {
        let bz = vec![[1, 0, 0], [0, 0, 0], [0, 0, 0]];
        assert!(!is_n([0, 1, 2], &bz));
    }

    /// The weights of all the types are equal to those computed from the
    /// frequencies at the 4 vertices of each tetrahedron.
    #[test]
    fn integration_weights_match_direct_calculation() {
        let mesh = [4i64, 3, 5];
        let addresses: Vec<Vec3I> = (0..60)
            .map(|n| [n % mesh[0], n / mesh[0] % mesh[1], n / mesh[0] / mesh[1]])
            .collect();
        let gp_map: Vec<i64> = (0..61).collect();
        let bzgrid = BzGridView {
            d_diag: mesh,
            addresses: &addresses,
            gp_map: &gp_map,
            bz_grid_type: 2,
        };
        // Some frequencies are negative.
        let make_frequencies = |num_band: usize, seed: f64| -> Vec<f64> {
            (0..60 * num_band)
                .map(|n| 1.5 + 2.0 * (seed * n as f64).sin())
                .collect()
        };
        let num_bands = [2, 3];
        let frequencies = [make_frequencies(2, 1.3), make_frequencies(3, 2.9)];
        let triplets = [[0, 7, 31], [0, 58, 12]];
        let frequency_points = [-0.5, 0.0, 0.4, 1.7, 4.1, 20.0];
        let rec_lattice = [[1.0, 0.1, 0.0], [0.0, 1.0, 0.2], [0.3, 0.0, 1.0]];
        let single = relative_grid_address(rec_lattice).0.to_vec();
        let doubled = [single.clone(), single.clone()].concat();
        for (tp_type, signs) in [
            (TpType::Type2, vec![[-1.0, 1.0], [1.0, -1.0], [1.0, 1.0]]),
            (TpType::Type3, vec![[-1.0, 1.0], [1.0, -1.0], [1.0, 1.0]]),
            (TpType::Type4, vec![[-1.0, 1.0]]),
        ] {
            let mut expected = vec![Vec::new(); tp_type.num_channels()];
            let mut expected_zero = Vec::new();
            for triplet in &triplets {
                for f0 in &frequency_points {
                    for b12 in 0..6 {
                        let frequency_at = |n: usize, relative: Vec3I| -> f64 {
                            let sign = if n == 1 && signs.len() == 3 { -1 } else { 1 };
                            let origin = addresses[triplet[n + 1]];
                            let [a, b, c] = std::array::from_fn(|x| {
                                (origin[x] + sign * relative[x]).rem_euclid(mesh[x]) as usize
                            });
                            let band = [b12 / 3, b12 % 3][n];
                            let f = frequencies[n][(a + 4 * (b + 3 * c)) * num_bands[n] + band];
                            if signs.len() == 3 && f < 0.0 {
                                0.0
                            } else {
                                f
                            }
                        };
                        let mut g = [0.0; 3];
                        let mut is_zero = 1;
                        for (g, [sign1, sign2]) in g.iter_mut().zip(&signs) {
                            let tetrahedra: Vec<[f64; 4]> = single
                                .iter()
                                .map(|t| {
                                    t.map(|v| {
                                        sign1 * frequency_at(0, v) + sign2 * frequency_at(1, v)
                                    })
                                })
                                .collect();
                            let values = tetrahedra.as_flattened();
                            if values.iter().any(|v| v <= f0) && values.iter().any(|v| v >= f0) {
                                *g = tetrahedron_weight(*f0, &tetrahedra, WeightFunction::I);
                                is_zero = 0;
                            }
                        }
                        let channels = match tp_type {
                            TpType::Type2 => vec![g[2], g[0] - g[1]],
                            TpType::Type3 => vec![g[2], g[0] - g[1], g[0] + g[1] + g[2]],
                            TpType::Type4 => vec![g[0]],
                        };
                        for (expected, value) in expected.iter_mut().zip(channels) {
                            expected.push(value);
                        }
                        expected_zero.push(is_zero);
                    }
                }
            }
            assert!(expected_zero.contains(&0) && expected_zero.contains(&1));
            // Two copies of the same tetrahedra give the same weights.
            for relative_grid_address in [&single, &doubled] {
                let mut iw = vec![9.0; expected.concat().len()];
                let mut iw_zero = vec![9; expected_zero.len()];
                integration_weight(
                    &mut iw,
                    &mut iw_zero,
                    &frequency_points,
                    relative_grid_address,
                    &triplets.map(|t| t.map(|gp| gp as i64)),
                    &bzgrid,
                    [&frequencies[0], &frequencies[1]],
                    num_bands,
                    tp_type,
                )
                .unwrap();
                assert_eq!(iw_zero, expected_zero);
                for (value, expected) in iw.iter().zip(expected.concat()) {
                    assert!((value - expected).abs() < 1e-13);
                }
            }
        }
    }
}
