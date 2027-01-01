//! Triplet integration-weight kernels.
//!
//! Port of `c/triplet_iw.c`.  These are the per-triplet workers that
//! compute the tetrahedron-method or Gaussian-smeared integration
//! weights consumed by `tpl_get_integration_weight*` (in
//! `c/triplet.c`).

#![allow(dead_code)]

use rayon::prelude::*;

use crate::bzgrid::{fill_neighboring_grid_points, BzGridError, BzGridView};
use crate::common::Vec3I;
use crate::tetrahedron_method::{integration_weight, WeightFunction};

/// `*mut T` wrapper opting into Send + Sync for rayon.  Used only inside
/// parallel kernels where the Rust author has manually verified that
/// the offsets touched by each task are disjoint.
#[derive(Clone, Copy)]
struct SyncMutPtr<T>(*mut T);
unsafe impl<T> Send for SyncMutPtr<T> {}
unsafe impl<T> Sync for SyncMutPtr<T> {}

impl<T> SyncMutPtr<T> {
    /// Method-style accessor for the raw pointer.  Calling this method
    /// (rather than touching the `.0` field) is what forces the 2021
    /// edition's disjoint-capture analysis to capture the whole
    /// wrapper into a closure, preserving its Send + Sync impls.
    fn ptr(self) -> *mut T {
        self.0
    }
}

const INV_SQRT_2PI: f64 = 0.398_942_280_401_432_7;

/// Triplet integration-weight type.
///
/// * `Type2`: q1+q2+q3=G, ph-ph lifetime — outputs `(g[2], g[0]-g[1])`.
/// * `Type3`: q1+q2+q3=G, collision matrix — outputs
///   `(g[2], g[0]-g[1], g[0]+g[1]+g[2])`.
/// * `Type4`: q+k_i-k_f=G, el-ph phonon decay — outputs `(g[0])`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TpType {
    Type2,
    Type3,
    Type4,
}

impl TpType {
    /// Map the C-side integer encoding (`tp_type`) onto the enum.
    pub fn try_from_i64(tp_type: i64) -> Result<Self, BzGridError> {
        match tp_type {
            2 => Ok(TpType::Type2),
            3 => Ok(TpType::Type3),
            4 => Ok(TpType::Type4),
            _ => Err(BzGridError::BadTpType),
        }
    }

    /// Number of g channels written into `iw` (== `g.shape[0]` on the
    /// Python side for Type2/Type3, 1 for Type4).
    pub fn num_channels(self) -> usize {
        match self {
            TpType::Type2 => 2,
            TpType::Type3 => 3,
            TpType::Type4 => 1,
        }
    }
}

/// The different vertices of the tetrahedra around q1 and q2 of a triplet.
///
/// A vertex is shared by many tetrahedra.  The 24 tetrahedra have 96 vertices,
/// of which 15 are different.
pub struct DistinctVertices {
    tp_type: TpType,
    /// Grid addresses of the vertices relative to q1 and to q2.
    relative_addresses: [Vec<Vec3I>; 2],
    /// Indices of the vertices of each tetrahedron.
    tetrahedra: Vec<[usize; 4]>,
}

/// Frequencies at the different vertices of a triplet, for q1 and q2.
pub struct VertexFrequencies {
    /// `[band][vertex]`.
    frequencies: [Vec<f64>; 2],
    /// Smallest and largest frequencies of each band.
    ranges: [Vec<(f64, f64)>; 2],
}

impl DistinctVertices {
    /// `relative_grid_address` holds 24 tetrahedra, or several sets of 24
    /// concatenated.
    ///
    /// When q1 moves to a vertex, q2 moves in the opposite direction if
    /// q0 + q1 + q2 = G (`Type2` and `Type3`), and in the same direction if
    /// q + k_i - k_f = G (`Type4`).
    pub fn new(relative_grid_address: &[[Vec3I; 4]], tp_type: TpType) -> Self {
        let sign = if tp_type == TpType::Type4 { 1 } else { -1 };
        let mut addresses = relative_grid_address.as_flattened().to_vec();
        addresses.sort();
        addresses.dedup();
        let index_of = |address| addresses.binary_search(&address).unwrap();
        Self {
            tp_type,
            tetrahedra: relative_grid_address
                .iter()
                .map(|tetrahedron| tetrahedron.map(index_of))
                .collect(),
            relative_addresses: [1, sign]
                .map(|sign| addresses.iter().map(|a| a.map(|x| sign * x)).collect()),
        }
    }

    /// Read the frequencies at the vertices of a triplet.
    ///
    /// `frequencies` and `num_bands` are those for q1 and q2.  Negative
    /// frequencies are replaced by zero except for `Type4`.
    pub fn read_frequencies(
        &self,
        triplet: [i64; 3],
        bzgrid: &BzGridView,
        frequencies: [&[f64]; 2],
        num_bands: [usize; 2],
    ) -> Result<VertexFrequencies, BzGridError> {
        let num_vertices = self.relative_addresses[0].len();
        let mut at_vertices = num_bands.map(|num_band| vec![0.0; num_band * num_vertices]);
        let mut grid_points = vec![0; num_vertices];
        for (n, out) in at_vertices.iter_mut().enumerate() {
            let addresses = &self.relative_addresses[n];
            fill_neighboring_grid_points(&mut grid_points, triplet[n + 1], addresses, bzgrid)?;
            for (v, &grid_point) in grid_points.iter().enumerate() {
                let bands = &frequencies[n][grid_point as usize * num_bands[n]..][..num_bands[n]];
                for (band, &frequency) in bands.iter().enumerate() {
                    out[band * num_vertices + v] = match self.tp_type {
                        TpType::Type2 | TpType::Type3 => frequency.max(0.0),
                        TpType::Type4 => frequency,
                    };
                }
            }
        }
        let ranges = [0, 1].map(|n| at_vertices[n].chunks(num_vertices).map(min_max).collect());
        Ok(VertexFrequencies {
            frequencies: at_vertices,
            ranges,
        })
    }
}

fn min_max(values: &[f64]) -> (f64, f64) {
    values
        .iter()
        .fold((f64::INFINITY, f64::NEG_INFINITY), |(min, max), &v| {
            (if v < min { v } else { min }, if v > max { v } else { max })
        })
}

/// Tetrahedron-method integration weights of a triplet at the frequency `f0`.
///
/// Each channel in `iw_ch` and `iw_zero` have the shape
/// `(num_band1, num_band2)`.  Most of the pairs of bands have zero weights.
/// They are found first by the ranges of the frequencies of the two bands,
/// without computing the sums and differences at each vertex.
pub fn integration_weight_at_frequency(
    iw_ch: &mut [&mut [f64]],
    iw_zero: &mut [i8],
    f0: f64,
    vertices: &DistinctVertices,
    vertex_frequencies: &VertexFrequencies,
) {
    let tp_type = vertices.tp_type;
    debug_assert_eq!(iw_ch.len(), tp_type.num_channels());
    let signs: &[[f64; 2]] = match tp_type {
        TpType::Type2 | TpType::Type3 => &[[-1.0, 1.0], [1.0, -1.0], [1.0, 1.0]],
        TpType::Type4 => &[[-1.0, 1.0]],
    };
    let num_vertices = vertices.relative_addresses[0].len();
    let [freqs1, freqs2] = &vertex_frequencies.frequencies;
    let [ranges1, ranges2] = &vertex_frequencies.ranges;
    let num_band2 = ranges2.len();
    iw_zero.fill(1);
    for iw in iw_ch.iter_mut() {
        iw.fill(0.0);
    }
    let mut values = vec![0.0; num_vertices];
    let mut tetrahedra = vec![[0.0; 4]; vertices.tetrahedra.len()];
    let mut may_have_weight = vec![false; num_band2];
    for (b1, &(min1, max1)) in ranges1.iter().enumerate() {
        // f0 is in the range of f1 + f2, f2 - f1 or f1 - f2.  This loop has no
        // branches so that the compiler can use vector instructions.
        for (result, &(min2, max2)) in may_have_weight.iter_mut().zip(ranges2) {
            *result = ((min1 + min2 <= f0) & (f0 <= max1 + max2))
                | ((min2 - max1 <= f0) & (f0 <= max2 - min1))
                | ((min1 - max2 <= f0) & (f0 <= max1 - min2));
        }
        for b2 in (0..num_band2).filter(|&b2| may_have_weight[b2]) {
            let f1 = &freqs1[b1 * num_vertices..][..num_vertices];
            let f2 = &freqs2[b2 * num_vertices..][..num_vertices];
            let b12 = b1 * num_band2 + b2;
            let mut g = [0.0; 3];
            for (g, [sign1, sign2]) in g.iter_mut().zip(signs) {
                for ((value, &f1), &f2) in values.iter_mut().zip(f1).zip(f2) {
                    *value = sign1 * f1 + sign2 * f2;
                }
                let (min, max) = min_max(&values);
                if min <= f0 && f0 <= max {
                    for (tetrahedron, indices) in tetrahedra.iter_mut().zip(&vertices.tetrahedra) {
                        *tetrahedron = indices.map(|v| values[v]);
                    }
                    *g = integration_weight(f0, &tetrahedra, WeightFunction::I);
                    iw_zero[b12] = 0;
                }
            }
            for (iw, value) in iw_ch.iter_mut().zip(combine_channels(g, tp_type)) {
                iw[b12] = value;
            }
        }
    }
}

/// Values of the output channels from the weights g[0], g[1] and g[2] at
/// f0 = -f1 + f2, f1 - f2 and f1 + f2.  The first `tp_type.num_channels()`
/// of them are used.
fn combine_channels(g: [f64; 3], tp_type: TpType) -> [f64; 3] {
    match tp_type {
        TpType::Type2 | TpType::Type3 => [g[2], g[0] - g[1], g[0] + g[1] + g[2]],
        TpType::Type4 => [g[0], 0.0, 0.0],
    }
}

/// Public: Gaussian-smeared integration weights for a single triplet.
///
/// Mirrors `tpi_get_integration_weight_with_sigma`.  `iw_ch` is a slice
/// of per-channel output blocks (length = `tp_type.num_channels()`,
/// each `num_band0 * num_band * num_band` long).  `cutoff <= 0`
/// disables the cutoff-skip optimisation (matches C semantics).
pub fn integration_weight_with_sigma_per_triplet(
    iw_ch: &mut [&mut [f64]],
    iw_zero: &mut [i8],
    sigma: f64,
    cutoff: f64,
    frequency_points: &[f64],
    num_band0: i64,
    triplet: [i64; 3],
    frequencies: &[f64],
    num_band: i64,
    tp_type: TpType,
) {
    debug_assert_eq!(iw_ch.len(), tp_type.num_channels());
    let nbb = (num_band * num_band) as usize;
    let nb0 = num_band0 as usize;

    for b12 in 0..nbb {
        let b1 = (b12 as i64) / num_band;
        let b2 = (b12 as i64) % num_band;
        let f1 = frequencies[(triplet[1] * num_band + b1) as usize];
        let f2 = frequencies[(triplet[2] * num_band + b2) as usize];
        for j in 0..nb0 {
            let adrs = j * nbb + b12;
            let f0 = frequency_points[j];
            let (ch, iwz) = compute_sigma_channels(f0, f1, f2, sigma, cutoff, tp_type);
            iw_zero[adrs] = iwz;
            for (k, iw_ch_k) in iw_ch.iter_mut().enumerate() {
                iw_ch_k[adrs] = ch[k];
            }
        }
    }
}

/// Public: Gaussian-smeared integration weights for a single triplet,
/// with the inner `b12` loop parallelised over rayon.  See the
/// non-`_inner_par` variant for the slice contract.
pub fn integration_weight_with_sigma_per_triplet_inner_par(
    iw_ch: &mut [&mut [f64]],
    iw_zero: &mut [i8],
    sigma: f64,
    cutoff: f64,
    frequency_points: &[f64],
    num_band0: i64,
    triplet: [i64; 3],
    frequencies: &[f64],
    num_band: i64,
    tp_type: TpType,
) {
    debug_assert_eq!(iw_ch.len(), tp_type.num_channels());
    let nbb = (num_band * num_band) as usize;
    let nb0 = num_band0 as usize;

    let ch_ptrs: Vec<SyncMutPtr<f64>> = iw_ch
        .iter_mut()
        .map(|s| SyncMutPtr(s.as_mut_ptr()))
        .collect();
    let iwz_ptr = SyncMutPtr(iw_zero.as_mut_ptr());

    // SAFETY: each task writes only the elements j * nbb + b12 of its own b12,
    // which are different for different b12.
    (0..nbb).into_par_iter().for_each(|b12| {
        let b1 = (b12 as i64) / num_band;
        let b2 = (b12 as i64) % num_band;
        let f1 = frequencies[(triplet[1] * num_band + b1) as usize];
        let f2 = frequencies[(triplet[2] * num_band + b2) as usize];
        for j in 0..nb0 {
            let adrs = j * nbb + b12;
            let f0 = frequency_points[j];
            let (ch, iwz) = compute_sigma_channels(f0, f1, f2, sigma, cutoff, tp_type);
            unsafe {
                *iwz_ptr.ptr().add(adrs) = iwz;
                for (k, ch_ptr) in ch_ptrs.iter().enumerate() {
                    *ch_ptr.ptr().add(adrs) = ch[k];
                }
            }
        }
    });
}

/// Pure helper: compute the per-channel Gaussian-smeared values and the
/// iw_zero flag for a single `(f0, f1, f2)`.  `cutoff <= 0` disables the
/// skip optimisation (matches the C convention).  Only the first
/// `tp_type.num_channels()` entries of the returned array are meaningful.
fn compute_sigma_channels(
    f0: f64,
    f1: f64,
    f2: f64,
    sigma: f64,
    cutoff: f64,
    tp_type: TpType,
) -> ([f64; 3], i8) {
    match tp_type {
        TpType::Type2 | TpType::Type3 => {
            if cutoff > 0.0
                && (f0 + f1 - f2).abs() > cutoff
                && (f0 - f1 + f2).abs() > cutoff
                && (f0 - f1 - f2).abs() > cutoff
            {
                return ([0.0, 0.0, 0.0], 1);
            }
            let g0 = gaussian(f0 + f1 - f2, sigma);
            let g1 = gaussian(f0 - f1 + f2, sigma);
            let g2 = gaussian(f0 - f1 - f2, sigma);
            (combine_channels([g0, g1, g2], tp_type), 0)
        }
        TpType::Type4 => {
            if cutoff > 0.0 && (f0 + f1 - f2).abs() > cutoff {
                ([0.0, 0.0, 0.0], 1)
            } else {
                ([gaussian(f0 + f1 - f2, sigma), 0.0, 0.0], 0)
            }
        }
    }
}

/// Mirrors `funcs_gaussian` from `c/funcs.c`.
fn gaussian(x: f64, sigma: f64) -> f64 {
    INV_SQRT_2PI / sigma * (-x * x / 2.0 / sigma / sigma).exp()
}

/// `(first band, number of bands)` of each degenerate set, single bands
/// included.  `degenerate_ids[b]` is the smallest band index of the set of
/// band `b`, and the bands of a set are consecutive.
fn degenerate_sets(degenerate_ids: &[i64]) -> Vec<(usize, usize)> {
    let num_band = degenerate_ids.len();
    let starts: Vec<usize> = (0..num_band)
        .filter(|&b| degenerate_ids[b] == b as i64)
        .collect();
    starts
        .iter()
        .zip(starts.iter().skip(1).chain([&num_band]))
        .map(|(&s, &e)| (s, e - s))
        .collect()
}

/// Average the integration weights of one triplet over the degenerate
/// blocks, in place.
///
/// Mirrors `_average_weights_over_degenerate_sets` in phono3py's
/// `triplets.py`.  `iw` holds the channels one after another, each of
/// shape `(num_band0, num_band, num_band)` with the band at q' before the
/// band at q''; `iw_zero` has the shape of one channel.  A degenerate
/// block is a degenerate set at q' times a degenerate set at q'', one of
/// them possibly a single band.  All weights of a block are replaced by
/// their mean.  In `iw_zero`, all elements of a block are unmarked when
/// any of them is unmarked, so that an element stays marked only when the
/// whole block has zero weights.  Marks are never added.
///
/// `degenerate_ids1` and `degenerate_ids2` (`num_band` each) give the
/// smallest band index of the degenerate set of each band at q' and q''.
pub fn average_weights_over_degenerate_sets(
    iw: &mut [f64],
    iw_zero: &mut [i8],
    degenerate_ids1: &[i64],
    degenerate_ids2: &[i64],
    num_band0: usize,
    num_band: usize,
) {
    let sets1 = degenerate_sets(degenerate_ids1);
    let sets2 = degenerate_sets(degenerate_ids2);
    // (first band at q', bands at q', first band at q'', bands at q'') of
    // each block with more than one element.
    let blocks: Vec<(usize, usize, usize, usize)> = sets1
        .iter()
        .flat_map(|&(s1, c1)| sets2.iter().map(move |&(s2, c2)| (s1, c1, s2, c2)))
        .filter(|&(_, c1, _, c2)| c1 * c2 > 1)
        .collect();
    if blocks.is_empty() {
        return;
    }
    let nbb = num_band * num_band;
    for matrix in iw.chunks_mut(nbb) {
        for &(s1, c1, s2, c2) in &blocks {
            let sum: f64 = (s1..s1 + c1)
                .map(|b1| matrix[b1 * num_band + s2..][..c2].iter().sum::<f64>())
                .sum();
            let mean = sum / (c1 * c2) as f64;
            for b1 in s1..s1 + c1 {
                matrix[b1 * num_band + s2..][..c2].fill(mean);
            }
        }
    }
    debug_assert_eq!(iw_zero.len(), num_band0 * nbb);
    for matrix in iw_zero.chunks_mut(nbb) {
        for &(s1, c1, s2, c2) in &blocks {
            if (s1..s1 + c1).any(|b1| matrix[b1 * num_band + s2..][..c2].contains(&0)) {
                for b1 in s1..s1 + c1 {
                    matrix[b1 * num_band + s2..][..c2].fill(0);
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn degenerate_sets_include_single_bands() {
        assert_eq!(
            degenerate_sets(&[0, 1, 1, 3, 3, 3, 6]),
            vec![(0, 1), (1, 2), (3, 3), (6, 1)]
        );
        assert_eq!(degenerate_sets(&[0, 1, 2]), vec![(0, 1), (1, 1), (2, 1)]);
        assert_eq!(degenerate_sets(&[0, 0, 0]), vec![(0, 3)]);
    }

    #[test]
    fn average_weights_over_degenerate_sets_keeps_block_sums() {
        let num_band0 = 2;
        let num_band = 4;
        let nbb = num_band * num_band;
        let num_band_prod = num_band0 * nbb;
        let ids1 = [0i64, 1, 1, 3];
        let ids2 = [0i64, 0, 0, 3];
        // Two channels of distinct values; one element of the (1..3, 0..3)
        // block of channel-pair (j=0) is zero in both channels and marked.
        let mut iw: Vec<f64> = (0..2 * num_band_prod)
            .map(|i| ((i * 7919) % 97) as f64 - 40.0)
            .collect();
        let mut iw_zero = vec![0i8; num_band_prod];
        let k = 2 * num_band + 1;
        iw[k] = 0.0;
        iw[num_band_prod + k] = 0.0;
        iw_zero[k] = 1;
        // For j=1 the whole (1..3, 0..3) block and the non-degenerate
        // element (3, 3) are zero in both channels and marked.
        let marked_j1: Vec<usize> = (1..3)
            .flat_map(|b1| (0..3).map(move |b2| nbb + b1 * num_band + b2))
            .chain([nbb + 3 * num_band + 3])
            .collect();
        for &m in &marked_j1 {
            iw[m] = 0.0;
            iw[num_band_prod + m] = 0.0;
            iw_zero[m] = 1;
        }
        let orig = iw.clone();

        average_weights_over_degenerate_sets(
            &mut iw,
            &mut iw_zero,
            &ids1,
            &ids2,
            num_band0,
            num_band,
        );

        let block_sum = |v: &[f64], off: usize| -> f64 {
            (1..3)
                .flat_map(|b1| (0..3).map(move |b2| (b1, b2)))
                .map(|(b1, b2)| v[off + b1 * num_band + b2])
                .sum()
        };
        for off in (0..2 * num_band_prod).step_by(nbb) {
            assert!((block_sum(&iw, off) - block_sum(&orig, off)).abs() < 1e-12);
            let first = iw[off + num_band];
            for b1 in 1..3 {
                for b2 in 0..3 {
                    assert!((iw[off + b1 * num_band + b2] - first).abs() < 1e-12);
                }
            }
            // Band 0 at q' and band 3 at q'' are not degenerate.
            assert_eq!(iw[off + 3 * num_band + 3], orig[off + 3 * num_band + 3]);
        }
        // Partly marked block: unmarked.  Fully marked block and the
        // non-degenerate element: still marked.  Nothing else is marked.
        let marked: Vec<usize> = (0..num_band_prod).filter(|&m| iw_zero[m] != 0).collect();
        assert_eq!(marked, marked_j1);
    }

    #[test]
    fn gaussian_at_zero_is_peak() {
        let sigma = 0.1;
        let g0 = gaussian(0.0, sigma);
        let expected = INV_SQRT_2PI / sigma;
        assert!((g0 - expected).abs() < 1e-12);
    }

    #[test]
    fn gaussian_one_sigma_drops_to_e_minus_half() {
        let sigma = 0.5;
        let g = gaussian(sigma, sigma);
        let expected = INV_SQRT_2PI / sigma * (-0.5_f64).exp();
        assert!((g - expected).abs() < 1e-12);
    }

    #[test]
    fn gaussian_integration_weight_with_sigma_type4_no_cutoff() {
        let mut iw = vec![0.0f64; 2];
        let mut iw_zero = vec![0i8; 2];
        let frequency_points = [1.0, 2.0];
        let frequencies = [0.0, 1.0];
        // num_band = 1, num_band0 = 2, triplet = (_, 0, 1) so f1=0, f2=1.
        let mut chs: [&mut [f64]; 1] = [iw.as_mut_slice()];
        integration_weight_with_sigma_per_triplet(
            &mut chs,
            &mut iw_zero,
            0.5,
            -1.0, // cutoff disabled
            &frequency_points,
            2,
            [0, 0, 1],
            &frequencies,
            1,
            TpType::Type4,
        );
        // For j=0: f0=1, f1=0, f2=1, x=f0+f1-f2=0
        // For j=1: f0=2, f1=0, f2=1, x=1
        let expected0 = gaussian(0.0, 0.5);
        let expected1 = gaussian(1.0, 0.5);
        assert!((iw[0] - expected0).abs() < 1e-12);
        assert!((iw[1] - expected1).abs() < 1e-12);
        assert_eq!(iw_zero, vec![0, 0]);
    }

    #[test]
    fn gaussian_integration_weight_with_sigma_type4_cutoff_zeros() {
        let mut iw = vec![0.0f64; 1];
        let mut iw_zero = vec![0i8; 1];
        let mut chs: [&mut [f64]; 1] = [iw.as_mut_slice()];
        // cutoff small enough to discard everything (|x|=1 > 0.5)
        integration_weight_with_sigma_per_triplet(
            &mut chs,
            &mut iw_zero,
            0.5,
            0.5,
            &[2.0],
            1,
            [0, 0, 1],
            &[0.0, 1.0],
            1,
            TpType::Type4,
        );
        assert_eq!(iw, vec![0.0]);
        assert_eq!(iw_zero[0], 1);
    }
}
