//! Imaginary part of the self energy (gamma) by the ph-ph interaction.
//!
//! gamma at a grid point q0 is the sum over the triplets, and over the bands s1
//! and s2 at q1 and q2, of |V|^2 times the integration weights and the
//! occupations.  It is added up here without keeping V of all the triplets.
//!
//! One band s0 at q0 and one triplet are computed at a time.  With
//! M[x1, x2] of `fc3_fourier`, where the sum over the components at q0 is done,
//! and the eigenvectors e1 and e2 times exp(i q.tau) / sqrt(mass), V is
//!
//!   V[s1, s2] = sum_{x2} (sum_{x1} e1[x1, s1] * M[x1, x2]) * e2[x2, s2].
//!
//! Therefore the work arrays of a thread have sizes of the square of the number
//! of bands, and not of its cube.

use std::cell::RefCell;
use std::ops::Range;

use faer::mat::MatRef;
use rayon::prelude::*;

use crate::bzgrid::{BzGridError, BzGridView};
use crate::common::{cmplx_mul, cmplx_scale, Cmplx, Vec3D, Vec3I};
use crate::diagonalize::cmplx_as_c64;
use crate::fc3_fourier::{expi, get_positions, Fc3AtQ0, YzBlock};
use crate::funcs::bose_einstein;
use crate::imag_self_energy::imag_self_energy_at_triplet;
use crate::interaction::{compute_q_vecs, get_interaction_at_triplet, InteractionScratch};
use crate::real_to_reciprocal::AtomTriplets;
use crate::reciprocal_to_normal::multiply;
use crate::triplet::is_n;
use crate::triplet_iw::{
    average_weights_over_degenerate_sets, integration_weight_at_frequency,
    integration_weight_with_sigma_per_triplet, DistinctVertices, TpType, VertexFrequencies,
};

/// Number of tasks for each thread, to balance the work of the threads.
const TASKS_PER_THREAD: usize = 8;
/// The triplets are not divided into chunks of fewer triplets than this, because
/// the triplets of a chunk share a part of the sums over lbar.
const MIN_TRIPLETS: usize = 32;
/// The sum over x2 is done for all the pairs of bands by a matrix product if
/// more than 1 / 8 of them have weights that are not zero.  This is the case for
/// the smearing without a cutoff.  Otherwise the sum is done pair by pair.
const DENSE_FRACTION: usize = 8;

/// Input data that are common to the grid points.
pub struct CollisionData<'a> {
    pub frequencies: &'a [f64],
    pub eigenvectors: &'a [Cmplx],
    pub bz_grid_addresses: &'a [[i64; 3]],
    pub d_diag: [i64; 3],
    pub q_mat: [[i64; 3]; 3],
    pub fc3: &'a [f64],
    pub is_compact_fc3: bool,
    pub atom_triplets: &'a AtomTriplets<'a>,
    pub masses: &'a [f64],
    pub band_indices: &'a [i64],
    pub temperatures_thz: &'a [f64],
    /// Whether gamma is separated into those of the normal and the umklapp
    /// processes.
    pub is_n_u: bool,
    pub symmetrize_fc3_q: bool,
    pub cutoff_frequency: f64,
}

impl CollisionData<'_> {
    fn num_band(&self) -> usize {
        self.masses.len() * 3
    }

    fn frequencies_at(&self, grid_point: i64) -> &[f64] {
        &self.frequencies[grid_point as usize * self.num_band()..][..self.num_band()]
    }

    fn eigenvectors_at(&self, grid_point: i64) -> &[Cmplx] {
        let size = self.num_band() * self.num_band();
        &self.eigenvectors[grid_point as usize * size..][..size]
    }
}

/// Method of the integration weights.
pub enum WeightMethod<'a> {
    Tetrahedron {
        vertices: DistinctVertices,
        bzgrid: &'a BzGridView<'a>,
        /// Smallest band index of the degenerate set of each band,
        /// `(num_grid, num_band)`.  The weights are averaged over the sets if
        /// it is given.
        degenerate_ids: Option<&'a [i64]>,
    },
    /// Gaussian smearing.  The weight is zero where the differences of the
    /// frequencies are larger than `cutoff`, unless `cutoff <= 0`.
    Gaussian { sigma: f64, cutoff: f64 },
}

impl<'a> WeightMethod<'a> {
    pub fn tetrahedron(
        relative_grid_address: &[[Vec3I; 4]],
        bzgrid: &'a BzGridView<'a>,
        degenerate_ids: Option<&'a [i64]>,
    ) -> Self {
        Self::Tetrahedron {
            vertices: DistinctVertices::new(relative_grid_address, TpType::Type2),
            bzgrid,
            degenerate_ids,
        }
    }

    /// Prepare the weights of a triplet.
    fn at_triplet(
        &'a self,
        data: &'a CollisionData,
        triplet: [i64; 3],
    ) -> Result<TripletWeights<'a>, BzGridError> {
        let num_band = data.num_band();
        Ok(match self {
            Self::Tetrahedron {
                vertices,
                bzgrid,
                degenerate_ids,
            } => TripletWeights::Tetrahedron {
                vertices,
                frequencies: vertices.read_frequencies(
                    triplet,
                    bzgrid,
                    [data.frequencies; 2],
                    [num_band; 2],
                )?,
                degenerate_ids: degenerate_ids
                    .map(|ids| [1, 2].map(|n| &ids[triplet[n] as usize * num_band..][..num_band])),
            },
            Self::Gaussian { sigma, cutoff } => TripletWeights::Gaussian {
                sigma: *sigma,
                cutoff: *cutoff,
                frequencies: data.frequencies,
                triplet,
            },
        })
    }
}

/// Integration weights of one triplet.
enum TripletWeights<'a> {
    Tetrahedron {
        vertices: &'a DistinctVertices,
        frequencies: VertexFrequencies,
        degenerate_ids: Option<[&'a [i64]; 2]>,
    },
    Gaussian {
        sigma: f64,
        cutoff: f64,
        frequencies: &'a [f64],
        triplet: [i64; 3],
    },
}

impl TripletWeights<'_> {
    /// Write the weights of a band at q0 whose frequency is `f0`.
    ///
    /// `g` has two channels one after another, and each of them and `g_zero`
    /// have the shape `(num_band, num_band)`.
    fn set_at_band(&self, g: &mut [f64], g_zero: &mut [i8], f0: f64, num_band: usize) {
        let (g1, g2_3) = g.split_at_mut(num_band * num_band);
        match self {
            Self::Tetrahedron {
                vertices,
                frequencies,
                degenerate_ids,
            } => {
                integration_weight_at_frequency(&mut [g1, g2_3], g_zero, f0, vertices, frequencies);
                if let Some([ids1, ids2]) = degenerate_ids {
                    average_weights_over_degenerate_sets(g, g_zero, ids1, ids2, 1, num_band);
                }
            }
            Self::Gaussian {
                sigma,
                cutoff,
                frequencies,
                triplet,
            } => integration_weight_with_sigma_per_triplet(
                &mut [g1, g2_3],
                g_zero,
                *sigma,
                *cutoff,
                &[f0],
                1,
                *triplet,
                frequencies,
                num_band as i64,
                TpType::Type2,
            ),
        }
    }
}

/// Write gamma at the grid point of `triplets`.
///
/// `collisions` has the shape `(num_temps, num_band0)`, or
/// `(2, num_temps, num_band0)` with the normal and the umklapp processes when
/// `is_n_u` is true.
pub fn get_pp_collision(
    collisions: &mut [f64],
    data: &CollisionData,
    method: &WeightMethod,
    triplets: &[[i64; 3]],
    triplet_weights: &[i64],
) -> Result<(), BzGridError> {
    let gammas = if data.symmetrize_fc3_q {
        get_gammas_from_interaction(data, method, triplets, triplet_weights)?
    } else {
        get_gammas(data, method, triplets, triplet_weights)?
    };
    let size = data.temperatures_thz.len() * data.band_indices.len();
    collisions.fill(0.0);
    for (triplet, gammas) in triplets.iter().zip(gammas.chunks(size)) {
        let is_umklapp = data.is_n_u && !is_n(*triplet, data.bz_grid_addresses);
        let start = if is_umklapp { size } else { 0 };
        for (sum, gamma) in collisions[start..][..size].iter_mut().zip(gammas) {
            *sum += gamma;
        }
    }
    Ok(())
}

/// gamma of each triplet, `[triplet][temperature][band]`, from the interaction
/// strength of all the bands.
///
/// Each thread needs arrays whose sizes are the cube of the number of bands.
/// This is used to symmetrize fc3, and to test `get_gammas`.
fn get_gammas_from_interaction(
    data: &CollisionData,
    method: &WeightMethod,
    triplets: &[[i64; 3]],
    triplet_weights: &[i64],
) -> Result<Vec<f64>, BzGridError> {
    let num_band = data.num_band();
    let num_band0 = data.band_indices.len();
    let size = num_band0 * num_band * num_band;
    let stride = data.temperatures_thz.len() * num_band0;
    let mut gammas = vec![0.0; triplets.len() * stride];
    let compute = |(n, gammas): (usize, &mut [f64])| {
        let triplet = triplets[n];
        let weights = method.at_triplet(data, triplet)?;
        let (mut g1, mut g2_3, mut g_zero) = (Vec::new(), Vec::new(), Vec::new());
        for &band in data.band_indices {
            let mut g = vec![0.0; 2 * num_band * num_band];
            let mut g_zero_at_band = vec![0; num_band * num_band];
            let f0 = data.frequencies_at(triplet[0])[band as usize];
            weights.set_at_band(&mut g, &mut g_zero_at_band, f0, num_band);
            g1.extend_from_slice(&g[..num_band * num_band]);
            g2_3.extend_from_slice(&g[num_band * num_band..]);
            g_zero.extend(g_zero_at_band);
        }
        let mut fc3_normal_squared = vec![0.0; size];
        let mut scratch = InteractionScratch::new();
        get_interaction_at_triplet(
            &mut fc3_normal_squared,
            &g_zero,
            num_band0,
            num_band,
            data.frequencies,
            data.eigenvectors,
            triplet,
            data.bz_grid_addresses,
            data.d_diag,
            data.q_mat,
            data.fc3,
            data.is_compact_fc3,
            data.atom_triplets,
            data.masses,
            data.band_indices,
            data.symmetrize_fc3_q,
            data.cutoff_frequency,
            triplets.len() < rayon::current_num_threads(),
            &mut scratch,
        );
        for (gammas, &temperature) in gammas.chunks_mut(num_band0).zip(data.temperatures_thz) {
            imag_self_energy_at_triplet(
                gammas,
                num_band0,
                num_band,
                &fc3_normal_squared,
                data.frequencies,
                triplet,
                triplet_weights[n],
                &g1,
                &g2_3,
                &scratch.g_pos,
                temperature,
                data.cutoff_frequency,
                false,
            );
        }
        Ok(())
    };
    gammas
        .par_chunks_mut(stride)
        .enumerate()
        .try_for_each(compute)?;
    Ok(gammas)
}

/// gamma of each triplet, `[triplet][temperature][band]`.
fn get_gammas(
    data: &CollisionData,
    method: &WeightMethod,
    triplets: &[[i64; 3]],
    triplet_weights: &[i64],
) -> Result<Vec<f64>, BzGridError> {
    let num_band = data.num_band();
    let num_band0 = data.band_indices.len();
    let num_temps = data.temperatures_thz.len();
    let positions = get_positions(data.atom_triplets);
    // m' of q1.
    let address1 = |n: usize| data.bz_grid_addresses[triplets[n][1] as usize];
    let remainder = |n: usize, axis: usize| address1(n)[axis].rem_euclid(data.d_diag[axis]);

    // The first and the second sums over lbar are common to the triplets that
    // have the same m'_3, and the same m'_3 and m'_2.  The triplets can have
    // different BZ images of q0, whose eigenvectors can be different.
    let mut indices: Vec<usize> = (0..triplets.len()).collect();
    indices.sort_by_key(|&n| (triplets[n][0], remainder(n, 2), remainder(n, 1)));
    let mut gammas = vec![0.0; triplets.len() * num_temps * num_band0];
    for indices in indices.chunk_by(|&n, &next| triplets[n][0] == triplets[next][0]) {
        let triplet = triplets[indices[0]];
        let freqs0 = data.frequencies_at(triplet[0]);
        let [q0, _, _] = compute_q_vecs(triplet, data.bz_grid_addresses, data.d_diag, data.q_mat);
        let mut all_eigvecs0 = Vec::new();
        weight_eigenvectors(
            &mut all_eigvecs0,
            data.eigenvectors_at(triplet[0]),
            q0,
            &positions,
            data.masses,
        );
        let eigvecs0: Vec<Cmplx> = data
            .band_indices
            .iter()
            .flat_map(|&band| &all_eigvecs0[band as usize * num_band..][..num_band])
            .copied()
            .collect();
        let fc3_at_q0 = Fc3AtQ0::new(
            q0,
            data.d_diag,
            data.q_mat,
            data.fc3,
            data.is_compact_fc3,
            data.atom_triplets,
            &eigvecs0,
        );

        // gamma of a task, `[band][triplet][temperature]`.
        let compute = |(bands, indices): &(Range<usize>, &[usize])| {
            let inputs = indices
                .iter()
                .map(|&n| TripletInput::new(data, method, triplets[n], triplet_weights[n]))
                .collect::<Result<Vec<_>, _>>()?;
            let mut out = vec![0.0; bands.len() * indices.len() * num_temps];
            let mut slots = out.chunks_mut(num_temps);
            SCRATCH.with_borrow_mut(|scratch| {
                for s0 in bands.clone() {
                    let f0 = freqs0[data.band_indices[s0] as usize];
                    let mut previous: Option<usize> = None;
                    for (&n, input) in indices.iter().zip(&inputs) {
                        let slot = slots.next().unwrap();
                        if f0 > data.cutoff_frequency {
                            let num_done = match previous {
                                None => 0,
                                Some(p) if remainder(p, 1) != remainder(n, 1) => 1,
                                Some(_) => 2,
                            };
                            fc3_at_q0.sum_over_lbar(&mut scratch.sums, s0, address1(n), num_done);
                            add_gamma(slot, data, &positions, input, f0, scratch);
                            previous = Some(n);
                        }
                    }
                }
            });
            Ok(out)
        };
        let tasks = divide_work(indices, num_band0, |&n, &next| {
            remainder(n, 2) == remainder(next, 2)
        });
        let results = tasks
            .par_iter()
            .with_max_len(1)
            .map(compute)
            .collect::<Result<Vec<_>, _>>()?;
        for ((bands, indices), result) in tasks.iter().zip(&results) {
            let mut values = result.iter();
            for s0 in bands.clone() {
                for n in *indices {
                    for t in 0..num_temps {
                        gammas[(n * num_temps + t) * num_band0 + s0] = *values.next().unwrap();
                    }
                }
            }
        }
    }
    Ok(gammas)
}

/// Divide the work into tasks, each of which is some bands at q0 and some
/// triplets.
///
/// A task has all the bands if the triplets are enough for the threads.
/// Otherwise the bands are divided, too.  `is_same` is true for the triplets
/// that can be in the same task.
fn divide_work(
    indices: &[usize],
    num_band0: usize,
    is_same: impl Fn(&usize, &usize) -> bool,
) -> Vec<(Range<usize>, &[usize])> {
    let num_tasks = TASKS_PER_THREAD * rayon::current_num_threads();
    let max_triplets = indices.len().div_ceil(num_tasks).max(MIN_TRIPLETS);
    let chunks: Vec<&[usize]> = indices
        .chunk_by(is_same)
        .flat_map(|same| same.chunks(max_triplets))
        .collect();
    let num_divisions = num_tasks.div_ceil(chunks.len()).min(num_band0);
    let max_bands = num_band0.div_ceil(num_divisions);
    (0..num_band0)
        .step_by(max_bands)
        .map(|start| start..(start + max_bands).min(num_band0))
        .flat_map(|bands| chunks.iter().map(move |&chunk| (bands.clone(), chunk)))
        .collect()
}

/// A triplet with the values that are common to the bands at q0.
struct TripletInput<'a> {
    triplet: [i64; 3],
    triplet_weight: f64,
    weights: TripletWeights<'a>,
    /// Occupations of the bands at q1 and q2 at each temperature.  They are
    /// zero at zero temperature.
    occupations: Vec<[Vec<f64>; 2]>,
}

impl<'a> TripletInput<'a> {
    fn new(
        data: &'a CollisionData,
        method: &'a WeightMethod,
        triplet: [i64; 3],
        triplet_weight: i64,
    ) -> Result<Self, BzGridError> {
        let occupations_at = |grid_point: i64, temperature: f64| -> Vec<f64> {
            let freqs = data.frequencies_at(grid_point);
            if temperature > 0.0 {
                let occupation = |&f: &f64| bose_einstein(f, temperature);
                freqs.iter().map(occupation).collect()
            } else {
                vec![0.0; freqs.len()]
            }
        };
        Ok(Self {
            triplet,
            triplet_weight: triplet_weight as f64,
            weights: method.at_triplet(data, triplet)?,
            occupations: data
                .temperatures_thz
                .iter()
                .map(|&t| [1, 2].map(|n| occupations_at(triplet[n], t)))
                .collect(),
        })
    }
}

/// Work arrays of a thread.  The matrices are row-major and have `num_band^2`
/// elements.
#[derive(Default)]
struct Scratch {
    /// Results of the three sums of `Fc3AtQ0::sum_over_lbar`.
    sums: [Vec<YzBlock>; 3],
    /// M, `[x1][x2]`.
    fc3_reciprocal: Vec<Cmplx>,
    /// e1 and e2, `[band][component]`.
    eigvecs1: Vec<Cmplx>,
    eigvecs2: Vec<Cmplx>,
    /// Sum of e1 times M over x1, `[s1][x2]`.
    product: Vec<Cmplx>,
    /// V, `[s1][s2]`.
    fc3_normal: Vec<Cmplx>,
    /// The two channels of the integration weights, and where they are zero.
    g: Vec<f64>,
    g_zero: Vec<i8>,
}

thread_local! {
    /// The arrays are kept for the next calls.  Allocating them in each task
    /// increased the memory that is not returned to the system.
    static SCRATCH: RefCell<Scratch> = RefCell::default();
}

/// Free the work arrays of all the threads.
///
/// This must not be called in a parallel loop of rayon.
pub fn release_scratch() {
    rayon::broadcast(|_| SCRATCH.take());
}

/// Add gamma of one band at q0 and one triplet at each temperature.
///
/// M has been computed in `scratch.sums[2]`.
fn add_gamma(
    gammas: &mut [f64],
    data: &CollisionData,
    positions: &[Vec3D],
    input: &TripletInput,
    f0: f64,
    scratch: &mut Scratch,
) {
    let num_band = data.num_band();
    let size = num_band * num_band;
    let Scratch {
        sums,
        fc3_reciprocal,
        eigvecs1,
        eigvecs2,
        product,
        fc3_normal,
        g,
        g_zero,
    } = scratch;
    for array in [&mut *fc3_reciprocal, product, fc3_normal] {
        array.resize(size, [0.0, 0.0]);
    }
    g.resize(2 * size, 0.0);
    g_zero.resize(size, 0);

    input.weights.set_at_band(g, g_zero, f0, num_band);
    let (g1, g2_3) = g.split_at(size);

    let num_patom = num_band / 3;
    for (jk, block) in sums[2].iter().enumerate() {
        let start = (jk / num_patom * num_band + jk % num_patom) * 3;
        for bc in 0..9 {
            fc3_reciprocal[start + bc / 3 * num_band + bc % 3] = [block[0][bc], block[1][bc]];
        }
    }
    let triplet = input.triplet;
    let [_, q1, q2] = compute_q_vecs(triplet, data.bz_grid_addresses, data.d_diag, data.q_mat);
    for (out, grid_point, q) in [
        (&mut *eigvecs1, triplet[1], q1),
        (&mut *eigvecs2, triplet[2], q2),
    ] {
        let eigvecs = data.eigenvectors_at(grid_point);
        weight_eigenvectors(out, eigvecs, q, positions, data.masses);
    }
    let matrix = |array| MatRef::from_row_major_slice(cmplx_as_c64(array), num_band, num_band);
    multiply(product, matrix(eigvecs1), matrix(fc3_reciprocal));
    let num_nonzero = g_zero.iter().filter(|&&is_zero| is_zero == 0).count();
    let is_dense = num_nonzero * DENSE_FRACTION > size;
    if is_dense {
        multiply(fc3_normal, matrix(product), matrix(eigvecs2).transpose());
    }

    let freqs1 = data.frequencies_at(triplet[1]);
    let freqs2 = data.frequencies_at(triplet[2]);
    for s12 in (0..size).filter(|&s12| g_zero[s12] == 0) {
        let (s1, s2) = (s12 / num_band, s12 % num_band);
        if freqs1[s1] > data.cutoff_frequency && freqs2[s2] > data.cutoff_frequency {
            let [re, im] = if is_dense {
                fc3_normal[s12]
            } else {
                sum_products(
                    &product[s1 * num_band..][..num_band],
                    &eigvecs2[s2 * num_band..][..num_band],
                )
            };
            let strength =
                (re * re + im * im) * input.triplet_weight / (f0 * freqs1[s1] * freqs2[s2]);
            for (gamma, [n1, n2]) in gammas.iter_mut().zip(&input.occupations) {
                let (n1, n2) = (n1[s1], n2[s2]);
                *gamma += ((n1 + n2 + 1.0) * g1[s12] + (n1 - n2) * g2_3[s12]) * strength;
            }
        }
    }
}

/// Write the eigenvectors at q times exp(i q.tau) / sqrt(mass),
/// `[band][component]`.
fn weight_eigenvectors(
    out: &mut Vec<Cmplx>,
    eigvecs: &[Cmplx],
    q: Vec3D,
    positions: &[Vec3D],
    masses: &[f64],
) {
    let num_band = masses.len() * 3;
    out.resize(num_band * num_band, [0.0, 0.0]);
    for (x, row) in eigvecs.chunks_exact(num_band).enumerate() {
        let factor = cmplx_scale(1.0 / masses[x / 3].sqrt(), expi(q, positions[x / 3]));
        for (s, &value) in row.iter().enumerate() {
            out[s * num_band + x] = cmplx_mul(factor, value);
        }
    }
}

/// Sum of `a[n] * b[n]`.  It is divided into `LANES` sums so that the compiler
/// can use vector instructions.
fn sum_products(a: &[Cmplx], b: &[Cmplx]) -> Cmplx {
    const LANES: usize = 4;
    let (mut re, mut im) = ([0.0; LANES], [0.0; LANES]);
    for (x, y) in a.chunks(LANES).zip(b.chunks(LANES)) {
        for (lane, (x, y)) in x.iter().zip(y).enumerate() {
            re[lane] += x[0] * y[0] - x[1] * y[1];
            im[lane] += x[0] * y[1] + x[1] * y[0];
        }
    }
    [re.iter().sum(), im.iter().sum()]
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::fc3_fourier::tests::{Crystal, Lcg, D_DIAG, Q_MAT};
    use crate::grgrid::{all_grid_addresses, grid_index_from_address};
    use crate::tetrahedron_method::all_relative_grid_address;
    use crate::triplet::{integration_weight, integration_weight_with_sigma};

    /// gamma of the normal and the umklapp processes, computed from the
    /// interaction and the integration weights of all the bands of each triplet.
    fn get_reference(
        data: &CollisionData,
        method: &WeightMethod,
        triplets: &[[i64; 3]],
        triplet_weights: &[i64],
    ) -> Vec<f64> {
        let (num_temps, num_band) = (data.temperatures_thz.len(), data.num_band());
        let num_band0 = data.band_indices.len();
        let size = num_band0 * num_band * num_band;
        let mut gamma = vec![0.0; 2 * num_temps * num_band0];
        for (&triplet, &triplet_weight) in triplets.iter().zip(triplet_weights) {
            let mut interaction = vec![0.0; size];
            get_interaction_at_triplet(
                &mut interaction,
                &vec![0; size],
                num_band0,
                num_band,
                data.frequencies,
                data.eigenvectors,
                triplet,
                data.bz_grid_addresses,
                D_DIAG,
                Q_MAT,
                data.fc3,
                data.is_compact_fc3,
                data.atom_triplets,
                data.masses,
                data.band_indices,
                data.symmetrize_fc3_q,
                data.cutoff_frequency,
                false,
                &mut InteractionScratch::new(),
            );
            let [f0, f1, f2] = triplet.map(|grid_point| data.frequencies_at(grid_point));
            let f0: Vec<f64> = data.band_indices.iter().map(|&s| f0[s as usize]).collect();
            let (mut g, mut g_zero) = (vec![0.0; 2 * size], vec![0; size]);
            match method {
                WeightMethod::Tetrahedron {
                    bzgrid,
                    degenerate_ids,
                    ..
                } => {
                    integration_weight(
                        &mut g,
                        &mut g_zero,
                        &f0,
                        &all_relative_grid_address()[0],
                        &[triplet],
                        bzgrid,
                        [data.frequencies; 2],
                        [num_band; 2],
                        TpType::Type2,
                    )
                    .unwrap();
                    if let Some(ids) = degenerate_ids {
                        let [_, ids1, ids2] =
                            triplet.map(|gp| &ids[gp as usize * num_band..][..num_band]);
                        average_weights_over_degenerate_sets(
                            &mut g,
                            &mut g_zero,
                            ids1,
                            ids2,
                            num_band0,
                            num_band,
                        );
                    }
                }
                WeightMethod::Gaussian { sigma, cutoff } => integration_weight_with_sigma(
                    &mut g,
                    &mut g_zero,
                    *sigma,
                    cutoff / sigma,
                    &f0,
                    &[triplet],
                    data.frequencies,
                    num_band as i64,
                    TpType::Type2,
                    false,
                ),
            }
            let (g1, g2_3) = g.split_at(size);
            let is_umklapp = !is_n(triplet, data.bz_grid_addresses) as usize;
            for (t, &temperature) in data.temperatures_thz.iter().enumerate() {
                let occupation = |f: f64| {
                    if temperature > 0.0 && f > data.cutoff_frequency {
                        bose_einstein(f, temperature)
                    } else {
                        0.0
                    }
                };
                for n in 0..size {
                    let n1 = occupation(f1[n / num_band % num_band]);
                    let n2 = occupation(f2[n % num_band]);
                    let weight = (n1 + n2 + 1.0) * g1[n] + (n1 - n2) * g2_3[n];
                    let s0 = n / (num_band * num_band);
                    gamma[(is_umklapp * num_temps + t) * num_band0 + s0] +=
                        weight * interaction[n] * triplet_weight as f64;
                }
            }
        }
        gamma
    }

    /// Compare the results for random fc3, frequencies and eigenvectors with the
    /// reference, and the results of one thread with those of all the threads.
    fn compare(method: &WeightMethod, bz_grid_addresses: &[Vec3I], symmetrize_fc3_q: bool) {
        let num_band = 6;
        let num_grid = bz_grid_addresses.len();
        let crystal = Crystal::new(2, false, true, true);
        let mut rng = Lcg(3);
        let frequencies: Vec<f64> = (0..num_grid * num_band)
            .map(|_| 5.0 + 5.0 * rng.next())
            .collect();
        let eigenvectors: Vec<Cmplx> = (0..num_grid * num_band * num_band)
            .map(|_| [rng.next(), rng.next()])
            .collect();
        let mut data = CollisionData {
            frequencies: &frequencies,
            eigenvectors: &eigenvectors,
            bz_grid_addresses,
            d_diag: D_DIAG,
            q_mat: Q_MAT,
            fc3: &crystal.fc3,
            is_compact_fc3: crystal.is_compact_fc3,
            atom_triplets: &crystal.atom_triplets(),
            masses: &[20.0, 30.0],
            band_indices: &[5, 0, 2],
            temperatures_thz: &[0.0, 6.0],
            is_n_u: true,
            symmetrize_fc3_q,
            cutoff_frequency: 1.0,
        };
        // q0 is the last grid point or its image in the grid, which have
        // different eigenvectors.
        let last = num_grid as i64 - 1;
        let address0 = bz_grid_addresses[last as usize];
        let image0 = grid_index_from_address(address0, D_DIAG);
        let triplets: Vec<[i64; 3]> = (0..last)
            .map(|grid_point1| {
                let address1 = bz_grid_addresses[grid_point1 as usize];
                let address2 = std::array::from_fn(|x| -address0[x] - address1[x]);
                let grid_point0 = if grid_point1 % 4 == 0 { image0 } else { last };
                let grid_point2 = grid_index_from_address(address2, D_DIAG);
                [grid_point0, grid_point1, grid_point2]
            })
            .collect();
        let triplet_weights: Vec<i64> = (0..last).map(|n| n % 3 + 1).collect();
        let expected = get_reference(&data, method, &triplets, &triplet_weights);
        assert!(expected.iter().all(|&g| g > 0.0));
        let assert_close = |gamma: &[f64], expected: &[f64]| {
            for (g, e) in gamma.iter().zip(expected) {
                assert!((g - e).abs() < 1e-12 * e.abs(), "{g} {e}");
            }
        };

        let mut gamma = vec![0.0; expected.len()];
        get_pp_collision(&mut gamma, &data, method, &triplets, &triplet_weights).unwrap();
        assert_close(&gamma, &expected);
        let mut gamma_one_thread = vec![0.0; expected.len()];
        let one_thread = rayon::ThreadPoolBuilder::new().num_threads(1).build();
        one_thread
            .unwrap()
            .install(|| {
                get_pp_collision(
                    &mut gamma_one_thread,
                    &data,
                    method,
                    &triplets,
                    &triplet_weights,
                )
            })
            .unwrap();
        assert_eq!(gamma_one_thread, gamma);

        data.is_n_u = false;
        let (normal, umklapp) = expected.split_at(expected.len() / 2);
        let expected: Vec<f64> = normal.iter().zip(umklapp).map(|(n, u)| n + u).collect();
        let mut gamma = vec![0.0; expected.len()];
        get_pp_collision(&mut gamma, &data, method, &triplets, &triplet_weights).unwrap();
        assert_close(&gamma, &expected);
    }

    #[test]
    fn gamma_matches_sum_over_all_bands() {
        // Grid points at addresses around zero, and another image of one of them.
        let mut addresses = all_grid_addresses(D_DIAG);
        for address in &mut addresses {
            *address = std::array::from_fn(|x| address[x] - D_DIAG[x] * (address[x] / 2).min(1));
        }
        let gp_map: Vec<i64> = (0..=addresses.len() as i64).collect();
        let [x, y, z] = addresses[22];
        addresses.push([x + D_DIAG[0], y, z]);
        let bzgrid = BzGridView {
            d_diag: D_DIAG,
            addresses: &addresses,
            gp_map: &gp_map,
            bz_grid_type: 2,
        };
        // The sets of degenerate bands differ at every third grid point, so that
        // they can be different at q1 and q2.
        let degenerate_ids: Vec<i64> = (0..addresses.len())
            .flat_map(|n| [[0, 1, 1, 3, 4, 4], [0, 0, 0, 3, 3, 5]][usize::from(n % 3 == 0)])
            .collect();
        let tetrahedron = |degenerate_ids| {
            WeightMethod::tetrahedron(&all_relative_grid_address()[0], &bzgrid, degenerate_ids)
        };
        for method in [
            tetrahedron(None),
            tetrahedron(Some(&degenerate_ids)),
            WeightMethod::Gaussian {
                sigma: 1.0,
                cutoff: -1.0,
            },
            WeightMethod::Gaussian {
                sigma: 0.25,
                cutoff: 0.75,
            },
        ] {
            compare(&method, &addresses, false);
            compare(&method, &addresses, true);
        }
    }
}
