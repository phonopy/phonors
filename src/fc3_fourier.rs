//! Transform of fc3 to reciprocal space at many triplets that share q0.
//!
//! `real_to_reciprocal` sums over all pairs of supercell atoms at every
//! triplet.  Here most of the sum is done once for q0.  Let i, j, k be the
//! atoms of q0, q1, q2 in the primitive cell, tau their positions, and R0,
//! R1, R2 the lattice vectors of the primitive cells in which the three
//! atoms are.  With q0 + q1 + q2 = G, the phase is
//!
//!   exp(i q0.(R0 - R2)) * exp(i q1.(R1 - R2))
//!   * exp(i q0.tau_i) * exp(i q1.tau_j) * exp(i q2.tau_k),
//!
//! because exp(i G.R2) = 1.  The first two factors have only lattice vectors
//! and not the atomic positions.  This convention is called D-type in the
//! documentation of phonopy.
//!
//! The lattice vector R1 - R2 is R_l = l_1 a_p + l_2 b_p + l_3 c_p with
//! integers l_i.  The grid point q1 is Q D^-1 m' with integers m'_i and
//! D = diag(n_1, n_2, n_3).  Therefore
//! q1.R_l = 2 pi sum_i m'_i (Q^T l)_i / n_i, and exp(i q1.R_l) depends
//! only on the remainders lbar_i = (Q^T l)_i mod n_i (`l1`, `l2`, `l3` in
//! the code).  Lattice vectors with the same lbar have the same phase at
//! every q1, so that fc3 can be summed over them before q1 is given.
//!
//! The eigenvectors at q0 are also common to the triplets, so that the sum
//! over the atom i and its Cartesian component a is done before q1 is given,
//! too.  Below, a, b, c are the Cartesian components of the atoms i, j, k, and
//! e0 is the eigenvector of the band s0 times exp(i q0.tau_i) / sqrt(mass_i).
//!
//! 1. A(ijk, lbar)[a, b, c] = sum of fc3 * exp(i q0.(R0 - R2)) over the pairs
//!    of supercell atoms that have the same lbar.
//! 2. C(s0, jk, lbar)[b, c] = sum of e0[i, a] * A(ijk, lbar)[a, b, c] over i
//!    and a.
//! 3. M(s0, jk)[b, c] = sum of C(s0, jk, lbar)[b, c] *
//!    exp(2 pi i sum_x m'_x lbar_x / n_x) over lbar.  The sums over lbar_3,
//!    lbar_2 and lbar_1 are done one after another.  The result of the first
//!    sum depends only on m'_3, and that of the second sum on m'_3 and m'_2, so
//!    that they are used for all the triplets that have these in common.
//!
//! `Fc3AtQ0::new` does 1 and 2, and `Fc3AtQ0::sum_over_lbar` does 3 for one
//! band.  The symbols follow J. Phys.: Condens. Matter 35, 353001 (2023),
//! where q0, q1, q2 are written as q, q', q''.

use std::collections::{BTreeMap, BTreeSet};
use std::f64::consts::PI;

use faer::mat::MatRef;
use rayon::prelude::*;

use crate::common::{cmplx_conj, cmplx_mul, Cmplx, Vec3D};
use crate::diagonalize::cmplx_as_c64;
use crate::real_to_reciprocal::AtomTriplets;
use crate::reciprocal_to_normal::multiply;

/// A at one atom triplet ijk and lbar, `[a][bc]`.
type XyzBlock = [[Cmplx; 9]; 3];

/// The 9 Cartesian components bc of C or M at one pair of atoms jk, the real
/// parts and then the imaginary parts.
///
/// They are in separate arrays, because the sums are faster than with
/// `[Cmplx; 9]`.
pub type YzBlock = [[f64; 9]; 2];

/// `sum += phase * tensor`.
fn add_with_phase(sum: &mut YzBlock, tensor: &YzBlock, phase: Cmplx) {
    let ([sum_re, sum_im], [re, im]) = (sum, tensor);
    for c in 0..9 {
        sum_re[c] += phase[0] * re[c] - phase[1] * im[c];
        sum_im[c] += phase[0] * im[c] + phase[1] * re[c];
    }
}

/// `[l1, l2, l3]` and A at this lbar, for one atom triplet.
type LbarTensor = ([usize; 3], XyzBlock);

/// Lattice vector R_l of the primitive cell in which a supercell atom is.
///
/// The atom is at the end of a shortest vector, which starts at an atom in
/// the primitive cell at the origin.
#[derive(Clone, Copy)]
struct LatticeVector {
    /// `Q^T l`.
    qt_l: [i64; 3],
    /// `exp(-i q0.R_l)`.
    phase: Cmplx,
}

/// The sum over one component of lbar.
struct LbarSum {
    /// The value of the component and the index of the result, for each term.
    terms: Vec<(usize, usize)>,
    num_results: usize,
}

/// fc3 with the sums that are common to the triplets of q0 done.
pub struct Fc3AtQ0 {
    d_diag: [i64; 3],
    /// C, `[band][(jk, lbar)]`.
    fc3_at_bands: Vec<YzBlock>,
    /// The sums over lbar_3, lbar_2 and lbar_1.
    lbar_sums: [LbarSum; 3],
    /// `exp(2 pi i m l / n)` along each axis, `[m][l]`.
    phases: [Vec<Vec<Cmplx>>; 3],
}

pub fn expi(q: Vec3D, r: Vec3D) -> Cmplx {
    let (sin_p, cos_p) = (2.0 * PI * (q[0] * r[0] + q[1] * r[1] + q[2] * r[2])).sin_cos();
    [cos_p, sin_p]
}

/// `exp(2 pi i m l / n)` for l = 0, ..., n - 1.
fn grid_phases(m: i64, n: i64) -> Vec<Cmplx> {
    (0..n)
        .map(|l| {
            let (sin_p, cos_p) = (2.0 * PI * (m * l % n) as f64 / n as f64).sin_cos();
            [cos_p, sin_p]
        })
        .collect()
}

/// `[i, j, k]` of the index `ijk = (i * n + j) * n + k`.
fn split_ijk(ijk: usize, n: usize) -> [usize; 3] {
    [ijk / (n * n), ijk / n % n, ijk % n]
}

/// Positions of the atoms in the primitive cell.
pub fn get_positions(atom_triplets: &AtomTriplets) -> Vec<Vec3D> {
    let position = |&satom: &i64| {
        let [_, start] = atom_triplets.multiplicity[satom as usize * atom_triplets.num_patom];
        atom_triplets.svecs[start as usize]
    };
    atom_triplets.p2s_map.iter().map(position).collect()
}

impl Fc3AtQ0 {
    /// Compute C (`fc3_at_bands`), which is common to the triplets of q0.
    ///
    /// `eigvecs0` is e0 of the bands to compute, `[band][component]`.
    pub fn new(
        q0: Vec3D,
        d_diag: [i64; 3],
        q_mat: [[i64; 3]; 3],
        fc3: &[f64],
        is_compact_fc3: bool,
        atom_triplets: &AtomTriplets,
        eigvecs0: &[Cmplx],
    ) -> Self {
        let num_patom = atom_triplets.num_patom;
        let num_pairs = num_patom * num_patom;
        let vectors = get_lattice_vectors(q0, &get_positions(atom_triplets), q_mat, atom_triplets);
        let tensors: Vec<Vec<LbarTensor>> = (0..num_patom.pow(3))
            .into_par_iter()
            .map(|ijk_atoms| {
                sum_atom_pairs(
                    ijk_atoms,
                    d_diag,
                    &vectors,
                    fc3,
                    is_compact_fc3,
                    atom_triplets,
                )
            })
            .collect();
        // A of each atom i at jk.
        let tensors_at = |jk: usize| tensors.iter().skip(jk).step_by(num_pairs);
        let lbars: Vec<Vec<[usize; 3]>> = (0..num_pairs)
            .into_par_iter()
            .map(|jk| {
                let lbars = tensors_at(jk).flatten().map(|(lbar, _)| *lbar);
                // At least one lbar, so that M has all jk.
                let lbars: BTreeSet<_> = lbars.chain([[0; 3]]).collect();
                lbars.into_iter().collect()
            })
            .collect();

        // Divide C into the parts of each jk, `[jk][band][lbar]`.  The zeros of
        // C are written in parallel, because on Linux `vec!` took longer than
        // the calculation of C when there are few atoms.
        let num_lbars: usize = lbars.iter().map(Vec::len).sum();
        let num_band0 = eigvecs0.len() / (num_patom * 3);
        let mut fc3_at_bands: Vec<YzBlock> =
            rayon::iter::repeat_n([[0.0; 9]; 2], num_band0 * num_lbars).collect();
        let mut parts: Vec<Vec<&mut [YzBlock]>> = lbars.iter().map(|_| Vec::new()).collect();
        for fc3_at_band in fc3_at_bands.chunks_mut(num_lbars) {
            let mut rest = fc3_at_band;
            for (part, lbars) in parts.iter_mut().zip(&lbars) {
                let (fc3_at_jk, others) = rest.split_at_mut(lbars.len());
                part.push(fc3_at_jk);
                rest = others;
            }
        }
        parts
            .into_par_iter()
            .enumerate()
            .for_each(|(jk, part)| sum_over_atoms0(part, tensors_at(jk), &lbars[jk], eigvecs0));
        Self {
            d_diag,
            fc3_at_bands,
            lbar_sums: make_lbar_sums(&lbars),
            phases: d_diag.map(|n| (0..n).map(|m| grid_phases(m, n)).collect()),
        }
    }

    /// Number of the elements of each of `sums` of `sum_over_lbar`.
    pub fn sizes_of_sums(&self) -> [usize; 3] {
        self.lbar_sums.each_ref().map(|sum| sum.num_results)
    }

    /// Sum C (`fc3_at_bands`) of one band over lbar to compute M at one q1.
    ///
    /// M, `[jk]`, is written in `sums[2]`, and the results of the first two sums
    /// in `sums[0]` and `sums[1]`.  `s0` is the index of the band, and
    /// `address1` is m' of q1.  The first `num_done` sums are not done.  Their
    /// results must be in `sums`.
    pub fn sum_over_lbar(
        &self,
        sums: &mut [Vec<YzBlock>; 3],
        s0: usize,
        address1: [i64; 3],
        num_done: usize,
    ) {
        let num_lbars = self.lbar_sums[0].terms.len();
        for n in num_done..3 {
            let axis = 2 - n;
            let m = address1[axis].rem_euclid(self.d_diag[axis]);
            let phases = &self.phases[axis][m as usize];
            let LbarSum { terms, num_results } = &self.lbar_sums[n];
            let (previous, results) = sums.split_at_mut(n);
            let tensors = match previous.last() {
                Some(tensors) => tensors,
                None => &self.fc3_at_bands[s0 * num_lbars..][..num_lbars],
            };
            results[0].clear();
            results[0].resize(*num_results, [[0.0; 9]; 2]);
            for (&(l, index), tensor) in terms.iter().zip(tensors) {
                add_with_phase(&mut results[0][index], tensor, phases[l]);
            }
        }
    }
}

/// Write C at one jk, `[band][lbar]`.
///
/// `tensors` is A of each atom i, and `lbars` is all lbar in them.
fn sum_over_atoms0<'a>(
    mut out: Vec<&mut [YzBlock]>,
    tensors: impl Iterator<Item = &'a Vec<LbarTensor>>,
    lbars: &[[usize; 3]],
    eigvecs0: &[Cmplx],
) {
    let num_band0 = out.len();
    let num_band = eigvecs0.len() / num_band0;
    let row_size = lbars.len() * 9;
    // A, `[component of i][lbar][bc]`.
    let mut matrix = vec![[0.0, 0.0]; num_band * row_size];
    for (i, tensors_lbar) in tensors.enumerate() {
        for (lbar, tensor) in tensors_lbar {
            let index = lbars.binary_search(lbar).unwrap();
            for (a, values) in tensor.iter().enumerate() {
                matrix[(i * 3 + a) * row_size + index * 9..][..9].copy_from_slice(values);
            }
        }
    }
    let mut product = vec![[0.0, 0.0]; num_band0 * row_size];
    multiply(
        &mut product,
        MatRef::from_row_major_slice(cmplx_as_c64(eigvecs0), num_band0, num_band),
        MatRef::from_row_major_slice(cmplx_as_c64(&matrix), num_band, row_size),
    );
    for (out, row) in out.iter_mut().zip(product.chunks(row_size)) {
        for (block, values) in out.iter_mut().zip(row.chunks(9)) {
            *block = std::array::from_fn(|x| std::array::from_fn(|n| values[n][x]));
        }
    }
}

/// The sums over lbar_3, lbar_2 and lbar_1.  `lbars` is lbar of each jk in
/// ascending order.
fn make_lbar_sums(lbars: &[Vec<[usize; 3]>]) -> [LbarSum; 3] {
    // `[jk, lbar_1, lbar_2, lbar_3]`.  The last one is removed after each sum.
    let mut keys: Vec<Vec<usize>> = lbars
        .iter()
        .enumerate()
        .flat_map(|(jk, lbars)| {
            lbars
                .iter()
                .map(move |[l1, l2, l3]| vec![jk, *l1, *l2, *l3])
        })
        .collect();
    std::array::from_fn(|_| {
        let mut results: Vec<Vec<usize>> = Vec::new();
        let mut terms = Vec::new();
        for mut key in keys.drain(..) {
            let l = key.pop().unwrap();
            if results.last() != Some(&key) {
                results.push(key);
            }
            terms.push((l, results.len() - 1));
        }
        keys = results;
        LbarSum {
            terms,
            num_results: keys.len(),
        }
    })
}

/// Lattice vector of each shortest vector in `atom_triplets.svecs`, in the
/// same order.
///
/// A vector from the atom `start_patom` to a translation of the atom `patom`
/// is r = R_l + tau[patom] - tau[start_patom], which gives the integers l.
fn get_lattice_vectors(
    q0: Vec3D,
    tau: &[Vec3D],
    q_mat: [[i64; 3]; 3],
    atom_triplets: &AtomTriplets,
) -> Vec<LatticeVector> {
    let mut vectors = vec![
        LatticeVector {
            qt_l: [0; 3],
            phase: [1.0, 0.0],
        };
        atom_triplets.svecs.len()
    ];
    for (n, &[count, start]) in atom_triplets.multiplicity.iter().enumerate() {
        let (satom, start_patom) = (n / tau.len(), n % tau.len());
        let patom = atom_triplets
            .p2s_map
            .iter()
            .position(|&s| s == atom_triplets.s2p_map[satom])
            .unwrap();
        for index in start as usize..(start + count) as usize {
            let r = atom_triplets.svecs[index];
            let l: Vec3D =
                std::array::from_fn(|x| (tau[start_patom][x] + r[x] - tau[patom][x]).round());
            vectors[index] = LatticeVector {
                qt_l: std::array::from_fn(|x| (0..3).map(|y| q_mat[y][x] * l[y] as i64).sum()),
                phase: cmplx_conj(expi(q0, l)),
            };
        }
    }
    vectors
}

/// A(ijk, lbar) at one ijk, in ascending order of lbar.
///
/// It is the average of three terms, as in `real_to_reciprocal`.  The
/// shortest vectors start at the atom of q0 in the first term, of q1 in the
/// second and of q2 in the third, and the first index of fc3 is that of this
/// atom.
fn sum_atom_pairs(
    ijk_atoms: usize,
    d_diag: [i64; 3],
    vectors: &[LatticeVector],
    fc3: &[f64],
    is_compact_fc3: bool,
    atom_triplets: &AtomTriplets,
) -> Vec<LbarTensor> {
    let num_patom = atom_triplets.num_patom;
    let [i, j, k] = split_ijk(ijk_atoms, num_patom);
    let origin = |patom: usize| atom_triplets.p2s_map[patom] as usize;
    let vectors_to = |start_patom: usize, satom: usize| -> &[LatticeVector] {
        let [count, start] = atom_triplets.multiplicity[satom * num_patom + start_patom];
        &vectors[start as usize..(start + count) as usize]
    };

    let mut tensors_l1l2l3 = BTreeMap::new();
    // First term: the shortest vectors start at the atom of q0.
    for (x, y, fc3_xy, first_term_only) in
        get_nonzero_fc3(i, j, k, fc3, is_compact_fc3, atom_triplets)
    {
        let weight = if first_term_only { 1.0 } else { 1.0 / 3.0 };
        let fc3_ijk = std::array::from_fn(|n| weight * fc3_xy[n]);
        let vectors012 = [origin(i), x, y].map(|satom| vectors_to(i, satom));
        add_atom_pair(&mut tensors_l1l2l3, &fc3_ijk, vectors012, d_diag);
    }
    // Second term: the shortest vectors start at the atom of q1.
    for (x, y, fc3_xy, first_term_only) in
        get_nonzero_fc3(j, i, k, fc3, is_compact_fc3, atom_triplets)
    {
        if !first_term_only {
            let fc3_ijk = std::array::from_fn(|n| {
                let [a, b, c] = split_ijk(n, 3);
                fc3_xy[b * 9 + a * 3 + c] / 3.0
            });
            let vectors012 = [x, origin(j), y].map(|satom| vectors_to(j, satom));
            add_atom_pair(&mut tensors_l1l2l3, &fc3_ijk, vectors012, d_diag);
        }
    }
    // Third term: the shortest vectors start at the atom of q2.
    for (x, y, fc3_xy, first_term_only) in
        get_nonzero_fc3(k, j, i, fc3, is_compact_fc3, atom_triplets)
    {
        if !first_term_only {
            let fc3_ijk = std::array::from_fn(|n| {
                let [a, b, c] = split_ijk(n, 3);
                fc3_xy[c * 9 + b * 3 + a] / 3.0
            });
            let vectors012 = [y, x, origin(k)].map(|satom| vectors_to(k, satom));
            add_atom_pair(&mut tensors_l1l2l3, &fc3_ijk, vectors012, d_diag);
        }
    }
    tensors_l1l2l3.into_iter().collect()
}

/// fc3 that is not zero, at the pairs of supercell atoms (x, y) that are
/// translations of the primitive cell atoms `patom_x` and `patom_y`.
///
/// Each item is x, y, fc3, and whether only the first term is computed.  It
/// is so where the three terms are equal (`all_shortest`), and everywhere if
/// `make_r0_average` is false.
fn get_nonzero_fc3<'a>(
    start_patom: usize,
    patom_x: usize,
    patom_y: usize,
    fc3: &'a [f64],
    is_compact_fc3: bool,
    atom_triplets: &AtomTriplets,
) -> Vec<(usize, usize, &'a [f64], bool)> {
    let num_satom = atom_triplets.num_satom;
    let row = if is_compact_fc3 {
        start_patom
    } else {
        atom_triplets.p2s_map[start_patom] as usize
    };
    let is_image =
        |satom: usize, patom: usize| atom_triplets.s2p_map[satom] == atom_triplets.p2s_map[patom];
    let mut pairs = Vec::new();
    for x in (0..num_satom).filter(|&s| is_image(s, patom_x)) {
        for y in (0..num_satom).filter(|&s| is_image(s, patom_y)) {
            let source = (row * num_satom + x) * num_satom + y;
            if atom_triplets.nonzero_indices[source] != 0 {
                let first_term_only = !atom_triplets.make_r0_average
                    || atom_triplets.all_shortest[(start_patom * num_satom + x) * num_satom + y]
                        != 0;
                pairs.push((x, y, &fc3[source * 27..][..27], first_term_only));
            }
        }
    }
    pairs
}

/// Add fc3 at one pair of supercell atoms to A.
///
/// `vectors012` are the lattice vectors of the atoms of q0, q1 and q2, one
/// for each shortest vector, and the average is taken over them.  fc3 is
/// added at lbar = `[l1, l2, l3]`, the remainders of the difference between
/// the lattice vectors of the atoms of q1 and q2.
fn add_atom_pair(
    tensors_l1l2l3: &mut BTreeMap<[usize; 3], XyzBlock>,
    fc3_ijk: &[f64; 27],
    vectors012: [&[LatticeVector]; 3],
    d_diag: [i64; 3],
) {
    let [vectors0, vectors1, vectors2] = vectors012;
    let weight = 1.0 / (vectors0.len() * vectors1.len() * vectors2.len()) as f64;
    let mut phase0 = [0.0, 0.0];
    for r0 in vectors0 {
        phase0[0] += weight * r0.phase[0];
        phase0[1] -= weight * r0.phase[1];
    }
    for r1 in vectors1 {
        for r2 in vectors2 {
            let l1l2l3: [usize; 3] =
                std::array::from_fn(|n| (r1.qt_l[n] - r2.qt_l[n]).rem_euclid(d_diag[n]) as usize);
            let phase = cmplx_mul(phase0, r2.phase);
            let tensor: &mut XyzBlock = tensors_l1l2l3.entry(l1l2l3).or_default();
            for (value, fc3) in tensor.as_flattened_mut().iter_mut().zip(fc3_ijk) {
                value[0] += phase[0] * fc3;
                value[1] += phase[1] * fc3;
            }
        }
    }
}

#[cfg(test)]
pub mod tests {
    use super::*;
    use crate::real_to_reciprocal::real_to_reciprocal;

    /// Pseudo random numbers in [-1, 1).
    pub struct Lcg(pub u64);
    impl Lcg {
        pub fn next(&mut self) -> f64 {
            self.0 = self
                .0
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            (self.0 >> 11) as f64 / (1u64 << 52) as f64 - 1.0
        }
    }

    pub const D_DIAG: [i64; 3] = [4, 3, 5];
    pub const Q_MAT: [[i64; 3]; 3] = [[1, 1, 0], [0, 1, -1], [1, 1, 1]];
    /// Supercell dimensions.
    const DIMS: [i64; 3] = [2, 2, 3];

    fn q_of(address: [i64; 3]) -> Vec3D {
        std::array::from_fn(|x| {
            (0..3)
                .map(|y| Q_MAT[x][y] as f64 * address[y] as f64 / D_DIAG[y] as f64)
                .sum()
        })
    }

    /// Grid addresses of 60 triplets that have all m' of q1.  m'_1 changes
    /// fastest and m'_3 slowest.  Some of them have other BZ images of q0, q1
    /// and q2.
    pub fn make_addresses() -> Vec<[[i64; 3]; 3]> {
        (0..60i64)
            .map(|n| {
                let axis = (n % 3) as usize;
                let mut address0 = [1, 2, -1];
                let mut address1 = [n % 4 - 1, n / 4 % 3 - 1, n / 12 - 2];
                address0[axis] -= D_DIAG[axis] * (n / 3 % 2);
                address1[axis] += D_DIAG[axis] * (n % 2);
                let address2 = std::array::from_fn(|x| {
                    -address0[x] - address1[x] + D_DIAG[x] * ((n + x as i64) % 3 - 1)
                });
                [address0, address1, address2]
            })
            .collect()
    }

    /// Supercell with random fc3.
    pub struct Crystal {
        pub fc3: Vec<f64>,
        pub is_compact_fc3: bool,
        num_patom: usize,
        make_r0_average: bool,
        svecs: Vec<Vec3D>,
        multiplicity: Vec<[i64; 2]>,
        p2s_map: Vec<i64>,
        s2p_map: Vec<i64>,
        all_shortest: Vec<i8>,
        nonzero_indices: Vec<i8>,
    }

    impl Crystal {
        /// With `has_empty_jk`, fc3 is zero where two or three of the atoms are
        /// the second atom of the primitive cell.
        pub fn new(
            num_patom: usize,
            has_empty_jk: bool,
            make_r0_average: bool,
            is_compact_fc3: bool,
        ) -> Self {
            let positions = &[[0.0, 0.0, 0.0], [0.5, 0.3, 0.25]][..num_patom];
            let num_cells = DIMS.iter().product::<i64>();
            let num_satom = num_patom * num_cells as usize;
            let mut atoms = Vec::new();
            for p in 0..num_patom {
                for a in 0..DIMS[0] {
                    for b in 0..DIMS[1] {
                        for c in 0..DIMS[2] {
                            atoms.push((p, [a, b, c]));
                        }
                    }
                }
            }
            let p2s_map = [0, num_cells][..num_patom].to_vec();
            let s2p_map = atoms.iter().map(|a| p2s_map[a.0]).collect();
            let (mut svecs, mut multiplicity) = (Vec::new(), Vec::new());
            for (p, cell) in &atoms {
                for origin in positions {
                    let mut images: Vec<(f64, Vec3D)> = Vec::new();
                    for n in 0..27i64 {
                        let shift = [n / 9 - 1, n / 3 % 3 - 1, n % 3 - 1];
                        let v: Vec3D = std::array::from_fn(|x| {
                            (cell[x] + shift[x] * DIMS[x]) as f64 + positions[*p][x] - origin[x]
                        });
                        images.push((v[0] * v[0] + v[1] * v[1] + v[2] * v[2], v));
                    }
                    let shortest = images.iter().map(|i| i.0).fold(f64::MAX, f64::min);
                    let start = svecs.len() as i64;
                    svecs.extend(images.iter().filter(|i| i.0 < shortest + 1e-8).map(|i| i.1));
                    multiplicity.push([svecs.len() as i64 - start, start]);
                }
            }
            assert!(multiplicity.iter().any(|m| m[0] > 2));

            let mut rng = Lcg(1);
            let num_rows = if is_compact_fc3 { num_patom } else { num_satom };
            let num_pairs = num_satom * num_satom;
            let fc3 = (0..num_rows * num_pairs * 27).map(|_| rng.next()).collect();
            let nonzero_indices = (0..num_rows * num_pairs)
                .map(|n| {
                    let row = n / num_pairs * num_satom / num_rows;
                    let satoms = [row, n / num_satom % num_satom, n % num_satom];
                    let num_second: usize = satoms.iter().map(|&s| atoms[s].0).sum();
                    (rng.next() > -0.6 && !(has_empty_jk && num_second >= 2)) as i8
                })
                .collect();
            let all_shortest = (0..num_patom * num_pairs)
                .map(|_| (rng.next() > 0.0) as i8)
                .collect();
            Self {
                fc3,
                is_compact_fc3,
                num_patom,
                make_r0_average,
                svecs,
                multiplicity,
                p2s_map,
                s2p_map,
                all_shortest,
                nonzero_indices,
            }
        }

        pub fn atom_triplets(&self) -> AtomTriplets<'_> {
            AtomTriplets {
                svecs: &self.svecs,
                num_satom: self.s2p_map.len(),
                num_patom: self.num_patom,
                multiplicity: &self.multiplicity,
                p2s_map: &self.p2s_map,
                s2p_map: &self.s2p_map,
                make_r0_average: self.make_r0_average,
                all_shortest: &self.all_shortest,
                nonzero_indices: &self.nonzero_indices,
            }
        }
    }

    /// Compare M with the sum over the components at q0 of the result of
    /// `real_to_reciprocal`, at all q1.
    fn compare(make_r0_average: bool, is_compact_fc3: bool) {
        for (num_patom, has_empty_jk) in [(1, false), (2, false), (2, true)] {
            let crystal = Crystal::new(num_patom, has_empty_jk, make_r0_average, is_compact_fc3);
            let atom_triplets = crystal.atom_triplets();
            let positions = get_positions(&atom_triplets);
            let num_band = num_patom * 3;
            let mut rng = Lcg(2);
            // Two bands.
            let eigvecs0: Vec<Cmplx> = (0..2 * num_band)
                .map(|_| [rng.next(), rng.next()])
                .collect();
            let addresses = make_addresses();
            let fc3_at_q0 = Fc3AtQ0::new(
                q_of(addresses[0][0]),
                D_DIAG,
                Q_MAT,
                &crystal.fc3,
                is_compact_fc3,
                &atom_triplets,
                &eigvecs0,
            );
            for s0 in 0..2 {
                let mut sums = Default::default();
                for (n, address) in addresses.iter().enumerate() {
                    // m'_1 has 4 values and m'_2 has 3 values.
                    let num_done = match n {
                        n if n % 12 == 0 => 0,
                        n if n % 4 == 0 => 1,
                        _ => 2,
                    };
                    fc3_at_q0.sum_over_lbar(&mut sums, s0, address[1], num_done);
                    assert_eq!(sums[2].len(), num_patom * num_patom);

                    let q_vecs = address.map(q_of);
                    let mut fc3_reciprocal = vec![[0.0; 2]; num_patom.pow(3) * 27];
                    real_to_reciprocal(
                        &mut fc3_reciprocal,
                        &q_vecs,
                        &crystal.fc3,
                        is_compact_fc3,
                        &atom_triplets,
                        false,
                    );
                    let mut expected = vec![[[0.0; 2]; 9]; num_patom * num_patom];
                    for (index, value) in fc3_reciprocal.iter().enumerate() {
                        let [i, j, k] = split_ijk(index / 27, num_patom);
                        let [a, b, c] = split_ijk(index % 27, 3);
                        let mut term = cmplx_mul(eigvecs0[s0 * num_band + i * 3 + a], *value);
                        for (q, atom) in q_vecs.iter().zip([i, j, k]) {
                            term = cmplx_mul(term, cmplx_conj(expi(*q, positions[atom])));
                        }
                        let sum = &mut expected[j * num_patom + k][b * 3 + c];
                        *sum = [sum[0] + term[0], sum[1] + term[1]];
                    }
                    let is_empty = |block: &[Cmplx; 9]| *block == [[0.0; 2]; 9];
                    assert_eq!(expected.iter().any(is_empty), has_empty_jk);
                    assert!(expected.as_flattened().iter().any(|v| v[0].abs() > 1.0));
                    for (expected, actual) in expected.iter().zip(&sums[2]) {
                        for (bc, value) in expected.iter().enumerate() {
                            assert!((value[0] - actual[0][bc]).abs() < 1e-10);
                            assert!((value[1] - actual[1][bc]).abs() < 1e-10);
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn matches_real_to_reciprocal_r0_average_compact() {
        compare(true, true);
    }

    #[test]
    fn matches_real_to_reciprocal_r0_average_full() {
        compare(true, false);
    }

    #[test]
    fn matches_real_to_reciprocal_no_r0_average() {
        compare(false, true);
    }
}
