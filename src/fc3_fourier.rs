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
//! Below, ijk = (i * num_patom + j) * num_patom + k is the index of the
//! three atoms (`ijk_atoms` in the code).
//!
//! 1. A(ijk, lbar) = sum of fc3 * exp(i q0.(R0 - R2)) over the pairs of
//!    supercell atoms that have the same lbar.
//! 2. B(m'_3, ijk, lbar_1, lbar_2) = sum of
//!    A(ijk, lbar) * exp(2 pi i m'_3 lbar_3 / n_3) over lbar_3, for
//!    m'_3 = 0, ..., n_3 - 1.
//! 3. At each triplet, sum of B(m'_3, ijk, lbar_1, lbar_2) *
//!    exp(2 pi i (m'_1 lbar_1 / n_1 + m'_2 lbar_2 / n_2)) over
//!    (lbar_1, lbar_2), times the phases of the atomic positions.
//!
//! `Fc3AtQ0::new` does 1 and 2, and `Fc3AtQ0::evaluate` does 3.  The
//! symbols follow J. Phys.: Condens. Matter 35, 353001 (2023), where q0,
//! q1, q2 are written as q, q', q''.

use std::collections::BTreeMap;
use std::f64::consts::PI;

use rayon::prelude::*;

use crate::common::{cmplx_conj, cmplx_mul, Cmplx, Vec3D};
use crate::real_to_reciprocal::AtomTriplets;

/// Smallest number of primitive cells in the supercell to use `Fc3AtQ0`.
/// For fewer cells the pairs of supercell atoms are few, and the sums over
/// them once for q0 do not pay off.
const MIN_NUM_CELLS: usize = 8;

/// The 27 Cartesian components of A or B at one atom triplet ijk.
///
/// The real and imaginary parts are in separate arrays, because the sums
/// are faster than with `[Cmplx; 27]`.
#[derive(Default)]
struct XyzBlock {
    re: [f64; 27],
    im: [f64; 27],
}

impl XyzBlock {
    /// `self += phase * tensor`.
    fn add_with_phase(&mut self, tensor: &XyzBlock, phase: Cmplx) {
        for c in 0..27 {
            self.re[c] += phase[0] * tensor.re[c] - phase[1] * tensor.im[c];
            self.im[c] += phase[0] * tensor.im[c] + phase[1] * tensor.re[c];
        }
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

/// fc3 with the sums that are common to the triplets of q0 done.
pub struct Fc3AtQ0 {
    d_diag: [i64; 3],
    /// Positions of the atoms in the primitive cell.
    tau: Vec<Vec3D>,
    /// `[ijk, lbar_1, lbar_2]` at which A is not empty, in ascending order.
    columns: Vec<[usize; 3]>,
    /// B(m'_3, ijk, lbar_1, lbar_2) at `[m'_3][column]`, where `column` is
    /// the index in `columns`.  For each m'_3 and ijk, it is a plane of
    /// lbar_1 and lbar_2.
    planes_l1l2: Vec<Vec<XyzBlock>>,
}

fn expi(q: Vec3D, r: Vec3D) -> Cmplx {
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

impl Fc3AtQ0 {
    /// Do the sums that are common to the triplets of q0.
    ///
    /// Returns `None` if the supercell has too few primitive cells for this
    /// to be faster than `real_to_reciprocal`.
    pub fn new(
        q0: Vec3D,
        d_diag: [i64; 3],
        q_mat: [[i64; 3]; 3],
        fc3: &[f64],
        is_compact_fc3: bool,
        atom_triplets: &AtomTriplets,
    ) -> Option<Self> {
        let num_patom = atom_triplets.num_patom;
        if atom_triplets.num_satom < MIN_NUM_CELLS * num_patom {
            return None;
        }

        let tau: Vec<Vec3D> = atom_triplets
            .p2s_map
            .iter()
            .map(|&s| {
                let [_, start] = atom_triplets.multiplicity[s as usize * num_patom];
                atom_triplets.svecs[start as usize]
            })
            .collect();
        let vectors = get_lattice_vectors(q0, &tau, q_mat, atom_triplets);
        let sums: Vec<Vec<LbarTensor>> = (0..num_patom.pow(3))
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
        let mut columns = Vec::new();
        let mut column_terms = Vec::new();
        for (ijk_atoms, tensors_l1l2l3) in sums.iter().enumerate() {
            for terms in tensors_l1l2l3.chunk_by(|(l1l2l3, _), (next, _)| l1l2l3[..2] == next[..2])
            {
                let [l1, l2, _] = terms[0].0;
                columns.push([ijk_atoms, l1, l2]);
                column_terms.push(terms);
            }
        }
        // Allocate planes_l1l2 in this thread.  Memory that is allocated by
        // many threads can stay in the process after it is freed.
        let mut planes_l1l2: Vec<Vec<XyzBlock>> = (0..d_diag[2])
            .map(|_| Vec::with_capacity(column_terms.len()))
            .collect();
        planes_l1l2
            .par_iter_mut()
            .enumerate()
            .for_each(|(m3, plane)| {
                let phases = grid_phases(m3 as i64, d_diag[2]);
                for terms in &column_terms {
                    plane.push(sum_over_l3(terms, &phases));
                }
            });
        Some(Self {
            d_diag,
            tau,
            columns,
            planes_l1l2,
        })
    }

    /// Write fc3 in reciprocal space at a triplet, in the layout of
    /// `real_to_reciprocal`.  `address1` is m' of q1.
    ///
    /// `q_vecs[0]` may be another BZ image of the q0 given to `new`, since
    /// the images are chosen at each triplet to make q0 + q1 + q2 small.
    /// This does not change B, which has only lattice vectors in its phases.
    pub fn evaluate(&self, fc3_reciprocal: &mut [Cmplx], q_vecs: &[Vec3D; 3], address1: [i64; 3]) {
        let num_patom = self.tau.len();
        let address: [i64; 3] = std::array::from_fn(|x| address1[x].rem_euclid(self.d_diag[x]));
        let phases_l1 = grid_phases(address[0], self.d_diag[0]);
        let phases_l2 = grid_phases(address[1], self.d_diag[1]);
        let phases_tau =
            |q: Vec3D| -> Vec<Cmplx> { self.tau.iter().map(|&t| expi(q, t)).collect() };
        let [phases_i, phases_j, phases_k] = q_vecs.map(phases_tau);

        let plane = &self.planes_l1l2[address[2] as usize];
        let mut start = 0;
        fc3_reciprocal.fill([0.0, 0.0]);
        for columns in self.columns.chunk_by(|a, b| a[0] == b[0]) {
            let mut sum = XyzBlock::default();
            for ([_, l1, l2], tensor) in columns.iter().zip(&plane[start..]) {
                sum.add_with_phase(tensor, cmplx_mul(phases_l1[*l1], phases_l2[*l2]));
            }
            start += columns.len();
            let ijk_atoms = columns[0][0];
            let [i, j, k] = split_ijk(ijk_atoms, num_patom);
            let phase = cmplx_mul(cmplx_mul(phases_i[i], phases_j[j]), phases_k[k]);
            for (c, value) in fc3_reciprocal[ijk_atoms * 27..][..27]
                .iter_mut()
                .enumerate()
            {
                *value = cmplx_mul([sum.re[c], sum.im[c]], phase);
            }
        }
    }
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
            let tensor = tensors_l1l2l3.entry(l1l2l3).or_default();
            for c in 0..27 {
                tensor.re[c] += phase[0] * fc3_ijk[c];
                tensor.im[c] += phase[1] * fc3_ijk[c];
            }
        }
    }
}

/// B(m'_3, ijk, lbar_1, lbar_2) at one m'_3 and (ijk, lbar_1, lbar_2).
///
/// `terms` is A(ijk, lbar) at this (ijk, lbar_1, lbar_2), and
/// `phases[lbar_3]` is exp(2 pi i m'_3 lbar_3 / n_3).
fn sum_over_l3(terms: &[LbarTensor], phases: &[Cmplx]) -> XyzBlock {
    let mut sum = XyzBlock::default();
    for ([_, _, l3], tensor) in terms {
        sum.add_with_phase(tensor, phases[*l3]);
    }
    sum
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::real_to_reciprocal::real_to_reciprocal;

    /// Pseudo random numbers in [-1, 1).
    struct Lcg(u64);
    impl Lcg {
        fn next(&mut self) -> f64 {
            self.0 = self
                .0
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            (self.0 >> 11) as f64 / (1u64 << 52) as f64 - 1.0
        }
    }

    const D_DIAG: [i64; 3] = [4, 3, 5];
    const Q_MAT: [[i64; 3]; 3] = [[1, 1, 0], [0, 1, -1], [1, 1, 1]];

    fn q_of(address: [i64; 3]) -> Vec3D {
        let mut q = [0.0; 3];
        for (x, slot) in q.iter_mut().enumerate() {
            *slot = (0..3)
                .map(|y| Q_MAT[x][y] as f64 * address[y] as f64 / D_DIAG[y] as f64)
                .sum();
        }
        q
    }

    /// One and two atoms in the primitive cell, and two atoms with fc3 that
    /// is zero at some ijk.  Compare with `real_to_reciprocal` at all q1,
    /// with other BZ images of q0 and q2 at some of them.
    fn compare(make_r0_average: bool, is_compact_fc3: bool) {
        for (num_patom, has_empty_ijk) in [(1, false), (2, false), (2, true)] {
            assert_eq!(
                count_matches(
                    num_patom,
                    has_empty_ijk,
                    [2, 2, 3],
                    make_r0_average,
                    is_compact_fc3
                ),
                Some(60)
            );
        }
    }

    /// Number of q1 compared, or `None` if `Fc3AtQ0` is not used.
    ///
    /// With `has_empty_ijk`, fc3 is zero where two of i, j, k are the second
    /// atom.
    fn count_matches(
        num_patom: usize,
        has_empty_ijk: bool,
        dims: [i64; 3],
        make_r0_average: bool,
        is_compact_fc3: bool,
    ) -> Option<i32> {
        let positions = &[[0.0, 0.0, 0.0], [0.5, 0.3, 0.25]][..num_patom];
        let num_cells = dims.iter().product::<i64>();
        let num_satom = num_patom * num_cells as usize;
        let mut atoms = Vec::new();
        for (p, _) in positions.iter().enumerate() {
            for a in 0..dims[0] {
                for b in 0..dims[1] {
                    for c in 0..dims[2] {
                        atoms.push((p, [a, b, c]));
                    }
                }
            }
        }
        let p2s_map = &[0i64, num_cells][..num_patom];
        let s2p_map: Vec<i64> = atoms.iter().map(|a| p2s_map[a.0]).collect();
        let (mut svecs, mut multiplicity) = (Vec::new(), Vec::new());
        for (p, cell) in &atoms {
            for origin in positions {
                let mut images: Vec<(f64, Vec3D)> = Vec::new();
                for n in 0..27i64 {
                    let shift = [n / 9 - 1, n / 3 % 3 - 1, n % 3 - 1];
                    let mut v = [0.0; 3];
                    for x in 0..3 {
                        v[x] = (cell[x] + shift[x] * dims[x]) as f64 + positions[*p][x] - origin[x];
                    }
                    images.push((v[0] * v[0] + v[1] * v[1] + v[2] * v[2], v));
                }
                let shortest = images.iter().map(|i| i.0).fold(f64::MAX, f64::min);
                let start = svecs.len() as i64;
                svecs.extend(images.iter().filter(|i| i.0 < shortest + 1e-8).map(|i| i.1));
                multiplicity.push([svecs.len() as i64 - start, start]);
            }
        }

        let mut rng = Lcg(1);
        let num_rows = if is_compact_fc3 { num_patom } else { num_satom };
        let num_pairs = num_satom * num_satom;
        let fc3: Vec<f64> = (0..num_rows * num_pairs * 27).map(|_| rng.next()).collect();
        let nonzero_indices: Vec<i8> = (0..num_rows * num_pairs)
            .map(|n| {
                let row = n / num_pairs * num_satom / num_rows;
                let [i, j, k] = [row, n / num_satom % num_satom, n % num_satom].map(|s| atoms[s].0);
                (rng.next() > -0.6 && !(has_empty_ijk && i + j + k == 2)) as i8
            })
            .collect();
        let all_shortest: Vec<i8> = (0..num_patom * num_pairs)
            .map(|_| (rng.next() > 0.0) as i8)
            .collect();
        let atom_triplets = AtomTriplets {
            svecs: &svecs,
            num_satom,
            num_patom,
            multiplicity: &multiplicity,
            p2s_map,
            s2p_map: &s2p_map,
            make_r0_average,
            all_shortest: &all_shortest,
            nonzero_indices: &nonzero_indices,
        };

        let address0 = [1i64, 2, -1];
        let addresses1: Vec<[i64; 3]> = (0..60)
            .map(|n| [n / 15 - 1, n / 5 % 3 - 1, n % 5 - 2])
            .collect();
        let fc3_at_q0 = Fc3AtQ0::new(
            q_of(address0),
            D_DIAG,
            Q_MAT,
            &fc3,
            is_compact_fc3,
            &atom_triplets,
        )?;

        assert!(multiplicity.iter().any(|m| m[0] > 2));
        let mut count = 0;
        for (n, &address1) in addresses1.iter().enumerate() {
            let n = n as i64;
            let mut address1 = address1;
            address1[(n % 3) as usize] += D_DIAG[(n % 3) as usize] * (n % 2);
            let mut image0 = address0;
            image0[(n % 3) as usize] -= D_DIAG[(n % 3) as usize] * (n / 3 % 2);
            let mut address2 = [0; 3];
            for x in 0..3 {
                address2[x] = -image0[x] - address1[x] + D_DIAG[x] * ((n + x as i64) % 3 - 1);
            }
            let q_vecs = [q_of(image0), q_of(address1), q_of(address2)];
            let mut expected = vec![[0.0; 2]; num_patom.pow(3) * 27];
            let mut actual = vec![[9.0; 2]; num_patom.pow(3) * 27];
            real_to_reciprocal(
                &mut expected,
                &q_vecs,
                &fc3,
                is_compact_fc3,
                &atom_triplets,
                false,
            );
            fc3_at_q0.evaluate(&mut actual, &q_vecs, address1);
            assert!(expected.iter().any(|c| c[0].abs() > 1.0));
            let is_empty = |tensor: &[Cmplx]| tensor.iter().all(|c| *c == [0.0; 2]);
            assert_eq!(expected.chunks(27).any(is_empty), has_empty_ijk);
            for (e, a) in expected.iter().zip(&actual) {
                assert!((e[0] - a[0]).abs() < 1e-10 && (e[1] - a[1]).abs() < 1e-10);
            }
            count += 1;
        }
        Some(count)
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

    #[test]
    fn not_used_for_few_primitive_cells() {
        assert!(count_matches(2, false, [2, 2, 2], true, true).is_some());
        assert!(count_matches(2, false, [2, 1, 3], true, true).is_none());
    }
}
