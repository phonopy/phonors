//! Transform of fc3 to reciprocal space at many triplets that share q0.
//!
//! `real_to_reciprocal` sums over all pairs of supercell atoms at every
//! triplet.  Here most of the sum is done once for q0.  Let r0, r1, r2 be
//! the vectors from the atom at which the shortest vectors start (the
//! anchor) to the atoms of q0, q1, q2.  With q2 = G - q0 - q1, the phase is
//!
//!   exp(i q0.(r0 - r2)) * exp(i q1.(r1 - r2)) * exp(i G.r2),
//!
//! and r1 - r2 = R_l + tau_j - tau_k, where tau is the position of an
//! atom in the primitive cell and R_l = l_1 a_p + l_2 b_p + l_3 c_p is a
//! lattice vector with integers l_i.  The grid point q1 is Q D^-1 m' with
//! integers m'_i and D = diag(n_1, n_2, n_3).  Therefore
//! q1.R_l = 2 pi sum_i m'_i (Q^T l)_i / n_i, and only
//! lbar_i = (Q^T l)_i mod n_i is needed.
//!
//! 1. A(ijk, lbar) = sum of fc3 * exp(i q0.(r0 - r2)) over the pairs of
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
use crate::real_to_reciprocal::{get_phase_factor, AtomTriplets};

/// Smallest number of primitive cells in the supercell to use `Fc3AtQ0`.
/// For fewer cells the pairs of supercell atoms are few, and the sums over
/// them once for q0 do not pay off.
const MIN_NUM_CELLS: usize = 8;

/// 3x3x3 block of complex numbers, with the 27 real parts first and then
/// the 27 imaginary parts.  The sums over blocks are faster in this order
/// than with `[Cmplx; 27]`.
type Block = [[f64; 27]; 2];

/// `(lbar_1, lbar_2)` and the block at it.
type Plane = Vec<([usize; 2], Block)>;

/// Shortest vector r from an anchor atom to a supercell atom.
#[derive(Clone, Copy)]
struct ShortestVector {
    /// `Q^T l`, where R_l is the lattice vector from the primitive cell of
    /// the anchor to that of the supercell atom.
    qt_l: [i64; 3],
    /// `exp(-i q0.r)`.
    phase: Cmplx,
}

/// fc3 with the sums that are common to the triplets of q0 done.
pub struct Fc3AtQ0 {
    q0: Vec3D,
    d_diag: [i64; 3],
    /// Positions of the atoms in the primitive cell.
    tau: Vec<Vec3D>,
    /// B(m'_3, ijk, lbar_1, lbar_2) at `[m'_3][ijk]`.
    planes: Vec<Vec<Plane>>,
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

fn add_scaled(sum: &mut Block, block: &Block, phase: Cmplx) {
    for c in 0..27 {
        sum[0][c] += phase[0] * block[0][c] - phase[1] * block[1][c];
        sum[1][c] += phase[0] * block[1][c] + phase[1] * block[0][c];
    }
}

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
        let vectors = get_shortest_vectors(q0, &tau, q_mat, atom_triplets);
        let sums: Vec<Vec<([usize; 3], Block)>> = (0..num_patom.pow(3))
            .into_par_iter()
            .map(|ijk| {
                sum_atom_pairs(
                    ijk,
                    q0,
                    d_diag,
                    &vectors,
                    fc3,
                    is_compact_fc3,
                    atom_triplets,
                )
                .into_iter()
                .collect()
            })
            .collect();
        let planes = (0..d_diag[2])
            .into_par_iter()
            .map(|m3| {
                let phases = grid_phases(m3, d_diag[2]);
                sums.iter().map(|s| sum_over_l3(s, &phases)).collect()
            })
            .collect();
        Some(Self {
            q0,
            d_diag,
            tau,
            planes,
        })
    }

    /// Write fc3 in reciprocal space at a triplet, in the layout of
    /// `real_to_reciprocal`.  `address1` is m' of q1.
    ///
    /// `q_vecs[0]` may be another BZ image of the q0 given to `new`, since
    /// the images are chosen at each triplet to make q0 + q1 + q2 small.
    /// With G0 the difference, the phase of the atomic positions is
    /// exp(i G0.tau_i) * exp(i q1.tau_j) * exp(i (G - G0 - q1).tau_k).
    pub fn evaluate(&self, fc3_reciprocal: &mut [Cmplx], q_vecs: &[Vec3D; 3], address1: [i64; 3]) {
        let num_patom = self.tau.len();
        let address: [i64; 3] = std::array::from_fn(|x| address1[x].rem_euclid(self.d_diag[x]));
        let phases_l1 = grid_phases(address[0], self.d_diag[0]);
        let phases_l2 = grid_phases(address[1], self.d_diag[1]);
        let phases_tau =
            |q: Vec3D| -> Vec<Cmplx> { self.tau.iter().map(|&t| expi(q, t)).collect() };
        let phases_i = phases_tau(std::array::from_fn(|x| q_vecs[0][x] - self.q0[x]));
        let phases_j = phases_tau(q_vecs[1]);
        let phases_k = phases_tau(std::array::from_fn(|x| self.q0[x] + q_vecs[2][x]));

        for (ijk, (out, plane)) in fc3_reciprocal
            .chunks_exact_mut(27)
            .zip(&self.planes[address[2] as usize])
            .enumerate()
        {
            let mut sum: Block = [[0.0; 27]; 2];
            for ([l1, l2], block) in plane {
                add_scaled(&mut sum, block, cmplx_mul(phases_l1[*l1], phases_l2[*l2]));
            }
            let [i, j, k] = split_ijk(ijk, num_patom);
            let phase = cmplx_mul(cmplx_mul(phases_i[i], phases_j[j]), phases_k[k]);
            for (c, value) in out.iter_mut().enumerate() {
                *value = cmplx_mul([sum[0][c], sum[1][c]], phase);
            }
        }
    }
}

/// `ShortestVector` of each vector in `atom_triplets.svecs`.
fn get_shortest_vectors(
    q0: Vec3D,
    tau: &[Vec3D],
    q_mat: [[i64; 3]; 3],
    atom_triplets: &AtomTriplets,
) -> Vec<ShortestVector> {
    let mut vectors = vec![
        ShortestVector {
            qt_l: [0; 3],
            phase: [1.0, 0.0],
        };
        atom_triplets.svecs.len()
    ];
    for (n, &[count, start]) in atom_triplets.multiplicity.iter().enumerate() {
        let (satom, anchor) = (n / tau.len(), n % tau.len());
        let patom = atom_triplets
            .p2s_map
            .iter()
            .position(|&s| s == atom_triplets.s2p_map[satom])
            .unwrap();
        for index in start as usize..(start + count) as usize {
            let r = atom_triplets.svecs[index];
            let l: [i64; 3] =
                std::array::from_fn(|x| (tau[anchor][x] + r[x] - tau[patom][x]).round() as i64);
            vectors[index] = ShortestVector {
                qt_l: std::array::from_fn(|x| (0..3).map(|y| q_mat[y][x] * l[y]).sum()),
                phase: cmplx_conj(expi(q0, r)),
            };
        }
    }
    vectors
}

/// A(ijk, lbar) at one ijk.
///
/// The three legs are those of `real_to_reciprocal`: the anchor is the
/// atom of q0, q1 or q2, and the first index of fc3 is that of the anchor.
/// They are averaged as described at `real_to_reciprocal_elements`.
fn sum_atom_pairs(
    ijk: usize,
    q0: Vec3D,
    d_diag: [i64; 3],
    vectors: &[ShortestVector],
    fc3: &[f64],
    is_compact_fc3: bool,
    atom_triplets: &AtomTriplets,
) -> BTreeMap<[usize; 3], Block> {
    let (num_patom, num_satom) = (atom_triplets.num_patom, atom_triplets.num_satom);
    let [i, j, k] = split_ijk(ijk, num_patom);
    let num_legs = if atom_triplets.make_r0_average { 3 } else { 1 };
    let satoms_of = |patom: usize| -> Vec<usize> {
        (0..num_satom)
            .filter(|&s| atom_triplets.s2p_map[s] == atom_triplets.p2s_map[patom])
            .collect()
    };

    let mut sums = BTreeMap::new();
    for leg in 0..num_legs {
        let (anchor, patom_x, patom_y) = [(i, j, k), (j, i, k), (k, j, i)][leg];
        let origin = atom_triplets.p2s_map[anchor] as usize;
        let row = if is_compact_fc3 { anchor } else { origin };
        let multiplicity = |satom: usize| atom_triplets.multiplicity[satom * num_patom + anchor];
        let vectors_to = |satom: usize| -> &[ShortestVector] {
            let [count, start] = multiplicity(satom);
            &vectors[start as usize..(start + count) as usize]
        };
        let elements: [usize; 27] = std::array::from_fn(|n| {
            let [a, b, c] = split_ijk(n, 3);
            [n, b * 9 + a * 3 + c, c * 9 + b * 3 + a][leg]
        });
        let satoms_y = satoms_of(patom_y);
        for x in satoms_of(patom_x) {
            for &y in &satoms_y {
                let is_shortest = atom_triplets.make_r0_average
                    && atom_triplets.all_shortest[(anchor * num_satom + x) * num_satom + y] != 0;
                let source = (row * num_satom + x) * num_satom + y;
                if atom_triplets.nonzero_indices[source] == 0 || (leg > 0 && is_shortest) {
                    continue;
                }
                let fc3_xy = &fc3[source * 27..(source + 1) * 27];
                let fc3_ijk = elements.map(|n| fc3_xy[n]);
                let [satom0, satom1, satom2] =
                    [[origin, x, y], [x, origin, y], [y, x, origin]][leg];
                let phase0 = get_phase_factor(q0, atom_triplets.svecs, multiplicity(satom0));
                let (vectors1, vectors2) = (vectors_to(satom1), vectors_to(satom2));
                let weight = if is_shortest { 3.0 } else { 1.0 }
                    / (num_legs * vectors1.len() * vectors2.len()) as f64;
                for r1 in vectors1 {
                    for r2 in vectors2 {
                        let phase = cmplx_mul(phase0, r2.phase);
                        let lbar: [usize; 3] = std::array::from_fn(|n| {
                            (r1.qt_l[n] - r2.qt_l[n]).rem_euclid(d_diag[n]) as usize
                        });
                        let block: &mut Block = sums.entry(lbar).or_insert([[0.0; 27]; 2]);
                        for c in 0..27 {
                            block[0][c] += weight * phase[0] * fc3_ijk[c];
                            block[1][c] += weight * phase[1] * fc3_ijk[c];
                        }
                    }
                }
            }
        }
    }
    sums
}

/// B(m'_3, ijk, lbar_1, lbar_2) at one m'_3 and ijk.
///
/// `sums` is A(ijk, lbar) in ascending order of lbar, and
/// `phases[lbar_3]` is exp(2 pi i m'_3 lbar_3 / n_3).
fn sum_over_l3(sums: &[([usize; 3], Block)], phases: &[Cmplx]) -> Plane {
    sums.chunk_by(|(a, _), (b, _)| a[..2] == b[..2])
        .map(|column| {
            let mut sum: Block = [[0.0; 27]; 2];
            for ([_, _, l3], block) in column {
                add_scaled(&mut sum, block, phases[*l3]);
            }
            let [l1, l2, _] = column[0].0;
            ([l1, l2], sum)
        })
        .collect()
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

    /// Two atoms in the primitive cell.  Compare with
    /// `real_to_reciprocal` at all q1, with other BZ images of q0 and q2 at
    /// some of them.
    fn compare(make_r0_average: bool, is_compact_fc3: bool) {
        assert_eq!(
            count_matches([2, 2, 3], make_r0_average, is_compact_fc3),
            Some(60)
        );
    }

    /// Number of q1 compared, or `None` if `Fc3AtQ0` is not used.
    fn count_matches(dims: [i64; 3], make_r0_average: bool, is_compact_fc3: bool) -> Option<i32> {
        let positions = [[0.0, 0.0, 0.0], [0.5, 0.3, 0.25]];
        let num_cells = dims.iter().product::<i64>();
        let (num_patom, num_satom) = (2usize, 2 * num_cells as usize);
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
        let p2s_map = [0i64, num_cells];
        let s2p_map: Vec<i64> = atoms.iter().map(|a| p2s_map[a.0]).collect();
        let (mut svecs, mut multiplicity) = (Vec::new(), Vec::new());
        for (p, cell) in &atoms {
            for origin in &positions {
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
            .map(|_| (rng.next() > -0.6) as i8)
            .collect();
        let all_shortest: Vec<i8> = (0..num_patom * num_pairs)
            .map(|_| (rng.next() > 0.0) as i8)
            .collect();
        let atom_triplets = AtomTriplets {
            svecs: &svecs,
            num_satom,
            num_patom,
            multiplicity: &multiplicity,
            p2s_map: &p2s_map,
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
            let mut expected = vec![[0.0; 2]; 8 * 27];
            let mut actual = vec![[9.0; 2]; 8 * 27];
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
    fn matches_real_to_reciprocal_single_leg() {
        compare(false, true);
    }

    #[test]
    fn not_used_for_few_primitive_cells() {
        assert!(count_matches([2, 2, 2], true, true).is_some());
        assert!(count_matches([2, 1, 3], true, true).is_none());
    }
}
