# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

## [0.11.0] - 2027-01-02

### Changed
- **Breaking.** `collision_at_grid_point` no longer takes
  `symmetrize_fc3_q`.  `interaction` still takes it.
- `collision_at_grid_point` is faster.  The triplets of a grid point share
  q0, so most of the sum over the pairs of supercell atoms, and the sum
  with the eigenvectors at q0, are done once for the grid point.  The work
  arrays of a thread grow with the square of the number of atoms in the
  primitive cell, not with its cube.
- `interaction` and `reciprocal_to_normal_squared` are faster.  The sums
  over the components of the eigenvectors are done as matrix products.

### Removed
- **Breaking.** `collision_at_grid_points_batched`, `pp_collision` and
  `pp_collision_with_sigma`.  Call `collision_at_grid_point` for each grid
  point instead.
- **Breaking.** `release_collision_scratch`.  There are no work arrays to
  free any more.
- **Breaking.** The argument `t_type` of `transpose_compact_fc3` and
  `transpose_compact_fc4`.  They always transpose the first two atoms, as
  they did with `t_type=0`.  The other transposes of `transpose_compact_fc3`,
  `t_type` 1 and 2, are removed.

### Fixed
- `transpose_compact_fc`, `transpose_compact_fc3` and `transpose_compact_fc4`
  did not transpose the elements for two atoms whose distance is half a
  lattice vector of the supercell.  Compact force constants therefore kept a
  drift after the symmetrization, also by `perm_trans_symmetrize_compact_fc`,
  when the number of primitive cells in the supercell was even (#60).

## [0.10.0] - 2026-12-25

### Changed
- **Breaking.** The functions of the NAC of Gonze and Lee no longer take
  `g_list`.  They select the reciprocal lattice vectors G of the
  dipole-dipole sum for each q-point, as those for which
  exp(-(q+G).eps.(q+G) / (4 lambda^2)) is larger than 1e-16, where eps is
  the dielectric constant.  The dipole-dipole part is then periodic in q
  up to a phase factor.  With one list used at all the q-points it was
  not, and the frequencies at symmetrically equivalent q-points differed.
  The functions are `recip_dipole_dipole_q0`, `recip_dipole_dipole`,
  `derivative_recip_dipole_dipole`,
  `dynamical_matrices_at_qpoints_gonze`,
  `dynamical_matrices_at_gridpoints_gonze` and
  `derivative_dynmats_at_qpoints_gonze`.  The first three also take
  `reciprocal_lattice` after `dielectric`.  Calls written for
  phonors 0.9 raise `TypeError`.
- These functions include the sum over the lattice vectors in real space,
  in addition to the sum over the reciprocal lattice vectors.  The
  dipole-dipole part then does not depend on lambda, which determines only
  the numbers of the terms of the two sums.  Without the sum in real
  space, an error remained when lambda was small for the size of the
  primitive cell.  The short-range force constants and `dd_q0` calculated
  with phonors 0.9 cannot be used with this version.  The definition is
  in `src/dipole_dipole.rs`.  `libm` is added to the dependencies for the
  complementary error function.
- The sum over the reciprocal lattice vectors is faster for primitive
  cells with many atoms.  The phase factors are calculated for each atom
  instead of each pair of atoms.
- The `numpy` and `pyo3` crates are updated to 0.30.  Rust 1.101.0 stops
  with an internal error when it compiles the `numpy` crate 0.28 for
  Windows on x86_64.
- The minimum version of Rust is 1.85.  The value in `Cargo.toml` was
  1.75, which was already too old for the dependencies.

### Fixed
- `derivative_dynmat_at_q` makes every element of the derivative of the
  dynamical matrix Hermitian.  The elements whose two band indices are
  both smaller than the index of the derivative direction were left as
  computed.  The results change only when the force constants are not
  symmetric, and then agree with those of
  `derivative_dynmats_at_qpoints`.
- The functions of the NAC of Wang et al. use `q_direction` only at the
  Gamma point.  When it was given, it replaced q in the NAC terms at every
  q-point.  The functions are `dynamical_matrices_at_qpoints`,
  `dynamical_matrices_at_gridpoints`, `derivative_dynmat_at_q` and
  `derivative_dynmats_at_qpoints`.
- `derivative_dynmat_at_q` leaves out the NAC terms at the Gamma point
  when `q_direction` is not given, as documented.  The result was not
  finite.

## [0.9.1] - 2026-12-23

### Added
- `run_symmetry_adapted_modes`, the core of
  `diagonalize_dynamical_matrices_by_symmetry` in
  `phonopy.phonon.symmetry_adapted_modes`, which finds the eigenvalues,
  the eigenvectors and the degenerate sets of the bands from the little
  group of q, in parallel over the q-points.  Each invariant subspace is
  checked to be irreducible, and the q-points where one is not are
  reported in `is_irreducible`, for the caller to run them again with
  another random matrix.
- `get_little_groups_of_qpoints`, which finds the operations of the space
  group that belong to the little group of each q-point, with and without
  time reversal, in parallel over the q-points.  It is the Rust version of
  `_get_little_groups_of_qpoints` in
  `phonopy.phonon.symmetry_adapted_modes`.

## [0.9.0] - 2026-11-21

### Added
- `derivative_dynmats_at_qpoints` and
  `derivative_dynmats_at_qpoints_gonze`, which compute the derivatives of
  the dynamical matrices with respect to q at many q-points in parallel
  over the q-points.  The first is for no NAC and the NAC of Wang, and
  the second for the NAC of Gonze and Lee.

### Changed
- A function given an array of two or more dimensions that is not in C
  order raises `ValueError`.  Before, an array in Fortran order was
  accepted and read or written in the wrong order.

## [0.8.0] - 2026-11-04

### Added
- `multiply_by_phase`, `rotate_spin_components`,
  `apply_time_reversal_to_spin_components`, `add_to_normal_equation_rhs`
  and `apply_inverse_normal_matrix`, the element-wise steps of the
  finite-difference derivative of the local potential in phelel.  Each
  works in place and in parallel.
- `sort_g_points_by_bin`, `bin_sorted_supercell_fourier_coefficients` and
  `g_points_closed_under_rotation`, which bin the Fourier coefficients of a
  supercell for phelel in two steps: the rotated selected g-points are
  sorted by bin, and the coefficients are summed over them.  When the
  selected g-points are closed under a rotation, those sorted once are used
  for it, without sorting for each symmetry operation.

### Removed
- `bin_supercell_fourier_coefficients`.  Use `sort_g_points_by_bin` and
  `bin_sorted_supercell_fourier_coefficients`.

## [0.7.0] - 2026-11-01

### Added
- `bin_supercell_fourier_coefficients`, which bins the Fourier coefficients
  of a supercell by q-point for the Fourier series evaluation of phelel.

### Changed
- `bz_grid_addresses` is parallelized. The output is bit identical to the
  previous version and does not depend on the number of threads.
- The search of the BZ images of a grid point is bounded per grid point
  instead of using 125 fixed candidates, so the images are found
  correctly also for a reciprocal basis that is not reduced, unless it is
  so distorted. The search is expected to be faster, because only a few
  candidates are checked for most grid points.

## [0.6.0] - 2026-10-02

### Added
- `pp_collision`, `collision_at_grid_point`, and
  `collision_at_grid_points_batched` accept a new argument
  `degenerate_ids`. It is an integer array of the shape of `frequencies`,
  and for each band it gives the index of the first band of the degenerate
  set that the band belongs to. When `degenerate_ids` is given, the
  tetrahedron-method integration weights of each triplet are averaged over
  the degenerate bands at q' and over those at q''. The tetrahedron method
  makes the weight of each band from its frequencies at the neighbouring
  grid points, where the degeneracy is lifted, so bands that are degenerate
  at q' or q'' have different weights. After the averaging, they have equal
  weights. A pair of bands at q' and q'' is treated as having zero weight
  only when every pair in its degenerate block has zero weight. The default `None` leaves the weights unchanged.

## [0.5.0] - 2026-09-26

### Changed
- `grid_index_from_address`, which took a single address, is replaced by
  `grid_indices_from_addresses`, which takes addresses of shape `(n, 3)` and
  returns their GR grid-point indices.

### Fixed
- The tetrahedron-method integration weight at a frequency point exactly
  equal to a vertex frequency was zero. It is now the limit from above, so the
  weight is continuous there. This changes, e.g., isotope scattering rates,
  whose frequency points are the frequencies of the grid point itself.

## [0.4.0] - 2026-09-25

### Changed
- `integration_weights_at_grid_points`, `triplets_integration_weights`,
  `pp_collision`, `collision_at_grid_point`, and
  `collision_at_grid_points_batched` now accept `relative_grid_address` of
  shape `(24 * n, 4, 3)`, i.e., `n` concatenated sets of 24 tetrahedra, and
  average the tetrahedron-method weights over the sets. The previous
  `(24, 4, 3)` input is the `n = 1` case and behaves as before.

## [0.3.0] - 2026-06-27

### Added
- `eigvalsh_batch` kernel for diagonalizing a batch of Hermitian dynamical
  matrices. Each matrix is solved single-threaded while the batch is
  parallelized across cores, giving a large speedup over `numpy.linalg.eigh`
  for dense meshes of small matrices. Numerically a drop-in for
  `numpy.linalg.eigh`: eigenvalues are returned in ascending order,
  eigenvectors as columns, and the input matrices are left unmodified.
- `eigvalsh_values_batch` kernel: same as `eigvalsh_batch` but computes only
  the eigenvalues, skipping the eigenvectors and their output buffer. A
  drop-in for `numpy.linalg.eigvalsh`.

## [0.2.1] - 2026-06-11

### Added
- `fc4` (4th-order force constants) kernels

### Fixed
- Fix nonzero-Gamma point issue in `derivative_recip_dipole_dipole`

## [0.2.0] - 2026-05-25

### Added
- `derivative_recip_dipole_dipole` kernel for the q-derivative of the
  dipole-dipole part of the dynamical matrix in the Gonze-Lee formulation

## [0.1.2] - 2026-05-20

### Fixed
- Fix `RefCell` double-borrow panic in `pp_collision::with_scratch` under rayon
  work-stealing when `inner_par` is true; use take-and-put-back so the borrow
  is released before the closure runs.

## [0.1.1] - 2026-05-18

### Changed
- Set `gil_used = false` to release the GIL during Rust kernel execution

## [0.1.0] - 2026-05-10

Initial public release.  Provides the Rust kernel set used by
[phonopy](https://github.com/phonopy/phonopy) and
[phono3py](https://github.com/phonopy/phono3py).  Distributed as
`abi3-py310` wheels for Linux x86_64 / aarch64, macOS x86_64 /
arm64, and Windows x86_64.

[Unreleased]: https://github.com/phonopy/phonors/compare/v0.11.0...HEAD
[0.11.0]: https://github.com/phonopy/phonors/compare/v0.10.0...v0.11.0
[0.10.0]: https://github.com/phonopy/phonors/compare/v0.9.1...v0.10.0
[0.9.1]: https://github.com/phonopy/phonors/compare/v0.9.0...v0.9.1
[0.9.0]: https://github.com/phonopy/phonors/compare/v0.8.0...v0.9.0
[0.8.0]: https://github.com/phonopy/phonors/compare/v0.7.0...v0.8.0
[0.7.0]: https://github.com/phonopy/phonors/compare/v0.6.0...v0.7.0
[0.6.0]: https://github.com/phonopy/phonors/compare/v0.5.0...v0.6.0
[0.5.0]: https://github.com/phonopy/phonors/compare/v0.4.0...v0.5.0
[0.4.0]: https://github.com/phonopy/phonors/compare/v0.3.0...v0.4.0
[0.3.0]: https://github.com/phonopy/phonors/compare/v0.2.1...v0.3.0
[0.2.1]: https://github.com/phonopy/phonors/compare/v0.2.0...v0.2.1
[0.2.0]: https://github.com/phonopy/phonors/compare/v0.1.2...v0.2.0
[0.1.2]: https://github.com/phonopy/phonors/compare/v0.1.1...v0.1.2
[0.1.1]: https://github.com/phonopy/phonors/compare/v0.1.0...v0.1.1
[0.1.0]: https://github.com/phonopy/phonors/releases/tag/v0.1.0
