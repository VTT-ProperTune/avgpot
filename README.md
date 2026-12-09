# avgpot: configurationally averaged interatomic potentials for LAMMPS

[![License: GPL v2](https://img.shields.io/badge/License-GPL%20v2-blue.svg)](https://www.gnu.org/licenses/old-licenses/gpl-2.0)

`pair_style avg/adp` replaces a random substitutional alloy by an average host that can be mixed freely with real
atoms. It reads standard multi-element ADP (`adp`), EAM (`eam/alloy`) and Finnis–Sinclair (`eam/fs`) files. The pair
and angular terms are averaged exactly for independent site occupations; the embedding energy is averaged over a
Gaussian distribution of the site density (Gaussian-averaged embedding).

If you use it, please cite the paper listed under [Citation](#citation).

## Contents

```
src/pair_avg_adp.cpp, src/pair_avg_adp.h   the pair style
tools/make_aatom.py                        mean-field average atom (A-atom) as an eam/alloy file for stock LAMMPS
examples/in.solute                         a real Nb atom in a W-Mo-Nb average host
examples/in.real_atoms                     real atoms only: avg/adp against the stock adp style
```

## Potential files

No potential files are included. The style reads any multi-element `adp`, `eam/alloy` or `eam/fs` file in the
LAMMPS setfl format. The examples use the W–Mo–Nb ADP of S. Starikov, P. Grigorev and P. A. T. Olsson, Comput.
Mater. Sci. **233**, 112734 (2024), distributed by the NIST Interatomic Potentials Repository as `W_Mo_Nb.adp.alloy`;
place it in `examples/`.

## Building LAMMPS with avg/adp

Copy the two source files into the `src/` directory of a LAMMPS source tree and build LAMMPS as usual; no package
needs to be enabled. The style has been built and tested, compiled in and as a plugin, with the stable releases
2 Aug 2023 (update 4), 22 Jul 2025 (update 3) and 30 Sep 2026 and with the development branch of 30 Mar 2026; a plugin
must be built with the same MPI setting as the LAMMPS executable it is loaded into.

```bash
git clone -b stable https://github.com/lammps/lammps.git
cp src/pair_avg_adp.cpp src/pair_avg_adp.h lammps/src/
cmake -S lammps/cmake -B lammps/build -D BUILD_MPI=on -D CMAKE_BUILD_TYPE=Release
cmake --build lammps/build -j 8
```

With the traditional make system, copy the files in the same way and run e.g. `make mpi` in `lammps/src`.

## Running the examples

```bash
cd examples
../lammps/build/lmp -in in.real_atoms
../lammps/build/lmp -in in.solute
```

The first script evaluates a random W-Mo-Nb cell with displaced atoms with the stock `adp` style and with `avg/adp`
using element tokens only, and prints the energy and force differences, which should be at round-off. The second
builds an equiatomic average host, replaces one site by a real Nb atom, relaxes the positions at a fixed box and
prints the energy change (about 0.10 eV with the potential above). Each takes a fraction of a second. The examples
were last run with LAMMPS stable 22 Jul 2025 (update 3).

## Usage

```
pair_style avg/adp [embedding gauss|meanfield] [vcorr yes|no] [fs yes|no]
pair_coeff * * file token_1 ... token_N
```

Each atom type receives one token: an element name of the file, which makes it a real atom, or a composition
`El=x,El=y,...` (fractions such as `1/3` or decimals, summing to one), which makes it an average site. Several
compositions may be used at once, e.g. one type per region of a composition gradient.

| keyword | default | meaning |
|---|---|---|
| `embedding gauss` | yes | Gaussian-averaged embedding (GE) |
| `embedding meanfield` | | embedding at the mean site density; for EAM files the A-atom of Varvenne *et al.* |
| `vcorr yes/no` | yes | occupation-fluctuation pair term of the angular energy (exact); `no` only for comparison |
| `fs yes/no` | from file name | read the file as Finnis–Sinclair (`eam/fs`); detected from a `.fs` file name |

Examples:

```
pair_coeff * * WMoNb.adp.alloy W=1/3,Mo=1/3,Nb=1/3 W Mo Nb      # host (type 1) with real W, Mo, Nb (types 2-4)
pair_coeff * * NiCu.eam.alloy Ni=0.2,Cu=0.8 Ni=0.5,Cu=0.5         # two host compositions
```

Notes:

* With element tokens only, the style reproduces `adp`, `eam/alloy` and `eam/fs`.
* The occupation averages are exact for independent site occupations at fixed positions. They are evaluated on the
  radial grid of the potential file and interpolated with the same cubic splines as the stock styles, so between
  grid points the result carries the interpolation error of that grid.
* Occupation probabilities belong to atom types and are fixed during a run; forces are derivatives at fixed
  probabilities, and molecular dynamics conserves energy.
* Masses of average types are composition-weighted; they can be overridden with a `mass` command placed after
  `pair_coeff`.
* Potential files with up to 16 elements are supported. The style can be combined with other styles through
  `pair_style hybrid/overlay`; it does not accept `NULL` tokens, so it must cover all atom types. Inside `hybrid`, omit
  `embedding gauss` (the default), because `gauss` is also the name of a pair style.
* The `fs` keyword must be given before `pair_coeff`; the other keywords may be changed by repeating `pair_style`.
* The style works with any MPI decomposition and both settings of `newton pair`. Its coefficients are not stored in
  restart files, so `pair_style` and `pair_coeff` must be repeated after `read_restart`. There are currently no GPU, KOKKOS or
  OpenMP variants.
* Gaussian-averaged embedding costs a few times more per force evaluation than mean-field embedding; the ratio
  depends on the potential, compiler and machine.

## Mean-field average atom for stock LAMMPS

For EAM potentials, the mean-field average atom can be written as an ordinary `eam/alloy` file together with the real
elements, and used without this pair style:

```bash
python tools/make_aatom.py NiCu.eam.alloy Ni=0.5,Cu=0.5 NiCu_A.eam.alloy      # requires numpy
```
```
pair_style eam/alloy
pair_coeff * * NiCu_A.eam.alloy A Ni Cu
```

This gives the same results as `pair_style avg/adp embedding meanfield`. Mean-field embedding samples the embedding
function at the mean site density only; where its curvature has structure on the scale of the spread of site
densities, the bulk modulus of the average atom can be wrong. Check the curvature of the embedding functions near the
mean site density, or compare with `avg/adp` with Gaussian-averaged embedding.

## License

This project is licensed under the GNU General Public License v2.0 (GPL-2.0-only), the license of LAMMPS, into
which the pair style is compiled. See the `LICENSE` file for details.

## Citation

If avgpot contributes to published work, cite:

> J. Kaipainen, L. Linnala, A. Laukkanen, and T. Pinomaa. An average-atom formulation of angular-dependent
> potentials for random alloys. Submitted (2026).

```bibtex
@article{kaipainen2026avgpot,
  title   = {An average-atom formulation of angular-dependent potentials for random alloys},
  author  = {Kaipainen, Joni and Linnala, Lassi and Laukkanen, Anssi and Pinomaa, Tatu},
  year    = {2026},
  note    = {submitted}
}
```
