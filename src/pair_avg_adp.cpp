/* ----------------------------------------------------------------------
   pair_style avg/adp for LAMMPS (https://www.lammps.org/)
   Copyright (C) 2026 VTT Technical Research Centre of Finland Ltd.
   SPDX-License-Identifier: GPL-2.0-only (GNU GPL version 2, see LICENSE)
------------------------------------------------------------------------- */

/* ----------------------------------------------------------------------
   pair_style avg/adp

   Configurationally averaged angular-dependent potential (ADP) for random
   substitutional alloys.  Every atom type is a "site class" with an
   occupation vector p_t over the species of a multi-element ADP setfl
   file: a real atom (p = e_X) or an average site (p = composition).
   Sites are independent; the energy is the exact occupation average at
   fixed positions except for the embedding closure:

     E = sum_i <F>_i + sum_{i<j} [phi + v]_{t_i t_j}(r_ij)
       + sum_i sum_X p_{t_i X} [1/2|mu_i^X|^2 + 1/2||Lam_i^X||^2 - 1/6 (nu_i^X)^2]

     mu_i^X  = sum_j u_{X,t_j}(r_ij) d_ij,   Lam_i^X = sum_j w_{X,t_j}(r_ij) d_ij d_ij
     u_{X,t} = sum_Y p_tY u_XY,   phi_{ab} = sum_XY p_aX p_bY phi_XY
     v_{ab}  = sum_X p_aX g_{X;b} + sum_X p_bX g_{X;a}            (vcorr)
     g_{X;t} = 1/2 Var_t(u_X.) r^2 + 1/3 Var_t(w_X.) r^4         (0 for real t)

   Embedding closures for <F_t(rho_i)> with mean rb_i and variance tau_i:
     meanfield  F_t(rb)                         (the EAM average atom)
     gauss      E[F_t(rb + sqrt(tau) Z)]          (default): exact
                convolution of the tabulated cubic spline with the normal
                distribution of the same mean and variance

   Finnis-Sinclair (eam/fs) files: the density at an atom depends on its
   own species X, so every site carries one density channel per possible
   centre species, rb_i^X = sum_j rho_{X,t_j}(r_ij) with
   rho_{X,t} = sum_Y p_tY rho_{Y->X}, and the embedding energy is
   sum_X p_{t_i X} <F_X(rho_i^X)> with the same closures.

   With only real-atom types the style reproduces pair_style adp, eam/alloy
   or eam/fs.
   Reference: J. Kaipainen, L. Linnala, A. Laukkanen, and T. Pinomaa,
   An average-atom formulation of angular-dependent potentials for random
   alloys (submitted, 2026).
------------------------------------------------------------------------- */

#include "pair_avg_adp.h"

#include "atom.h"
#include "comm.h"
#include "error.h"
#include "force.h"
#include "math_special.h"
#include "memory.h"
#include "neigh_list.h"
#include "neighbor.h"
#include "potential_file_reader.h"
#include "text_file_reader.h"
#include "tokenizer.h"

#include <algorithm>
#include <cmath>
#include <cstring>

using namespace LAMMPS_NS;

namespace {

// Cubic Hermite lookup, bit-identical to the stock EAM/ADP lookup inside the
// table [0,(n-1)/rd]; linear (value and slope consistent) outside it.
inline void spl_eval(const double *c, int n, double rd, double x, double &v, double &d)
{
  double p = x * rd + 1.0;
  if (p < 1.0) {
    v = c[6] + c[2] * x;
    d = c[2];
    return;
  }
  if (p > (double) n) {
    const double *e = c + 7 * (n - 2);
    const double slope = e[0] + e[1] + e[2];
    v = c[7 * (n - 1) + 6] + slope * (x - (n - 1) / rd);
    d = slope;
    return;
  }
  int m = static_cast<int>(p);
  m = MIN(m, n - 1);
  m = MAX(m, 1);
  p -= m;
  p = MIN(p, 1.0);
  const double *cc = c + 7 * (m - 1);
  v = ((cc[3] * p + cc[4]) * p + cc[5]) * p + cc[6];
  d = (cc[0] * p + cc[1]) * p + cc[2];
}

// Table index and fractional position of x inside the table, with the clamps of spl_eval;
// valid only for 0 <= x <= (n-1)/rd (all radial lookups: r < cut).  One call per pair serves
// every radial table of the pair.
inline void spl_index(int n, double rd, double x, int &m, double &p)
{
  p = x * rd + 1.0;
  m = static_cast<int>(p);
  m = MIN(m, n - 1);
  m = MAX(m, 1);
  p -= m;
  p = MIN(p, 1.0);
}

// Lookup at a precomputed index (same arithmetic as spl_eval inside the table).
inline void spl_at(const double *c, int m, double p, double &v, double &d)
{
  const double *cc = c + 7 * (m - 1);
  v = ((cc[3] * p + cc[4]) * p + cc[5]) * p + cc[6];
  d = (cc[0] * p + cc[1]) * p + cc[2];
}

// second and third derivative of the same cubic piece (zero outside table)
inline void spl_eval23(const double *c, int n, double rd, double x, double &d2, double &d3)
{
  double p = x * rd + 1.0;
  if (p < 1.0 || p > (double) n) { d2 = d3 = 0.0; return; }
  int m = static_cast<int>(p);
  m = MIN(m, n - 1);
  m = MAX(m, 1);
  p -= m;
  p = MIN(p, 1.0);
  const double *cc = c + 7 * (m - 1);
  d2 = (2.0 * cc[0] * p + cc[1]) * rd;
  d3 = 2.0 * cc[0] * rd * rd;
}


const double LGAUSS = 8.0;    // integration window +-L sigma; dropped tail moments < 1e-12 (Appendix C)
const int MAXSPEC = 16;       // bound on the species count: fixes the comm buffer size before init_style()

}    // namespace

/* ---------------------------------------------------------------------- */

PairAvgADP::PairAvgADP(LAMMPS *lmp) : Pair(lmp)
{
  restartinfo = 0;
  manybody_flag = 1;
  one_coeff = 1;
  single_enable = 0;
  unit_convert_flag = utils::NOCONVERT;
  centroidstressflag = CENTROID_NOTAVAIL;

  emb_mode = EMB_GAUSS;
  vcorr_flag = 1;
  fs_user = -1;
  fs = 0;
  nch = 1;
  nspec = nrho = nr = 0;
  angular = 1;
  drho = dr = rdrho = rdr = cut = cutforcesq = 0.0;
  nclass = 0;
  nmax = 0;
  // upper bound, needed by pair_style hybrid before init_style(): nch*(1+extra) + 9*nspec <= 11*nspec
  comm_forward = comm_reverse = 11 * MAXSPEC;
}

PairAvgADP::~PairAvgADP()
{
  if (copymode) return;
  if (allocated) {
    memory->destroy(setflag);
    memory->destroy(cutsq);
  }
}

/* ---------------------------------------------------------------------- */

void PairAvgADP::allocate()
{
  allocated = 1;
  int n = atom->ntypes;
  memory->create(setflag, n + 1, n + 1, "pair:setflag");
  memory->create(cutsq, n + 1, n + 1, "pair:cutsq");
  for (int i = 1; i <= n; i++)
    for (int j = i; j <= n; j++) setflag[i][j] = 0;
}

/* ---------------------------------------------------------------------- */

void PairAvgADP::settings(int narg, char **arg)
{
  const int fs_prev = fs_user;
  emb_mode = EMB_GAUSS;
  vcorr_flag = 1;
  fs_user = -1;
  int iarg = 0;
  while (iarg < narg) {
    if (strcmp(arg[iarg], "embedding") == 0) {
      if (iarg + 2 > narg) utils::missing_cmd_args(FLERR, "pair_style avg/adp embedding", error);
      if (strcmp(arg[iarg + 1], "meanfield") == 0) emb_mode = EMB_MEANFIELD;
      else if (strcmp(arg[iarg + 1], "gauss") == 0) emb_mode = EMB_GAUSS;
      else error->all(FLERR, "Unknown pair_style avg/adp embedding closure: {}", arg[iarg + 1]);
      iarg += 2;
    } else if (strcmp(arg[iarg], "vcorr") == 0) {
      if (iarg + 2 > narg) utils::missing_cmd_args(FLERR, "pair_style avg/adp vcorr", error);
      vcorr_flag = utils::logical(FLERR, arg[iarg + 1], false, lmp);
      iarg += 2;
    } else if (strcmp(arg[iarg], "fs") == 0) {
      if (iarg + 2 > narg) utils::missing_cmd_args(FLERR, "pair_style avg/adp fs", error);
      fs_user = utils::logical(FLERR, arg[iarg + 1], false, lmp);
      iarg += 2;
    } else {
      error->all(FLERR, "Unknown pair_style avg/adp keyword: {}", arg[iarg]);
    }
  }
  // the file format is fixed when the file is read: fs cannot change after pair_coeff
  if (nclass > 0 && fs_user != fs_prev)
    error->all(FLERR, "pair_style avg/adp fs must be set before pair_coeff");
  // tables depend on vcorr: rebuild if coefficients were already read
  if (nclass > 0) build_tables();
}

/* ----------------------------------------------------------------------
   pair_coeff * * file.adp.alloy tok1 ... tokN
------------------------------------------------------------------------- */

void PairAvgADP::coeff(int narg, char **arg)
{
  if (!allocated) allocate();
  const int ntypes = atom->ntypes;
  if (narg != 3 + ntypes)
    error->all(FLERR, "Incorrect args for pair_coeff avg/adp: expected * * file followed by one "
               "token per atom type ({} types)", ntypes);
  if (strcmp(arg[0], "*") != 0 || strcmp(arg[1], "*") != 0)
    error->all(FLERR, "pair_coeff avg/adp must use * *");

  read_file(arg[2]);

  // map types to site classes (identical occupation vectors share a class)
  pcls.clear();
  ctoken.clear();
  type2class.assign(ntypes + 1, -1);
  for (int i = 1; i <= ntypes; i++) {
    const std::string tok = arg[2 + i];
    if (tok == "NULL") error->all(FLERR, "pair_coeff avg/adp does not support NULL types");
    std::vector<double> p;
    parse_token(tok, p);
    int found = -1;
    for (int c = 0; c < (int) pcls.size(); c++) {
      bool same = true;
      for (int x = 0; x < nspec; x++)
        if (fabs(pcls[c][x] - p[x]) > 1e-14) same = false;
      if (same) { found = c; break; }
    }
    if (found < 0) {
      pcls.push_back(p);
      ctoken.push_back(tok);
      found = (int) pcls.size() - 1;
    }
    type2class[i] = found;
  }
  nclass = (int) pcls.size();
  active.assign(nclass, {});
  creal.assign(nclass, 0);
  for (int c = 0; c < nclass; c++) {
    int nz = 0;
    for (int x = 0; x < nspec; x++)
      if (pcls[c][x] > 0.0) { active[c].push_back(x); nz++; }
    creal[c] = (nz == 1 && pcls[c][active[c][0]] == 1.0) ? 1 : 0;
  }

  build_tables();

  // masses: composition-weighted for average sites (override with "mass" if desired)
  for (int i = 1; i <= ntypes; i++) {
    const auto &p = pcls[type2class[i]];
    double m = 0.0;
    for (int x = 0; x < nspec; x++) m += p[x] * elem_mass[x];
    atom->set_mass(FLERR, i, m);
  }

  for (int i = 1; i <= ntypes; i++)
    for (int j = i; j <= ntypes; j++) setflag[i][j] = 1;

  if (comm->me == 0) {
    std::string msg = fmt::format("avg/adp: {} species, {} site classes\n", nspec, nclass);
    for (int c = 0; c < nclass; c++) {
      msg += fmt::format("  class {} ({}{}):", c, creal[c] ? "real " : "average ", ctoken[c]);
      for (int x = 0; x < nspec; x++) msg += fmt::format(" {}={:.6g}", elem[x], pcls[c][x]);
      msg += "\n";
    }
    utils::logmesg(lmp, msg);
  }
}

/* ---------------------------------------------------------------------- */

void PairAvgADP::parse_token(const std::string &tok, std::vector<double> &p)
{
  p.assign(nspec, 0.0);
  auto find = [&](const std::string &name) {
    for (int x = 0; x < nspec; x++)
      if (elem[x] == name) return x;
    error->all(FLERR, "pair_coeff avg/adp: element '{}' not in potential file", name);
    return -1;
  };
  if (tok.find('=') == std::string::npos) {
    p[find(tok)] = 1.0;
    return;
  }
  for (const auto &part : Tokenizer(tok, ",").as_vector()) {
    auto eq = part.find('=');
    if (eq == std::string::npos)
      error->all(FLERR, "pair_coeff avg/adp: bad composition entry '{}' in '{}'", part, tok);
    const std::string name = utils::trim(part.substr(0, eq));
    const std::string val = utils::trim(part.substr(eq + 1));
    double v;
    auto slash = val.find('/');
    if (slash != std::string::npos)
      v = utils::numeric(FLERR, val.substr(0, slash), false, lmp) /
          utils::numeric(FLERR, val.substr(slash + 1), false, lmp);
    else
      v = utils::numeric(FLERR, val, false, lmp);
    if (v < 0.0) error->all(FLERR, "pair_coeff avg/adp: negative concentration in '{}'", tok);
    p[find(name)] += v;
  }
  double sum = 0.0;
  for (double v : p) sum += v;
  if (fabs(sum - 1.0) > 1e-8)
    error->all(FLERR, "pair_coeff avg/adp: concentrations in '{}' sum to {:.12g}, not 1", tok, sum);
  for (double &v : p) v /= sum;
}

/* ----------------------------------------------------------------------
   read multi-element ADP setfl on rank 0 and broadcast
------------------------------------------------------------------------- */

void PairAvgADP::read_file(const char *filename)
{
  int nel = 0;
  int eamfile = 0;
  if (comm->me == 0) {
    const std::string fname(filename);
    fs = (fs_user >= 0) ? fs_user
                        : (fname.size() >= 3 && fname.compare(fname.size() - 3, 3, ".fs") == 0 ? 1 : 0);
    PotentialFileReader reader(lmp, filename, "avg/adp");
    try {
      reader.skip_line();
      reader.skip_line();
      reader.skip_line();
      ValueTokenizer values = reader.next_values(1);
      nel = values.next_int();
      if ((int) values.count() != nel + 1)
        error->one(FLERR, "Incorrect element names in ADP potential file");
      elem.clear();
      for (int i = 0; i < nel; i++) elem.push_back(values.next_string());
      values = reader.next_values(5);
      nrho = values.next_int();
      drho = values.next_double();
      nr = values.next_int();
      dr = values.next_double();
      cut = values.next_double();
      if (nrho < 5 || nr < 5 || dr <= 0.0 || drho <= 0.0)
        error->one(FLERR, "Invalid ADP potential file grid");
      elem_mass.assign(nel, 0.0);
      rawF.assign((size_t) nel * nrho, 0.0);
      rawRho.assign((size_t) nel * nr, 0.0);
      rawRphi.assign((size_t) nel * nel * nr, 0.0);
      rawU.assign((size_t) nel * nel * nr, 0.0);
      rawW.assign((size_t) nel * nel * nr, 0.0);
      rawRhoFS.assign(fs ? (size_t) nel * nel * nr : 0, 0.0);
      for (int i = 0; i < nel; i++) {
        values = reader.next_values(2);
        values.next_int();
        elem_mass[i] = values.next_double();
        reader.next_dvector(&rawF[(size_t) i * nrho], nrho);
        if (fs) {
          // FS block of element i: densities produced by i at an atom of each species j
          for (int j = 0; j < nel; j++) reader.next_dvector(&rawRhoFS[((size_t) i * nel + j) * nr], nr);
          std::copy_n(&rawRhoFS[((size_t) i * nel + i) * nr], nr, &rawRho[(size_t) i * nr]);
        } else {
          reader.next_dvector(&rawRho[(size_t) i * nr], nr);
        }
      }
      // r*phi, then u and w blocks (ADP).  An eam/alloy setfl ends after the
      // r*phi blocks: EOF at the first u block means EAM (u = w = 0).
      bool first_u = true;
      if (fs) eamfile = 1;    // FS setfl: r*phi blocks only
      for (int i = 0; i < nel && fs; i++)
        for (int j = 0; j <= i; j++) {
          reader.next_dvector(&rawRphi[((size_t) i * nel + j) * nr], nr);
          if (i != j)
            std::copy_n(&rawRphi[((size_t) i * nel + j) * nr], nr, &rawRphi[((size_t) j * nel + i) * nr]);
        }
      for (auto *arr : {&rawRphi, &rawU, &rawW}) {
        if (fs) break;
        for (int i = 0; i < nel && !eamfile; i++)
          for (int j = 0; j <= i; j++) {
            if (arr == &rawU && first_u) {
              first_u = false;
              try {
                reader.next_dvector(&(*arr)[((size_t) i * nel + j) * nr], nr);
              } catch (EOFException &) {
                eamfile = 1;
                break;
              }
            } else {
              reader.next_dvector(&(*arr)[((size_t) i * nel + j) * nr], nr);
            }
            if (i != j)
              std::copy_n(&(*arr)[((size_t) i * nel + j) * nr], nr,
                          &(*arr)[((size_t) j * nel + i) * nr]);
          }
        if (eamfile) break;
      }
    } catch (TokenizerException &e) {
      error->one(FLERR, e.what());
    }
  }

  MPI_Bcast(&nel, 1, MPI_INT, 0, world);
  MPI_Bcast(&nrho, 1, MPI_INT, 0, world);
  MPI_Bcast(&nr, 1, MPI_INT, 0, world);
  MPI_Bcast(&drho, 1, MPI_DOUBLE, 0, world);
  MPI_Bcast(&dr, 1, MPI_DOUBLE, 0, world);
  MPI_Bcast(&cut, 1, MPI_DOUBLE, 0, world);
  MPI_Bcast(&fs, 1, MPI_INT, 0, world);
  nspec = nel;
  if (comm->me != 0) {
    elem.assign(nel, "");
    elem_mass.assign(nel, 0.0);
    rawF.assign((size_t) nel * nrho, 0.0);
    rawRho.assign((size_t) nel * nr, 0.0);
    rawRphi.assign((size_t) nel * nel * nr, 0.0);
    rawU.assign((size_t) nel * nel * nr, 0.0);
    rawW.assign((size_t) nel * nel * nr, 0.0);
    rawRhoFS.assign(fs ? (size_t) nel * nel * nr : 0, 0.0);
  }
  for (int i = 0; i < nel; i++) {
    int len = (comm->me == 0) ? (int) elem[i].size() + 1 : 0;
    MPI_Bcast(&len, 1, MPI_INT, 0, world);
    std::vector<char> buf(len);
    if (comm->me == 0) std::copy_n(elem[i].c_str(), len, buf.data());
    MPI_Bcast(buf.data(), len, MPI_CHAR, 0, world);
    elem[i] = buf.data();
  }
  MPI_Bcast(elem_mass.data(), nel, MPI_DOUBLE, 0, world);
  MPI_Bcast(rawF.data(), (int) rawF.size(), MPI_DOUBLE, 0, world);
  MPI_Bcast(rawRho.data(), (int) rawRho.size(), MPI_DOUBLE, 0, world);
  MPI_Bcast(rawRphi.data(), (int) rawRphi.size(), MPI_DOUBLE, 0, world);
  MPI_Bcast(rawU.data(), (int) rawU.size(), MPI_DOUBLE, 0, world);
  MPI_Bcast(rawW.data(), (int) rawW.size(), MPI_DOUBLE, 0, world);
  if (fs) MPI_Bcast(rawRhoFS.data(), (int) rawRhoFS.size(), MPI_DOUBLE, 0, world);
  MPI_Bcast(&eamfile, 1, MPI_INT, 0, world);
  angular = 0;
  for (double v : rawU) if (v != 0.0) angular = 1;
  for (double v : rawW) if (v != 0.0) angular = 1;
  if (comm->me == 0)
    utils::logmesg(lmp, "avg/adp: {} file '{}' with {} elements{}\n",
                   fs ? "EAM Finnis-Sinclair (eam/fs)" : (eamfile ? "EAM (setfl)" : "ADP"),
                   filename, nel, angular ? "" : " (no angular terms)");

  rdr = 1.0 / dr;
  rdrho = 1.0 / drho;
  cutforcesq = cut * cut;
}

/* ----------------------------------------------------------------------
   averaged per-class tables (see header comment)
------------------------------------------------------------------------- */

void PairAvgADP::make_spline(const double *f, int n, double delta, std::vector<double> &s)
{
  // identical arithmetic to PairADP::interpolate(), 0-based nodes
  s.assign((size_t) n * 7, 0.0);
  auto S = [&](int m, int k) -> double & { return s[(size_t) m * 7 + k]; };
  for (int m = 0; m < n; m++) S(m, 6) = f[m];
  S(0, 5) = S(1, 6) - S(0, 6);
  S(1, 5) = 0.5 * (S(2, 6) - S(0, 6));
  S(n - 2, 5) = 0.5 * (S(n - 1, 6) - S(n - 3, 6));
  S(n - 1, 5) = S(n - 1, 6) - S(n - 2, 6);
  for (int m = 2; m <= n - 3; m++)
    S(m, 5) = ((S(m - 2, 6) - S(m + 2, 6)) + 8.0 * (S(m + 1, 6) - S(m - 1, 6))) / 12.0;
  for (int m = 0; m <= n - 2; m++) {
    S(m, 4) = 3.0 * (S(m + 1, 6) - S(m, 6)) - 2.0 * S(m, 5) - S(m + 1, 5);
    S(m, 3) = S(m, 5) + S(m + 1, 5) - 2.0 * (S(m + 1, 6) - S(m, 6));
  }
  S(n - 1, 4) = 0.0;
  S(n - 1, 3) = 0.0;
  for (int m = 0; m < n; m++) {
    S(m, 2) = S(m, 5) / delta;
    S(m, 1) = 2.0 * S(m, 4) / delta;
    S(m, 0) = 3.0 * S(m, 3) / delta;
  }
}

void PairAvgADP::build_tables()
{
  const int T = nclass, Sp = nspec;
  auto RAW = [&](const std::vector<double> &a, int x, int y, int k) {
    return a[((size_t) x * Sp + y) * nr + k];
  };
  std::vector<double> tmp(std::max(nr, nrho));

  spl_rho.assign(T, {});
  spl_k2.assign(T, {});
  spl_F.assign(T, {});
  for (int t = 0; t < T; t++) {
    const auto &p = pcls[t];
    for (int k = 0; k < nr; k++) {
      double m1 = 0.0;
      for (int y = 0; y < Sp; y++) m1 += p[y] * rawRho[(size_t) y * nr + k];
      tmp[k] = m1;
    }
    make_spline(tmp.data(), nr, dr, spl_rho[t]);
    for (int k = 0; k < nr; k++) {
      double m1 = 0.0, m2 = 0.0;
      for (int y = 0; y < Sp; y++) {
        const double v = rawRho[(size_t) y * nr + k];
        m1 += p[y] * v;
        m2 += p[y] * v * v;
      }
      tmp[k] = m2 - m1 * m1;
    }
    make_spline(tmp.data(), nr, dr, spl_k2[t]);
    for (int k = 0; k < nrho; k++) {
      double m1 = 0.0;
      for (int x = 0; x < Sp; x++) m1 += p[x] * rawF[(size_t) x * nrho + k];
      tmp[k] = m1;
    }
    make_spline(tmp.data(), nrho, drho, spl_F[t]);
  }

  // jumps of F'' and F''' at the knots of each F spline (linear extension
  // outside the table), for the exact Gaussian closure:
  //   F(x) = P(x) + sum_k [J2_k (x-x_k)_+^2 / 2 + J3_k (x-x_k)_+^3 / 6]
  jumpF.assign(T, {});
  for (int t = 0; t < T; t++) make_jumps(spl_F[t], jumpF[t]);

  // channel tables u_{X,t}, w_{X,t} and fluctuation functions g_{X;t}
  std::vector<double> g((size_t) Sp * T * nr, 0.0);
  spl_u.assign((size_t) Sp * T, {});
  spl_w.assign((size_t) Sp * T, {});
  std::vector<double> tu(nr), tw(nr);
  for (int x = 0; x < Sp; x++)
    for (int t = 0; t < T; t++) {
      const auto &p = pcls[t];
      for (int k = 0; k < nr; k++) {
        double u1 = 0.0, u2 = 0.0, w1 = 0.0, w2 = 0.0;
        for (int y = 0; y < Sp; y++) {
          const double uv = RAW(rawU, x, y, k), wv = RAW(rawW, x, y, k);
          u1 += p[y] * uv;
          u2 += p[y] * uv * uv;
          w1 += p[y] * wv;
          w2 += p[y] * wv * wv;
        }
        tu[k] = u1;
        tw[k] = w1;
        const double r = k * dr, r2 = r * r;
        g[((size_t) x * T + t) * nr + k] = 0.5 * (u2 - u1 * u1) * r2 + (w2 - w1 * w1) * r2 * r2 / 3.0;
      }
      make_spline(tu.data(), nr, dr, spl_u[(size_t) x * T + t]);
      make_spline(tw.data(), nr, dr, spl_w[(size_t) x * T + t]);
    }

  // pair tables r*(phi_ab + v_ab)
  spl_z.assign((size_t) T * T, {});
  for (int a = 0; a < T; a++)
    for (int b = 0; b < T; b++) {
      for (int k = 0; k < nr; k++) {
        double z = 0.0;
        for (int x = 0; x < Sp; x++)
          for (int y = 0; y < Sp; y++) z += pcls[a][x] * pcls[b][y] * RAW(rawRphi, x, y, k);
        if (vcorr_flag) {
          double v = 0.0;
          for (int x = 0; x < Sp; x++)
            v += pcls[a][x] * g[((size_t) x * T + b) * nr + k] +
                 pcls[b][x] * g[((size_t) x * T + a) * nr + k];
          z += (k * dr) * v;
        }
        tmp[k] = z;
      }
      make_spline(tmp.data(), nr, dr, spl_z[(size_t) a * T + b]);
    }

  // Finnis-Sinclair: per-centre-species density channels and species F tables
  spl_rhoX.clear();
  spl_kX.clear();
  spl_Fs.clear();
  jumpFs.clear();
  if (fs) {
    spl_rhoX.assign((size_t) Sp * T, {});
    spl_kX.assign((size_t) Sp * T, {});
    std::vector<double> tk(nr);
    for (int x = 0; x < Sp; x++)
      for (int t = 0; t < T; t++) {
        for (int k = 0; k < nr; k++) {
          double m1 = 0.0, m2 = 0.0;
          for (int y = 0; y < Sp; y++) {
            const double v = rawRhoFS[((size_t) y * Sp + x) * nr + k];    // produced by y at x
            m1 += pcls[t][y] * v;
            m2 += pcls[t][y] * v * v;
          }
          tmp[k] = m1;
          tk[k] = m2 - m1 * m1;
        }
        make_spline(tmp.data(), nr, dr, spl_rhoX[(size_t) x * T + t]);
        make_spline(tk.data(), nr, dr, spl_kX[(size_t) x * T + t]);
      }
    spl_Fs.assign(Sp, {});
    jumpFs.assign(Sp, {});
    for (int x = 0; x < Sp; x++) {
      make_spline(&rawF[(size_t) x * nrho], nrho, drho, spl_Fs[x]);
      make_jumps(spl_Fs[x], jumpFs[x]);
    }
  }
}

/* ----------------------------------------------------------------------
   jumps of F'' and F''' at the knots of an F spline (linear extension
   outside the table), for the exact Gaussian closure:
     F(x) = P(x) + sum_k [J2_k (x-x_k)_+^2 / 2 + J3_k (x-x_k)_+^3 / 6]
------------------------------------------------------------------------- */

void PairAvgADP::make_jumps(const std::vector<double> &spl, std::vector<double> &Jv) const
{
  Jv.assign(2 * (size_t) nrho, 0.0);
  const double r2 = rdrho * rdrho, r3 = r2 * rdrho;
  const double *c = spl.data();
  auto d2l = [&](int m) { return (6.0 * c[7 * m + 3] + 2.0 * c[7 * m + 4]) * r2; };   // F'' at p=1
  auto d2r = [&](int m) { return 2.0 * c[7 * m + 4] * r2; };                          // F'' at p=0
  auto d3 = [&](int m) { return 6.0 * c[7 * m + 3] * r3; };
  double *J = Jv.data();
  J[0] = d2r(0);
  J[1] = d3(0);
  for (int k = 1; k <= nrho - 2; k++) {
    J[2 * k] = d2r(k) - d2l(k - 1);
    J[2 * k + 1] = d3(k) - d3(k - 1);
  }
  J[2 * (nrho - 1)] = -d2l(nrho - 2);
  J[2 * (nrho - 1) + 1] = -d3(nrho - 2);
}

/* ----------------------------------------------------------------------
   embedding closure: E = <F_t>, dE = dE/drb, dT = dE/dtau
------------------------------------------------------------------------- */

void PairAvgADP::embed(int t, double rb, double tau, double &E, double &dE, double &dT) const
{
  embed_tab(spl_F[t].data(), jumpF[t].data(), rb, tau, E, dE, dT);
}

void PairAvgADP::embed_tab(const double *c, const double *J, double rb, double tau, double &E, double &dE,
                           double &dT) const
{
  if (emb_mode == EMB_MEANFIELD || tau <= 0.0) {
    spl_eval(c, nrho, rdrho, rb, E, dE);
    if (emb_mode == EMB_MEANFIELD) {
      dT = 0.0;
    } else {
      // tau == 0: zero-variance limit of the Gaussian closure; tau < 0 (interpolation
      // undershoot of the variance table): the energy is F(rb), independent of tau
      double d2, d3;
      spl_eval23(c, nrho, rdrho, rb, d2, d3);
      dT = (tau < 0.0) ? 0.0 : 0.5 * d2;
    }
    return;
  }
  // Exact convolution of the C1 piecewise-cubic spline (linear extension
  // outside the table).  With P the polynomial of the piece at the lower
  // window edge and J2, J3 the jumps of F'' and F''' at the knots inside
  // the window (+-LGAUSS sigma):
  //   F(x) = P(x) + sum_k [J2_k (x-x_k)_+^2/2 + J3_k (x-x_k)_+^3/6]
  // and with t_k = (x_k - rb)/sigma, A_n(t) = E[(Z-t)_+^n]:
  //   E[F]    = E[P]      + sum_k J2 s^2/2 A2 + J3 s^3/6 A3
  //   dE/drb  = E[P']     + sum_k J2 s A1     + J3 s^2/2 A2
  //   dE/dtau = E[P'']/2  + sum_k J2/2 A0     + J3 s/2 A1
  // Knots beyond +LGAUSS sigma contribute < 1e-15 relative and are dropped.
  const double sig = sqrt(tau), isig = 1.0 / sig;
  const double xmax = (nrho - 1) * drho;
  const double xlo = rb - LGAUSS * sig, xhi = rb + LGAUSS * sig;
  double b0, b1, b2 = 0.0, b3 = 0.0;
  int k0;
  if (xlo < 0.0) {
    b0 = c[6] + c[2] * rb;    // left linear extension
    b1 = c[2] * sig;
    k0 = 0;
  } else if (xlo >= xmax) {
    const double *e = c + 7 * (nrho - 2);
    const double slope = e[0] + e[1] + e[2];
    b0 = c[7 * (nrho - 1) + 6] + slope * (rb - xmax);
    b1 = slope * sig;
    k0 = nrho;                // no knots in the window
  } else {
    int k = static_cast<int>(xlo * rdrho);
    if (k > nrho - 2) k = nrho - 2;
    const double *cc = c + 7 * k;
    const double a3 = cc[3], a2 = cc[4], a1 = cc[5], a0 = cc[6];
    const double al = (rb - k * drho) * rdrho, be = sig * rdrho;
    b0 = ((a3 * al + a2) * al + a1) * al + a0;
    b1 = be * ((3.0 * a3 * al + 2.0 * a2) * al + a1);
    b2 = be * be * (3.0 * a3 * al + a2);
    b3 = be * be * be * a3;
    k0 = k + 1;
  }
  int k1 = static_cast<int>(ceil(xhi * rdrho)) - 1;
  if (k1 > nrho - 1) k1 = nrho - 1;
  const double h = drho * isig;
  double S2 = 0.0, S3 = 0.0, D1 = 0.0, D2 = 0.0, T0 = 0.0, T1 = 0.0;
  // knots are equally spaced in t: phi_{k+1} = phi_k r_k, r_{k+1} = r_k q with
  // r_k = exp(-t_k h - h^2/2), q = exp(-h^2); re-seeded exactly every 16 knots
  static const double RSQ2PI = 0.39894228040143267794, RSQ2 = 0.70710678118654752440,
                      SQPI2 = 1.25331413731550025121;
  const double q = exp(-h * h);
  double tk = (k0 * drho - rb) * isig, phi = 0.0, r = 0.0;
  for (int k = k0; k <= k1; k++, tk += h) {
    if (((k - k0) & 15) == 0) {
      phi = RSQ2PI * exp(-0.5 * tk * tk);
      r = exp(-tk * h - 0.5 * h * h);
    } else {
      phi *= r;
      r *= q;
    }
    const double A0 = (tk >= 0.0) ? SQPI2 * MathSpecial::my_erfcx(tk * RSQ2) * phi
                                  : 1.0 - SQPI2 * MathSpecial::my_erfcx(-tk * RSQ2) * phi;
    const double tt = tk * tk;
    const double A1 = phi - tk * A0;
    const double A2 = (1.0 + tt) * A0 - tk * phi;
    const double A3 = (tt + 2.0) * phi - tk * (tt + 3.0) * A0;
    const double j2 = J[2 * k], j3 = J[2 * k + 1];
    S2 += j2 * A2;
    S3 += j3 * A3;
    D1 += j2 * A1;
    D2 += j3 * A2;
    T0 += j2 * A0;
    T1 += j3 * A1;
  }
  const double s2 = sig * sig;
  E = b0 + b2 + 0.5 * s2 * S2 + s2 * sig * S3 / 6.0;
  dE = (b1 + 3.0 * b3) * isig + sig * D1 + 0.5 * s2 * D2;
  dT = b2 * isig * isig + 0.5 * T0 + 0.5 * sig * T1;
}

/* ---------------------------------------------------------------------- */

void PairAvgADP::init_style()
{
  if (nclass == 0) error->all(FLERR, "pair_coeff for avg/adp has not been set");
  if (nspec > MAXSPEC) error->all(FLERR, "avg/adp supports at most {} species in the potential file", MAXSPEC);
  neighbor->add_request(this);
  const int extra = (emb_mode == EMB_MEANFIELD) ? 0 : 1;
  const int nang = angular ? 9 * nspec : 0;
  nch = fs ? nspec : 1;
  comm_forward = nch * (1 + extra) + nang;
  comm_reverse = nch * (1 + extra) + nang;
  nmax = 0;    // per-atom arrays are re-sized for the channel count
}

double PairAvgADP::init_one(int i, int j)
{
  if (setflag[i][j] == 0) error->all(FLERR, "All pair coeffs are not set");
  cutsq[i][j] = cutsq[j][i] = cutforcesq;
  return cut;
}

void PairAvgADP::grow_peratom()
{
  nmax = atom->nmax;
  rho_a.assign((size_t) nmax * nch, 0.0);
  tau_a.assign((size_t) nmax * nch, 0.0);
  fp_a.assign((size_t) nmax * nch, 0.0);
  gp_a.assign((size_t) nmax * nch, 0.0);
  mu_a.assign((size_t) nmax * nspec * 3, 0.0);
  lam_a.assign((size_t) nmax * nspec * 6, 0.0);
}

/* ---------------------------------------------------------------------- */

void PairAvgADP::compute(int eflag, int vflag)
{
  ev_init(eflag, vflag);
  if (atom->nmax > nmax) grow_peratom();
  if (fs) {
    compute_fs(eflag, vflag);
    return;
  }

  double **x = atom->x;
  double **f = atom->f;
  int *type = atom->type;
  const int nlocal = atom->nlocal;
  const int newton_pair = force->newton_pair;
  const int inum = list->inum;
  int *ilist = list->ilist;
  int *numneigh = list->numneigh;
  int **firstneigh = list->firstneigh;
  const int T = nclass, Sp = nspec;
  const bool use_tau = (emb_mode != EMB_MEANFIELD);

  const int nall = newton_pair ? nlocal + atom->nghost : nlocal;
  std::fill_n(rho_a.begin(), nall, 0.0);
  std::fill_n(tau_a.begin(), nall, 0.0);
  std::fill_n(mu_a.begin(), (size_t) nall * Sp * 3, 0.0);
  std::fill_n(lam_a.begin(), (size_t) nall * Sp * 6, 0.0);

  // ---------------- pass 1: rho, tau, mu, lambda
  for (int ii = 0; ii < inum; ii++) {
    const int i = ilist[ii];
    const int ti = type2class[type[i]];
    const double xi = x[i][0], yi = x[i][1], zi = x[i][2];
    int *jlist = firstneigh[i];
    const int jnum = numneigh[i];
    for (int jj = 0; jj < jnum; jj++) {
      const int j = jlist[jj] & NEIGHMASK;
      const double dx = xi - x[j][0], dy = yi - x[j][1], dz = zi - x[j][2];
      const double rsq = dx * dx + dy * dy + dz * dz;
      if (rsq >= cutforcesq) continue;
      const int tj = type2class[type[j]];
      const double r = sqrt(rsq);
      int ms;
      double ps;
      spl_index(nr, rdr, r, ms, ps);
      const bool jupd = newton_pair || j < nlocal;
      double v, d, v2;
      spl_at(spl_rho[tj].data(), ms, ps, v, d);
      rho_a[i] += v;
      if (jupd) {
        if (ti != tj) spl_at(spl_rho[ti].data(), ms, ps, v2, d);
        else v2 = v;
        rho_a[j] += v2;
      }
      if (use_tau) {
        if (!creal[tj]) {
          spl_at(spl_k2[tj].data(), ms, ps, v, d);
          tau_a[i] += v;
        }
        if (jupd && !creal[ti]) {
          if (ti != tj) spl_at(spl_k2[ti].data(), ms, ps, v, d);    // same table as above otherwise
          tau_a[j] += v;
        }
      }
      if (!angular) continue;
      const double xx = dx * dx, yy = dy * dy, zz = dz * dz;
      const double yz = dy * dz, xz = dx * dz, xy = dx * dy;
      for (int X : active[ti]) {
        double u, w;
        spl_at(spl_u[(size_t) X * T + tj].data(), ms, ps, u, d);
        spl_at(spl_w[(size_t) X * T + tj].data(), ms, ps, w, d);
        double *m = &mu_a[imu(i, X)], *l = &lam_a[ilam(i, X)];
        m[0] += u * dx; m[1] += u * dy; m[2] += u * dz;
        l[0] += w * xx; l[1] += w * yy; l[2] += w * zz;
        l[3] += w * yz; l[4] += w * xz; l[5] += w * xy;
        if (jupd && ti == tj) {
          double *mj = &mu_a[imu(j, X)], *lj = &lam_a[ilam(j, X)];
          mj[0] -= u * dx; mj[1] -= u * dy; mj[2] -= u * dz;
          lj[0] += w * xx; lj[1] += w * yy; lj[2] += w * zz;
          lj[3] += w * yz; lj[4] += w * xz; lj[5] += w * xy;
        }
      }
      if (jupd && ti != tj) {
        for (int X : active[tj]) {
          double u, w;
          spl_at(spl_u[(size_t) X * T + ti].data(), ms, ps, u, d);
          spl_at(spl_w[(size_t) X * T + ti].data(), ms, ps, w, d);
          double *mj = &mu_a[imu(j, X)], *lj = &lam_a[ilam(j, X)];
          mj[0] -= u * dx; mj[1] -= u * dy; mj[2] -= u * dz;
          lj[0] += w * xx; lj[1] += w * yy; lj[2] += w * zz;
          lj[3] += w * yz; lj[4] += w * xz; lj[5] += w * xy;
        }
      }
    }
  }

  if (newton_pair) comm->reverse_comm(this);

  // ---------------- per-atom energies, closure derivatives, weighted fields
  for (int ii = 0; ii < inum; ii++) {
    const int i = ilist[ii];
    const int t = type2class[type[i]];
    double E, dE, dT;
    embed(t, rho_a[i], use_tau ? tau_a[i] : 0.0, E, dE, dT);
    fp_a[i] = dE;
    gp_a[i] = dT;
    double phi = E;
    static const std::vector<int> none;
    const std::vector<int> &chans = angular ? active[t] : none;
    for (int X : chans) {
      const double p = pcls[t][X];
      double *m = &mu_a[imu(i, X)], *l = &lam_a[ilam(i, X)];
      if (eflag) {
        const double nu = l[0] + l[1] + l[2];
        phi += p * (0.5 * (m[0] * m[0] + m[1] * m[1] + m[2] * m[2]) +
                    0.5 * (l[0] * l[0] + l[1] * l[1] + l[2] * l[2]) +
                    (l[3] * l[3] + l[4] * l[4] + l[5] * l[5]) - nu * nu / 6.0);
      }
      for (int k = 0; k < 3; k++) m[k] *= p;
      for (int k = 0; k < 6; k++) l[k] *= p;
    }
    if (eflag) {
      if (eflag_global) eng_vdwl += phi;
      if (eflag_atom) eatom[i] += phi;
    }
  }

  comm->forward_comm(this);

  // ---------------- pass 2: forces
  for (int ii = 0; ii < inum; ii++) {
    const int i = ilist[ii];
    const int ti = type2class[type[i]];
    const double xi = x[i][0], yi = x[i][1], zi = x[i][2];
    int *jlist = firstneigh[i];
    const int jnum = numneigh[i];
    for (int jj = 0; jj < jnum; jj++) {
      const int j = jlist[jj] & NEIGHMASK;
      const double dx = xi - x[j][0], dy = yi - x[j][1], dz = zi - x[j][2];
      const double rsq = dx * dx + dy * dy + dz * dz;
      if (rsq >= cutforcesq) continue;
      const int tj = type2class[type[j]];
      const double r = sqrt(rsq);
      int ms;
      double ps;
      spl_index(nr, rdr, r, ms, ps);
      const double recip = 1.0 / r;
      double v, rhojp, rhoip;
      spl_at(spl_rho[tj].data(), ms, ps, v, rhojp);
      if (ti != tj) spl_at(spl_rho[ti].data(), ms, ps, v, rhoip);
      else rhoip = rhojp;
      double psip = fp_a[i] * rhojp + fp_a[j] * rhoip;
      if (use_tau) {
        double kd;
        if (!creal[tj]) { spl_at(spl_k2[tj].data(), ms, ps, v, kd); psip += gp_a[i] * kd; }
        if (!creal[ti]) {
          if (ti != tj) spl_at(spl_k2[ti].data(), ms, ps, v, kd);    // same table as above otherwise
          psip += gp_a[j] * kd;
        }
      }
      double z, zp;
      spl_at(spl_z[(size_t) ti * T + tj].data(), ms, ps, z, zp);
      const double phi = z * recip;
      psip += zp * recip - phi * recip;
      const double fpair = -psip * recip;

      double ax = 0.0, ay = 0.0, az = 0.0;
      if (!angular) {
        // EAM: central forces only
      } else if (ti == tj) {
        for (int X : active[ti]) {
          double u, up, w, wp;
          spl_at(spl_u[(size_t) X * T + tj].data(), ms, ps, u, up);
          spl_at(spl_w[(size_t) X * T + tj].data(), ms, ps, w, wp);
          const double *mi = &mu_a[imu(i, X)], *mj = &mu_a[imu(j, X)];
          const double *li = &lam_a[ilam(i, X)], *lj = &lam_a[ilam(j, X)];
          const double dmx = mi[0] - mj[0], dmy = mi[1] - mj[1], dmz = mi[2] - mj[2];
          const double trdm = dmx * dx + dmy * dy + dmz * dz;
          const double sxx = li[0] + lj[0], syy = li[1] + lj[1], szz = li[2] + lj[2];
          const double syz = li[3] + lj[3], sxz = li[4] + lj[4], sxy = li[5] + lj[5];
          const double trl = sxx * dx * dx + syy * dy * dy + szz * dz * dz +
                             2.0 * (sxy * dx * dy + sxz * dx * dz + syz * dy * dz);
          const double nu = sxx + syy + szz;
          const double cnu = nu * (wp * r + 2.0 * w) / 3.0;
          ax += dmx * u + trdm * up * dx * recip + 2.0 * w * (sxx * dx + sxy * dy + sxz * dz) +
                wp * dx * recip * trl - cnu * dx;
          ay += dmy * u + trdm * up * dy * recip + 2.0 * w * (sxy * dx + syy * dy + syz * dz) +
                wp * dy * recip * trl - cnu * dy;
          az += dmz * u + trdm * up * dz * recip + 2.0 * w * (sxz * dx + syz * dy + szz * dz) +
                wp * dz * recip * trl - cnu * dz;
        }
      } else {
        // centre-i half: tables (X, t_j), fields of i
        for (int X : active[ti]) {
          double u, up, w, wp;
          spl_at(spl_u[(size_t) X * T + tj].data(), ms, ps, u, up);
          spl_at(spl_w[(size_t) X * T + tj].data(), ms, ps, w, wp);
          const double *m = &mu_a[imu(i, X)], *l = &lam_a[ilam(i, X)];
          const double trm = m[0] * dx + m[1] * dy + m[2] * dz;
          const double trl = l[0] * dx * dx + l[1] * dy * dy + l[2] * dz * dz +
                             2.0 * (l[5] * dx * dy + l[4] * dx * dz + l[3] * dy * dz);
          const double cnu = (l[0] + l[1] + l[2]) * (wp * r + 2.0 * w) / 3.0;
          ax += m[0] * u + trm * up * dx * recip + 2.0 * w * (l[0] * dx + l[5] * dy + l[4] * dz) +
                wp * dx * recip * trl - cnu * dx;
          ay += m[1] * u + trm * up * dy * recip + 2.0 * w * (l[5] * dx + l[1] * dy + l[3] * dz) +
                wp * dy * recip * trl - cnu * dy;
          az += m[2] * u + trm * up * dz * recip + 2.0 * w * (l[4] * dx + l[3] * dy + l[2] * dz) +
                wp * dz * recip * trl - cnu * dz;
        }
        // centre-j half: tables (X, t_i), fields of j, bond vector -d
        for (int X : active[tj]) {
          double u, up, w, wp;
          spl_at(spl_u[(size_t) X * T + ti].data(), ms, ps, u, up);
          spl_at(spl_w[(size_t) X * T + ti].data(), ms, ps, w, wp);
          const double *m = &mu_a[imu(j, X)], *l = &lam_a[ilam(j, X)];
          const double trm = m[0] * dx + m[1] * dy + m[2] * dz;
          const double trl = l[0] * dx * dx + l[1] * dy * dy + l[2] * dz * dz +
                             2.0 * (l[5] * dx * dy + l[4] * dx * dz + l[3] * dy * dz);
          const double cnu = (l[0] + l[1] + l[2]) * (wp * r + 2.0 * w) / 3.0;
          ax += -m[0] * u - trm * up * dx * recip + 2.0 * w * (l[0] * dx + l[5] * dy + l[4] * dz) +
                wp * dx * recip * trl - cnu * dx;
          ay += -m[1] * u - trm * up * dy * recip + 2.0 * w * (l[5] * dx + l[1] * dy + l[3] * dz) +
                wp * dy * recip * trl - cnu * dy;
          az += -m[2] * u - trm * up * dz * recip + 2.0 * w * (l[4] * dx + l[3] * dy + l[2] * dz) +
                wp * dz * recip * trl - cnu * dz;
        }
      }

      const double fx = dx * fpair - ax;
      const double fy = dy * fpair - ay;
      const double fz = dz * fpair - az;
      f[i][0] += fx;
      f[i][1] += fy;
      f[i][2] += fz;
      if (newton_pair || j < nlocal) {
        f[j][0] -= fx;
        f[j][1] -= fy;
        f[j][2] -= fz;
      }
      if (evflag) ev_tally_xyz(i, j, nlocal, newton_pair, eflag ? phi : 0.0, 0.0, fx, fy, fz,
                               dx, dy, dz);
    }
  }

  if (vflag_fdotr) virial_fdotr_compute();
}

/* ----------------------------------------------------------------------
   Finnis-Sinclair EAM: one density channel per centre species X
     rb_i^X  = sum_j rho_{X,t_j}(r_ij),  tau_i^X = sum_j k_{X,t_j}(r_ij)
     E_emb,i = sum_X p_{t_i X} <F_X(rho_i^X)>
   fp_a, gp_a hold p_X dE/drb and p_X dE/dtau per channel.
------------------------------------------------------------------------- */

void PairAvgADP::compute_fs(int eflag, int /*vflag*/)
{
  double **x = atom->x;
  double **f = atom->f;
  int *type = atom->type;
  const int nlocal = atom->nlocal;
  const int newton_pair = force->newton_pair;
  const int inum = list->inum;
  int *ilist = list->ilist;
  int *numneigh = list->numneigh;
  int **firstneigh = list->firstneigh;
  const int T = nclass, S = nspec;
  const bool use_tau = (emb_mode != EMB_MEANFIELD);

  const int nall = newton_pair ? nlocal + atom->nghost : nlocal;
  std::fill_n(rho_a.begin(), (size_t) nall * S, 0.0);
  std::fill_n(tau_a.begin(), (size_t) nall * S, 0.0);

  // ---------------- pass 1: density channels
  for (int ii = 0; ii < inum; ii++) {
    const int i = ilist[ii];
    const int ti = type2class[type[i]];
    const double xi = x[i][0], yi = x[i][1], zi = x[i][2];
    int *jlist = firstneigh[i];
    const int jnum = numneigh[i];
    for (int jj = 0; jj < jnum; jj++) {
      const int j = jlist[jj] & NEIGHMASK;
      const double dx = xi - x[j][0], dy = yi - x[j][1], dz = zi - x[j][2];
      const double rsq = dx * dx + dy * dy + dz * dz;
      if (rsq >= cutforcesq) continue;
      const int tj = type2class[type[j]];
      const double r = sqrt(rsq);
      int ms;
      double ps;
      spl_index(nr, rdr, r, ms, ps);
      const bool jupd = newton_pair || j < nlocal;
      const bool same = (ti == tj);    // same class: one lookup per channel serves both atoms
      double v, d;
      for (int X : active[ti]) {
        spl_at(spl_rhoX[(size_t) X * T + tj].data(), ms, ps, v, d);
        rho_a[(size_t) i * S + X] += v;
        if (jupd && same) rho_a[(size_t) j * S + X] += v;
        if (use_tau && !creal[tj]) {
          spl_at(spl_kX[(size_t) X * T + tj].data(), ms, ps, v, d);
          tau_a[(size_t) i * S + X] += v;
          if (jupd && same) tau_a[(size_t) j * S + X] += v;
        }
      }
      if (jupd && !same) {
        for (int X : active[tj]) {
          spl_at(spl_rhoX[(size_t) X * T + ti].data(), ms, ps, v, d);
          rho_a[(size_t) j * S + X] += v;
          if (use_tau && !creal[ti]) {
            spl_at(spl_kX[(size_t) X * T + ti].data(), ms, ps, v, d);
            tau_a[(size_t) j * S + X] += v;
          }
        }
      }
    }
  }

  if (newton_pair) comm->reverse_comm(this);

  // ---------------- embedding energies and weighted derivatives
  for (int ii = 0; ii < inum; ii++) {
    const int i = ilist[ii];
    const int t = type2class[type[i]];
    double phi = 0.0;
    for (int X = 0; X < S; X++) {
      fp_a[(size_t) i * S + X] = 0.0;
      gp_a[(size_t) i * S + X] = 0.0;
    }
    for (int X : active[t]) {
      const double p = pcls[t][X];
      double E, dE, dT;
      embed_tab(spl_Fs[X].data(), jumpFs[X].data(), rho_a[(size_t) i * S + X],
                use_tau ? tau_a[(size_t) i * S + X] : 0.0, E, dE, dT);
      phi += p * E;
      fp_a[(size_t) i * S + X] = p * dE;
      gp_a[(size_t) i * S + X] = p * dT;
    }
    if (eflag) {
      if (eflag_global) eng_vdwl += phi;
      if (eflag_atom) eatom[i] += phi;
    }
  }

  comm->forward_comm(this);

  // ---------------- pass 2: central forces
  for (int ii = 0; ii < inum; ii++) {
    const int i = ilist[ii];
    const int ti = type2class[type[i]];
    const double xi = x[i][0], yi = x[i][1], zi = x[i][2];
    int *jlist = firstneigh[i];
    const int jnum = numneigh[i];
    for (int jj = 0; jj < jnum; jj++) {
      const int j = jlist[jj] & NEIGHMASK;
      const double dx = xi - x[j][0], dy = yi - x[j][1], dz = zi - x[j][2];
      const double rsq = dx * dx + dy * dy + dz * dz;
      if (rsq >= cutforcesq) continue;
      const int tj = type2class[type[j]];
      const double r = sqrt(rsq);
      int ms;
      double ps;
      spl_index(nr, rdr, r, ms, ps);
      const double recip = 1.0 / r;
      double v, dv, psip = 0.0;
      double drho[MAXSPEC], dk[MAXSPEC];    // same-class pairs: derivatives reused for atom j
      for (int X : active[ti]) {
        spl_at(spl_rhoX[(size_t) X * T + tj].data(), ms, ps, v, dv);
        drho[X] = dv;
        psip += fp_a[(size_t) i * S + X] * dv;
        if (use_tau && !creal[tj]) {
          spl_at(spl_kX[(size_t) X * T + tj].data(), ms, ps, v, dv);
          dk[X] = dv;
          psip += gp_a[(size_t) i * S + X] * dv;
        }
      }
      if (ti == tj) {
        for (int X : active[tj]) {
          psip += fp_a[(size_t) j * S + X] * drho[X];
          if (use_tau && !creal[ti]) psip += gp_a[(size_t) j * S + X] * dk[X];
        }
      } else {
        for (int X : active[tj]) {
          spl_at(spl_rhoX[(size_t) X * T + ti].data(), ms, ps, v, dv);
          psip += fp_a[(size_t) j * S + X] * dv;
          if (use_tau && !creal[ti]) {
            spl_at(spl_kX[(size_t) X * T + ti].data(), ms, ps, v, dv);
            psip += gp_a[(size_t) j * S + X] * dv;
          }
        }
      }
      double z, zp;
      spl_at(spl_z[(size_t) ti * T + tj].data(), ms, ps, z, zp);
      const double phi = z * recip;
      psip += zp * recip - phi * recip;
      const double fpair = -psip * recip;
      f[i][0] += dx * fpair;
      f[i][1] += dy * fpair;
      f[i][2] += dz * fpair;
      if (newton_pair || j < nlocal) {
        f[j][0] -= dx * fpair;
        f[j][1] -= dy * fpair;
        f[j][2] -= dz * fpair;
      }
      if (evflag) ev_tally(i, j, nlocal, newton_pair, eflag ? phi : 0.0, 0.0, fpair, dx, dy, dz);
    }
  }

  if (vflag_fdotr) virial_fdotr_compute();
}

/* ---------------------------------------------------------------------- */

int PairAvgADP::pack_forward_comm(int n, int *list, double *buf, int, int *)
{
  const bool use_tau = (emb_mode != EMB_MEANFIELD);
  int m = 0;
  for (int k = 0; k < n; k++) {
    const int j = list[k];
    for (int c = 0; c < nch; c++) buf[m++] = fp_a[(size_t) j * nch + c];
    if (use_tau)
      for (int c = 0; c < nch; c++) buf[m++] = gp_a[(size_t) j * nch + c];
    if (!angular) continue;
    for (int c = 0; c < 3 * nspec; c++) buf[m++] = mu_a[(size_t) j * nspec * 3 + c];
    for (int c = 0; c < 6 * nspec; c++) buf[m++] = lam_a[(size_t) j * nspec * 6 + c];
  }
  return m;
}

void PairAvgADP::unpack_forward_comm(int n, int first, double *buf)
{
  const bool use_tau = (emb_mode != EMB_MEANFIELD);
  int m = 0;
  for (int i = first; i < first + n; i++) {
    for (int c = 0; c < nch; c++) fp_a[(size_t) i * nch + c] = buf[m++];
    if (use_tau)
      for (int c = 0; c < nch; c++) gp_a[(size_t) i * nch + c] = buf[m++];
    if (!angular) continue;
    for (int c = 0; c < 3 * nspec; c++) mu_a[(size_t) i * nspec * 3 + c] = buf[m++];
    for (int c = 0; c < 6 * nspec; c++) lam_a[(size_t) i * nspec * 6 + c] = buf[m++];
  }
}

int PairAvgADP::pack_reverse_comm(int n, int first, double *buf)
{
  const bool use_tau = (emb_mode != EMB_MEANFIELD);
  int m = 0;
  for (int i = first; i < first + n; i++) {
    for (int c = 0; c < nch; c++) buf[m++] = rho_a[(size_t) i * nch + c];
    if (use_tau)
      for (int c = 0; c < nch; c++) buf[m++] = tau_a[(size_t) i * nch + c];
    if (!angular) continue;
    for (int c = 0; c < 3 * nspec; c++) buf[m++] = mu_a[(size_t) i * nspec * 3 + c];
    for (int c = 0; c < 6 * nspec; c++) buf[m++] = lam_a[(size_t) i * nspec * 6 + c];
  }
  return m;
}

void PairAvgADP::unpack_reverse_comm(int n, int *list, double *buf)
{
  const bool use_tau = (emb_mode != EMB_MEANFIELD);
  int m = 0;
  for (int k = 0; k < n; k++) {
    const int j = list[k];
    for (int c = 0; c < nch; c++) rho_a[(size_t) j * nch + c] += buf[m++];
    if (use_tau)
      for (int c = 0; c < nch; c++) tau_a[(size_t) j * nch + c] += buf[m++];
    if (!angular) continue;
    for (int c = 0; c < 3 * nspec; c++) mu_a[(size_t) j * nspec * 3 + c] += buf[m++];
    for (int c = 0; c < 6 * nspec; c++) lam_a[(size_t) j * nspec * 6 + c] += buf[m++];
  }
}

double PairAvgADP::memory_usage()
{
  double bytes = Pair::memory_usage();
  bytes += (double) nmax * (4 * nch + 9 * nspec) * sizeof(double);
  size_t ntab = 0;
  for (auto *v : {&spl_rho, &spl_k2, &spl_F, &spl_z, &spl_u, &spl_w, &spl_rhoX, &spl_kX, &spl_Fs})
    for (const auto &s : *v) ntab += s.size();
  bytes += (double) ntab * sizeof(double);
  return bytes;
}
