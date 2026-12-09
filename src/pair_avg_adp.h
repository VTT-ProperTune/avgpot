/* -*- c++ -*- ----------------------------------------------------------
   pair_style avg/adp for LAMMPS (https://www.lammps.org/)
   Copyright (C) 2026 VTT Technical Research Centre of Finland Ltd.
   SPDX-License-Identifier: GPL-2.0-only (GNU GPL version 2, see LICENSE)
------------------------------------------------------------------------- */

/* ----------------------------------------------------------------------
   pair_style avg/adp : configurationally averaged ADP for random alloys,
   with real atoms and average-host sites mixed freely.

     pair_style avg/adp [embedding gauss|meanfield] [vcorr yes|no] [fs yes|no]
     pair_coeff * * file tok1 ... tokN      (one token per atom type)

   file: ADP setfl (adp), EAM setfl (eam/alloy) or Finnis-Sinclair setfl
   (eam/fs; detected from a ".fs" file name, or forced with "fs yes").

   tok = element name (real atom, e.g. Mo) or composition of an average
   site, e.g. W=1/3,Mo=1/3,Nb=1/3.
------------------------------------------------------------------------- */

#ifdef PAIR_CLASS
// clang-format off
PairStyle(avg/adp,PairAvgADP);
// clang-format on
#else

#ifndef LMP_PAIR_AVG_ADP_H
#define LMP_PAIR_AVG_ADP_H

#include "pair.h"

#include <string>
#include <vector>

namespace LAMMPS_NS {

class PairAvgADP : public Pair {
 public:
  PairAvgADP(class LAMMPS *);
  ~PairAvgADP() override;

  void compute(int, int) override;
  void settings(int, char **) override;
  void coeff(int, char **) override;
  void init_style() override;
  double init_one(int, int) override;

  int pack_forward_comm(int, int *, double *, int, int *) override;
  void unpack_forward_comm(int, int, double *) override;
  int pack_reverse_comm(int, int, double *) override;
  void unpack_reverse_comm(int, int *, double *) override;
  double memory_usage() override;

  enum { EMB_MEANFIELD = 0, EMB_GAUSS = 1 };

 protected:
  // ---- settings
  int emb_mode;      // embedding closure
  int vcorr_flag;    // include the occupation-fluctuation pair term
  int fs_user;       // -1: detect Finnis-Sinclair format from the file name; 0/1: forced

  // ---- raw setfl data (flattened, 0-based grids)
  int nspec, nrho, nr;
  int angular;       // 0 for EAM setfl files (no u, w blocks or all zero)
  int fs;            // Finnis-Sinclair: density depends on the centre species
  int nch;           // density channels per atom: 1 (setfl) or nspec (FS)
  double drho, dr, rdrho, rdr, cut, cutforcesq;
  std::vector<std::string> elem;
  std::vector<double> elem_mass;
  std::vector<double> rawF;     // [X][nrho]
  std::vector<double> rawRho;   // [X][nr]
  std::vector<double> rawRhoFS; // FS only: [Y][X][nr], density produced by Y at an X atom
  std::vector<double> rawRphi;  // [X][Y][nr]
  std::vector<double> rawU, rawW;

  // ---- site classes (one per distinct atom-type token)
  int nclass;
  std::vector<std::vector<double>> pcls;    // occupation vector per class
  std::vector<std::vector<int>> active;     // species with p > 0 (angular channels)
  std::vector<int> creal;                   // 1 if the class is a single real species
  std::vector<std::string> ctoken;
  std::vector<int> type2class;

  // ---- spline tables, 7 coefficients per node
  std::vector<std::vector<double>> spl_rho, spl_k2, spl_F;  // [class]
  std::vector<std::vector<double>> jumpF;  // [class][2*knot]: jumps of F'' and F''' (exact gauss)
  std::vector<std::vector<double>> spl_z;                   // [a*nclass+b] r*(phi+v)
  std::vector<std::vector<double>> spl_u, spl_w;            // [X*nclass+t]
  std::vector<std::vector<double>> spl_rhoX, spl_kX;        // FS: [X*nclass+t] density/variance at centre X
  std::vector<std::vector<double>> spl_Fs, jumpFs;          // FS: per-species F_X and its jumps

  // ---- per-atom fields
  int nmax;
  std::vector<double> rho_a, tau_a, fp_a, gp_a, mu_a, lam_a;   // rho..gp: nch channels per atom

  void allocate();
  void read_file(const char *);
  void parse_token(const std::string &, std::vector<double> &);
  void build_tables();
  void embed(int, double, double, double &, double &, double &) const;
  void embed_tab(const double *, const double *, double, double, double &, double &, double &) const;
  void make_jumps(const std::vector<double> &, std::vector<double> &) const;
  void compute_fs(int, int);
  void grow_peratom();
  static void make_spline(const double *, int, double, std::vector<double> &);

  inline int imu(int i, int x) const { return (i * nspec + x) * 3; }
  inline int ilam(int i, int x) const { return (i * nspec + x) * 6; }
};

}    // namespace LAMMPS_NS

#endif
#endif
