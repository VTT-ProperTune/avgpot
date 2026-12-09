#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-2.0-only
# Copyright (C) 2026 VTT Technical Research Centre of Finland Ltd. (GNU GPL version 2, see LICENSE)
"""Mean-field average atom (A-atom) of an EAM alloy potential, for stock LAMMPS.

Writes an eam/alloy file whose first element "A" is the average atom of Varvenne et al. [Acta Mater. 118, 164
(2016)] for the given composition, followed by the real elements of the input file:

    F_A    = sum_X c_X F_X          rho_A  = sum_X c_X rho_X
    phi_AA = sum_XY c_X c_Y phi_XY  phi_AX = sum_Y c_Y phi_XY   (A-atom with a real atom X)

so that a host of A atoms with embedded real solutes runs with the stock pair style:

    pair_style eam/alloy
    pair_coeff * * NiCu_A.eam.alloy A Ni Cu

The result is identical to pair_style avg/adp with "embedding meanfield".  The mean-field embedding evaluates F at
the mean site density; where the curvature of the embedding functions has structure on the scale of the spread of
site densities, its bulk modulus can be wrong (see the paper).  pair_style avg/adp with Gaussian-averaged embedding
(the default) is much less sensitive to this and also handles ADP and Finnis-Sinclair files.

    python make_aatom.py input.eam.alloy Ni=0.5,Cu=0.5 output.eam.alloy

Requires numpy.  Only eam/alloy (setfl) input files are supported.
"""
import argparse
import sys
from fractions import Fraction
from pathlib import Path

import numpy as np


def read_eam_alloy(path):
    lines = Path(path).read_text().splitlines()
    head = lines[3].split()
    ne, names = int(head[0]), head[1:]
    if len(names) != ne:
        sys.exit(f"{path}: line 4 lists {len(names)} element names for {ne} elements")
    g = lines[4].split()
    nrho, drho, nr, dr, cut = int(g[0]), float(g[1]), int(g[2]), float(g[3]), float(g[4])
    tok = " ".join(lines[5:]).split()
    pos, F, rho, elem = 0, [], [], []
    for _ in range(ne):
        elem.append(tok[pos:pos + 4])
        pos += 4
        F.append(np.array(tok[pos:pos + nrho], float))
        pos += nrho
        rho.append(np.array(tok[pos:pos + nr], float))
        pos += nr
    rphi = np.zeros((ne, ne, nr))
    for i in range(ne):
        for j in range(i + 1):
            rphi[i, j] = rphi[j, i] = np.array(tok[pos:pos + nr], float)
            pos += nr
    if pos != len(tok):
        sys.exit(f"{path}: {len(tok) - pos} numbers left over; this is not an eam/alloy file "
                 "(ADP and Finnis-Sinclair files are supported by pair_style avg/adp, not by this tool)")
    return dict(names=names, nrho=nrho, drho=drho, nr=nr, dr=dr, cut=cut, F=np.array(F), rho=np.array(rho),
                rphi=rphi, elem=elem)


def parse_composition(text, names):
    c = np.zeros(len(names))
    for part in text.split(","):
        el, val = part.split("=")
        if el.strip() not in names:
            sys.exit(f"element {el.strip()} is not in the potential file ({' '.join(names)})")
        c[names.index(el.strip())] += float(Fraction(val.strip()))
    if np.any(c < 0) or abs(c.sum() - 1.0) > 1e-8:
        sys.exit(f"composition {text} must be non-negative and sum to 1")
    return c


def write_aatom(s, c, path, name="A"):
    ne = len(s["names"])
    F = np.vstack([c @ s["F"], s["F"]])
    rho = np.vstack([c @ s["rho"], s["rho"]])
    rphi = np.zeros((ne + 1, ne + 1, s["nr"]))
    rphi[1:, 1:] = s["rphi"]
    rphi[0, 0] = np.einsum("x,y,xyr->r", c, c, s["rphi"])
    rphi[0, 1:] = rphi[1:, 0] = np.einsum("y,xyr->xr", c, s["rphi"])
    mass = sum(ci * float(e[1]) for ci, e in zip(c, s["elem"]))
    a0 = sum(ci * float(e[2]) for ci, e in zip(c, s["elem"]))
    heads = [["0", f"{mass:.10g}", f"{a0:.10g}", s["elem"][0][3]]] + s["elem"]

    def block(arr):
        return "\n".join(" ".join(f"{v:.16e}" for v in arr[k:k + 5]) for k in range(0, len(arr), 5))
    comp = ",".join(f"{n}={ci:g}" for n, ci in zip(s["names"], c) if ci > 0)
    out = [f"Mean-field average atom {name} ({comp}) with the real elements", "written by make_aatom.py", "",
           f"{ne + 1} {name} " + " ".join(s["names"]),
           f"{s['nrho']} {s['drho']:.16e} {s['nr']} {s['dr']:.16e} {s['cut']:.16e}"]
    for e in range(ne + 1):
        out += [" ".join(heads[e]), block(F[e]), block(rho[e])]
    for i in range(ne + 1):
        for j in range(i + 1):
            out.append(block(rphi[i, j]))
    Path(path).write_text("\n".join(out) + "\n")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("input", help="eam/alloy (setfl) potential file")
    ap.add_argument("composition", help="e.g. Ni=0.5,Cu=0.5 or W=1/3,Mo=1/3,Nb=1/3")
    ap.add_argument("output", help="eam/alloy file with the A-atom and the real elements")
    ap.add_argument("--name", default="A", help="element name of the average atom (default A)")
    a = ap.parse_args()
    s = read_eam_alloy(a.input)
    if a.name in s["names"]:
        sys.exit(f"--name {a.name} clashes with an element of the file")
    c = parse_composition(a.composition, s["names"])
    write_aatom(s, c, a.output, a.name)
    print(f"wrote {a.output}: elements {a.name} " + " ".join(s["names"]) +
          f"\n  pair_style eam/alloy\n  pair_coeff * * {a.output} {a.name} " + " ".join(s["names"]))


if __name__ == "__main__":
    main()
