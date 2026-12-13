#!/usr/bin/env python3
"""Draw the box diagram of the multi-band AGN model: ``docs/_static/agn_multiband_diagram.svg``.

One population of black holes feeds two accretion modes; the radiative mode gives the X-ray,
ultraviolet and optical, mid-infrared and radio-core emission, the jet mode the jets; the
mean accretion history integrates both modes' mean powers into the energy budget of the gas.

    python docs/tools/agn_multiband_diagram.py
"""
from __future__ import annotations

from pathlib import Path
from xml.sax.saxutils import escape

OUT = Path(__file__).resolve().parents[1] / "_static" / "agn_multiband_diagram.svg"
W, H = 1300, 1010
DX = 40   # left margin for the dashed routes
INK, MUTED, RULE, PAPER = "#1d232b", "#55606c", "#9aa4ae", "#ffffff"
COL = {"shared": ("#eef1f4", "#55606c"), "history": ("#fbefe3", "#b35c11"),
       "rad": ("#e6f0fa", "#1f63a8"), "jet": ("#f6e8ef", "#9b2f63"), "out": ("#e8f4ee", "#2a7a51")}

parts: list[str] = []


def box(x, y, w, h, title, lines, kind, code=None):
    fill, edge = COL[kind]
    parts.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="7" fill="{fill}" '
                 f'stroke="{edge}" stroke-width="1.6"/>')
    parts.append(f'<text x="{x + 10}" y="{y + 21}" font-size="14.5" font-weight="600" '
                 f'fill="{edge}">{escape(title)}</text>')
    if code:
        parts.append(f'<text x="{x + w - 10}" y="{y + 21}" font-size="11.5" text-anchor="end" '
                     f'font-family="DejaVu Sans Mono, monospace" fill="{MUTED}">{escape(code)}</text>')
    for i, ln in enumerate(lines):
        parts.append(f'<text x="{x + 10}" y="{y + 41 + 17 * i}" font-size="12.5" '
                     f'fill="{INK}">{escape(ln)}</text>')
    return (x, y, w, h)


def arrow(x1, y1, x2, y2, color=RULE, label=None, dash=False, lx=None, ly=None):
    d = ' stroke-dasharray="6 4"' if dash else ""
    parts.append(f'<line x1="{x1}" y1="{y1}" x2="{x2}" y2="{y2}" stroke="{color}" '
                 f'stroke-width="1.8" marker-end="url(#a_{color[1:]})"{d}/>')
    if label:
        parts.append(f'<text x="{lx if lx is not None else (x1 + x2) / 2 + 6}" '
                     f'y="{ly if ly is not None else (y1 + y2) / 2}" font-size="11.5" '
                     f'font-style="italic" fill="{color}">{escape(label)}</text>')


def bottom(b):
    return b[0] + b[2] / 2, b[1] + b[3]


def top(b):
    return b[0] + b[2] / 2, b[1]


# -- shared chain ------------------------------------------------------------------------
halo = box(360, 18, 520, 62, "Halo field (layer 2)", ["dn/dM(M_h, z), b(M_h), concentration, satellite profile u_s(k|M_h)"],
           "shared")
gal = box(300, 104, 640, 80, "Galaxy sector (layer 3)",
          ["centrals: M*_c(M_h) with scatter; satellites: dN_sat/dlg M*(M*|M_h)",
           "quenched fractions f_q^c(M_h), f_q^s(M_h) (Zu & Mandelbaum 2016)  [stage 9]"], "shared", "galaxies")
bh = box(360, 208, 520, 62, "Black holes: one population for every band",
         ["<log M_BH> = mu_BH + alpha_BH (lg M* - 11), scatter sigma_BH"], "shared", "AgnSector")
arrow(*bottom(halo), *top(gal))
arrow(*bottom(gal), *top(bh))

# -- the two accretion modes ----------------------------------------------------------------
rad = box(330, 316, 470, 132, "Radiative mode (Eddington ratio lambda)",
          ["xi(lambda / lambda*), lambda*(M*, z): break evolving with z",
           "active fraction f_ERDF(M*) x host term A_q(f_q)  [stage 9]",
           "satellites: f_duty_sat x S(M_h; gamma_sat, pivot)  [stage 9]",
           "L_bol = lambda L_Edd,  L_Edd = 1.26e38 M_BH/M_sun erg/s",
           "obscured fraction f_obs(L_X, z, M_h): one covering factor"], "rad", "AgnParams")
jet = box(840, 316, 380, 132, "Jet mode (lambda_j)",
          ["f_RL(M*, z) radio-loud duty cycle",
           "x host term A_sf(f_q), central boost B(M_h; kappa_RL)",
           "satellites: f_sat_rl x S(M_h; gamma_sat_rl)  [stage 9]",
           "xi_j(lambda_j / lambda_j*),  P_jet = lambda_j L_Edd"], "jet", "RadioParams")
arrow(560, 270, 565, 316)
arrow(760, 270, 1000, 316)

# -- emission branches ------------------------------------------------------------------------
y_e = 492
xr = box(20, y_e, 290, 112, "X-ray",
         ["L_X = L_bol / K_X(L_bol)  (Duras+20)", "absorbed by N_H: three classes",
          "XLF, X-ray selections"], "rad", "agn")
op = box(320, y_e, 300, 112, "UV, optical, [O III]",
         ["Shen+20 corrections, Richards+06 SED", "type 1 = 1 - f_obs; [O III] = L_bol / 3500",
          "host dilution (r band)"], "rad", "agn_optical")
ir = box(630, y_e, 290, 112, "Mid-infrared (torus)",
         ["L_torus = R_v(f_obs) L_bol (Stalevski+16)", "nu L_nu(6 um) = f_6 L_torus",
          "WISE colour with host stars and dust"], "rad", "agn_ir")
rd = box(930, y_e, 290, 112, "Radio, 150 MHz",
         ["jets: inverted cavity relation", "  (Cavagnolo+10); cores: fundamental",
          "  plane on L_X, M_BH; SF: Smith+21"], "jet", "agn_radio")
for b in (xr, op, ir):
    arrow(565, 448, b[0] + b[2] / 2, y_e, COL["rad"][1])
arrow(1030, 448, 1075, y_e, COL["jet"][1])
arrow(800, 430, 990, y_e, COL["rad"][1], dash=True, label="cores", lx=905, ly=470)

# -- observables of the emission ---------------------------------------------------------------
lay4 = box(20, 650, 1200, 62, "Layer 4: each selection's N_c(M_h) and N_s(M_h)",
           ["number density, effective bias, P(k): auto- and cross-spectra, w_p(r_p), w(theta), luminosity functions"],
           "out", "spectra")
for b in (xr, op, ir, rd):
    arrow(b[0] + b[2] / 2, y_e + 112, b[0] + b[2] / 2, 650, COL["out"][1])

# -- accretion history and energy ------------------------------------------------------------
hist = box(20, 760, 400, 112, "Accretion history (mean of the central)",
           ["DiffmahPop M(z'|M_0, z_obs) (Hearin+21)",
            "<L_bol>(M(z'), z') of the radiative mode",
            "<P_jet>(M(z'), z') of the jet mode",
            "E_c = int P_c(t) M_0 v_0^2 / (M(t) v^2(t)) dt"], "history", "history")
bud = box(450, 760, 380, 112, "Energy budget of the gas",
          ["E_AGN = eps_qso E_rad + E_kin", "share f_th kept as heat, the rest ejects gas",
           "timing: snapshot, history or memory",
           "Soltan check: int <L_bol> dt / eps_r M_BH c^2"], "history", "budget")
gas = box(860, 760, 360, 112, "Hot gas",
          ["closure: f_gas(M) from the ejected energy", "heat in hydrostatic equilibrium (hse)",
           "density and pressure profiles: X-ray, tSZ"], "history", "gas, hse")
arrow(420, 816, 450, 816, COL["history"][1])
arrow(830, 816, 860, 816, COL["history"][1])
# the two modes feed the history (mean powers, not the emission)
parts.append(f'<path d="M 330 420 H -14 V 748 L 96 760" fill="none" stroke="{COL["rad"][1]}" '
             f'stroke-width="1.8" stroke-dasharray="6 4" marker-end="url(#a_{COL["rad"][1][1:]})"/>')
parts.append(f'<text x="-30" y="412" font-size="11.5" font-style="italic" fill="{COL["rad"][1]}">'
             f'mean L_bol per halo</text>')
parts.append(f'<path d="M 1220 400 C 1252 560, 1252 720, 1214 742" fill="none" stroke="{COL["jet"][1]}" '
             f'stroke-width="1.8" stroke-dasharray="6 4"/>')
parts.append(f'<path d="M 1214 742 C 900 735, 500 735, 300 760" fill="none" stroke="{COL["jet"][1]}" '
             f'stroke-width="1.8" stroke-dasharray="6 4" marker-end="url(#a_{COL["jet"][1][1:]})"/>')
parts.append(f'<text x="930" y="733" font-size="11.5" font-style="italic" fill="{COL["jet"][1]}">'
             f'mean P_jet per halo (kinetic channel)</text>')

# -- legend ------------------------------------------------------------------------------
ly = 900
legend = [("shared", "shared by every band"), ("rad", "radiative mode and its bands"),
          ("jet", "jet mode and radio"), ("out", "clustering and luminosity functions"),
          ("history", "accretion history and energy")]
x = 20
for kind, lab in legend:
    fill, edge = COL[kind]
    parts.append(f'<rect x="{x}" y="{ly}" width="16" height="16" rx="3" fill="{fill}" stroke="{edge}"/>')
    parts.append(f'<text x="{x + 22}" y="{ly + 13}" font-size="12.5" fill="{INK}">{escape(lab)}</text>')
    x += 245
parts.append(f'<text x="20" y="{ly + 44}" font-size="12" fill="{MUTED}">Solid arrows: the emission of each '
             f'band at the redshift of observation. Dashed: the mean powers the accretion history integrates '
             f'along M(z\'); the radio cores read the radiative mode.</text>')
parts.append(f'<text x="20" y="{ly + 64}" font-size="12" fill="{MUTED}">[stage 9]: terms that let each band '
             f'select its own centrals and satellites (host star formation, satellite duty against halo mass); '
             f'at their defaults they change nothing.</text>')

colors = {c for c in (RULE, *(e for _, e in COL.values()))}
markers = "".join(f'<marker id="a_{c[1:]}" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" '
                  f'markerHeight="7" orient="auto-start-reverse"><path d="M 0 0 L 10 5 L 0 10 z" fill="{c}"/>'
                  f'</marker>' for c in colors)
svg = (f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" width="{W}" height="{H}" '
       f'font-family="DejaVu Sans, Helvetica, Arial, sans-serif">'
       f'<defs>{markers}</defs><rect width="{W}" height="{H}" fill="{PAPER}"/>'
       f'<g transform="translate({DX},0)">' + "".join(parts) + "</g></svg>\n")
OUT.write_text(svg)
print("written", OUT)
