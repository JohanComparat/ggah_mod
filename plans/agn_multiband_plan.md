# AGN multiband feedback budget: development plan for ggah_mod

Branch `feature/agn-multiband-budget`, off `main` at v1.7.7 (`8a3585e`).
Source: the review "AGN feedback models: a review for thermal injection in ggah_mod" (a project document), Parts 3–9, plus the project discussion of 2026-12-11.
This file is self-contained: development can continue from it without the doc.

## How to pick this up

1. Read this file, then `ggah_mod/sectors/budget.py`, `ggah_mod/sectors/radio.py`, and the `budget=` hook in `ggah_mod/sectors/gas.py` (`HotGasDPM._closure`, `feedback_terms`).
2. The hard rule: **every new piece reduces to 1.7.7 bit for bit at its null setting.** `tests/test_budget.py::TestTheNullSettingIs177` checks this against goldens from the 1.7.7 tag. Run it after every change that touches `energetics.py`, `gas.py` or `agn.py`.
3. Follow the repository's conventions. Every parameter is a `Param` with bounds, prior, unit, a `why` and a `kind` (`sectors/params.py`). Containers are `@sector_params` pytrees. No numpy on the traced path (`tests/test_sectors_paths.py`). Export new containers in `sectors/__init__.py` so the audits see them. Docstrings cite the papers.
4. Pick the next open stage in "Status and next steps" below. Build it with identity, gradient and parity tests. Update this file's status table and `CHANGELOG.md`.
5. Checks: `python -m pytest -q tests/test_budget.py tests/test_radio.py tests/test_torus.py tests/test_hse.py`, then `make check`.

## 1. Goal

ggah_mod's energy closure (`feedback="closure"`, `sectors/energetics.py`) uses E_AGN + E_SN only to eject gas. It rescales n_e and P_e by the same A(M), so kT never changes, and the energy left over is thrown away.
The goal is one per-halo AGN budget, split by channel, that predicts both of these:

- the AGN emission in X-ray, radio, mid-IR and optical, which gives the energy rates;
- the hot-gas observables (f_gas, tSZ, kSZ, kT, entropy), which record the time integral of that energy.

All of this from the same black holes that `agn.py` already uses for L_X.

## 2. Design discussion and decisions (project chat, 2026-12-11)

1. **Thermal channel: split before ejection, not leftover heat.**
   The first proposal (Part 3) heats the gas with the energy the closure leaves over, a posteriori, through A_P = (1+q_th)/(1+q_th(M_p)).
   At the 1.7.7 defaults (z = 0.2) that leftover is only 3–9% of the gas thermal energy. It comes from the curvature of `soft_saturate`, a numerical regulariser, not from physics. It is degenerate with `beta_p`, `gamma_p` and the pressure anchor.
   **Decision:** split the energy before ejection with f_th, and thermalise the heat as an entropy excess in hydrostatic equilibrium, on a gravitational (Voit+05) baseline.
2. **Best gas constraints on f_th:**
   - the tSZ/kSZ ratio on the same stacks, which measures temperature independently of f_gas;
   - entropy profiles and the K–f_gas relation;
   - kT–M fitted jointly with f_gas–M for groups (10^13–10^14 h⁻¹ M⊙, z < 0.5).
3. **Multiband priors on the budget:**
   - X-ray gives ε_r (Soltan argument) and the timing of the energy.
   - Radio gives E_kin (the Cavagnolo+10 P_jet–L_R relation).
   - Outflows give a floor on ε_qso.
   - AGN × tSZ at fixed halo mass gives f_th.

   **Decision:** radio (LoTSS) is a *required* constraint on E_kin. Mid-IR (WISE) constrains obscuration and the Compton-thick fraction, with F_THICK free (fixed at 0.3 today). Far-IR is only a check of the main sequence and quenched fraction, not a constraint on E_SN.
4. **ERC framing, and what 2030 data can do.**
   IR- and radio-selected samples extend the data vector.
   By about 2030 the data fix the *shapes* of the budget against mass and redshift, but not its absolute levels. Those are limited by the jet-power calibration (0.7 dex scatter, tens of cavity systems) and by ε_r (the local BH mass density is uncertain by a factor of about 2).
   A toy Fisher forecast gives σ(f_th) ≈ 0.1–0.2 at 4% per-bin errors. f_th = 0.5 would be a 4–6σ detection, f_th = 0.2 at most 2σ. An upper limit on thermal retention is still a physics result.
5. **Samples or maps.**
   Volume-limited radio and IR samples are the backbone: they fix the population shape and the CT fraction, and they are tracers to stack SZ around.
   For radio only, add a LoTSS map × DESI galaxy cross-spectrum per redshift slice, which captures the jet power below the catalogue limit.
   No IR intensity maps: the CIB and star formation dominate them.
6. **Rate against integral.**
   AGN emission in any band is a rate, a snapshot lasting 10⁵–10⁸ yr. The gas records its time integral.
   Displacement persists (for a time t_ret of a few dynamical times), while heat decays on t_cool.
   Quasar-era energy therefore matters most for f_gas, and present-day jets matter most for the temperature of cores.
   There is no per-object link, only links through quantities with memory (M_BH, the jet duty cycle). This is why AGN × tSZ works through the selected black-hole mass, not through the luminosity.
7. **Joco's framing.**
   The measured displaced gas, together with the pressure and density profiles, must be energetically compatible with the SN + AGN energy.
   The missing links are virialisation (accretion-shock heating, which sets the reference state) and quenching (Part 9 below).
8. **A parallel project thread is collecting AGN luminosity functions** (X-ray, radio, IR, optical) for the WP2 data vectors.

## 3. Equations

Units follow ggah_mod: halo masses in h⁻¹ M⊙, energies in h⁻¹ M⊙ (km/s)², comoving radii in h⁻¹ Mpc. Black-hole masses from `AgnSector.mean_mbh` are physical M⊙ and are converted with h.

### 3.1 The shipped closure (1.7.7)

$$E_{\rm AGN} = \epsilon_{\rm AGN}(M)\,\epsilon_r\,M_{\rm BH}c^2,\quad \epsilon_{\rm AGN}(M)=\frac{2\epsilon_p}{(M/M_p)^{-a_{\rm lo}}+(M/M_p)^{-a_{\rm hi}}},\quad E_{\rm SN}=\epsilon_{\rm SN}\frac{M_*}{1-R}e_{\rm SN}$$

$$x=\frac{E_{\rm AGN}+E_{\rm SN}}{M v_\Delta^2(1-\eta_{\rm ej}^{-1})},\qquad \Delta f_b = c\,(1-e^{-x/c}),\qquad f_{\rm ret}=f_b-\Delta f_b$$

At the defaults, ε_AGN is 0.0024, 0.042, 0.26 and 0.76 at 10¹², 10¹³, 10¹⁴ and 10¹⁵ h⁻¹ M⊙. Simulations use ε_f = 0.15 (EAGLE, OWLS).

### 3.2 Channel split (Part 5.1), implemented in `budget.py`

$$E_{\rm AGN} = \epsilon_{\rm qso}E_{\rm rad} + E_{\rm kin},\qquad E_{\rm rad}=\epsilon_r M_{\rm BH}c^2\ \ (\text{optionally }/(1-\epsilon_r))$$

Each channel is constrained by a different band:

| Term | Band | Prior |
| --- | --- | --- |
| ε_r and E_rad | X-ray, plus IR for obscured AGN | Soltan: ε_r ≈ 0.065–0.07 for ρ_BH = 4.3×10⁵ M⊙ Mpc⁻³ (Merloni & Heinz 08) |
| Timing of E_rad | XLF and ERDF against z | time weighting (3.4) |
| ε_qso | [OIII], CO, X-ray UFOs | Ė_kin/L_bol ≈ 0.2% (ionised) to 2.5% (molecular) (Fiore+17), a floor |
| E_kin | LOFAR 150 MHz, 1.4 GHz | ε_kin ≈ 3–5×10⁻³ of Ṁc² (Merloni & Heinz 08) |
| Mode switch χ | HERG/LERG | λ ≈ 0.01 (Heckman & Best 14) |
| f_th | tSZ, X-ray cavities | tSZ around quasars (Crichton+16, Hall+19); P_cav against L_cool (Rafferty+06) |

### 3.3 Split before ejection (Part 4.3), implemented

$$x=(1-f_{\rm th})\frac{E_{\rm AGN}+E_{\rm SN}}{Mv_\Delta^2(1-\eta_{\rm ej}^{-1})},\qquad E_{\rm th}=f_{\rm th}\,f_{\rm surv}\,(E_{\rm AGN}+E_{\rm SN})$$

The two couplings move the observables in different ways:

| Raised | f_gas | T or K | Y |
| --- | --- | --- | --- |
| ε_AGN | down | up if f_th > 0 | down at low M, flat at high M |
| f_th | up | up | up |

### 3.4 Time-weighted closure (Part 5.3), not built yet

$$x_{\rm eff}(M,z)=\int_z^\infty \frac{\epsilon_{\rm qso}\langle L_{\rm bol}\rangle(M(z'),z')+\langle P_{\rm jet}\rangle(M(z'),z')}{M(z')v_\Delta^2(z')(1-\eta_{\rm ej}^{-1})}\left|\frac{dt}{dz'}\right|dz',\qquad \langle L_{\rm bol}\rangle=f_{\rm ERDF}\langle\lambda\rangle L_{\rm Edd}$$

The rate–integral version (Part 8.1) is

$$E_{\rm ej}(M,t_0)=\int^{t_0}(1-f_{\rm th})\sum_c\langle P_c\rangle w_{\rm bind}e^{-(t_0-t)/t_{\rm ret}}dt,\qquad E_{\rm th}(M,t_0)=\int^{t_0}f_{\rm th}\sum_c\langle P_c\rangle e^{-(t_0-t)/t_{\rm cool}}dt$$

with ⟨P_qso⟩ = ε_qso f_duty ⟨L_bol⟩, ⟨P_kin⟩ = f_RL ⟨P_jet⟩ and w_bind = E_bind(M(t₀))/E_bind(M(t)).
The integral runs along a mean mass-accretion history, for example the median main branch.
ggah_mod has no MAH yet: add one, for example Correa+15 or van den Bosch+14.

A physics check: ε_AGN reaches 0.26–0.76 above 10¹⁴, while the radio census gives ε_kin/ε_r ≈ 0.04. So either the time weighting raises the effective coupling (early growth in shallow progenitors), or ε_kin rises with M_BH.

### 3.5 Thermalisation in HSE (Part 4.4), implemented in `hse.py`

$$K\equiv\frac{kT}{n_e^{2/3}},\quad K(r)=1.32K_{200}\Big(\frac{r}{R_{200}}\Big)^{1.1}+\Delta K(r),\quad \frac{dP_{\rm tot}}{dr}=-\rho_g\frac{GM(<r)}{r^2},\quad P_e=Kn_e^{5/3},\quad P_{\rm tot}=\frac{P_{\rm th}}{1-\alpha_{\rm nt}(r)}$$

$$E_{\rm th}=\int_0^{R_\Delta}\frac32\frac{\mu_e}{\mu}P_e\frac{\Delta K}{K}4\pi r^2dr,\qquad \Delta K(r)=\Delta K_0\,g(r/R_\Delta)$$

- g(x) is a deposition shape: a step inside r_cool, or a power law.
- Integrate the hydrostatic equation inwards from a boundary pressure at R_Δ, with the gas mass fixed to the closure's f_gas. This ties f_gas and T together.
- Every step is a cumulative integral, so the model stays JAX-differentiable.
- References: Chaudhuri+12 (the inverse problem), Pratt+10 (K–f_gas). The alternative is the energy-conserving polytrope of Ostriker+05 and Shaw+10.

Other pieces from Part 3, for use as checks:

- **Gas thermal energy:** E_th,0 = (3/2)(μ_e/μ)(m_e c²/σ_T) Y_Δ.
- **Temperature rise:** ΔkT = 6.96×10⁻⁶ μ (E_th/M_gas) keV, with E_th/M_gas in (km/s)².
- **Cooling time:** t_cool = (3/2)(μ_e/μ) kT / [(n_H/n_e) n_e Λ_bol]. Use a bolometric Λ (`build_band` over 0.01–100 keV), not the 0.5–2 keV table.
- **Derived f_th:** f_th = (1/M_gas) ∫ 𝒮[ln(t_cool/t_dyn)/w] ρ_g dV, with t_dyn = 0.1/H(z) and w ≈ 0.5.
- **Radio-mode checks:** L_cool(<r_cool) ≲ ε_SMBH L_Edd with ε_SMBH = 0.02, and min t_cool/t_ff ≳ 10.

### 3.6 Radio emission (Part 6.1), implemented in `radio.py`

$$L_\nu^{\rm R}=L^{\rm jet}+L^{\rm core}+L^{\rm SF},\qquad L_\nu\propto\nu^{-0.7}$$

- **R1 (radio-loud duty cycle):** f_RL = smin₆₄(10^{log f_RL,0 + β_RL(lg M* − 11) + γ_RL log(1+z)}, 1). Data: Best+05, Sabater+19.
- **R2 (jet power):** λ_j = P_jet/L_Edd follows a broken power law on [10⁻⁸, 1], convolved with the M_BH lognormal (σ_bh).
- **R3 (cavity calibration, inverted):** log(L₁.₄/10⁴⁰) = [log(P_jet/10⁴²) − 1.91]/0.75, with σ_R = 0.78 dex. The priors are ±0.18 on the normalisation and 0.75 ± 0.14 on the slope (Cavagnolo+10).
- **R4 (cores, fundamental plane):** log L₅GHz = 0.60 log L_X + 0.78 log M_BH + 7.33, with σ = 0.88 (Merloni, Heinz & Di Matteo 03).
- **R5 (star formation):** log L₁₅₀ = 0.90 log SFR + 0.33 log(M*/10¹⁰) + 22.22 (Smith+21, checked against arXiv:2011.08196).
- **Output:** ⟨P_jet⟩(M_h,z) = ∫ d lg M* P(M*|M_h) f_RL ∫ P_jet dP/dlogP.

### 3.7 Mid-IR (Part 6.2), `torus.py` (I1, I2, I3 done)

- **I1 (torus luminosity):** L_torus = 𝒞⁻¹(f_obs(L_X,z,M_h)) L_bol, and νL_ν(λ) = L_torus τ(λ) with ∫τ d lnλ = 1. 𝒞⁻¹ is the Stalevski+16 anisotropy correction (quartic in L_torus/L_bol, different for type 1 and type 2).
- **I2 (empirical check):** log L₂₋₁₀ = 40.981 + 1.024x − 0.047x², with x = log(νL₆μm/10⁴¹) (Stern 15).
  - The CT fraction then follows from Φ₆μm(L₆) = Σ_classes Φ_X^intr(L_X(L₆)) f_class dlogL_X/dlogL₆, against Φ_X^obs = Σ Φ_X^intr f_class S_X(N_H).
  - Make F_THICK a free parameter of `ObscurationParams`, possibly with an L or z tilt.
- **I3 (host light and WISE selection):** the host's stellar W1 and W2 from M* and M/L; SF dust from log SFR = log L_TIR − 43.41 (Kennicutt & Evans 12). The selection is the fraction of AGN whose total W1−W2 crosses the cut.

### 3.8 AGN × tSZ at fixed halo mass (Part 5.4)

$$\frac{Y_{\rm AGN\,hosts}}{Y_{\rm all}}(M)-1\simeq\frac{q_{\rm th}}{1+q_{\rm th}}\left(\frac{\langle M_{\rm BH}\rangle_{\rm sel}}{\langle M_{\rm BH}\rangle}-1\right)$$

`selected_mbh_moments` already gives ⟨M_BH⟩_sel for L_X-selected samples.
The predicted excess is a few per cent, below the 5–10% halo-mass calibration of AGN hosts, so this route is "not by 2030".

### 3.9 Virialisation and quenching (Part 9)

**Reference state.**

- Virial temperature: kT_vir = (μ m_p/2) v_Δ² ≈ 0.031 keV (v_Δ/100 km/s)².
- The accretion shock is stable if t_cool > t_comp (γ_eff > 10/7; Birnboim & Dekel 03, Dekel & Birnboim 06).
- Hot-mode fraction: f_hot = ½[1 + tanh((lg M − lg M_shock(z))/w_s)], with lg M_shock ≈ 11.5–12 and w_s ≈ 0.3.
- Gravitational baseline: K_grav = 1.32 K_200 (r/R_200)^1.1, in HSE with f_gas = f_b.
- Self-similar scalings: T ∝ M^{2/3}E^{2/3}, P_e ∝ f_gas M^{2/3}E^{8/3}, Y ∝ f_gas M^{5/3}E^{2/3}.

The fitted DPM at the 1.7.7 defaults (z = 0.2) holds several times the virial thermal energy below cluster masses:

| log₁₀ M | E_th,0/[(3/4) f_gas M v²] | kT_X/kT_vir |
| --- | --- | --- |
| 12 | 5.8 | 5.1 |
| 13 | 2.3 | 2.2 |
| 14 | 1.0 | 1.1 |
| 15 | 0.6 | 0.9 |

Its pressure also evolves as E(z)^6.05, against 8/3 for self-similar evolution. Both need scrutiny: they may be the DPM extrapolated below the masses where its pressure is measured.

**Energy compatibility (9.2), a likelihood term with no free coupling.**

$$E_{\rm SN}+E_{\rm AGN}\ge\Delta U+\Delta W,\quad U=\frac32\frac{\mu_e}{\mu}\int_0^{r_{\rm out}}P_edV,\quad W=-\int_0^{r_{\rm out}}\rho_g\frac{GM(<r)}{r}dV$$

Δ means measured minus the reference state. The difference to equality is the energy radiated. The 1.7.7 closure is the special case ΔU = 0 with point-mass ΔW.

**Quenching (9.3).**

- Halo quenching: f_hot → 1 and t_cool(R_Δ) > t_dyn.
- Preventive (radio-mode maintenance): H = ⟨P_kin⟩/L_cool(<r_cool) ≥ 1.
- Ejective: B = ∫Ė_kin dt / E_bind,gal ≥ 1. In TNG, quenching starts where B crosses 1, at M_BH ≈ 10^8.2 (Terrazas+20).
- Satellites: ram pressure ρ_ICM v² ≥ 2πG Σ* Σ_gas.
- Central quenched fraction: f_q^cen = 1 − (1 − f_prev)(1 − f_ej), with f_prev = f_hot Φ(ln H̄/σ_lnH), f_ej = Φ(ln B̄/σ_lnB) and σ_lnH ≈ σ_lnB ≈ ln10 σ_lm.
- Compare this with the zumandelbaum15 colour split, but do not feed it back: the colours stay an independent test.
- Data: split every stack (tSZ, kSZ, eROSITA, LoTSS f_RL) by colour at fixed M*. At fixed halo mass, the ejective picture predicts less gas around quiescent centrals; the preventive picture predicts similar gas with higher entropy.

## 4. Work packages (Part 8)

### WP1: the model (this branch)

| Module | Content | Null setting |
| --- | --- | --- |
| `sectors/budget.py` | channel split, split before ejection, later the time-weighted ⟨P_c⟩ integrals | f_th = 0 and E_kin = 0 give `f_retained_energy` |
| `sectors/radio.py` | R1–R5 | not built unless asked |
| `sectors/torus.py` | I1–I3, F_THICK free | F_THICK = 0.3 |
| `sectors/hse.py` | K_grav + ΔK in HSE, f_hot | `hse=None` or f_th = 0; DPM unchanged |
| `sectors/agn_optical.py` | type-1 continuum (optical k_bol); type-2 narrow lines, split by `type1_erdf` | not built unless asked |
| `sectors/quenching.py` | f_q from H, B and ram pressure | diagnostic only |
| `spectra/tracers.py` | number tracers `agn_radio`, `agn_ir`, `agn_optical`; intensity tracers `radio_emission`, `ir_emission` via `emission_weights` ⟨N L⟩, ⟨N L²⟩ | existing tracers unchanged |

### WP2: AGN data vector

- **Radio:** LoTSS-DR3 with DESI, 4MOST and WEAVE-LOFAR redshifts. Separate AGN from SF by the radio excess over R5.
- **IR:** WISE colour-selected AGN, SPHEREx spectra, 4MOST IR-AGN redshifts.
- **Optical:** DESI QSO and type 2.
- **Outputs:**
  - LFs in z slices;
  - auto- and cross-clustering with DESI galaxies;
  - host lensing (Euclid, Rubin);
  - LoTSS map × galaxies.

A parallel thread is collecting the AGN LFs.

### WP3: hot-gas data vector and joint inference

- **Data:** tSZ and kSZ from SO and ACT DR6 × DESI; eROSITA stacks with group f_gas and kT; tSZ stacked around each WP2 sample.
- **Inference:** joint likelihood with gradient-based sampling.
- **Feasibility on FLAMINGO, TNG and SIMBA mocks:**

| Question | Pass criterion |
| --- | --- |
| Is f_th recoverable? | bias < 1σ, σ(f_th) ≤ 0.15 |
| Do samples and maps agree? | consistent ⟨L_R⟩(M) |
| Is SF contamination under control? | budgets shift less than the statistical error |
| Does the rate–integral link hold? | within 0.1 dex against the simulation energy logs |

### Data sets (Part 6.4)

| Data | What it constrains |
| --- | --- |
| LoTSS-DR2/DR3 × SDSS/DESI | f_RL(M*), radio-AGN clustering, AGN × tSZ |
| LoTSS Deep LERG RLF (Kondapally+22) | E_kin(z) |
| Sabater+19 | saturation of f_RL |
| Best & Heckman 12 | HERG/LERG split |
| Cavagnolo+10, Rafferty+06 | P_jet–L_R calibration |
| Smith+21 | SF contamination |
| WISE AGN (Assef+18) | mid-IR counts and clustering |
| Stern 15 | torus normalisation |
| Stalevski+16 | 𝒞⁻¹ |
| Herschel FIR SFRs | main sequence (a check only) |
| Gas | ACT × BOSS/DESI (Amodeo+21), REXCESS/X-COP, eRASS1 groups (Lovisari+15, +20) |

## 5. Status and next steps

| Build step (Part 6.5 order) | Status |
| --- | --- |
| 1. Radio jet mode R1–R3, ⟨P_jet⟩(M_h,z) | **Done** (stage 1, e3dbda7). Defaults are provisional, not yet fitted to LoTSS |
| 2. Cores and SF R4, R5 | **Done** (stage 1). The fit to the Kondapally+22 RLF is open |
| 3. IR torus I1 with Stalevski, I2 check, F_THICK free | **Done** (stage 2): `sectors/torus.py` (Stalevski+16 Table 1 inverted, τ₉.₇ = 3/5/10; 6 µm LF with σ_6 scatter; `stern15_residual`), `ObscurationParams.f_thick` free (default 0.3, bit-identical) |
| 4. WISE selection I3 | **Done** (stage 3): `TorusSector.wise_selected_fraction`, `wise_occupation` (W1−W2 ≥ 0.8; host stars + SF dust + AGN power law α_mir; rest-frame, z ≲ 0.5). The fit to WISE counts and clustering jointly with the XLF is open |
| 5. Budget split ε_qso E_rad + E_kin | **Done** (stage 1): `kinetic` = none / efficiency / radio (⟨P_kin⟩ × t_kin). Refit of the closure open |
| 6. f_th: split before ejection | **Done** (stage 1) |
| 7. HSE thermalisation, `hse.py` | **Done** (stage 4): `solve_hse`, `HydrostaticGas`, `hot_fraction`; `HotGasDPM(hse=...)` heats the fitted DPM. Cooling (r_cool, the derived f_th, f_surv) is open |
| Time-weighted closure along a MAH (3.4) | Open: needs a MAH |
| `agn_optical.py`, quenching, layer-4 tracers | Open. Suggested next: the MAH and the time-weighted closure, then the tracers |

Stage 2 finding: the I2 check (Stern 15) gives residuals of +0.5 to +0.7 dex below L_X ≈ 10^43.1 and −0.3 to −0.45 dex above it. The step comes from the 0.05 dex wide obscured-fraction transition of the eROSITA × DESI MAP (`l_blend_width`): the covering factor drops from about 1 to about 0.35 there, and the type-1 torus ratio drops with it. The mid-IR data will therefore constrain the obscuration transition directly. The total 6 µm LF hardly depends on f_thick, because thin and thick AGN both get the type-2 view. f_thick is constrained by comparing it with the observed (absorbed) X-ray LF.

Stage 4 findings (z = 0.2, 200m, default closure):

- The equation of 3.5 with the undepleted K_grav has no solution in groups. At 10¹³ h⁻¹ M⊙ the hydrostatic gas holds at least f_gas = 0.090 (zero boundary pressure), and the closure leaves 0.073. The baseline therefore carries (f_gas/f_b)^(−a_K), with a_K = `k_depletion` = 2/3 (Pratt+10). Ejection then leaves kT unchanged, as the 1.7.7 closure does.
- An absolute hydrostatic baseline does not reproduce the fitted DPM. At 0.1 R_Δ its pressure is 3.3 times the DPM's at 10¹³ and 1.4 times at 10¹⁵. The gas sector therefore applies heated/unheated ratios to the DPM, at fixed gas mass. The DPM fits already contain the heat of real haloes, so `log10_pe_anchor` has to be refitted whenever f_th > 0.
- At f_th = 0.2, Y(<R_Δ) rises by 45, 22, 8 and 3 per cent at 10¹², 10¹³, 10¹⁴ and 10¹⁵ h⁻¹ M⊙, and L_X changes by +1, −34, −37 and −26 per cent, relative to the same budget without `hse=`. The heat leaves the density core, so L_X is the more sensitive of the two above 10¹³.

Stage 1 numbers with the provisional radio defaults: ⟨P_jet⟩ = 2.4×10⁴² erg/s at M* = 10^11.5. 5.6% of those galaxies are above 10²³ W/Hz at 150 MHz; Best+05 suggest 10–30% there.

## 6. Open questions

- What are the jet-mode radio defaults once fitted to LoTSS f_RL(M*) and the local RLF? Is the ERDF-shaped λ_j distribution flexible enough?
- The total radio LF is currently the sum of the component LFs. A proper convolution of jet, core and SF luminosities per galaxy is needed where the components are comparable (around 10²²–10²³ W/Hz).
- The torus SED is reduced to the 6 µm share f_6 and a 3.4–6 µm power law (α_mir). A template (Assef+10, or SKIRTOR from Stalevski+16) would allow observer-frame colours with k-corrections above z ≈ 0.5. Extinction of type-2 tori at 3.4 µm is not modelled. The SF-dust defaults in W1/W2 (`log10_f46_sf`, `alpha_sf`) are provisional.
- Cores use a constant k_bol; the `duras20` luminosity-dependent correction is not carried.
- Which MAH should the time-weighted closure use? And t_ret and t_cool along it?
- Is the DPM's thermal energy excess at 10¹²–10¹³ (5.8× and 2.3× virial) real, or an extrapolation?
- A hydrostatic baseline does not reproduce the DPM fits (stage 4). Is the difference feedback (cooling, entropy redistribution), or the DPM?
- The heated ratios are held constant beyond R_Δ, where the DPM profiles continue to `r_max_over_rdelta`; heat deposited there is not modelled.
- With a uniform floor (`a_dep` = 0) the boundary pressure at R_Δ confines the heated gas. Should the heat expand it beyond R_Δ?
- Does the shipped ε_AGN(M) (0.26–0.76 above 10¹⁴) survive once E_kin comes from radio? Is the needed coupling from time weighting or from ε_kin(M_BH)?
- How should the AGN-host halo mass be calibrated well enough for the AGN × tSZ route?
- How to recalibrate jet power against radio luminosity with Chandra/XMM cavities and LoTSS spectral ages (the main ERC risk)?
