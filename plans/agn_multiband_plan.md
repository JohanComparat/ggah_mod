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
   At the 1.7.7 defaults (z = 0.2) that leftover is only 6–16% of the gas thermal energy within R_Δ (review doc, rev 17; an earlier 3–9% divided by the energy within 2.54 R_Δ). It comes from the curvature of `soft_saturate`, a numerical regulariser, not from physics. It is degenerate with `beta_p`, `gamma_p` and the pressure anchor.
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
   A toy Fisher forecast gives σ(f_th) = 0.10–0.14 at 4% per-bin errors (review doc, rev 23). f_th = 0.5 would be a 5σ detection, f_th = 0.2 about 1.5σ. An upper limit on thermal retention is still a physics result.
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
| 1. Radio jet mode R1–R3, ⟨P_jet⟩(M_h,z) | **Done** (stage 1, e3dbda7). Defaults fitted (stage 8): MAP of the jet alone against Sabater+19 and Best+05 fractions, Sabater+19 local AGN LF, Best & Heckman 12 LERG LF and Kondapally+22 LERG LFs (calibration repository, script 99); χ²/ν = 2.43 with a 0.1 dex floor, every data set within 0.16 dex (median). δ1_j sits on its lower bound; γ_RL = 3.95 |
| 2. Cores and SF R4, R5 | **Done** (stage 1). The fit to the Kondapally+22 RLF is open |
| 3. IR torus I1 with Stalevski, I2 check, F_THICK free | **Done** (stage 2): `sectors/torus.py` (Stalevski+16 Table 1 inverted, τ₉.₇ = 3/5/10; 6 µm LF with σ_6 scatter; `stern15_residual`), `ObscurationParams.f_thick` free (default 0.3, bit-identical) |
| 4. WISE selection I3 | **Done** (stage 3): `TorusSector.wise_selected_fraction`, `wise_occupation` (W1−W2 ≥ 0.8; host stars + SF dust + AGN power law α_mir; rest-frame, z ≲ 0.5). The fit to WISE counts and clustering jointly with the XLF is open |
| 5. Budget split ε_qso E_rad + E_kin | **Done** (stage 1): `kinetic` = none / efficiency / radio (⟨P_kin⟩ × t_kin). Refit of the closure open |
| 6. f_th: split before ejection | **Done** (stage 1) |
| 7. HSE thermalisation, `hse.py` | **Done** (stage 4): `solve_hse`, `HydrostaticGas`, `hot_fraction`; `HotGasDPM(hse=...)` heats the fitted DPM. Cooling (r_cool, the derived f_th, f_surv) is open |
| Time-weighted closure along a MAH (3.4) | **Done** (stage 5): `sectors/history.py` (DiffmahPop mean central history, Hearin+21), `BudgetParams.timing` = snapshot / history / memory, `cosmic_time`. t_cool is a parameter; deriving it from the DPM with a bolometric Λ is open |
| Layer-4 tracers `agn_radio`, `agn_ir`, `agn_optical` | **Done** (stage 6): number tracers; the intensity tracers are open |
| `agn_optical.py` | **Done** (stage 6): Shen+20 bands, Richards+06 SED, [OIII], host dilution; Temple+21 SED open. At the defaults the type-1 LF is −0.15/+0.09/+0.90 dex from Kulkarni+19 at M_1450 = −22/−24/−26 (z = 0.5), and −0.73/−0.87/−0.33 at z = 1 |
| Documentation and validation | **Done** (stage 7): `docs/layer3_agn_multiband.md`; validation at the defaults in the calibration repository (script 98). 17 of 19 mid-IR, optical and radio bias measurements lie > 2σ above the model, the radio-loud fraction is 0.5–0.6 dex low, and the optical and mid-IR LFs evolve too little above z ≈ 0.8 |
| Quenching | Open. Suggested next: the MAH and the time-weighted closure, then the tracers |
| Stage 9: centrals and satellites per wavelength (5b) | **Built** (H1, H2 for the radiative and jet modes; branch feature/agn-multiband-stage9, commits 6c2223b–c51f30a): `GalaxySector.red_fraction`, `mean_red_fraction`; `AgnParams.log10_a_q`, `gamma_sat`; `RadioParams.f_sat_rl`, `gamma_sat_rl`, `kappa_rl`, `log10_a_sf_rl`. Every default reproduces 33459cc bit for bit. H1c not built (a limit). H3 (literature, validation, refit 102) open |

Stage 2 finding: the I2 check (Stern 15) gives residuals of +0.5 to +0.7 dex below L_X ≈ 10^43.1 and −0.3 to −0.45 dex above it. The step comes from the 0.05 dex wide obscured-fraction transition of the earlier AGN calibration (`l_blend_width`): the covering factor drops from about 1 to about 0.35 there, and the type-1 torus ratio drops with it. The mid-IR data will therefore constrain the obscuration transition directly. The total 6 µm LF hardly depends on f_thick, because thin and thick AGN both get the type-2 view. f_thick is constrained by comparing it with the observed (absorbed) X-ray LF.

Stage 5 finding: along the DiffmahPop history, the central's mean AGN luminosity at the default AGN parameters integrates to only part of the snapshot closure's ε_r M_BH c² (`AccretionHistory.soltan_ratio`, z = 0.2): 0.24–0.29 at 10^11.5–10^13, 0.09 at 10^13.8, 0.04 at 10^14.5 and 0.02 at 10^15.3 h⁻¹ M⊙. The X-ray-fitted ERDF and duty cycle, run back in time, grow 3–60 times less black hole than the M_BH–M* relation holds; black holes brought in by mergers, which a centrals-only history omits, are part of the difference. This is the benchmark B2 assigns to Trinity and BAQARO.

Stage 4 findings (z = 0.2, 200m, default closure):

- The equation of 3.5 with the undepleted K_grav has no solution in groups. At 10¹³ h⁻¹ M⊙ the hydrostatic gas holds at least f_gas = 0.090 (zero boundary pressure), and the closure leaves 0.073. The baseline therefore carries (f_gas/f_b)^(−a_K), with a_K = `k_depletion` = 2/3 (Pratt+10). Ejection then leaves kT unchanged, as the 1.7.7 closure does.
- An absolute hydrostatic baseline does not reproduce the fitted DPM. At 0.1 R_Δ its pressure is 3.3 times the DPM's at 10¹³ and 1.4 times at 10¹⁵. The gas sector therefore applies heated/unheated ratios to the DPM, at fixed gas mass. The DPM fits already contain the heat of real haloes, so `log10_pe_anchor` has to be refitted whenever f_th > 0.
- At f_th = 0.2, Y(<R_Δ) rises by 45, 22, 8 and 3 per cent at 10¹², 10¹³, 10¹⁴ and 10¹⁵ h⁻¹ M⊙, and L_X changes by +1, −34, −37 and −26 per cent, relative to the same budget without `hse=`. The heat leaves the density core, so L_X is the more sensitive of the two above 10¹³.

- **The DPM is not energetically compatible with the budget below 10^13.5 h⁻¹ M⊙ (the test of 9.2).** We take the unheated hydrostatic state at the DPM's gas mass as the reference, and the excess is E_th,0 minus its thermal energy. All of E_SN + E_AGN, before any is spent on ejection, pays for it only above about 10^13.3. The gravitational term ΔW is not included.

| log₁₀ M | E_ref/E_th,0 | excess/E_inj | leftover/E_th,0 |
| --- | --- | --- | --- |
| 12 | 0.15 | 2.9 | 0.11 |
| 13 | 0.37 | 1.3 | 0.14 |
| 14 | 0.80 | 0.35 | 0.13 |
| 15 | 1.34 | −0.76 | 0.06 |

  Review doc 9.1 reads the excess as feedback heat. Below 10^13.5 it cannot be, at the 1.7.7 couplings: the DPM pressure is too high there, or the couplings too low. A negative excess at 10¹⁵ means the DPM is cooler than the reference (non-thermal support, or the 1−b = 0.64 of its fit).

Stage 1 numbers with the provisional radio defaults: ⟨P_jet⟩ = 2.4×10⁴² erg/s at M* = 10^11.5. With the scatter of log L at fixed P_jet corrected to 1.30 dex (stage 6 audit; Cavagnolo+10 quote 0.78 dex orthogonal to the relation), 4.1% of those galaxies are above 10^23.7 W/Hz at 150 MHz (2.8% at 0.78 dex), the 150 MHz equivalent of the 10²³ W/Hz at 1.4 GHz at which Best+05 find 10–30%. The jet duty cycle is too low by a factor of 3–7.

## 5b. Stage 9 plan: each wavelength selects its own centrals and satellites

**Why.** The joint refit of the AGN chain (run 100, calibration repository) reaches the published biases only by making satellites as active as centrals (`f_duty_sat` ≈ 1.05 instead of 0.046), which contradicts the low satellite fractions measured at every wavelength (< 20 %; Leauthaud+15 18 ± 2 % from lensing; Shen+13; Comparat+23) and degrades the small-scale X-ray cross-correlation. The evidence (review talk, June 2025) points to selections that differ in host and in position in the halo:
- high-L radio AGN live in 10¹³–10¹⁵ h⁻¹ M⊙ haloes, at cluster centres, with a cluster association that grows with radio luminosity (Croston+19, Pan+25); f_RL rises steeply with M* (Sabater+19; Kondapally+22, +25 for LERGs, flatter for HERGs);
- obscured AGN sit in 10¹³–10¹⁴ (Powell+18 in X-rays at matched L, z, M*, λ; DiPompeo+17 and Petter+23 in the mid-IR), unobscured X-ray, optical, mid-IR and low-L radio AGN in 10¹²–3×10¹³;
- the radial density of X-ray AGN in massive haloes is suppressed relative to galaxies, and luminous quasars avoid clusters;
- at M* < 10^10.5 optical AGN are more often centrals than control galaxies (Wang & Li 2019).

Mendez et al. (2016) is not used, as a benchmark or as an argument: its uncertainties are underestimated for the size of its samples.

Today the radiative chain (X-ray, and through it `agn_optical` and `agn_ir`) has one satellite factor, `f_duty_sat`, independent of halo mass, and the obscured fraction of satellites carries no halo-mass tilt; the jet mode's satellites follow the galaxies (`radio_loud_duty` at each satellite's M*) with no preference for centrals.
The plan keeps one black-hole population (one M_BH–M* relation, one ERDF shape) and adds where the phases occur.

### H1. Satellite duty cycles that depend on halo mass, per accretion mode

- Radiative mode: `AgnParams.gamma_sat` (default 0),

  f_sat^rad(M_h) = f_duty_sat · smin₆₄[(M_h/M_p)^(−γ_sat), 1/f_duty_sat],  M_p = 10¹³ h⁻¹ M⊙ (static, in the field's mass definition).

  Applied inside the satellite integrals of `satellite_occupation`, `xlf` and `_branch_xlfs`, where the (N_*, N_M) kernel already exists (the halo-mass weight moves inside `field.integrate`).
- Jet mode: `RadioParams.f_sat_rl` (default 1, today's behaviour) and `gamma_sat_rl` (default 0), the same form; plus a central term `kappa_rl` (default 0), f_RL,cen = f_RL(M*) · (M_h/M_p)^κ_RL under the same smooth cap, for the hot-halo fuelling that puts luminous radio AGN at cluster centres.
- Obscured satellites (optional, H1c): the halo-mass tilt `l_blend_m_amp` applied to satellites through the luminosity moment evaluated on a coarse host-mass grid (about 12 nodes) and interpolated, if the cost allows; otherwise stated as a limit.

### H2. The host's star-formation state

- `GalaxySector.red_fraction(log10m, role)` returns f_q^c(M_h) and f_q^s(M_h) (Zu & Mandelbaum 2016 Eqs. 12–13, and the M* term of the separable form where chosen), translated to the field's mass definition with `translate_mass`.
- Radiative mode, `AgnParams.log10_a_q` (default 0): the duty of a quiescent host relative to a star-forming one at fixed M*, normalised so that the number of AGN at fixed M* is unchanged,

  D_rad(M*, M_h, role) = [(1 − f_q) + f_q A_q] / [(1 − f̄_q(M*)) + f̄_q(M*) A_q],  A_q = 10^log10_a_q,

  with f̄_q(M*) the galaxy population's quenched fraction at that M*. At first order the luminosity functions do not move and A_q acts on clustering; A_q < 1 suppresses satellites and massive-halo centrals, as the X-ray satellite fractions ask. Aird+18 (arXiv:1705.01132; star-forming and quiescent) and Aird+19 (arXiv:1810.04683; against SFR) give P(λ | M*) per host type and set the prior; a break offset per type (`log10_lstar_q`) is the second step if the data ask.
- Jet mode, `RadioParams.log10_a_sf_rl` (default 0): the same form with the roles of the types swapped (the jet duty of a star-forming host relative to a quiescent one), constrained by the LERG and HERG fractions against M* split by host type (Kondapally+22, +25).
- Satellites are more often quenched than centrals at fixed M*, and f_q rises with M_h: the host term alone moves the satellite fractions and the halo masses of each selection in the observed directions; the explicit γ terms of H1 remain as residual freedom.

### H3. Data, validation and refit

- Transcriptions with provenance (calibration repository): satellite fractions (Leauthaud+15, Shen+13, Comparat+23), the central fraction of AGN against M* (Wang & Li 2019), radio cluster association against L₁₅₀ (Croston+19, Pan+25), P(λ | M*) per host type (Aird+18, +19), LERG and HERG fractions per host type (Kondapally+22, +25), obscured and unobscured clustering (Powell+18, Petter+23, our WISE unobscured measurement).
- Validation (script 98): per wavelength, ⟨N_cen⟩ and ⟨N_sat⟩ against M_h, f_sat and the mean halo mass, next to the luminosity functions and biases.
- Refit (run 102) after run 101, freeing `gamma_sat`, `log10_a_q`, `f_sat_rl`, `gamma_sat_rl`, `kappa_rl`, `log10_a_sf_rl` with `f_duty_sat`.

### Order, tests and constraints

1. `GalaxySector.red_fraction` and its test against `colour_bin_occupation`.
2. H2 radiative (centrals and satellites), then H1 radiative; `agn_optical` and `agn_ir` inherit both through the chain.
3. H1 and H2 for the jet mode.
4. H1c if affordable.
5. Literature, validation panels, refit, docs.

Every new parameter is a `Param` with bounds, prior, unit and reason; every default is the null (1.7.7 bit for bit, and the stage-8 radio defaults unchanged); tests: null settings, number conservation of D at fixed M*, f_sat falling with γ_sat, gradients against finite differences, the three audits (`invert_monotone`, MAY_NAME_ONE for M_p and the zu16 masses, no numpy on the traced path). Built in a separate worktree, so the running refit, which imports this one, is not disturbed.

### What was built (stage 9, H1 and H2)

- `GalaxySector.red_fraction(field, params, role, *, log10_mstar=None)`: Zu & Mandelbaum (2016) Eqs. 12–13 at $M_{200m}$ (the field's masses translated with `translate_mass`; `ZU16_MASS_DEFINITION` in `occupation.py`, on the MAY_NAME_ONE list), with the Peng et al. (2010) $M_*$ term for the separable forms. It takes the field rather than bare masses, because the translation needs the concentrations. Missing quenching parameters fall back to the `GalaxyParams` (LS10) defaults: `galaxy_defaults("zumandelbaum15")` carries none. `mean_red_fraction` is $\bar f_q(M_*)$ over given or default stellar-mass distributions. Tested against the zu16 colour occupations, `colour_bin_occupation` (hybrid, separable) and the red stellar-mass function.
- H2 radiative: `AgnParams.log10_a_q` (0; box −2 to 1; prior −0.5 ± 0.3 from Aird et al. 2018, Sec. 3.3: quiescent duty 2–6 times lower at z < 1). `host_duty_ratio` is written as $[1 + f_q(A-1)]/[1 + \bar f_q(A-1)]$, exactly one at $A = 1$. $\bar f_q$ is over the AGN sector's own hosts (`AgnSector.host_population`): each central at its mean $M_*$, as `central_duty` counts it, plus the satellites' CSMF. Centrals: `central_host_factor` in `p_active_loglx_given_m` (needs `field=`; `history.py` passes `host=False`) and in `active_bhmf`; satellites: `satellite_host_factor` inside `_satellite_kernel`, so `satellite_occupation`, `xlf`, `_branch_xlfs`, `validity_cost`, the torus and the optical sectors inherit it.
- H1 radiative: `AgnParams.gamma_sat` (0; box −1 to 3; prior 0 ± 0.5, no measurement adopted) and `lg_mh_sat_pivot` (13.0; box 12–14.5; flat; field's definition). After the first build (pivot-normalised power laws, which boosted satellites below the pivot, finding 2 below) the terms are one-sided: S = exp[−γ softplus(ln M_h/M_p)] = (1 + M_h/M_p)^−γ (`halo_mass_suppression`), exactly one at γ = 0 and one well below M_p. The jet mode's κ_RL boost is the same function with −κ, inside the cap of f_RL (`capped_boost` = smin₆₄[B, 1/f]/smin₆₄[1, 1/f], exactly one at B = 1), about `RadioParams.lg_mh_rl_pivot`.
- Quenching fallback: galaxy parameters without the zu16 quenching set (`galaxy_defaults("zumandelbaum15")`) use `ZU16_PUBLISHED`, Zu & Mandelbaum's own fit, the companion of the zu15 occupation; the LS10 colour fit is used only when passed.
- Jet mode: `RadioParams.f_sat_rl` (1; prior 1.0 ± 0.5), `gamma_sat_rl` (0; 0 ± 0.5), `kappa_rl` (0; 0.3 ± 0.3: Croston et al. 2019, Best et al. 2007, Pan et al. 2026 arXiv:2605.23750), `log10_a_sf_rl` (0; −0.4 ± 0.3, Kondapally et al. 2022 Fig. 10) through `RadioSector.jet_distribution`, read by `mean_jet_power` (so the budget's kinetic channel), `occupation` and the jet's `luminosity_function`. Cores (R4) and SF (R5) carry no host term.
- Not built: H1c. The coarse host-mass grid would cost little ((N_*, 12, N_lx) ≈ 1.6 × 10⁶ nodes) but touches six satellite paths and the catalogue selection; stated as a limit in `satellite_occupation`. Also without host terms: the history's centrals, the radio cores, `xrb.py`'s satellite share.
- Bit-identity: `tests/goldens/stage9_null.npz` (21 outputs of the X-ray, mid-IR, optical and radio chains at z = 0.3, from a clean export of 33459cc) equal to the last bit, both with the terms skipped (concrete null) and with them evaluated (forced, the traced path).

### Stage 9 findings of the first build (z = 0.3, defaults, `zumandelbaum15` with the LS10 quenching defaults)

- **Satellites are not more quenched than centrals at the stellar masses of the AGN.** At the LS10 quenching defaults (lg_mh_qc = 11.845, μ_c = 1.531; lg_mh_qs = 12.844, μ_s = 0.621) the quenched fraction of centrals (with their stellar-mass scatter) is 0.12, 0.32, 0.69, 0.93, 0.99 at log M* = 9.5, 10, 10.5, 11, 11.5, and of satellites 0.72, 0.71, 0.74, 0.84, 0.96; counted at their mean stellar mass, as the AGN sector counts them, centrals are 0.85 and 1.00 quenched at 10^10.5 and 10^11. Above 10^10.7 M⊙, where the X-ray duty cycle (slope 2.12) puts the AGN, centrals are the more quenched. So A_q < 1 lowers the bias but *raises* the satellite fraction (X-ray, L_X > 10^43: f_sat 0.0105 → 0.0122, b 0.993 → 0.985 at log10_a_q = −0.5). With Zu & Mandelbaum's published SDSS values (`ZU16_PUBLISHED`) the satellite fraction falls (L_X > 10^42: 0.0136 → 0.0126, against 0.0136 → 0.0169 at the LS10 values). The plan's statement that the host term alone moves the satellite fractions in the observed direction holds only for the published quenching parameters.
- **The pivot makes γ and κ redistribute rather than suppress.** The tilts are one at 10¹³ h⁻¹ M⊙, so γ_sat > 0 boosts satellites in lighter hosts (up to 1/f_duty_sat = 21.7 below ~10^10.3 h⁻¹ M⊙ at γ = 0.5) and the X-ray satellite fraction is not monotonic (0.0136, 0.0124, 0.0193 at γ_sat = 0, 0.5, 1; L_X > 10^42); the bias falls monotonically. κ_RL = 0.5 removes central jets below 10¹³ (most of the central radio AGN above 10²³ W/Hz) and adds them above: the radio bias rises 1.462 → 1.651 and the satellite fraction rises 0.155 → 0.200, with fewer radio AGN (2.83 → 2.19 × 10⁻⁴ h³ Mpc⁻³). A refit should free f_duty_sat with γ_sat and log10_f_rl0 with κ_RL.
- **Number conservation.** The identity Σ_hosts n D = n at fixed M* is exact (1e-12) over the AGN sector's hosts. The selected AGN numbers move by −3.7 % (L_X > 10^43) and −5 % (10^42) at log10_a_q = −0.5, because the central's luminosity kernel at fixed halo mass is wider than a satellite's at fixed M*. With the central's scatter included in $\bar f_q$ (the galaxy population's) the move was −13 %; hence the sector's own bookkeeping.
- Demonstration of the first build (pivot-normalised terms, LS10 fallback; z = 0.3; X-ray L_X > 10^43 hard; agn_ir W1−W2 ≥ 0.8; agn_radio L_150 > 10²³ W/Hz): defaults f_sat/b = 0.0105/0.993, 0.0090/0.935, 0.155/1.462; log10_a_q = −0.5, γ_sat = 0.5, f_sat_rl = 0.3, κ_RL = 0.5 together: 0.0151/0.980, 0.0130/0.924, 0.070/1.538.

### Stage 9 follow-up: one-sided halo-mass terms and the published quenching fallback

Findings 1 and 2 led to two changes: the halo-mass terms act above a fitted pivot only, and the quenching parameters fall back to `ZU16_PUBLISHED`. Every default is still 33459cc bit for bit.

- Quenched fractions with the fallback (centrals with their stellar-mass scatter / satellites / all galaxies): 0.55 / 0.76 / 0.61 at log M* = 10.5, 0.70 / 0.79 / 0.72 at 11, 0.86 / 0.84 / 0.85 at 11.5. Counted at their mean stellar mass, as the AGN sector counts them, centrals are 0.57, 0.85 and 1.00 quenched, against an AGN-host mean of 0.62, 0.83 and 0.93. Satellites are the more quenched up to about 10^11.4 M⊙ against centrals with their scatter, and up to about 10^10.9 M⊙ against centrals at their mean stellar mass.
- f_sat / b / n [h³ Mpc⁻³] at z = 0.3:

| Setting | X-ray (L_X > 10^43) | agn_ir | agn_radio (> 10²³ W/Hz) |
| --- | --- | --- | --- |
| defaults | 0.0105 / 0.993 / 1.92e-4 | 0.0090 / 0.935 / 3.12e-4 | 0.155 / 1.462 / 2.83e-4 |
| log10_a_q = −0.5 | 0.0092 / 0.986 / 1.97e-4 | 0.0074 / 0.931 / 3.23e-4 | — |
| gamma_sat = 0.5 | 0.0061 / 0.987 / 1.91e-4 | 0.0053 / 0.929 / 3.11e-4 | — |
| gamma_sat = 1.0 | 0.0042 / 0.985 / 1.91e-4 | 0.0037 / 0.928 / 3.11e-4 | — |
| f_sat_rl = 0.3 | — | — | 0.052 / 1.354 / 2.53e-4 |
| gamma_sat_rl = 0.5 | — | — | 0.078 / 1.341 / 2.60e-4 |
| kappa_rl = 0.5 | — | — | 0.137 / 1.457 / 3.20e-4 |
| kappa_rl = 1.0 | — | — | 0.127 / 1.441 / 3.47e-4 |
| kappa_rl = 0.5, pivot 14 | — | — | 0.151 / 1.467 / 2.90e-4 |
| log10_a_sf_rl = −0.4 | — | — | 0.161 / 1.497 / 2.83e-4 |
| a_q −0.5, γ_sat 0.5, f_sat_rl 0.3, κ_RL 0.5 | 0.0055 / 0.981 / 1.96e-4 | 0.0046 / 0.927 / 3.23e-4 | 0.046 / 1.363 / 2.89e-4 |

- The satellite fractions now fall monotonically with γ_sat and γ_sat^RL, and with log10_a_q at the published quenching. κ_RL > 0 lowers the radio satellite fraction, but it does not raise the bias: at the stage-8 jet defaults f_RL is already one above 10^11.4 M⊙ at z = 0.3 (0.06, 0.28 and 1.0 at log M* = 10.5, 11 and 11.5), so the jets it adds are those of group centrals of about 10^11 M⊙. κ_RL can only place jets at cluster centres together with a lower γ_RL or a smaller f_RL at high mass.
- At log10_a_q = −0.5 the selected X-ray AGN number moves by +2.7 % (L_X > 10^43).

## 6. Open questions

- SPHEREx local IR AGN sample (0.02 < z < 0.3, selection on the rest 3.5–4.5 µm hot-dust share or f(3.7 µm)/f(1.6 µm)): **postponed** until the SPHEREx High Reliability Source Catalog (due August 2027); there is no SPHEREx catalogue yet, and the design note is kept with the private development records.

- The jet-mode defaults are fitted (stage 8). Open: δ1_j sits on its lower bound (−1), so the λ_j distribution wants a narrower peak than the box allows; γ_RL = 3.95 puts every galaxy above ~10^10.3 M⊙ in the jet mode at z ≈ 2; σ_cav = 0.54 dex is 3σ below its prior. The core (R4) alone exceeds the local radio-AGN LF of Sabater+19 by 0.4–1.0 dex at 10²²–10²⁴ W/Hz, so jet + core cannot fit the samples of all radio AGN (χ²/ν = 11.8); R4 needs its own revision.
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

## 7. References of the review (Parts 1–2)

Copied from the review doc (rev 25). Every arXiv identifier was checked by search there, and the equations and values were read from the papers marked ✓. The journal volumes and pages are from memory and need checking before citing. Parts 1–2 of the doc, the survey of how other codes inject AGN heat, are not copied here; the plan uses only their conclusions.

| Reference | What it provides | Link |
| --- | --- | --- |
| Di Matteo, Springel & Hernquist 2005, Nature 433, 604 | Thermal quasar feedback, ε_f = 0.05 | astro-ph/0502199 |
| Springel, Di Matteo & Hernquist 2005, MNRAS 361, 776 | Bondi accretion with α = 100 in SPH | astro-ph/0411108 |
| Booth & Schaye 2009, MNRAS 398, 53 ✓ | β boost, ΔT_min = 10⁸ K, E_crit, ε_f = 0.15 | 0904.2572, ADS |
| Schaye et al. 2015, MNRAS 446, 521 (EAGLE) ✓ | C_visc, ΔT_AGN = 10^8.5 K | 1407.7040 |
| Rosas-Guevara et al. 2015, MNRAS 454, 1038 | Viscous Bondi accretion | 1312.0598, ADS |
| Le Brun et al. 2014, MNRAS 441, 1270 (cosmo-OWLS) | ΔT_AGN = 10^8.0–10^8.7 K | 1312.5462 |
| McCarthy et al. 2017, MNRAS 465, 2936 (BAHAMAS) | ΔT_AGN = 10^7.8 K calibrated on gas fractions | 1603.02702 |
| Schaye et al. 2023, MNRAS 526, 4978 (FLAMINGO) | Calibrated thermal AGN feedback | 2306.04024 |
| Kugel et al. 2023, MNRAS 526, 6103 | Emulator calibration of FLAMINGO | 2306.05492 |
| Sijacki et al. 2007, MNRAS 380, 877 | Quasar heating plus radio bubbles | 0705.2238 |
| Sijacki et al. 2008, MNRAS 387, 1403 | Cosmic-ray AGN bubbles | 0801.3285 |
| Dubois et al. 2012, MNRAS 420, 2662 | Dual quasar and jet modes in AMR | 1108.0110 |
| Weinberger et al. 2017, MNRAS 465, 3291 (IllustrisTNG) ✓ | χ switch, ε_f,high = 0.1, ε_f,kin ≤ 0.2, f_re = 20 | 1607.03486 |
| Henden et al. 2018, MNRAS 479, 5385 (FABLE) | TNG-like model retuned for groups and clusters | 1804.05064 |
| Davé et al. 2019, MNRAS 486, 2827 (SIMBA) ✓ | Torque-limited accretion, jets, X-ray heating | 1901.10203, ADS |
| Croton et al. 2006, MNRAS 365, 11 ✓ | Radio-mode heating against cooling, κ_AGN | astro-ph/0508046, ADS |
| Bower et al. 2006, MNRAS 370, 645 | α_cool, ε_SMBH switch | astro-ph/0511338 |
| Somerville et al. 2008, MNRAS 391, 481 ✓ | Cooling-flow Bondi radio mode, κ_radio | 0808.1227 |
| Henriques et al. 2015, MNRAS 451, 2663 (L-Galaxies) | Radio mode ∝ M_BH M_hot | 1410.0365 |
| Croton et al. 2016, ApJS 222, 22 (SAGE) ✓ | κ_R, heating radius, quasar winds | 1601.04709 |
| Fontanot et al. 2020, MNRAS 496, 3943 (GAEA) ✓ | Radio and cold-mode accretion, quasar winds | 2002.10576 |
| Mead et al. 2021, MNRAS 502, 1401 (HMcode-2020) ✓ | T_AGN in a halo model | 2009.01858 |
| Ostriker, Bode & Babul 2005, ApJ 634, 964 | Polytropic ICM with feedback energy | astro-ph/0504334 |
| Bode, Ostriker & Vikhlinin 2009, ApJ 700, 989 | ε_f M_* c² calibrated on X-ray clusters | 0905.3748 |
| Shaw et al. 2010, ApJ 725, 1452 ✓ | Energy equation for tSZ halo model | 1006.1945 |
| Sharma et al. 2012, MNRAS 420, 3174 | t_cool/t_ff ≈ 10 thermal instability | 1106.4816 |
| Voit et al. 2015, Nature 519, 203 | Precipitation-regulated feedback | 1409.1598 |
| King 2003, ApJ 596, L27 | Momentum-driven winds, M–σ | astro-ph/0308342 |
| Murray, Quataert & Thompson 2005, ApJ 618, 569 | Radiation-pressure-driven winds | astro-ph/0406070 |
| Sazonov et al. 2005, MNRAS 358, 168 | Compton and photo-ionisation heating | astro-ph/0411086 |
| Choi et al. 2012, ApJ 754, 125 | Mechanical plus X-ray feedback | 1205.2082 |
| Costa et al. 2018, MNRAS 479, 2079 | Trapped IR radiation pressure | 1709.08638 |
| Pfrommer 2013, ApJ 779, 10 | Cosmic-ray heating in M87 | 1303.5443 |
| Silk & Rees 1998, A&A 331, L1 | Energy argument for M_BH–σ | astro-ph/9801013 |
| Fabian 2012, ARA&A 50, 455 | Observational review | 1204.4114 |
| Somerville & Davé 2015, ARA&A 53, 51 | Review of models | 1412.2712 |
