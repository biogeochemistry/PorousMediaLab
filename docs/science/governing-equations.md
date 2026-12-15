# Governing Equations

PorousMediaLab solves coupled biogeochemical reaction networks in 0D batch reactors, 1D saturated or compacted porous columns, and variably saturated 1D soil columns.

## 0D batch reactors (`Batch`)

In a closed well-mixed reactor (or $N$ independent cells), species concentrations $C_k(t)$ evolve according to:

$$\frac{\mathrm{d}C_k}{\mathrm{d}t} = \sum_{r} \nu_{k,r}\, R_r(\mathbf{C}, t)$$

where $\nu_{k,r}$ is the stoichiometric coefficient of species $k$ in reaction $r$ and $R_r$ is the reaction rate expression, coupled optionally to instantaneous Henry partitioning and acid-base charge-balance equilibrium.

## 1D reactive transport (`Column`)

For each transported species $k$ with carrier capacity $\kappa_k(x)$ per unit bulk volume, effective diffusivity $D_k(x)$, downward advective velocity $w_k$, and optional nonlocal exchange (bioirrigation) rate $\alpha_k(x)$ toward bath concentration $C_{0,k}(t)$:

$$\frac{\partial (\kappa_k C_k)}{\partial t} = -\frac{\partial J_k}{\partial x} - \theta_k \alpha_k (C_k - C_{0,k}) + \kappa_k \sum_{r} \nu_{k,r} \frac{\kappa_r}{\kappa_k} R_r(\mathbf{C}, t)$$

where the downward-positive total bulk flux is:

$$J_k = -\kappa_k D_k \frac{\partial C_k}{\partial x} + \kappa_k w_k C_k$$

Carrier capacity $\kappa_k$ is:

- $\kappa_k = \phi(x)$ for aqueous solutes (`phase='aqueous'`),
- $\kappa_k = 1 - \phi(x)$ for volume-based solids (`phase='solid'`, `density=None`),
- $\kappa_k = (1 - \phi(x))\rho_k(x)$ for mass-based solids (`phase='solid'`, `density=...`),
- $\kappa_k = \theta_k(x)$ for explicit-carrier species.

Because each declared reaction carries its own carrier capacity $\kappa_r$, cross-phase stoichiometry automatically preserves bulk mass:

$$\sum_k \kappa_k \left(\frac{\mathrm{d}C_k}{\mathrm{d}t}\right)_r = \kappa_r R_r \sum_k \nu_{k,r}$$

## Overlying finite reservoir (`Reservoir`)

Under `coupling='monolithic'`, an aqueous species coupled to a well-mixed overlying water box of effective height $H = V_{\text{contact}} / A_{\text{sed}}$ and external areal source $S$ obeys:

$$H \frac{\mathrm{d}C_{\text{top}}}{\mathrm{d}t} = -J_{\text{top}} - J_{\text{irr}} + S, \qquad C(0, t) = C_{\text{top}}(t)$$

where $J_{\text{top}}$ and $J_{\text{irr}}$ are inward-to-sediment diffusive/advective and nonlocal fluxes.

## Acid-base equilibrium and charge balance

For a system of monoprotic or polyprotic acids $a$ with total concentrations $T_a$, dissociation constants $K_{a,j}$, ionization fractions $\alpha_{a,j}(\text{pH})$ (summing to 1), explicit ions $i$ with charge $z_i$, and optional signed background charge $C_{\text{Bg}}$:

$$[\text{H}^+] - \frac{K_w}{[\text{H}^+]} + \gamma \left( C_{\text{Bg}} + \sum_i z_i C_i + \sum_a T_a \sum_j z_{a,j} \alpha_{a,j}(\text{pH}) \right) = 0$$

where $\gamma$ (`conc_to_molar`) converts model concentration units to $\text{mol}\,\text{L}^{-1}$ and $\text{pH} = -\log_{10}[\text{H}^+]$.

## Henry and linear sorption partitioning

For an aqueous species $C_{\text{aq}}$ and gas or solid partner $C_{\text{p}}$ with dimensionless ratio $H_{cc} = C_{\text{aq}} / C_{\text{p}}$, instantaneous partitioning conserves bulk mass $\kappa_{\text{aq}} C_{\text{aq}} + \kappa_{\text{p}} C_{\text{p}}$ while enforcing $C_{\text{aq}} = H_{cc} C_{\text{p}}$.

## Variably saturated water flow (`RichardsModel`)

With upward elevation $z$, pressure head $\psi$, volumetric water content $\theta(\psi)$, effective saturation $S_e(\psi)$, and specific storage $S_s$:

$$\frac{\partial S}{\partial t} = -\frac{\partial q}{\partial z}, \qquad q = -K(\psi)\left(\frac{\partial \psi}{\partial z} + 1\right), \qquad S(\psi) = \theta(\psi) + S_s \int_0^\psi S_e(h)\,\mathrm{d}h$$

When mapped onto a `Column` via `model.to_column(column)`, the downward Darcy flux $q_{\text{col}}(x, t)$, volumetric water content $\theta(x, t)$, and total storage $S(x, t)$ drive conservative transient solute transport:

$$\frac{\partial (S C)}{\partial t} = -\frac{\partial}{\partial x}\left(-\theta D \frac{\partial C}{\partial x} + q_{\text{col}} C\right) + \text{reactions}$$
