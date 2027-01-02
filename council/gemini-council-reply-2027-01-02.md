Here is my adversarial review of the proposed v0.2.0 remediation plan.

---

### (a) Which Repair I Would Attack First and How

**Target: The combined repair of TP-003 and TP-005 (Cell margins + Richardson derivative heuristic).**

#### Why:
Replacing a dyadic grid with a "non-dyadic cross-check schedule" while downgrading the name from "certified" to "heuristic" is classic security theater. It concedes that the math is unverified while still vending a verdict that downstream users will treat as a filter. If a library claims to audit energy conditions across spacetime cells, sampling and Richardson extrapolation without verified enclosure bounds is structurally unsound regardless of the grid ratio.

#### The Attack Vector:
1. **Targeting the non-dyadic Richardson schedule:** 
   Let the library select an arbitrary step-ratio sequence (e.g., $r = 3$ or $r = \sqrt{2}$). Construct an adversarial metric perturbation $h_{\mu\nu}(x)$ using a localized high-frequency wave packet or Fourier mode tuned to the library’s specific sampling base:
   $$f(x) = \epsilon \cos(\omega \cdot x + \phi)$$
   Choose $\omega$ such that the sample nodes at $x_0 \pm h_k$ align precisely with the zeros or nodes of the perturbation's finite-difference stencil, while the true curvature/stress-tensor derivatives inside the cell oscillate violently with amplitude $\sim \epsilon \omega^2$.
2. **Sub-grid dipping attack (breaking the cell outcome):**
   Construct a metric where the stress-energy tensor $T_{\mu\nu} u^\mu u^\nu$ has an interior dip of depth $-1.0$ localized in a narrow support $[x_c - \delta, x_c + \delta]$ situated between the finite sampling points. 
3. **Execution & Failure condition:**
   The Richardson estimator will compare two non-dyadic stencils, find agreement within $\epsilon_{\text{tol}}$ (because both stencils undersample the frequency $\omega$), declare low truncation error, and classify the cell as passing or return a falsely narrow margin, completely missing the interior violation. If it returns anything other than `INDETERMINATE`, the repair is broken.

*(Secondary immediate attack: **TP-002** metric Gram–Schmidt. Standard Gram–Schmidt on pseudo-Riemannian manifolds fails on lightlike/null vectors where $g(v, v) = 0$. Feeding a null tetrad or null dust configuration into metric Gram–Schmidt will cause zero-division or severe pivot degradation unless it implements modified pseudo-Gram–Schmidt with signature tracking and null-pivot detection.)*

---

### (b) Defect Classes Missing From This List

1. **Pseudo-Riemannian Metric Degeneracy and Null-Cone Failure (Signature Singularities):**
   - Energy-condition checking requires an explicit, invariant signature check (e.g., $(-, +, +, +)$). At coordinate horizons (e.g., Schwarzschild $r=2M$) or near coordinate singularities, $\det(g) \to 0$ or changes sign.
   - The current list does not test whether tetrad construction, tensor inversion, or Christoffel evaluations catch metric degeneracy before entering linear algebra routines, causing catastrophic cancellation or silent sign flips in energy-density projections.

2. **Jordan Block Degeneracy in Segre/Hawking-Ellis Spectral Classification:**
   - TP-004 addresses rapidity-40 boost instability (a floating-point/boost issue for Type I), but misses **algebraically special, non-diagonalizable stress tensors**. 
   - A null dust / pure radiation field ($T_{ab} = \Phi k_a k_b$ with $k^a k_a = 0$) or Type II/III/IV Segre types possess non-trivial Jordan blocks. Standard eigensolvers computing eigenvalues/spectral margins either fail to converge, split degenerate eigenvalues spuriously, or yield non-orthogonal eigenbases.

3. **Silent Precision Demotion and Leaky `mpmath` Contexts:**
   - Even if `mpmath` numbers are passed end-to-end, operations combining `mpmath.mpf` with NumPy arrays, SciPy routines, or math built-ins silently coerce values back to standard IEEE 754 float64.
   - Furthermore, `mpmath` relies on a global context (`mp.dps`). If concurrency (multithreading) is used during cell-wise grid evaluations, threads mutating `mp.dps` corrupt precision across concurrent evaluations without raising exceptions.

4. **Sign Convention and Contraction Index-Order Ambiguity:**
   - GR codes are plagued by convention collisions: $(-, +, +, +)$ vs $(+, -, -, -)$, and $R^\mu{}_{\nu\alpha\beta} = \partial_\alpha \Gamma^\mu_{\nu\beta} - \dots$ vs opposite sign.
   - If an input tensor $T_{\mu\nu}$ is contracted using an unverified metric signature, the Null Energy Condition ($T_{\mu\nu} k^\mu k^\nu \ge 0$) silently inverts into $\le 0$. There is no automated contract-check verifying consistency between the user-supplied metric signature and the tensor convention.

---

### (c) Evidence Required to Close Findings

No issue is closed based on code inspection. Every defect requires an executable proof suite in CI under the following terms:

| Defect | Evidence Required to Close |
| :--- | :--- |
| **TP-001** | **Exact boundary unit test:** Ingestion of exact edge margins (e.g., $-10^{-4000}$, $-10^{-308}$, $-0.0$, $+0.0$) through the entire API stack. The output type must strictly retain `mpmath.mpf` (or equivalent arbitrary-precision scalar). An explicit assertion that passing a negative subnormal or underflow value *cannot* evaluate to `margin >= 0` under any Boolean cast. |
| **TP-002** | **Gated rejection proof:** (1) A test with an un-orthonormalized tetrad where the frame deviation $\delta = \|e_a \cdot e_b - \eta_{ab}\| > \tau$ triggers a hard failure or forced `INDETERMINATE` verdict. (2) Stress-testing the metric Gram–Schmidt routine with near-null vectors ($g(v, v) < 10^{-50}$); the routine must detect the isotropic vector and abort/branch rather than dividing by near-zero. |
| **TP-003** | **Enclosure verification, not heuristic sampling:** Cell checking cannot be marked "resolved" if it merely samples points and outputs a Boolean pass. To close, the API must either: (a) Use interval arithmetic (e.g., Arb/`python-flint`) to prove mathematical bounds across the whole box; or (b) Explicitly return `INDETERMINATE` whenever the Lipschitz bound / mesh granularity ratio cannot rule out an interior zero-crossing. |
| **TP-004** | **Boost-invariance fuzzing:** A test suite generating random exact Type-I stress tensors, applying Lorentz boosts with rapidities $\eta \in [1, 100]$ along arbitrary spatial unit vectors, and asserting that the Segre classification invariant remains Type I across all $\eta$. |
| **TP-005** | **Adversarial frequency sweep:** A property-based test (e.g., Hypothesis) that synthesizes synthetic metric variations with frequencies $\omega$ spanning $10^{-3}$ to $10^6$ times the stencil base step. The estimator must return `INDETERMINATE` whenever truncation error bounds cannot be verified, and must never report an error estimate that is smaller than the true error. |

**Final Condition:** A single silent pass on an adversarial input reopens the defect immediately.