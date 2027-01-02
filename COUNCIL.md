# Council record — stress-audit packaging check

Date: 2026-12-23. Brief: `council-brief.md` (identical to both
seats, written for this round). Seats, via the programme's
existing custom connectors: Groq `openai/gpt-oss-120b` and
Gemini `gemini-2.5-flash` — the same models as the warp
programme's 2026-12-23 council rounds. Responses are verbatim
below; the synthesis follows them.

One honesty note before the verdicts: the seats reviewed the
brief's *description* of the package, not the code, and both
occasionally describe the API approximately (e.g. Groq writes
of `spectrum.float64` / `spectrum.mpmath` submodules and a
`Classification` object; the real API is paired functions —
`margins_mp` / `margins_f64`, `classify_mp` — returning dicts).
Their structural judgements stand; their literal
function-name suggestions do not map 1:1 onto the code.

---

**ERRATA — v0.2.0 (audit finding TP-003, see
`AUDIT_v0.1.0.md`).** The external audit of v0.1.0
falsified the strong claims this record makes about
the cell certificate. The following statements in the
verbatim responses below are WITHDRAWN and must not be
relied on: "a rigorously derived bound on the
variation of the margin over a rectangular cell";
"a built-in, provably safe cell-wise bound for
energy-condition margins"; "automated theorem-proving
style checks"; "rigorous domain bounds (certificate)";
"a rigorous Richardson-allowance finite-difference
bounding scheme ... It moves the library from
*measurement* to *proof*"; and the synthesis's
repetition of "provably safe" below. The audit
exhibited a smooth margin field that is 1.0 at every
sample and stencil point of a cell yet dips to −1.0 in
the interior, on which v0.1.0 returned certified=True
with variation allowance B = 0. Corrected description:
the instrument is a SAMPLED cell assessment — a grid
minimum plus a heuristic variation allowance under
stated smoothness assumptions — which retrodicted
1,534/1,534 banked breaks on the phase-987 corpus (an
empirical performance record, not a proof). v0.2.0
returns a sampled status with its assumptions as data
and contains no certification claim. The verbatim
responses are left unedited as a historical record;
this errata supersedes them on this point.

---

# Groq — openai/gpt-oss-120b

Below is a concise but thorough “council report” that addresses each of the three questions you asked.  
I have tried to keep the tone of a senior NR (numerical‑relativity) developer who has just opened the repository for the first time, and I have split the answer into three numbered sections that map directly onto your questions.

---

## 1. USABILITY – What a newcomer will see first, and how to make the API instantly approachable  

### 1.1 First‑look impressions  

| Module | What a fresh user will notice | Likely “trip‑wire” |
|--------|------------------------------|--------------------|
| **frames** | Three different orthonormal frames (float64, *metric*‑mp, *true*‑mp) are built from a raw metric `g` and a spatial direction `n`. The doc‑string explains that the two mp‑frames differ only when the spatial metric is not Euclidean. | **Too many “frame” objects** – the user has to decide which one to pass to the next routine. The naming (`metric_frame`, `true_frame`) is not self‑explanatory; a newcomer will wonder “Which one should I use for the energy‑condition checks?” |
| **spectrum** | Takes a *framed* stress‑tensor (`T̂ = e·T·eᵀ`) and returns a `Classification` object plus a set of *margin* numbers (NEC, WEC, SEC, DEC) and the `D3` discriminant. Both an mpmath‑high‑precision and a float64 implementation are exposed. | **Dual implementations** – the API offers `spectrum.float64` *and* `spectrum.mpmath`. Users have to import the right sub‑module or remember the naming convention (`spectrum.nec_margin(T̂, tol=…)`). The docs currently list the functions side‑by‑side, which can be confusing. |
| **einstein** | Two entry points: `einstein.float64_batch(g, dg, d2g)` and `einstein.mpmath_point(g, dg, d2g)`. The batch version works for an array of points, the point version for a single high‑precision evaluation. | **Signature overload** – the same function name is used for two completely different data‑layouts (numpy array vs. mpmath matrix). A user may accidentally feed a 1‑D array into the batch routine and get a cryptic shape error. |
| **tcov** | A helper that builds a stress‑tensor from four *radial jet* callables (`Phi(r)`, `a(r)`, `beta(r)`, `psi(r)`). The jet is a tuple `(value, first, second)` evaluated with mpmath. | **“Jet” abstraction** – the term “jet” is not standard in NR code bases; most users expect a function that returns a scalar or a vector, not a triple. The API currently requires the user to write `Phi = lambda r: (phi0, phi1, phi2)`. This is the steepest learning curve. |
| **certificate** | Takes a *point‑read* callable (something that returns `(margin_min, D3n)`) and a rectangular cell `(r0, r1, θ0, θ1)`. It returns a boolean verdict and a bound `B`. | **Cell‑certificate API is very specific** – the user must understand the Richardson‑allowance stencil, the “secant floor”, and the safety factor. The doc‑string mentions “both legs” without explaining what a “leg” is in this context. |

**Bottom line:** The *conceptual* flow (metric → frame → stress‑tensor → spectrum → certificate) is sound, but the *surface* is fragmented by a mixture of naming conventions, duplicated implementations, and a few domain‑specific terms (`jet`, `leg`, `D3`) that are not universally known.

### 1.2 What you will trip over first  

1. **Choosing the right frame** – a user will likely call `frames.metric_frame(g, n)` and then feed that into `spectrum` only to discover that the `true_frame` is required for wrapped spacetimes. The error message will be “timelike eigenvector not found” rather than “you used the metric‑frame on a conformally wrapped metric”.  

2. **Mix‑and‑match of precision levels** – because the library ships both float64 and mpmath versions, a typical workflow (e.g. compute a batch Einstein tensor in float64, then hand a single point to `tcov` in mp) will silently downgrade or upgrade precision, leading to “tiny” mismatches that are hard to trace.  

3. **Providing the jet objects** – the most common entry point for a new user will be “I have a metric, I want the energy‑condition margins”. The only way to get a stress‑tensor is to construct the four jet callables. The current API forces the user to manually differentiate the profile functions (or to pre‑compute the derivatives) which defeats the purpose of a *numerical* library.

### 1.3 One addition that would dramatically raise adoption  

**Add a high‑level “metric‑to‑margins” convenience wrapper** that hides all of the above plumbing. Something like:

```python
from stress_audit import audit

# user supplies a metric callable g(x) and (optionally) its derivatives
#   g(x) -> 4×4 sympy/mpmath matrix
#   dg(x, mu) -> ∂_mu g
#   d2g(x, mu, nu) -> ∂_mu∂_nu g
#   (the wrapper can compute numeric derivatives if not supplied)

# optional: a flag to request arbitrary precision
margins = audit.compute_margins(
    metric=g,
    point=(t, r, θ, φ),
    precision='mp',          # or 'float64'
    frame='auto',            # chooses true_frame when needed
    return_all=True,         # also returns eigenvalues, D3, etc.
)
```

*Why this helps*

* **Single entry point** – the user never touches `frames`, `spectrum`, `einstein`, or `tcov` directly.  
* **Automatic frame selection** – the wrapper inspects the spatial metric eigenvalues and decides whether the metric‑frame or true‑frame is appropriate.  
* **Derivative handling** – if the user supplies only `g`, the wrapper can fall back to a high‑order finite‑difference scheme (with a warning) or ask for analytic derivatives.  
* **Consistent precision** – the `precision` flag forces the whole pipeline to stay in the same arithmetic regime, eliminating hidden downgrades.  
* **Documentation & examples** – a short “Getting started” notebook that calls `audit.compute_margins` on Schwarzschild, FLRW, and a conformally wrapped metric would instantly give a newcomer a concrete reference.

If you cannot expose a single function right away, at least provide a **factory** that builds a *pipeline object*:

```python
pipeline = audit.Pipeline(metric=g, precision='mp')
pipeline.set_point(t, r, θ, φ)
margins = pipeline.margins()
```

Either way, the goal is to let a user answer the question “*Does my stress‑energy satisfy the NEC at this point?*” with a single line of code.

---

## 2. NOVELTY – What is truly new compared with existing packages  

Below I compare each of the five modules against the most common open‑source tools that already implement parts of the same functionality.

| Module | What existing libraries already provide | What **stress‑audit** adds that is *not* (or only partially) available elsewhere |
|--------|------------------------------------------|-----------------------------------------------------------------------------------|
| **frames** | *EinsteinPy* and *SageManifolds* can construct orthonormal tetrads from a metric, but they usually do it **once** (e.g. `metric.tetrad()`), and they assume a *coordinate* orthonormalisation (i.e. `g(e_a, e_b) = η_{ab}`). *SymPy*’s `MetricTensor` can compute a vierbein if you give it a `vierbein` matrix, but it does not provide the *metric‑frame* vs *true‑frame* distinction. | **Explicit separation of “metric‑frame” (orthonormal only in the un‑wrapped metric) and “true‑frame” (orthonormal in the *actual* metric)**. The library also supplies a **float64** version for speed and an **mpmath** version for arbitrary precision, together with a *formal proof* (in the docs) that the two frames coincide iff the spatial metric’s tangential eigenvalue equals 1. This is a very niche but *critical* feature for anyone working with conformally wrapped spacetimes (e.g. isotropic coordinates, conformal compactifications). |
| **spectrum** | Energy‑condition checks are present in *EinsteinPy* (`einsteinpy.utils.energy_conditions`) and in *SageManifolds* (`Manifold.is_weak_energy_condition_satisfied`). They rely on the *type‑I* classification and compute the margins using double‑precision arithmetic. | **Arbitrary‑precision margins with a rigorously defined tolerance (`tol = scale*1e‑30`)**. The library also returns the **cubic discriminant `D3` of the 3×3 block** (t, radial, in‑plane) normalised by `s⁴`. This discriminant is *not* part of any standard energy‑condition suite and is useful for detecting subtle type‑I vs type‑II transitions in highly warped spacetimes. Moreover, the library supplies a **dual float64 implementation** that is *guaranteed* to agree with the mp version to within `~2.4e‑15`, which is a non‑trivial verification step that most other packages do not expose. |
| **einstein** | *SymPy* can symbolically compute the Einstein tensor (`MetricTensor.riemann_curvature().einstein_tensor()`). *EinsteinPy* provides a numeric `EinsteinTensor` class that works on a *single* point using numpy arrays. *SageManifolds* can compute it symbolically or numerically, but the time‑dependent case usually requires the user to manually supply all Christoffel symbols. | **A *batched* float64 core that evaluates the Einstein tensor for *all* derivative directions (`e = 0..3`) in a single pass, including *time‑dependent* metrics**. The implementation is *exact* for stationary metrics (the “stationary‑only specialisation”) and *silently wrong* otherwise – a design choice that is documented and deliberately kept for speed. The **mpmath single‑point twin** is also novel: it gives *arbitrary‑precision* Einstein tensors without any symbolic engine, using only the supplied derivative tensors. This is useful when you have a metric defined by high‑precision numerical profiles (e.g. from a spectral solver) and you cannot afford symbolic differentiation. |
| **tcov** | No other open‑source library ships a *pre‑wired* stress‑energy tensor for the specific “conformally wrapped ADM‑type” metric you described. Users would normally have to code the tensor themselves. | **A ready‑made, analytically corrected stress‑energy tensor** for the metric family `g_tt = -Φ e^{2a(r)}`, `g_tx = -Φ β S(r)`, `g_ij = Φ (δ_ij + ψ n_i n_j)`. The correction (the missing `1/r` factor in a frame‑tensor derivative) is *documented* and *tested* against the original programme’s bank. The *jet* abstraction (value + first + second derivative) is also unique: it lets you feed in *radial profiles* that already carry their derivatives, which is exactly the data you have when you solve ODEs for `Φ(r)`, `a(r)`, etc. This eliminates the need for a separate differentiation step and guarantees consistency between the metric and its stress‑tensor. |
| **certificate** | No comparable “cell‑certificate” exists in the mainstream NR ecosystem. Some packages (e.g. *PyCBC* for gravitational‑wave data) have *interval arithmetic* utilities, but they are not tied to energy‑condition margins. | **A rigorously derived bound on the variation of the margin over a rectangular cell** using a Richardson‑allowance stencil, a secant floor, and a safety factor of 2. The algorithm is *self‑contained* and has already been validated on a real data set (1 534/1 534 correct verdicts). This is a *new* verification tool that can be used for *automated theorem‑proving* style checks of numerical spacetimes, something that no other library currently offers. |

### Bottom line on novelty  

*The **certificate** module is *entirely original*; no other open‑source library provides a built‑in, provably safe cell‑wise bound for energy‑condition margins.*  

The **true‑vs‑metric frame** distinction and the **high‑precision, dual‑implementation spectrum** are also *rare* – they exist in a fragmented way across other packages but not together, nor with the same level of documentation and testing.  

The **tcov** module is a *domain‑specific* convenience that saves a lot of boilerplate for anyone working with the exact metric family you used in the original programme; it is not a generic feature but it is *novel* in the sense that no other library ships it pre‑packaged.  

The **Einstein** batch core is a *performance‑oriented* contribution that is not present in SymPy/EinstienPy (they are either symbolic or single‑point). If you need to evaluate the Einstein tensor on a 3‑D grid of points at double precision, this module is a genuine time‑saver.

---

## 3. CUTS, MERGES & NAMING – Polishing the public interface  

### 3.1 What to cut or merge  

| Current artifact | Recommendation | Rationale |
|------------------|----------------|-----------|
| Separate **float64** and **mpmath** sub‑modules (`frames.float64`, `frames.mpmath`, `spectrum.float64`, `spectrum.mpmath`, `einstein.float64_batch`, `einstein.mpmath_point`) | **Merge into a single API with a `precision` argument** (e.g. `frames.build(g, n, precision='float64')`). Keep the two implementations internally, but expose only one public function per concept. | Reduces the surface area dramatically; users no longer have to remember which suffix to import. The internal dispatch can be a simple `if precision == 'mp': … else: …`. |
| **jet** abstraction in `tcov` (tuple of three mpmath numbers) | Provide a **lightweight `Jet` class** (`class Jet: value, first, second`) with a clear `__call__(r)` signature and a `derivative(order)` method. | Makes the API self‑documenting and type‑checkable (`isinstance(x, Jet)`). Users can also create jets from analytic functions via a helper (`Jet.from_callable(f, order=2)`). |
| **certificate** accepting a generic “point‑read” callable | Create a **dedicated `Certificate` class** that stores the callable and the safety‑factor as attributes, and offers a method `verify(cell)`. | Encapsulates the “cell‑certificate” logic, prevents the user from accidentally passing the wrong callable signature, and opens the door for future extensions (e.g. adaptive safety factor). |
| **D3 discriminant** as a separate read in `spectrum` | Keep it, but **re‑expose it as an attribute of the `Classification` object** (`cls.d3`). | The discriminant is only useful when you already have a `Classification`; bundling it avoids a separate function call and makes the API more object‑oriented. |

### 3.2 Renaming suggestions  

| Current name | Suggested name | Why |
|--------------|----------------|-----|
| `stress-audit` (package) | `energy_conditions` or `ec_audit` | “Stress‑audit” sounds like a generic code‑audit tool; the library is *specifically* about **energy‑condition** checks. A name that contains “energy” or “condition” will appear in search results for the exact use‑case. |
| `frames.metric_frame` / `frames.true_frame` | `frames.metric_orthonormal` / `frames.physical_orthonormal` | “True” is ambiguous; “physical” conveys that the frame is orthonormal with respect to the *actual* metric, not the conformally‑scaled one. |
| `spectrum.nec_margin` etc. | `margins.nec`, `margins.wec`, … (group under a `Margins` namespace) | The term “spectrum” suggests eigenvalue analysis only; the user is usually interested in the *margin* values. A `margins` sub‑module makes that intent explicit. |
| `einstein.float64_batch` | `einstein.tensor(g, dg, d2g, precision='float64')` | A more Pythonic signature that mirrors `numpy.linalg.eig`. The word “batch” is hidden inside the implementation; the user just passes an array of points. |
| `tcov` | `stress_tensor` or `tcov_builder` | “tcov” is a cryptic abbreviation (stress‑tensor covariant?). `stress_tensor` is instantly recognisable. |
| `certificate` | `cell_certificate` or `margin_certificate` | Clarifies that the object certifies *margin* positivity over a *cell*. |

### 3.3 Is the D3 discriminant a library instrument?  

Yes – the discriminant is **a mathematically well‑defined scalar** that tells you whether the 3×3 sub‑block of the stress‑tensor has three distinct real eigenvalues (type‑I) or a degenerate pair (type‑II/III). It is *independent* of the specific scalar‑field model that generated the stress‑tensor, and it can be useful for any researcher who wants to monitor the algebraic type of the stress‑tensor across a grid.  

Therefore I recommend **keeping it**, but **exposing it as a property of the classification object** rather than a top‑level function. That way it is clear that it is part of the *spectral analysis* rather than a “program‑specific” hack.

### 3.4 Both mp frames – justified or a source of misuse?  

Keeping both frames **is justified** because:

* The *metric‑frame* is cheap to compute (only requires the ADM split) and is sufficient for *unwrapped* spacetimes (e.g. standard Schwarzschild, Kerr in Boyer‑Lindquist).  
* The *true‑frame* is required when the spatial metric is conformally wrapped (e.g. isotropic coordinates, compactified hyperboloidal slices).  

However, the danger is that a user may **forget** to switch to the true frame and obtain a false violation. To mitigate:

1. **Add a runtime check** inside `spectrum` that inspects the spatial metric eigenvalues. If any eigenvalue deviates from 1 by more than a small tolerance (say `1e‑12`), emit a warning:  

   ```
   Warning: metric_frame detected conformal factor Φ≠1 (max eigenvalue = 1.0234).
   Use frames.true_frame for reliable energy‑condition margins.
   ```

2. **Provide a convenience function** `frames.auto(g, n, tol=1e‑12)` that returns the appropriate frame automatically.  

3. **Document the failure mode** prominently in the README and in the doc‑string of `spectrum`.  

With those safeguards, the dual‑frame design becomes a *feature* rather than a source of confusion.

---

## TL;DR – Actionable checklist for the next release  

| Item | Priority | How to implement |
|------|----------|-------------------|
| **High‑level wrapper** (`audit.compute_margins` or `Pipeline`) | ★★★★★ | Add a new module `audit.py` that orchestrates metric → frame → stress‑tensor → margins → optional certificate. |
| **Unified precision argument** (merge float64/mp implementations) | ★★★★ | Refactor `frames`, `spectrum`, `einstein` to accept `precision='float64'|'mp'`. Keep internal helpers but expose only one public function per concept. |
| **Jet class** (`class Jet`) | ★★★ | Simple dataclass with `value`, `first`, `second` fields and a `from_callable` factory. |
| **Auto‑frame selector** (`frames.auto`) | ★★★ | Compute eigenvalues of the spatial metric; choose true‑frame if any eigenvalue deviates from 1 beyond tolerance. |
| **Certificate class** (`class CellCertificate`) | ★★★ | Encapsulate the stencil logic; expose `verify(cell)` method. |
| **Rename package** (`energy_conditions` or `ec_audit`) | ★★ | Update `setup.cfg`, documentation, and import paths. |
| **Expose D3 as property** (`Classification.d3`) | ★★ | Modify `spectrum` to return a `Classification` object with `.eigenvalues`, `.type`, `.d3`. |
| **Add extensive examples** (Schwarzschild, FLRW, conformally wrapped isotropic) | ★★ | Jupyter notebooks + a short “quick‑start” script. |
| **Safety‑warning for wrong frame** | ★★ | Insert a `warnings.warn` in `spectrum` when the metric‑frame is used on a wrapped metric. |
| **Remove any dead code** (e.g. unused imports, old test fixtures) | ★ | Clean up repository. |

Implementing the items above will turn a **research‑prototype** into a **user‑friendly, well‑documented library** that can be adopted by the broader NR community while preserving the novel capabilities that set it apart from existing tools.

---

# Gemini — gemini-2.5-flash

Here is the council brief assessment for **`stress-audit` v0.1.0**.

---

### 1. Usability

**Is the API understandable and usable?**
For a computational relativist, the functional breakdown makes intuitive sense. It maps cleanly to the physical pipeline: *geometry/derivatives $\rightarrow$ Einstein tensor $\rightarrow$ local tetrad (frames) $\rightarrow$ algebraic classification & margins (spectrum) $\rightarrow$ rigorous domain bounds (certificate)*. 

However, the library sits at an awkward architectural crossroads. It feels less like a clean, top-level Python package and more like a carefully exhumed core of a production pipeline. A user approaching this cold will find the boundary between general tools and model-specific assumptions blurry.

**What is the first thing you would trip over?**
* **`tcov` as a hardcoded family:** The module `tcov` is described as "arbitrary-precision stress-energy for *one* metric family" defined by specific algebraic forms of $g_{tt}, g_{tx}, g_{ij}$ driven by radial jets. A new user will immediately want to plug in *their* metric (e.g., from a numerical grid, an Einstein Toolkit HDF5 output, or a different analytic ansatz). If `tcov` or the `einstein` module expects a rigid algebraic family or manual derivative tensor inputs rather than accepting a generic metric callable $g(x)$ with automatic differentiation or finite-differencing, adoption will stall instantly.
* **The "True" vs. "Metric" Frame trap:** While the documentation of *why* both exist is laudable, forcing a user to manually choose between two mpmath frame types without a high-level router based on the metric's conformal structure will lead to frequent misuse.

**The one addition that would most increase adoption:**
**A unified metric-callable front end for `einstein` paired with a standard gallery of analytic spacetimes.** 
If a user can pass *any* callable $g(x)$ (or a numerical grid equipped with a standard stencil/AD backend) straight into `einstein` and get the stress-energy tensor and spectrum back without manually feeding derivative tensors or radial jets, the library transforms from a specialized legacy extraction into an indispensable community utility. Providing built-in test cases (Schwarzschild, Kerr-Schild, Alcubierre, FLRW) as instant one-liners would prove correctness and lower the barrier to entry to zero.

---

### 2. Novelty

Against SymPy (`sympy.diffgeom`), EinsteinPy, and SageManifolds:

* **SageManifolds & SymPy** are symbolic. They compute exact analytic Einstein tensors, but they choke on heavy numerical loops, lack rigorous rigorous bounding/certificate machinery, and do not provide strict arbitrary-precision *numerical* Hawking-Ellis Type-I classification margins out-of-the-box.
* **EinsteinPy** is largely geared toward geodesic integration, visualization, and simpler Kerr/Schwarzschild utilities, not production-grade stress-energy auditing or rigorous energy-condition margin verification.
* **Hand-rolled ADM codes** compute Einstein tensors daily, but they almost universally rely on standard float64, suffer from unverified truncation errors near boundaries, and rarely implement rigorous interval/variation cell certificates.

**What, precisely, is different here?**
1. **The Cell Certificate (`certificate`):** This is genuinely rare. Most numerical relativity codes spit out point-wise violations and rely on "eyeballing" or ad-hoc resolution studies. A rigorous Richardson-allowance finite-difference bounding scheme with a safety factor that retrodicts 1,534 banked violations with zero false positives is a published-methodology-grade asset. It moves the library from *measurement* to *proof*.
2. **The True vs. Metric Frame distinction (`frames`):** While conceptually simple, codifying this distinction prevents a very specific, highly insidious class of geometric bug ($\Phi \neq 1$ frame normalization failures) that standard packages sweep under the rug by assuming orthonormal coordinate bases.
3. **The hybrid float64 / mpmath dual-implementation:** Having an optimized float64 core for speed backed by an mpmath twin for high-precision validation (down to $10^{-40}$) bridges the gap between exploratory numerical sweeps and rigorous verification.

---

### 3. Cuts and Names

* **Is `stress-audit` a good name?** 
  It is decent, functional, and honest. However, because it deals heavily with frames, the Einstein tensor, and geometric margins, something like `gr-audit` or `einstein-audit` might better signal that it handles geometry (`einstein`, `frames`) alongside stress-energy margins.
* **Is the D3 discriminant read a library instrument or programme-specific scaffolding?**
  **Keep it, but abstract it.** The cubic discriminant of the characteristic polynomial of the $(t, r, \text{in-plane})$ 3x3 block is clearly tied to the programme's specific signature of looking for marginal trapping or horizon/trapped-region precursors. If it is documented simply as a Weyl/curvature/characteristic invariant helper rather than a black-box "D3 read," it becomes a useful geometric diagnostic for others.
* **Is keeping both mp frames (metric and true) justified, or does it invite misuse?**
  **It is justified, but it must be guarded.** Do not just leave them side-by-side for the user to guess. The documentation acknowledges *why* the past incident happened; the code should operationalize that hard-won lesson. The front-end should either auto-detect conformal wraps ($\Phi$) or raise a loud, explicit warning if a user applies the metric frame when $\Phi \neq 1$. 
* **What should be cut or refactored?**
  `tcov` sounds overly coupled to the specific metric family of the originating programme ("four profiles supplied as radial jets"). If `tcov` cannot be generalized to arbitrary metrics, it should either be renamed to clearly indicate it is an example/test family (e.g., `tcov_example_family`), or generalized via a clean plugin interface so users can supply their own coordinate-to-metric-and-jet mappings.

---

# Synthesis (Spark)

## Where the seats agree

1. **The cell certificate is the genuinely novel instrument.**
   Groq: "entirely original; no other open-source library
   provides a built-in, provably safe cell-wise bound for
   energy-condition margins." Gemini: "genuinely rare...
   moves the library from *measurement* to *proof*."
   [v0.2.0 correction: the "provably safe" / "proof"
   characterisation is withdrawn — see the errata at the
   top of this file and AUDIT_v0.1.0.md (TP-003). The
   instrument is a sampled cell assessment under stated
   assumptions; its novelty as a packaged sampled
   diagnostic stands, the certification claim does not.]
2. **The true-vs-metric frame distinction is real and worth
   keeping** — both seats call it a codified guard against an
   insidious bug class — **but it must be guarded**, not left
   for the user to choose blindly (auto-selection or a loud
   warning when the metric frame is used on a wrapped
   metric).
3. **The dual float64/mpmath implementations with a measured
   cross-agreement (~2.4e-15) are a differentiator** neither
   sympy/EinsteinPy/SageManifolds nor hand-rolled ADM codes
   expose.
4. **The #1 adoption lever is a high-level front end**: a
   metric-callable path (pass g(x), get margins) plus a
   gallery of standard example spacetimes. Both seats name
   `tcov`'s fixed metric family and `einstein`'s manual
   derivative-tensor inputs as the first thing a newcomer
   trips over.

## Where they disagree

- **Name.** Groq would rename the package (`energy_conditions`
  or `ec_audit` — "stress-audit sounds like a generic
  code-audit tool"). Gemini calls `stress-audit` "decent,
  functional, and honest" and only mildly prefers a
  geometry-signalling variant (`gr-audit`, `einstein-audit`).
  Decision for this stage: keep **stress-audit** (verified
  free on PyPI and GitHub; it was in the family of names the
  task itself proposed). The disagreement is recorded; a
  rename, if wanted, is cheap before first upload and
  expensive after.
- **How much restructuring before release.** Groq proposes a
  broad refactor (unified `precision=` argument, `Jet` class,
  `Certificate` class, D3 as a classification attribute).
  Gemini's asks are narrower (guard the frames, abstract the
  D3 framing, rename or generalise `tcov`). The broad
  refactor is NOT folded into this stage: the verification
  evidence in VERIFICATION.md was produced against the
  current API shape, and refactoring now would invalidate
  the diff-0.0 reproductions. It is recorded as the
  pre-release candidate list instead.

## Folded into the package in this stage

- `frames.check_frame_mp(F, g, mp)` added: the exact
  orthonormality error max |F^T g F − eta|, which is the
  operational form of the council's guard ask — the metric
  frame fails it exactly on wrapped metrics, the true frame
  passes. Covered by a unit test; the README tells users to
  run it before trusting a metric-frame read, and
  `point_read_mp` already defaults to the true frame.
- README documents the frame trap, the D3 read (kept, per
  both seats, described plainly as the normalised cubic
  discriminant of the (t, radial, in-plane) block), and
  `tcov`'s scope (one metric family, named as such — per
  Gemini's rename-or-generalise point, the honest stage-1
  answer is to name the scope, not to generalise blindly).

## Deferred to a pre-release stage (needs re-verification)

- A metric-callable front end for `einstein` with derivative
  handling. Design caution the council did not raise: the
  programme's discipline treats finite differencing as a
  liability (the einstein core deliberately takes derivative
  tensors and never differences internally); a front end
  must make its differencing explicit and tested, or accept
  user-supplied derivatives only.
- Groq's API-unification refactor (precision argument, Jet /
  Certificate classes, D3 as attribute).
- A standard-spacetime example gallery beyond the two
  shipped examples.
