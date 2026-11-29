# Investigation: is a new fusion design platform worth building, and where to start

Response to `docs/proposal.md`. Research date: 2026-11-24.

**How to read the evidence.** Repository facts (licence, latest release, commit and
contributor counts) were read from the GitHub API on the research date. Other claims
carry a source link. Claims marked *(snippet)* were seen only as a search-result
summary of the linked page, not read in full. Estimates marked *(estimate)* are ours.
Section 12 lists what could not be verified.

**Decision, 2026-11-24.** After reading this report the project owner chose to pursue
the full platform of `docs/proposal.md`: every discipline, requirements in and an
optimized design out, whole-system optimization, on our own computational foundation.
Sections 2 to 4 are the evidence as assessed before that choice. The choice overrides
two verdicts in section 4, on our own equilibrium solvers and on whole-system
optimization. The later sections were written or revised to pursue it.

## 1. Summary

1. **The full vision is not buildable from scratch by a small team, and nobody has
   built it yet.** The three serious whole-plant frameworks (PROCESS, Bluemira, FUSE)
   each have 26 to 36 all-time contributors and institutional backing, and none
   delivers "requirements in, consistent optimized reactor out". Bluemira's own 2026
   paper reports that its higher-fidelity results disagree with the systems-code inputs
   and are not fed back.
2. **The plasma and coil optimization layer is crowded, active and free.** DESC,
   SIMSOPT, VMEC++, ESSOS and VMEX are all MIT-licensed and each had 200 to 570 commits
   in the last 12 months. A new code that solves 3D equilibria or optimizes filament
   coils would duplicate them and lose.
3. **Three gaps are real and well evidenced:**
   - Magnet engineering arrives late and in pieces. Finite-build coils, forces, HTS
     strain, stress and quench each live in a separate paper or near-abandoned
     repository. There is no maintained open quench or conductor design tool for fusion.
   - Nothing interactive exists. No maintained tool, open or commercial, lets a designer
     move a coil and see the field respond. The closest prior art is two hobby
     repositories with zero stars.
   - Fidelity levels disagree and are reconciled by hand. This is the central unsolved
     problem of whole-plant design, documented by the PROCESS, Bluemira and FUSE teams
     themselves.
4. **Chosen direction: the full platform, built breadth-first.** A thin plant model
   that spans every discipline at low fidelity comes first, so the central promise
   exists early. Each discipline is then deepened in turn, starting with magnets, where
   the open gap is. The report's original recommendation, a coil and magnet engineering
   library with an editor, becomes that first depth track.
5. **Three things can make it better than PROCESS, Bluemira and FUSE, not only newer:**
   gradients through the whole plant model, fidelity levels that correct each other
   automatically, and an interactive editor. None of the three has all of these, and
   the first two cannot be added to a codebase afterwards.
6. **As a business, seat licences for a fusion-specific design tool are not viable
   today.** About 27 companies work on magnetic confinement, the best funded build
   in-house, and the tools they use are free. Keep commercial options open cheaply, but
   plan this as an open-source research project for its first two years.

Section 13 records the decisions taken: JAX as the differentiation backbone,
stellarators as the first device class, and the Apache-2.0 licence.

## 2. Landscape

### 2.1 Stellarator equilibrium and coil codes

| Code | What it does | Gradients | Stack | Licence | Activity (12 months) |
|---|---|---|---|---|---|
| [DESC](https://github.com/PlasmaControl/DESC) | 3D equilibrium, plasma and coil optimization | JAX autodiff | Python, JAX | MIT | v0.17.4; 208 commits, ~40 contributors |
| [SIMSOPT](https://github.com/hiddenSymmetries/simsopt) | Optimization framework, Biot-Savart, wraps VMEC and SPEC | Analytic for coils, finite difference for equilibria | Python, C++, Fortran | MIT | v1.11.1; 417 commits, ~46 contributors |
| [VMEC++](https://github.com/proximafusion/vmecpp) | Rewrite of VMEC by Proxima Fusion | Finite difference; implicit derivatives in progress | C++, Python bindings | MIT | v0.9.4; 459 commits, ~21 contributors |
| [ESSOS](https://github.com/uwplasma/ESSOS) | Coil optimization, field-line and particle tracing | JAX autodiff | Python, JAX | MIT | v0.23.0; 567 commits, ~5 contributors |
| [VMEX](https://github.com/uwplasma/vmex) | JAX reimplementation of VMEC (new in 2026) | Implicit adjoints | Python, JAX | MIT | v0.15.0 |

Supporting codes include GVEC, SPEC and its successor SPECTRE (equilibria with magnetic
islands), REGCOIL and QUADCOIL (current-potential coil methods), pyQSC and pyQIC
(near-axis expansion), and SIMPLE, ASCOT5 and firm3d (particle tracing).

Two large open datasets now exist: [QUASR](https://quasr.flatironinstitute.org/) with
about 370,000 devices, and Proxima's ConStellaration (about 158,000 plasma boundaries)
and [CoilStellaration](https://arxiv.org/pdf/2611.12689) (177,000 coil sets) *(snippet)*.

### 2.2 Tokamak equilibrium and transport

| Code | What it does | Licence | Activity |
|---|---|---|---|
| [FreeGSNKE](https://github.com/FusionComputingLab/freegsnke) | Static and time-evolving free-boundary Grad-Shafranov, pure Python | LGPL-3.0 | v3.1.1; 510 commits |
| [TokaMaker](https://github.com/OpenFUSIONToolkit/OpenFUSIONToolkit) | Free-boundary Grad-Shafranov on finite elements, plus eddy currents | LGPL-3.0 | v26.9; 185 commits |
| [TORAX](https://github.com/google-deepmind/torax) | 1D core transport in JAX, by Google DeepMind | Apache-2.0 | v2.0.0; 1007 commits, ~62 contributors |
| [FreeGS](https://github.com/freegs-plasma/freegs) | Static free-boundary Grad-Shafranov | LGPL-3.0 | 6 commits; maintenance only |

### 2.3 Whole-plant frameworks

| | [PROCESS](https://github.com/ukaea/PROCESS) | [Bluemira](https://github.com/Fusion-Power-Plant-Framework/bluemira) | [FUSE](https://github.com/ProjectTorreyPines/FUSE.jl) |
|---|---|---|---|
| Owner, language | UKAEA, Python | UKAEA and KIT, Python | General Atomics, Julia |
| Level | 0D/1D systems code | 0D to 3D CAD and neutronics | 1.5D integrated modelling plus reduced engineering |
| Optimizer | SQP, finite-difference gradients | Local, per subsystem | Multi-objective genetic algorithm |
| Stellarators | Sizing around an externally supplied configuration | Spin-off repo dormant since April 2025 | None |
| Licence | MIT | LGPL-2.1 | Apache-2.0 |
| Latest release | v3.4.2 | v2.16.0 | v1.2.1 |
| All-time contributors | 26 | 31 | 36 |

What each one's own authors report:

- **Bluemira** averages 8.7 minutes per design point, and 8.25% of runs fail (against
  1.25% for PROCESS), most often when building and running the neutronics model, and
  sometimes in CAD boolean and offset operations. Its magnets module covers only the
  toroidal field coil so far. Peak toroidal field, field ripple and the vertical
  stability margin computed at higher fidelity differ from the PROCESS values; net
  electric power differs only slightly. The flow is one-way: the results are not fed
  back to PROCESS
  ([Coleman et al. 2026](https://iopscience.iop.org/article/10.1088/1741-4326/aea584)).
- **PROCESS** constraints assessed with surrogates "quickly break" under higher-fidelity
  checks ([Morris et al. 2021](https://iopscience.iop.org/article/10.1088/1741-4326/ac18dd)).
  The STEP programme calls PROCESS and JETTO "assumption integrators"
  ([STEP overview](https://pmc.ncbi.nlm.nih.gov/articles/PMC11423680/)).
- **FUSE** is the closest thing to "requirements in, design out" for tokamaks: more
  than 10,000 designs in hours on a small cluster. Its engineering is reduced-order, it
  produces no CAD, and installation takes 20 to 40 minutes through a private Julia
  registry ([paper](https://arxiv.org/html/2409.05894v1),
  [install docs](https://fuse.help/dev/install.html)).

A fourth entrant matters: [cottax](https://github.com/timobogaarts/cottax) (October
2026, MIT) rebuilds PROCESS models on a JAX computation graph and reports optimization
runtimes 100 to 1000 times lower ([arXiv 2610.22687](https://arxiv.org/abs/2610.22687)).
It is being considered as the basis of a stellarator plant framework. It has 7 stars,
so it is early, but it is aimed squarely at the "unified optimization" gap.

Neutronics is the healthiest open ecosystem (OpenMC, DAGMC, Paramak, cad_to_dagmc), and
all of it sits on the OpenCASCADE CAD kernel. Tritium (PathSim, FESTIM) and exhaust
(Hermes-3, UEDGE) have open tools of their own.

### 2.4 Visualization

- DESC plots with Matplotlib and Plotly. SIMSOPT plots with Matplotlib, Mayavi or
  Plotly and exports VTK files for ParaView. Bluemira has a CAD viewer. None edits a
  design.
- FUSE has a desktop results viewer and, since May 2026, a website for browsing
  precomputed design points *(snippet)*.
- The digital twins built on NVIDIA Omniverse (UKAEA, General Atomics, Thea, CFS with
  Siemens) are closed, server-class systems for operations and design review. They are
  not installable design tools.
- Two hobby projects show that the idea works in a browser:
  [omaraflak/stellarator](https://github.com/omaraflak/stellarator) lets you drag coils
  in a three.js scene, and [passarin55/stellarator](https://github.com/passarin55/stellarator)
  traces Poincaré sections on an interpolated grid. Both have zero stars and a handful
  of commits.

## 3. What researchers struggle with

Well evidenced:

| Problem | Evidence |
|---|---|
| Fidelity levels disagree and are reconciled by hand | Bluemira, PROCESS and FUSE papers (section 2.3) |
| Coupling between codes is hard-coded and opaque | [arXiv 2610.22687](https://arxiv.org/html/2610.22687); STEP reports difficulty coupling solvers |
| No stellarator path from requirements to a plant | PROCESS needs an external configuration; FUSE has none; stellarator codes are called "few-discipline codes that cannot be readily coupled" |
| Engineering constraints on coils are fragmented | In-loop stress and joint coil-support optimization were presented as firsts in 2026 ([arXiv 2607.05749](https://arxiv.org/abs/2607.05749), [arXiv 2603.15240](https://arxiv.org/abs/2603.15240)) *(snippet)*; PROCESS quench issue open since 2017 |
| Installing compiled stacks | SIMSOPT issues on Boost, illegal instructions, Python 3.13 and MPI; CoilStellaration recommends a container |
| JAX compile time and memory | DESC issue #2405: about 50 s of an 80 to 100 s solve is compilation; 70 issues mention memory |
| 3D equilibria with islands or free boundaries | All production optimizers assume nested flux surfaces; VMEC++ issue #628 "Solve free boundary once and for all" is open |
| Single-stage optimization | DESC issue #1014 has listed four competing formulations since May 2024 |
| No standard benchmarks | Stated motivation of the ConStellaration paper |

Inferred, without direct evidence:

- Interactive and exploratory use is under-served. No user study confirms that this
  hurts; the absence of tools is the only evidence.
- Reproducibility is weakened by closed pieces (Bluemira's transport solver, OMFIT, the
  STEP repository).

## 4. Is there a need, and what would be distinctive

Tested against the evidence, the differentiators proposed in `docs/proposal.md` sort
as follows.

| Proposed advantage | Verdict |
|---|---|
| Interactive visualization tied to validated physics | **Strong.** Nothing exists. The viewer alone is easy to copy, so the value is the link to a trusted core. |
| Stronger engineering realism for magnets | **Strong.** Fragmented today, and the methods are published and tractable. |
| Easy installation | **Real but modest.** A pure-Python install is a genuine convenience, not a reason to switch. |
| Built-in validation and uncertainty | **Real.** Manufacturing tolerance and error-field analysis fits naturally with coils. |
| Coherent integrated architecture | **Unproven.** Every framework claims it. It only shows once several disciplines exist. |
| Better numerical performance | **Weak.** SIMSOPT's C++ Biot-Savart and JAX on GPU are already fast. |
| Own equilibrium solvers | **Negative.** High cost, no advantage, and the open problems are research-grade. |
| Whole-system optimization | **Long-term only.** cottax and FUSE are ahead and better staffed. |

## 5. Build versus integrate

Under the chosen direction the platform's own models run inside the optimization
loop. "Reference" means an external code used to validate and calibrate them, and
available as an optional high-fidelity run.

| Capability | Decision | Reason |
|---|---|---|
| Filament Biot-Savart, vector potential, derivatives | Build | Mature, analytic checks exist, core of everything else |
| Field-line tracing, Poincaré sections | Build | Simple and needed for interactivity |
| Finite-build coils, self-field, forces | Build | Published formulas, moderate effort, an open niche |
| HTS critical-current margin and strain | Build | Small models, high value, no dominant tool |
| Current-potential coil design (REGCOIL-style) | Build later | A linear least-squares problem |
| Plant-level systems models | Build, porting published models | PROCESS is MIT-licensed; PROCESS and cottax are references |
| Near-axis expansion | Build | Small, gives a differentiable stellarator plasma model |
| Fixed-boundary Grad-Shafranov | Build | Tractable, analytic Solov'ev checks |
| Free-boundary Grad-Shafranov | Build, with FreeGSNKE and TokaMaker as references | Doable in pure Python, but robust inverse solves take sustained effort |
| 3D equilibrium | Reference only (VMEC++, DESC, VMEX) | A funded team's multi-year rewrite still has open free-boundary problems |
| Transport | Build reduced models; gyrokinetic and neoclassical codes as references | First-principles solvers need years of work and cross-code benchmarking |
| MHD stability | Build operational limits and local criteria; global codes as references | Same |
| Neutronics | Build reduced transport; OpenMC as reference | Monte Carlo transport is a healthy ecosystem already |
| CAD export | Integrate (build123d on OpenCASCADE), optional | No reason to write a kernel |
| Quench and structural mechanics | Start with reduced models, integrate finite elements | Coupled quench is hard |

Interchange should use the formats the community already relies on: VMEC `wout` and
input files, MAKEGRID coil files, SIMSOPT JSON, and IMAS where tokamak data is
involved.

Licence constraint: code may be copied from MIT, BSD and Apache projects with
attribution. LGPL projects (FreeGS, FreeGSNKE, TokaMaker, Bluemira) may be called as
optional dependencies but their source must not be copied in. Reimplement from the
published equations.

## 6. Alternative directions

| | A. Full platform from scratch | B. Coil and magnet engineering library with editor | C. Editor over existing codes | D. Differentiable stellarator systems framework | E. Contribute to DESC or SIMSOPT |
|---|---|---|---|---|---|
| What it is | The proposal as written | Validated magnetics core, engineering checks, interactive front end | A workbench that drives DESC, SIMSOPT, VMEC++ | Whole-plant optimization with gradients | No new project |
| Strength | Maximum coherence | Fills two evidenced gaps; small first release | Fastest route to a visible product | Hits the central unsolved problem | Immediate users and reviewers |
| Weakness | Years before anything useful; competes with funded teams everywhere | Narrow at first | Inherits their install pain; no core of our own | cottax and FUSE are ahead; needs many models before it is useful | No independent identity or commercial option |
| First useful release | Far | Near | Near | Far | Immediate |
| Outcome | **Chosen** | First depth track inside A | Adapters serve as validation references | Its method (gradients through the plant model) is adopted in A | Do alongside for credibility |

The report first recommended B, on the grounds of time to a useful release. A was
chosen because breadth, the requirements-to-design promise and whole-system
optimization are the purpose of the project. Section 7 takes from B and D what makes A
tractable.

## 7. Roadmap toward the full platform

### Principles

1. **Breadth first at low fidelity, then depth.** A thin end-to-end plant model comes
   early. Every later release deepens one discipline without changing the overall
   shape. This is the proposal's horizontal and vertical development, in that order.
2. **Differentiable from the first line.** PROCESS uses finite-difference gradients
   and FUSE a genetic algorithm. Exact gradients through the whole plant model are the
   clearest technical advantage available, and cottax's reported 100 to 1000 times
   speed-up shows the size of it.
3. **Fidelity consistency is the centre of the design.** Each quantity has one
   interface and several implementations. A higher-fidelity result corrects the
   lower-fidelity model that the optimizer uses, automatically. Section 3 shows this is
   the problem every existing framework reconciles by hand.
4. **Own the models, borrow the knowledge.** PROCESS is MIT-licensed, so its published
   models can be ported with attribution. Existing codes become validation references,
   not runtime dependencies.
5. **The editor grows with the model.** Each release adds what it computes to the same
   3D scene.

### Releases

Each release is usable on its own. No durations are given because they depend on how
much time you commit.

| Release | Deliverable | Users | Validation | Why use it |
|---|---|---|---|---|
| 0. Foundations | Differentiable array core, units and conventions, field and vector potential of loops and filament coils, field-line tracing | Students, anyone needing fields without a compiled stack | Analytic loop and wire results, zero divergence, cross-check against SIMSOPT | One-line install, documented accuracy |
| 1. Plant spine | Low-fidelity model of a whole stellarator plant: plasma power balance, radial build, magnet limits, blanket and shield, heating, power conversion, net electric power, cost. Requirements in, optimized design point out, with exact gradients and sensitivities | Systems designers, students of reactor design | PROCESS on the same inputs; published design points | The central promise, at low fidelity, with gradients |
| 2. Editor | A `show(design)` call in the editor package, which lives in its own repository (section 9): 3D geometry generated from the design point, parameter editing with immediate re-solve, coil dragging with live field, Pareto fronts | Designers, teachers | Editor output identical to library output | Nothing comparable exists |
| 3. Magnet depth | Finite-build winding packs, self-field, forces, HTS margin and strain, clearances, coil optimization. Results correct the spine's magnet model: the first fidelity loop | Coil designers | Published self-force results, SIMSOPT force module, analytic solenoids | "Can this coil set be built", fed back into the plant optimum |
| 4. Equilibrium | Our own axisymmetric Grad-Shafranov solver and near-axis stellarator model, both differentiable. 3D equilibria through VMEC++ or DESC until we have our own | Plasma designers | Solov'ev solutions, FreeGSNKE, VMEC++ | Plasma shape consistent with the coils and the plant |
| 5. Neutronics and blanket | Reduced neutron transport for wall loading, shielding and breeding; OpenMC as the high-fidelity reference | Blanket designers | OpenMC benchmarks | Breeding and shielding inside the optimization loop |
| 6+. Remaining disciplines | Transport, stability limits, exhaust, fuel cycle, structures, control, CAD export | | | Order decided by what users of releases 1 to 5 ask for |

Uncertainty runs through every release: the gradients from release 1 give sensitivities
directly, and manufacturing tolerances enter with release 3.

### What this path costs

- Release 1 competes directly with PROCESS, FUSE and cottax, all better staffed. It
  must be visibly better on gradients, fidelity correction or stellarator coverage, or
  it will not be used.
- Releases 0 and 1 produce little that is new to the field. The first distinctive
  results are release 2 (the editor) and release 3 (the fidelity loop).
- Three methods stay external longest: 3D equilibrium, gyrokinetic transport and Monte
  Carlo neutron transport. Each took a funded team years. The platform uses its own
  reduced models in the optimization loop and these codes as references, and replaces
  a reference with its own solver only when users justify it.

**Going public.** Open the repository at release 0, once the first validated functions
and their tests exist. Publish a software paper (JOSS) and a Zenodo DOI at release 1.
The open-source fusion conference [OSSFE](https://ossfe.org/OSSFE_2026/programme/list-of-posters/)
is the right venue to present releases 1 and 2.

## 8. Architecture

**Core.** Whole-system optimization needs gradients through every model, and
retrofitting automatic differentiation onto NumPy code is a rewrite. JAX was adopted
as a core dependency on 2026-11-24; DESC, TORAX, ESSOS, VMEX and cottax use it too.
The rejected alternative was NumPy with hand-written derivatives, as SIMSOPT does for
coils, which stays light but does not scale to a plant model with dozens of coupled
disciplines.

What the choice means in practice:

- Library code computes with `jax.numpy`. Public functions accept NumPy or JAX arrays
  and return JAX arrays. Returning NumPy arrays would cut the gradient between one
  model and the next.
- JAX computes in 32-bit unless 64-bit mode is switched on, and the switch is
  process-wide. `bforge` switches it on at import, as the project's `float64` rule
  requires. Other JAX code in the same process is affected.
- Checked on this machine with JAX 0.12.1 on Python 3.12 and 3.14: the default is
  32-bit, 64-bit mode works, and gradients flow through NumPy inputs. JAX installs
  SciPy as well.
- Known costs: compilation delays (DESC issue #2405), a wheel of 50 to 90 MB,
  experimental native Windows support and no in-browser Python.

**Plant model.** Models are nodes in a dependency graph, not calls in a hand-written
order. The solver works out the execution order and the coupled loops from the graph.
Hard-coded ordering is the published criticism of PROCESS, Bluemira and FUSE
([arXiv 2610.22687](https://arxiv.org/html/2610.22687)).

**Design, run, session.** The precedents (Onshape, Luminary, AiiDA, signac) agree:

- A **design** is an immutable revision identified by a hash of its content.
- A **run** is an immutable record keyed by the hash of design revision, model,
  fidelity, parameters and code version. Identical requests return cached results.
- A **session** is the only mutable object: a pointer to a head revision plus view
  state.

Designs therefore exist independently of any editor, simulations have their own
lifecycle, and everything is local files first. Real-time collaboration can be added
to the session layer later without touching designs or runs.

**Fidelity.** One interface per physical quantity, with interchangeable
implementations tagged by fidelity, as FUSE does with its generic and specific actors.
Every result records which implementation produced it, so a low-fidelity number is
never mistaken for a high-fidelity one. When a higher-fidelity run exists for a design,
its result calibrates the low-fidelity model near that design, and the optimizer
continues with the corrected model. No existing framework does this automatically
(section 3), so it is both the main research risk and the main opportunity.

## 9. Visualization strategy

**Feasibility.** Measured Biot-Savart throughput, in segment-point pairs per second:

| Backend | Pairs per second | Source |
|---|---|---|
| NumPy, one laptop | about 3e7 | Our timing, one machine |
| SIMSOPT C++, 8 threads | about 2e9 | [benchmark PR](https://github.com/jungdaesuh/simsopt/pull/68) |
| JAX on an A100 GPU | about 4e10 | Same |

For a 4096-segment coil set *(estimate)*:

- Moving one coil and updating the normal field on a 1024-point surface takes about
  4 ms in NumPy. Live feedback while dragging is easy.
- A Poincaré section (8 lines, 40 transits) takes about a minute in NumPy and about a
  second in threaded native code.

So the "approximate now, refine in the background" idea in the proposal is sound, in
two tiers: per-frame incremental updates, and Poincaré sections on release using
compiled code, which a JAX core provides. Nobody has demonstrated Poincaré sections updating
continuously during a drag.

**Stack.**

1. Prototype the editor with [Viser](https://viser.studio/main/): one `pip install`, a
   browser client, drag handles and notebook support.
2. If its limits bite, write a TypeScript and three.js client served by a local Python
   process over WebSocket, embeddable in notebooks through anywidget. WebGPU is now on
   by default in Chrome, Edge, Safari and most Firefox builds; use it as an enhancement
   over WebGL.
3. The same front end can later talk to a hosted backend unchanged.
4. No desktop shell and no in-browser CAD kernel until users ask.

Keep the editor in a separate repository from its first commit, depending on the core
only through its public API.

## 10. Licensing and commercialization

**Market.** The Fusion Industry Association's July 2026 report counts 56 companies,
$14.24 billion in cumulative funding and more than 16,000 employees; 48% of companies
pursue magnetic confinement
([FIA](https://www.fusionindustryassociation.org/fusion-industry-attracts-record-annual-funding-of-4-48bn-raising-total-to-14-24bn/)).
About six are stellarator companies. Type One and Thea designed with free academic
codes *(snippet)*. Proxima, CFS, General Atomics and Tokamak Energy open-source their
own tools. No public evidence was found of any fusion organization paying for
fusion-specific physics design software. A few small vendors exist (Next Step Fusion,
nTtau Digital, VeloAlpha); none has disclosed meaningful revenue.

*(estimate)* 100 to 400 seats worldwide could realistically be paid for, across fewer
than 15 buyers, giving a ceiling of low single-digit millions of dollars a year.

**Models.**

| Model | Fit |
|---|---|
| Permissive open core, proprietary editor and hosted compute (Flexcompute, Seqera) | Best fit if a product emerges. Their markets are far larger than fusion. |
| Copyleft core with paid commercial licence (Posit, Qt) | Keeps leverage over well-funded users, but every widely used stellarator code is MIT, so it would cost adoption. |
| Relicensing later (HashiCorp, Redis) | Avoid. Both triggered forks. |
| Grants and foundations | Plausible only with a university or lab partner; funders pay institutions. |
| Consulting and design services | The most realistic early revenue. |

**Recommendation.**

- Core: permissive. Apache-2.0 was adopted on 2026-11-24, replacing MIT while there
  was a single copyright holder, for its explicit patent grant. MIT, which DESC and
  SIMSOPT use, was the alternative.
- Contributions: sign-off (DCO), no contributor licence agreement. A permissive core
  never needs relicensing.
- Editor: separate private repository, licence undecided.
- State publicly that the core stays open.
- Export control: published magnetics and equilibrium software is low risk under US
  rules. A closed product, or tritium-breeding features, would need legal advice.

**Strongest counter-argument.** Funding grew 69% in a year, new entrants cannot each
afford a software team, and a permissive core gives away the only moat. The reply is
that without adoption there is nothing to sell, and adoption in this community
requires a permissive licence.

## 11. Risks and long-term potential

| Risk | Assessment |
|---|---|
| One-person project | The largest risk. Mitigate with a narrow scope and public validation. |
| Fast, funded neighbours | Proxima releases weekly; a five-person group ships JAX ports of most codes; the US Department of Energy is funding a public AI design platform *(snippet)*. Any gap may close. |
| The viewer is easy to copy | True. The defensible part is the validated core and engineering models. |
| Validation burden | Every engineering model needs an independent reference. This sets the pace. |
| JAX costs | Compile time and memory are documented problems in DESC; see section 8. |
| Breadth without depth | A plant model that is shallow everywhere convinces nobody. Release 3 must follow release 1 closely. |
| Fidelity correction does not work well | It is unproven at plant scale. The fallback is recording and displaying the disagreement, which is still more than existing tools do. |

Parts of the vision that will not be ours for a long time: a 3D equilibrium solver,
gyrokinetic transport and Monte Carlo neutron transport. Whole-plant design at uniform
high fidelity is not realistic for anyone; the platform's claim is consistency between
fidelities, not high fidelity everywhere.

**If it succeeds.** A researcher states requirements and gets an optimized,
internally consistent plant design with its sensitivities, sees it in 3D, changes a
requirement and watches the design move, and then deepens any discipline while the
plant-level optimum updates to match. Reaching that across all disciplines needs a
team, an institutional partner and funding. The evidence that would justify seeking
them is users of releases 1 to 3.

## 12. Not verified

- Claims marked *(snippet)* throughout.
- The exact tokamak and stellarator company counts in the FIA report.
- Whether Type One, Proxima, Gauss or Renaissance have unreleased in-house tools.
- Licences of GX, GENE, stella, EFIT, CHEASE and Terpsichore.
- SIMSOPT's finite-build winding-pack support.
- The 2026 papers on SPECTRE, coil finite elements and CoilStellaration were not read
  in full.
- Tools not assessed: CERN's quench codes, FISPACT-II, SOLPS-ITER, JINTRAC.
- The claims made by the two hobby stellarator repositories were read, not reproduced.
- No review article or workshop report listing user pain points was found; section 3
  rests on issue trackers and paper introductions.
- Whether "BForge" is free as a trademark.

## 13. Decisions

1. **Differentiation backbone.** Decided 2026-11-24: JAX is a core dependency. See
   section 8.
2. **First device class.** Decided 2026-11-24: stellarator first, with device-neutral
   interfaces. No existing tool goes from requirements to a stellarator plant, and the
   magnet depth track matters most here. The cost is fewer published design points to
   validate against than tokamaks have.
3. **Licence.** Decided 2026-11-24: the core is Apache-2.0.
4. **Project description.** Done 2026-11-24: `README.md`, `CLAUDE.md`,
   `pyproject.toml` and `CITATION.cff` describe the platform scope.
5. **Units of plasma quantities.** Decided 2026-11-24: SI with no exception. Powers
   are in W, densities in m^-3, and a temperature is the energy k_B T in J, with an
   exported constant `KEV` so that `15 * KEV` reads naturally.
6. **How models are connected.** Decided 2026-11-24: a small assembler of our own, in
   which each model declares its inputs and outputs by name and the assembler works
   out the order. cottax does this well but was five weeks old with a changing
   interface, so its design is followed and it is not a dependency.
7. **Optimizer.** Decided 2026-11-24: SciPy's SLSQP driven by JAX gradients. SciPy
   becomes a declared dependency when the optimizer is added. Added 2026-11-25: SLSQP
   alone stops early where one variable matters far more than another, so its result
   is tested against the second-order conditions for a minimum, and moved until it
   passes, by an active-set Newton method of our own that uses the exact second
   derivatives from JAX.
8. **Scope of release 1.** Decided 2026-11-24:
   - The stellarator configuration is an input, as in PROCESS: a few numbers from a
     published configuration, around which the plant is sized.
   - Impurity line radiation is left out, because it needs atomic data tables, so
     radiation is underestimated.
   - Tritium breeding is assumed, not computed.
   - The confinement enhancement factor is an input.
   - Release 1 is six pull requests: fusion power; confinement, limits and plasma
     power balance; model assembly and optimizer; radial build, magnets and shielding;
     plant power balance and cost; the assembled plant with its validation. It was
     five until 2026-11-27, when the validation was given a pull request of its own.
   - Added 2026-11-27: of the magnet limits, release 1 has the peak field on the coils
     and the critical current density of the superconductor. Protection against a
     quench, the stored magnetic energy and the stress in the coils wait for release
     3. Until then nothing but the critical current limits the current density, so a
     design should also carry an `at_most` constraint on
     `superconductor_current_density`, at a value known to be buildable.
   - Added 2026-11-27: the neutron fluence at the coils is the fit that PROCESS takes
     from ITER shielding calculations of 1990, for which no primary source was found.
     It is a fit for thick steel shields and overestimates thin ones. It is there to
     give the shield thickness a lower limit until release 5.
   - Added 2026-11-27: the plant power balance sums the terms that PROCESS sums, with
     every neutron multiplied in the blanket. The heat that the cryogenic plant
     removes and its efficiency are inputs, because the constants of the heat loads in
     PROCESS could not be traced to a source. Until releases 3 and 5 compute that
     heat, the cryogenic power does not respond to the coils or the shield in an
     optimization.
   - Added 2026-11-27: the cost model is the generic reactor of Sheffield, as
     Sheffield and Spong state it for a stellarator (DOI 10.13182/FST15-161), in US
     dollars of 2010. The 2015 cost model of PROCESS is unpublished and does not run
     for stellarators, and its 1990 model rests on unpublished sources. A cost is
     therefore not comparable with a PROCESS run term by term.
   - Added 2026-11-27: the last pull request validates release 1 end to end: the
     Stellaris design point from its published tables, a PROCESS run of its
     `helias_5b` input at a pinned commit with tolerances fixed in advance, and a
     notebook in `examples/` with the exact sensitivities of the net electric power
     to each requirement. PROCESS installs from its repository and is not a
     dependency.
   - Added 2026-11-27: the validation is in `docs/validation.md`. Against PROCESS
     every compared quantity is within the tolerance fixed for it in advance, and the
     net electric power is 4% above. Against Stellaris the thermal energy is 14%
     above the published value, because the plant gives the helium ash the profile of
     the fuel, as PROCESS does, where the paper gives it that of the reaction rate. A
     model of the helium ash is left to a later release: it would make the plant a
     loop through the confinement time.
   - Added 2026-11-27: in the assembled plant, `auxiliary_heating_power` is an input,
     the heating that the plant delivers, and `required_heating_power` is the heating
     that a steady plasma needs. A design constrains the second to be at most the
     first. Clipping the required power at zero inside the plant would put a kink in
     the gradients at ignition.
9. **Scope of release 3.** Decided 2026-11-27: release 3 is ten pull requests, each
   with its own approved plan.
   1. Coil centre lines as Fourier curves: position, tangent, curvature, torsion,
      length and the closed polyline for the filament functions. Validated against
      the circle and the ellipse in closed form.
   2. Self-field and self-force of a coil with a circular cross-section, by the
      regularized Biot-Savart integral of Hurwitz, Landreman and Antonsen
      ([arXiv 2310.09313](https://arxiv.org/abs/2310.09313)), and the force from the
      other coils. Validated against the hoop force of a circular loop and the force
      between two coaxial loops.
   3. Rectangular winding packs: the frame of the winding pack, the field inside the
      conductor and its peak
      ([arXiv 2310.12087](https://arxiv.org/abs/2310.12087)). Validated against a
      straight bar, a thick circular coil and a bundle of filaments. The frame must
      stay defined where the curvature of the centre line is zero, as the centroid
      frame does. The Frenet frame does not: its normal is undefined at a straight
      point and turns abruptly near one.
   4. Inductance and stored magnetic energy, with the plant's model of the stored
      energy. Validated against the mutual inductance of coaxial loops and the long
      solenoid.
   5. Forces on a coil set and the stress in the coils, with the plant's model of the
      stress. Validated against the hoop stress of a thin solenoid.
   6. Critical current of a high-temperature superconductor, its temperature margin
      and the strain of a wound tape. Validated against the published fit and the
      strain of a circular coil.
   7. Protection against a quench: the time to discharge the stored energy, the
      hot-spot temperature and the current density they allow, with the plant's
      model of that limit. Validated against an exponential discharge in closed form
      and against PROCESS.
   8. Clearances between coils and from coils to the plasma, and the smallest bend
      radius, in forms an optimizer can differentiate.
   9. Coil optimization: stellarator symmetry, the normal field on a given plasma
      boundary, the results of 2 to 8 as constraints, the sensitivity to
      manufacturing tolerances and the import of MAKEGRID coil files.
   10. The fidelity loop: the results for a coil set correct the plant's models of
       the peak field, the coil current, the largest force per length and the
       distance to the plasma near the design.

   - The plant's models of the stored energy, the stress and the quench limit, which
     release 1 deferred, come with pull requests 4, 5 and 7, so the tenth is the
     fidelity loop alone.
   - SIMSOPT is a reference from pull request 2 on, as PROCESS was in release 1: run
     at a pinned version outside the tests, with tolerances written into
     `docs/validation.md` before its results are read. It is not a dependency.
   - The coefficients of a curve are stored in the order of SIMSOPT's
     `CurveXYZFourier`, and every integral along a curve is a sum over a uniform grid
     of the curve parameter.
   - Added 2026-11-27, with pull request 2: the self-field is evaluated as Eq. (26)
     of Hurwitz, Landreman and Antonsen, with the integral of the subtracted term
     in its limit for a small conductor, Eq. (25), as SIMSOPT does. It differs from
     the regularized integral, Eq. (17), by the order of the squared ratio of the
     conductor radius to the scale of the coil, which the model neglects in any
     case, and the net force of a coil on itself is zero only to that order.
   - Added 2026-11-27, with pull request 2: the field of the other coils at a coil
     is that of the polylines of `curve_filament_vertices`, with an error of second
     order in the number of segments, and not a second field function that sums
     over the smooth curve. The force functions take a field at the points of the
     coil and return a force per length, `curve_self_force_per_length` being the
     force in `curve_self_magnetic_field`. The radius of the conductor is
     `conductor_radius`.
   - Added 2026-11-27, with pull request 3: the frame is the centroid frame, and the
     two sides of a winding pack are given by the plant's `winding_pack_width`, along
     the normal of the frame, and `winding_pack_ratio`. The self-field of a round and
     of a rectangular conductor are one expression, in the length whose square
     regularizes the Biot-Savart integral, which for a rectangle is Maxwell's
     geometric mean distance of the rectangle from itself.
   - Added 2026-11-27, with pull request 3: the model of the field in the conductor
     has the current along the tangent of the centre line, as its source has. The
     turns of a wound conductor keep their place in the winding pack, and where the
     frame twists they add a field along the tangent that the model lacks. No source
     was found for that field, so it is left out and its effect is measured instead:
     section 5.2 of `docs/validation.md`. It does not enter the self-force at the
     order of the model, and changes the largest field strength of the coil of the
     tests by 2.4e-5 at most.
   - Added 2026-11-27, with pull request 3: `winding_pack_peak_field` takes the field
     of the other coils on the centre line and holds it uniform over a cross-section,
     as the force functions do. Its error is about that field times the width of the
     pack over the distance to those coils. The field of a coil set at the surface of
     each conductor waits for pull request 5. The largest field of a straight bar is
     at the middle of its narrow faces, not of its wide ones.
   - Added 2026-11-27, with pull request 3: a bundle of filaments that fills the
     conductor, summed by `filament_magnetic_field`, checks the self-force of a
     rectangular and of a round conductor on a curve that does not lie in a plane.
     For the round conductor of pull request 2 this is a check that does not rest on
     the paper it follows: the two agree within 0.1%. The tolerances of the
     comparisons with the bundle were set after the results were known, so they are
     consistency checks, as the comparison with Stellaris is, and not validations.
   - Added 2026-11-27, with pull request 4: a coil set is one array of shape
     `(C, M, 3)`, `coil_set_coefficients`, with one `curve_coefficients` for each
     coil and rows of zeros for a coil of lower order. All its coils share
     `point_count` and the conductor. One array can be differentiated and mapped
     over, which a list of arrays cannot. Pull requests 5 and 9 take a coil set in
     the same form.
   - Added 2026-11-27, with pull request 4: the inductance matrix has the
     self-inductances on its diagonal and the mutual inductances elsewhere, so the
     self-inductance of one coil is the matrix of a set of one. The self-inductance
     adds back the integral of the term it subtracts, a complete elliptic integral,
     and not its limit for a thin conductor, which is what pull request 2 adds back
     for the field. The sum then converges to the regularized integral itself. On the
     curve of the tests the limit would leave it 6e-5 away.
   - Added 2026-11-27, with pull request 4: the plant's inductance has the form of
     PROCESS, the reference value times the square of the coil minor radius over the
     major radius, without the factor of PROCESS for the number of coils, which
     PROCESS sets to one. With the same current in every coil it is the sum of all
     entries of the inductance matrix, which is how pull request 10 will correct it.
     The stored energy is an output only, until pull request 7 uses it.
   - Added 2026-11-27, with pull request 4: the long solenoid of this list is a
     solenoid of thin tape against the current sheet of Lorenz. The matrix has the
     mutual inductance of two turns as that of filaments at their centres, so its sum
     is below the current sheet by Rosa's correction for a winding, 1.2% for 40 turns
     in a length of four radii. The tolerance fixed in the plan, 1%, came from an
     estimate that counted neighbouring turns alone and from a prototype with too few
     points, and was not met. The comparison is now with Lorenz's value less Rosa's
     correction, at a tolerance set after the result was known, so it is a
     consistency check: section 6.2 of `docs/validation.md`. The comparison with
     SIMSOPT in section 6.1 is the validation.
   - Added 2026-11-28, with pull request 5: the force on every coil of a coil set is
     that of its own field and of the field of the other coils on its centre line.
     For a coil set that field is summed over the uniform grid of each other coil,
     and no longer taken from a polyline, as pull request 2 decided for two coils: the
     sum converges geometrically where the polyline is of second order, it is the sum
     of the inductance matrix, so that the net force on a coil is the gradient of the
     energy to the error of the sums, and SIMSOPT takes the same sum. It is not a
     public field function. The functions of pull request 2 are unchanged.
   - Added 2026-11-28, with pull request 5: the peak field of a coil set has the
     field of the other coils at each sampled place of the surface of a conductor,
     which pull request 3 had left for this one. The other coils are filaments on
     their centre lines, so the result is not to be trusted where two conductors
     nearly touch.
   - Added 2026-11-28, with pull request 5: the stress of a coil is the pressure
     with which the force on its winding pack presses on the ground insulation, the
     force per length over the side of the winding pack along its binormal, as Lion
     et al. state it (Nucl. Fusion 61, 126021 (2021), Eq. (44)). No other stress has
     a source that holds for a coil of any shape: the two papers of 2026 named in
     section 3 compute it by finite elements. There is no function for a hoop
     stress. A coil that a case and a structure hold in place has no hoop stress
     that its own load determines, and the stress in that structure needs its
     design.
   - Added 2026-11-28, with pull request 5: the thin solenoid of this list is a
     stack of 81 turns of thin tape. Its force per length is within 1e-5 of the sum
     of the closed forms of its turns. In a thin solenoid the pressure on the winding
     is the magnetic pressure and the hoop stress is that pressure times the radius
     over the thickness. The stack is 0.65% below both for a current sheet of its
     length, because its turns are filaments at their centres, and that sheet is 5.4%
     below an infinitely long one: section 7.2 of `docs/validation.md`.
   - Added 2026-11-28, with pull request 5: the plant has the largest force per
     length on its coils and the stress it puts on the insulation, in the form of
     PROCESS: the force follows the coil current and the peak field from a reference
     value, and the stress is that force over the toroidal width of the winding pack.
     PROCESS stores a force per volume and the area of a winding pack and uses only
     their product, so the plant takes that product as one input. The stress is an
     output, which a design limits with a constraint. With the critical current it
     is the second limit on the current density of the coils; protection against a
     quench, the third, comes with pull request 7. The comparison with PROCESS is a
     consistency check, because its numbers were read before the tolerance was
     written: section 7.3 of `docs/validation.md`.
   - Added 2026-11-28, with pull request 5: the form of PROCESS takes the largest
     force per length to follow the peak field. That is exact for a coil set resized
     as a whole. It fails where the winding pack alone is resized: the peak field
     follows the width of the winding pack and the force hardly does, so the plant's
     stress is too high for a winding pack narrower than the reference one and too
     low for a wider one. Section 7.4 of `docs/validation.md` measures it. The
     review of pull request 5 found it. Decided 2026-11-28: the plant keeps the form
     of PROCESS for now, and the fidelity loop of pull request 10 corrects it from
     the results of a coil set.
   - Added 2026-11-28, with pull request 6: the strain of a wound tape is that of
     Paz-Soldan ([arXiv 2003.02154](https://arxiv.org/abs/2003.02154), Eqs. (1) to (3))
     at the edge of the tape: from bending in the plane of the tape, from twisting, and
     their sum, which that paper limits to 0.4%. The tape is wound flat on the winding
     pack of pull request 3, its wide face perpendicular to the normal of the pack, as
     a pancake on a bobbin, which is the convention of that paper and of SIMSOPT. A
     tape stacked the other way has a quarter turn added to its rotation. The strain
     from bending out of the plane of the tape is left out, as in that paper: it is
     smaller by the ratio of the thickness of the tape to its width, and it depends on
     where the superconducting layer sits in the tape, for which no source was found.
   - Added 2026-11-28, with pull request 6: the twist of a tape needs the rate at which
     the rotation of the winding pack changes along the coil. A rotation given at each
     point is differentiated as the trigonometric polynomial through its samples, so
     the functions of pull request 3 keep their argument, and the points must resolve
     the rotation. The frame is differentiated along the curve by JAX, as SIMSOPT does.
     On the circular coil of this list a tape at a constant angle to the centroid frame
     does not twist and bends in its plane with the sine of that angle: a tape of 4 mm
     on its side reaches 0.4% at a radius of 0.5 m. The comparison with SIMSOPT is
     section 8.1 of `docs/validation.md`.
   - Added 2026-11-28, with pull request 6: the critical current of a
     high-temperature superconductor is the fit of P. V. Gade's thesis (KIT, 2019,
     DOI 10.5445/IR/1000098163, Eq. (5.18) and Table 5.2) to a tape of REBCO of
     SuperPower of 2011 or earlier, in a field perpendicular to the tape. Its seven constants are
     those of `jcrit_rebco` of PROCESS, which names no source for them. The current
     density is that in the layer of REBCO, which the thesis does not say and its own
     conductor shows: section 8.3 of `docs/validation.md`. The measurements behind
     the fit stop at 20 T at 4.2, 14 and 50 K, at 15 T at 22 and 33 K and at lower
     fields from 65 K on. Beyond them it is an extrapolation, and it cannot validate
     the coils of Stellaris, which are at 24.9 T. It also understates the tapes
     made since, mostly because their layers are thicker. Section 8.4 has the numbers.
   - Added 2026-11-28, with the review of pull request 6: the thesis prints a
     critical temperature of 90 K for its fit and plots the fit of 92 K. PROCESS has
     the printed 90 K. So has the function, which is then lower by 1.6% at 20 K and
     15 T and by 8% at 50 K and 10 T: section 8.3 of `docs/validation.md`. Decided
     2026-11-28: the function keeps the printed 90 K.
   - Added 2026-11-28, with pull request 6: the other fits were set aside for these
     reasons. Senatore et al. (2016 and 2024) give their parameters in figures and in
     tables for single fields. The two other fits of REBCO in PROCESS have constants
     that PROCESS chose or fitted itself. The scaling law of Succi et al. (2025) is of
     tapes of today and was compared with measurements up to 31 T at 4.2 K, but its
     own measurements stop at 15 T, and neither the paper nor the thesis could be read:
     their repositories turn automated readers away. It is the fit to take up if a
     later release needs the tapes of today.
   - Added 2026-11-28, with the review of pull request 6: a task to follow, in a
     pull request of its own, is to check the fit against measurements of
     SuperPower above 20 T. A talk of SuperPower at MT-21 of October 2009 plots the
     series of the thesis and carries the one at 4.2 K on to about 31 T. The review
     reads the function as 24 to 42% high against the points at 50 K between 24 and
     33 T, which would make a margin of REBCO optimistic there. That reading has not
     been reproduced. Until the check is made the fit is unverified above 20 T, as
     the docstrings of the two functions say.
   - Added 2026-11-28, with pull request 6: the temperature margin is the current
     sharing temperature less the conductor temperature, with the current sharing
     temperature that at which the fit has fallen to the current density of the tape.
     The fit has no closed inverse, so the root is found by eight Newton steps in the
     logarithm of the reduced field over its complement, where the equation is concave
     and four steps suffice over the range of the fit. The derivatives are those of the
     root, by the implicit function theorem through `jax.custom_jvp`, and not those of
     the steps. Beyond the critical current the margin is negative, so that a
     constraint on it has a gradient there.
   - Added 2026-11-28, with pull request 6: the plant keeps Nb3Sn. The two functions
     of REBCO take the plant's names, so a design passes them as `extra_models`, with
     `superconductor_fraction` the fraction of the winding pack that is REBCO.
