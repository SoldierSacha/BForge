# Exploring an Open-Source Fusion Research and Reactor Design Platform

I'd like to explore a potential new project, independent of our current stellarator research.

**Could the tools, algorithms, and computational infrastructure we've developed in our research repository serve as the foundation for a broader, open-source fusion research and reactor design platform?**

We've developed a substantial amount of software for plasma equilibrium, magnetic geometry, stability analysis, coil optimization, engineering constraints, and numerical validation. Some of these tools may have applications well beyond the specific equilibria we've been studying.

I'd like to investigate whether extracting, generalizing, and expanding these capabilities into a standalone framework would be worthwhile.

I'm open to investing substantial time and effort into this, including developing entirely new computational methods and infrastructure where doing so would be beneficial.

The long-term vision could be something considerably more ambitious than an equilibrium solver: **a comprehensive, integrated environment for designing, simulating, analyzing, and optimizing fusion reactors.**

However, this is an exploratory proposal. I don't want to assume that any particular architecture, technology, scientific approach, or development roadmap is necessarily the right one.

The objective at this stage is rigorous research, brainstorming, and technical planning.

## 1. The broader vision

Imagine a platform where a researcher could specify a set of reactor requirements and use computational tools to explore designs that satisfy them.

For example, given target fusion power, geometry, magnetic-field limits, engineering constraints, and economic requirements, could the platform help design and optimize a fusion reactor that:

- Produces a physically consistent plasma equilibrium.
- Satisfies relevant stability and confinement constraints.
- Uses feasible magnetic coils and structural components.
- Meets thermal, mechanical, neutronic, and material constraints.
- Accounts for heating, current drive, fuel consumption, and tritium breeding.
- Produces net electrical power after accounting for recirculating power.
- Remains robust to manufacturing tolerances, disturbances, and component failures.
- Achieves competitive performance and economics under explicit assumptions.

This would naturally require connecting several areas of plasma physics, numerical mathematics, fusion engineering, and systems optimization.

A long-term goal could be a platform capable of evaluating complete fusion reactor concepts, rather than optimizing isolated subsystems.

This is an ambitious vision, not an assumption that such a platform can be built in full or that every aspect can be simulated with equal fidelity.

I want to understand what is scientifically and computationally achievable, what would be genuinely useful, and how the project could evolve toward that vision.

## 2. Scientific and engineering capabilities

Potential areas to investigate include:

**Plasma equilibrium and magnetic geometry**
- Two-dimensional and three-dimensional MHD equilibria.
- Magnetic coordinates, flux surfaces, field-line tracing, and Poincaré maps.
- Equilibrium reconstruction and free-boundary calculations.
- Equilibrium optimization and sensitivity analysis.

**Plasma stability and transport**
- Ideal-MHD stability, including Mercier, ballooning, kink, and other relevant modes.
- Neoclassical transport, turbulent transport, and energetic-particle confinement.
- Bootstrap current and self-consistent current profiles.
- Stability boundaries, confinement metrics, and operational limits.

**Magnets and coil engineering**
- Magnetic-field calculation and coil optimization.
- Finite-sized windings, HTS conductor constraints, and current-density limits.
- Electromagnetic forces, structural stresses, and mechanical supports.
- Quench protection, cryogenics, and magnetic-field limits.
- Coil manufacturing tolerances, error fields, and optimization under realistic engineering constraints.

**Neutronics and blanket engineering**
- Neutron transport, shielding, and energy deposition.
- Tritium breeding and blanket optimization.
- Radiation damage, activation, and material lifetimes.

**Thermal and power systems**
- Plasma exhaust and divertor engineering.
- Heat transfer, cooling, and thermal management.
- Power conversion, plant efficiency, and recirculating power.

**Fuel-cycle modeling**
- Tritium inventory and breeding ratios.
- Fuel consumption, extraction, processing, and recycling.
- Startup inventory and fuel-cycle constraints.

**Heating and current drive**
- Neutral-beam and radiofrequency heating.
- Current-drive efficiency and auxiliary power.
- Plasma startup and operational scenarios.

**Plasma control and fault tolerance**
- Diagnostics, sensors, and control systems.
- Power supplies and time-dependent coil currents.
- Feedback control, magnetic-shape control, and equilibrium recovery.
- Coil failures, degraded operating conditions, and fault-tolerant optimization.

**CAD, geometry, and mechanical design**
- Parametric representations of reactor components.
- Coils, vessels, blankets, shielding, ports, and maintenance spaces.
- Geometric clearances, interference detection, and assembly constraints.
- CAD interoperability and engineering exports.

**Systems optimization and reactor economics**
- Integrated optimization across physics and engineering disciplines.
- Net-electric-power estimates and plant efficiency.
- Capital costs, operating costs, and economic competitiveness.
- Multi-objective optimization and tradeoff analysis.

**Uncertainty, verification, and validation**
- Numerical error estimation and convergence analysis.
- Manufacturing and operational uncertainties.
- Sensitivity analysis and uncertainty propagation.
- Benchmarking against experiments, established solvers, and analytical results.
- Reproducibility and validation of coupled multiphysics calculations.

These are possible directions, not a fixed feature list. Additional capabilities may be important, while some listed areas may not justify development.

Part of the investigation should be deciding what belongs in the platform, what is technically feasible, and what would provide the greatest value.

## 3. Building our own computational foundation

I'm particularly interested in the possibility of developing much of the scientific and computational infrastructure ourselves.

I don't necessarily want the platform to be a wrapper around existing frameworks.

Developing our own equilibrium solvers, optimizers, stability methods, geometric representations, and engineering models could offer advantages in architectural consistency, performance, extensibility, and dependency management.

Minimizing mandatory external dependencies is appealing, especially if it allows us to build a coherent computational system rather than connect many incompatible tools.

However, **I don't want independence to become a constraint that leads to unnecessary reinvention or weaker scientific methods.**

The team should evaluate the tradeoffs objectively.

Questions worth exploring:

- Which computational methods are sufficiently mature that implementing them ourselves would be practical?
- Where could an original implementation offer a meaningful advantage?
- Which algorithms or numerical techniques would be particularly difficult to reproduce and validate?
- Could we develop a relatively self-contained core while retaining optional interoperability with external scientific software?
- How should we balance computational performance, scientific accuracy, maintainability, and ease of use?
- What architecture would allow the platform to grow without becoming unnecessarily complex?

I'm open to building new implementations from first principles where appropriate, but also to using existing numerical libraries, established algorithms, or external tools when justified.

The objective is to arrive at the best technical approach, not to minimize dependencies at the expense of correctness.

## 4. Visualization and interactive reactor design

**Visualization is especially important to me. I'd like it to be a central part of the platform rather than an afterthought.**

Beyond a Python library, it would be exciting to have an interactive environment where researchers could visualize, manipulate, simulate, and optimize fusion reactor designs.

One possibility is a browser-based interface. Another is an editor launched locally from a scientific computing environment. Other architectures may be better.

I don't want to commit to a particular implementation yet.

Some capabilities worth investigating:

- Interactive 3D visualization of complete reactor geometries.
- Direct manipulation of plasma boundaries, coils, and engineering components.
- Magnetic-field-line tracing, Poincaré sections, flux surfaces, and particle trajectories.
- Visualization of stability, pressure, transport, forces, temperatures, and neutron loading.
- Interactive parameter editing and constraint specification.
- Simulation execution, monitoring, and visualization.
- Optimization progress, design comparisons, and Pareto frontiers.
- Diagnostic plots, sensitivities, and uncertainty visualization.
- Saving, loading, reproducing, and comparing reactor designs.
- Potential support for collaborative research and remote computation.

It would also be interesting to investigate how much feedback could be provided interactively.

For example, could changing a coil position or current produce an immediate approximate field update, followed by a higher-fidelity simulation?

Could users explore alternative designs visually while computational jobs run?

I also want the team to examine **how reactor designs, editor instances, user sessions, and simulations should relate to one another**.

Should reactor models exist independently of active editor sessions? Should simulations have their own lifecycles? How should results, project states, and design revisions persist? Would a local-first approach make sense, with optional remote or collaborative capabilities?

These are architectural questions to investigate, not decisions already made.

Ideally, the computational capabilities would remain accessible independently of any graphical interface, but the team should assess the best overall design.

The broader possibility is something resembling a modern fusion-specific CAD/CAE environment, tightly connected to the scientific models that describe the reactor.

## 5. Existing frameworks and the research landscape

Before deciding what to build, I want a thorough investigation of existing software.

Relevant examples include DESC, SIMSOPT, Bluemira, and any other applicable frameworks, solvers, or reactor engineering platforms.

The investigation should go beyond a superficial feature comparison.

Consider:

- Scientific capabilities and supported physical models.
- Numerical methods, accuracy, and performance.
- Software architecture and extensibility.
- Available optimization and differentiation methods.
- Engineering realism and multiphysics integration.
- Visualization and user experience.
- Automation, scripting, and reproducibility.
- Dependencies, licensing, and interoperability.
- Development activity, maintenance, documentation, and community adoption.
- Important missing capabilities or limitations.

I'd particularly like to understand **what problems researchers currently struggle to solve with existing software**.

Where are the gaps?

Are the main opportunities in new algorithms, better engineering integration, improved visualization, unified optimization, easier workflows, or something else?

Could a new framework offer a genuinely superior approach, or would contributing to existing software produce more value?

I don't want to assume that developing a competing framework is worthwhile merely because it's technically possible.

## 6. Audit of our existing repository

The first practical step should be to examine what we've already built.

Identify reusable components from our current research, including:

- Mathematical and numerical methods.
- Equilibrium construction and solvers.
- Magnetic geometry and coordinate systems.
- Stability evaluators and certificates.
- Coil design and magnetic-field calculations.
- Finite-winding and engineering models.
- Optimization routines.
- Field-line and particle-following tools.
- Error-field and fault-recovery methods.
- Numerical verification and testing infrastructure.
- Data representations, visualization utilities, and simulation workflows.

For each component, assess:

- Its current functionality.
- Its generality beyond our research problem.
- Its numerical reliability and validation status.
- Its software quality and maintainability.
- Its dependencies and integration requirements.
- The effort needed to turn it into a documented, reusable public API.
- Whether it should be extracted, rewritten, extended, or omitted.

Distinguish clearly between research-specific experimental code and general-purpose tools suitable for a public scientific library.

The goal is to determine whether we already have the beginnings of a useful framework and what the strongest foundation would be.

## 7. Architecture and long-term extensibility

I would like the team to explore possible software architectures without assuming that any one is correct.

Some important considerations include:

- Reusable mathematical and physical primitives.
- Clear representations of reactor geometry, fields, materials, and physics states.
- Modular computational methods and interchangeable solvers.
- Coupling between plasma physics and engineering disciplines.
- Optimization across multiple physical systems.
- Efficient execution, parallelism, and potentially distributed computation.
- Persistent simulation results and reproducible computational experiments.
- Interfaces for scripting, visualization, automation, and external software.
- Numerical verification, testing, and scientific validation.
- A design that remains understandable and maintainable as capabilities expand.

An especially important question is how to organize models with different levels of fidelity.

For example, early-stage reactor optimization may require fast approximate calculations, while detailed engineering validation may require expensive, high-fidelity simulations.

How should those approaches interact? How should uncertainties, inconsistent assumptions, and model limitations be handled?

The team should examine alternative architectures, identify their tradeoffs, and recommend the most appropriate direction.

## 8. Incremental development and release strategy

This would be an enormous undertaking, so **the project should be designed to produce useful results incrementally**.

I don't want to spend years building infrastructure before releasing anything valuable.

Instead, I'd like a development strategy in which each major stage produces a standalone, usable, and well-documented tool or framework.

The platform should ideally support both:

- **Vertical development:** Improving the fidelity, accuracy, performance, and capabilities of existing scientific models.
- **Horizontal development:** Adding new physical disciplines, engineering systems, and higher-level workflows.

For example, a first release might focus on magnetic geometry and coils, equilibrium analysis, visualization, or another area where our existing tools provide an advantage.

Later releases could expand toward coupled physics, engineering, and complete reactor optimization.

These examples are not predetermined milestones. The team should identify the best sequence based on scientific value, technical dependencies, available infrastructure, and development effort.

Each proposed stage should have:

- A clearly defined purpose and target users.
- A useful standalone deliverable.
- An explicit scientific scope and limitations.
- Validation and benchmarking requirements.
- Dependencies on earlier stages.
- A realistic estimate of implementation difficulty.
- A clear reason why the resulting tool would be worth using.

I'd also like consideration of when to make the repository public, how to organize documentation and examples, and how to encourage community contributions.

## 9. What would make this project genuinely distinctive?

The ultimate objective is not simply to reproduce the capabilities of existing frameworks in a new codebase.

I'd like to identify opportunities to make something meaningfully better.

Potential advantages might include:

- A more coherent and integrated scientific architecture.
- Better numerical performance or more capable algorithms.
- Greater control over the computational stack.
- Easier development and extension of new physical models.
- Stronger engineering realism.
- Integrated multiphysics and system-level optimization.
- Interactive, high-quality scientific visualization.
- Better automation and reproducibility.
- More accessible workflows for researchers and engineers.
- Built-in uncertainty analysis and validation.
- Optimization of entire fusion systems rather than isolated components.

Some of these may turn out to be less important than expected. Others may reveal opportunities we haven't considered.

I'd like the team to identify the most promising differentiators based on actual technical analysis rather than assumptions.

## 10. Requested investigation and deliverables

For now, **this is a research, feasibility, brainstorming, and architecture-planning exercise—not a request to begin implementation**.

I'd like a thorough and critical investigation covering:

1. **Repository audit:** What reusable tools and infrastructure do we already have?
2. **Landscape review:** What do existing fusion research frameworks offer, and where are their limitations?
3. **Opportunity assessment:** Is there a meaningful need for a new framework? What would distinguish ours?
4. **Scientific scope:** Which physics and engineering capabilities would provide the most value?
5. **Build-versus-integrate analysis:** Where should we develop our own methods, reuse established algorithms, or support external tools?
6. **Architecture proposals:** What are the strongest alternative approaches for the computational core, data models, execution system, and extensibility?
7. **Visualization strategy:** What could an interactive fusion design environment look like, and how might it interact with the scientific core?
8. **Incremental roadmap:** What sequence of independently useful releases would lead toward the broader vision?
9. **First-release recommendation:** What is the strongest initial product we could build, considering our existing code and the needs of researchers?
10. **Risks and feasibility:** What are the largest scientific, mathematical, engineering, and software challenges? Which parts of the vision may be unrealistic?
11. **Long-term potential:** What could the platform eventually become if developed successfully, and what would be required to reach that point?

I would also welcome **alternative visions that differ substantially from the ones outlined here**.

Perhaps a general-purpose fusion reactor design framework is the right direction. Perhaps a specialized scientific library with exceptional visualization would be more valuable. Perhaps an integrated design environment connecting multiple independent computational systems is better.

There may be other approaches that haven't occurred to me.

**I don't want the proposal itself to constrain the investigation or bias the recommendation toward a predetermined architecture.**

I'd prefer several serious alternatives, with their strengths, weaknesses, dependencies, and tradeoffs made explicit.

### Guiding principles

- **Think ambitiously, but evaluate rigorously.**
- Prioritize scientific correctness, numerical validation, and practical usefulness.
- Don't assume existing software is inadequate, or that our own implementation would necessarily be superior.
- Avoid unnecessary dependencies, but don't sacrifice correctness or performance merely to eliminate them.
- Treat visualization and usability as important design considerations.
- Favor modularity and long-term extensibility without overengineering the initial release.
- Build incrementally, with each stage delivering independent value.
- Distinguish achievable near-term goals from speculative long-term possibilities.
- Challenge assumptions and identify better directions when appropriate.
- Remain open to fundamentally different architectures or project scopes.

**The ultimate ambition is an open-source fusion research and design platform that could eventually support the complete process of designing, simulating, evaluating, and optimizing a fusion reactor.**

The immediate goal is to determine whether that ambition is worthwhile, what a compelling first step would be, and which technical direction offers the strongest foundation.

I want an informed, creative, and technically rigorous recommendation—not simply a plan to implement the ideas listed above.
