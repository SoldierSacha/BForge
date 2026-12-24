# Tutorials

Work through one task from start to finish in each tutorial.

::::{grid} 1 2 2 2
:gutter: 3

:::{grid-item-card} [Fields and field lines](fields_and_field_lines.ipynb)

Add the fields of two conductors and trace the field lines.
:::

:::{grid-item-card} [Check a coil for buildability](coil_buildability.ipynb)

Check the bends, the field, the forces and the conductor of one coil against their limits.
:::
::::

Each tutorial is a notebook in
[`examples/`](https://github.com/SoldierSacha/BForge/tree/main/examples) in the
repository, so you can run it yourself. It is shown here with the outputs that are
committed with it. The tests run every notebook against the current library, and each
states its own checks as assertions, so a tutorial cannot go out of date in silence.

Tutorials on a plant design point, on a coil set and its optimization, on the
sensitivity to manufacturing deviations and on the feedback from the coils to the plant
follow when release 3 is done.

```{toctree}
:hidden:

fields_and_field_lines
coil_buildability
```
