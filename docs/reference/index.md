# Reference

The reference is generated from the docstrings of the library, so it says what the code
says. Every public name comes from `import bforge`. Each function and class has a page
of its own, and the constants share one. The page of a function is its docstring: the
unit of every argument and of the result, the equation and its source where it has one
and, for most, what a value outside its domain gives and an example that the tests run.

The names are grouped by topic and not by file, since the files do not show in the
namespace.

```{toctree}
:maxdepth: 1

fields
coil-geometry
coil-forces
coil-sets
superconductor
plant
assemblies
constants
```

The names of the quantities that the functions take and return, with their units, are
one list for the whole library.

```{toctree}
:maxdepth: 1

Names of quantities <../quantities>
```
