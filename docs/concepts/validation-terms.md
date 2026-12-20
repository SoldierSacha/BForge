# Validation

BForge compares its models with other codes and with published numbers, and writes every
comparison into one document, the [validation record](../validation.md). The record
gives each comparison one of three standings. They do not promise the same thing, and
this page tells you what each one promises.

## The three standings

| Standing | When the tolerance was set | What a pass shows |
|---|---|---|
| Validation | Before the reference was run or read | A prediction was put at risk and held |
| Consistency check | After the result was known | The model and the reference do not contradict each other |
| Reported only | There is none | Nothing. The number is given for the reader, and no test asserts it |

### Validation

A comparison is a validation where its case and its tolerance were written into the
record before the reference code was run, or before the published number was read. The
model could have failed it. Where the tolerances of a comparison were committed before
the functions and their tests were written, the record says so.

### Consistency check

A comparison is a consistency check where its tolerance was set after the result was
known. Passing it shows that the model and the reference do not contradict each other.
It is not a prediction that was put at risk, and the record never calls it a
validation.

A validation can become a consistency check, and the record says when it did. Where a
tolerance that was fixed in advance was not met and the comparison was then given
another, the record says that the first was not met and calls the comparison a
consistency check. Where a tolerance that was fixed in advance is not met and nothing
was changed, the record says that it is not met.

### Reported only

A number that is marked as reported only is one that no test asserts. It is given so
that you can judge a result. It can go out of date without a test failing, so build
nothing on it without computing it again.

Unless the record says otherwise of a number, a test asserts it, with the tolerance that
the record states.

## Other checks

**Each function is tested on its own.** Apart from the record, every public function has
tests of its own: against analytic results where there are any, and of the invariants
that apply to it, such as zero divergence of a field, linearity in the current, symmetry
and the limit far from a coil. An expected value comes from the cited source or from an
independent derivation, which the test states. It is never copied from the output of
the function under test.

**The sources were audited.** The source of every fit and every table of constants was
read again after the code existed, one source at a time: what BForge takes was compared
with what the source prints, and the printed equation was evaluated against a number or
a curve of the same source. The record gives the verdict for each source, and says where
a source does not agree with itself.

**A docstring states where its source holds.** The rule of the project, in `CLAUDE.md`,
is that the docstring of a function says in one sentence the range in which its source
holds, or that a fit or a scaling has a source that states none. A definition or a
balance needs no such sentence, and a docstring older than the rule is brought in line
when it is next changed.
[Scope and limits](scope-and-limits.md) gathers what each family of models leaves out.

## Reference codes

SIMSOPT, PROCESS and cfspopcon are references, not dependencies. Each is run at a pinned
version, outside the tests, by a script that prints what the reference computes and
takes nothing from `bforge`. The printed numbers are copied into a test, with a comment
that names the script. So you run the tests of BForge without any reference code, and
you can make a comparison again once you install the reference:
[`validation/README.md`](https://github.com/SoldierSacha/BForge/blob/main/validation/README.md)
has the steps.

## Read the record

The record is a log, not a guide: it is long, and it keeps what was found in the order
in which it was found, with the corrections that came later. Its opening paragraphs
say, section by section, which comparisons are validations and which are consistency
checks. To judge one function, start from its page in the
[reference](../reference/index.md): its docstring points to the part of the record that
compares it.

:::{card} [Next: Scope and limits](scope-and-limits.md)

See what each model computes and what it leaves out.
:::
