# Style guide for the documentation

The pages of the site are for people who use BForge. They are not records. The
validation record, the decision records, the investigation and the proposal are logs,
and they keep their own form. The model for the look and the voice of the user pages is
the documentation of Fireworks AI, at docs.fireworks.ai.

## Voice

- Write to the reader as "you".
- Write short, direct sentences, one idea in each, in the present tense and the active
  voice.
- Say what the reader can do, then what happens. Leave out how the page or the project
  came to be.

## Headings

- Use the headings that a reader expects: "Install", "Quickstart", "Example",
  "Parameters", "Next". Write them in sentence case.
- Name what the reader does or finds under the heading. Do not make a heading carry an
  argument.

## Code first

- Show the command or the example first, and explain it after, in a sentence or two.
- Every example runs: as a doctest on a page, or in a notebook that the tests run.
- Where the reader has alternatives, such as `pip` and `uv`, give each its own tab.
- Pass the arguments of a function by keyword where the call would otherwise be a list
  of numbers.
- Say what an array holds: what a row is, what a column is, and its unit. Where the rows
  differ, as in the Fourier coefficients of a curve, put a short comment on each row.
- Name every symbol of an equation in the sentence that gives it.
- Keep a line of code within 72 characters, which the code box of the site holds, so
  that no reader scrolls sideways. The formatter joins a short call into one line again:
  end its arguments with a comma to keep one argument on each line, and split a long
  expression into named steps.
- Collapse a cell of a notebook that only sets up its plots, with the tag `hide-input`,
  so that the first code a reader sees calls BForge.

## Numbers

- Every number is exact and has a source: it is printed by an example that runs, or the
  sentence names where it comes from.
- Give a number with its unit.
- Cite the validation record by its subject, not by a section number, until the record
  has its labels.

## Layout

- The home page is a hero, with a one-line pitch and buttons to the installation and
  the quickstart, over rows of cards.
- A card is a bold title and one sentence in plain words. The title is the link: write
  it as a Markdown link in the title of the card, and the whole card opens the page.
- End each page with a "Next" card, which links to the page that the reader should open
  after this one. A page that is itself rows of cards needs none.
- A notebook is also read outside the site, so it ends with a "Next" section in words
  and names a file of the repository by its path.
