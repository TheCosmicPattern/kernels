# AI use in this repository

**AI use.** There is one author, who is solely responsible for
all content, including any errors. AI tools, principally Anthropic Claude, were
used as assistive technology — for retrieval, drafting, and implementing and
running the verification code — under written operating constraints that are
part of this repository and that predate the results. No model is an author.

No claim in this repository rests on a model's assertion. Every asserted result
is accompanied by an executable check that ships with it and that a reader can
run; where a claim could not be checked it is typed as open rather than
asserted. The verification suites, the claim-typing gates, the published
refutations and the failing twins are the evidence, and none of them depends on
how the prose was drafted.

## The method is on disk, dated, and prescriptive

Not a justification — it is unusual, and you can check it. The tooling did not
supply the method; the method was written first, independently of any output, and
the release gates enforce it.

Worth keeping near the shipped text — not as justification, but because it is
unusual and checkable. The tooling did not supply the method. The method was
written first, independently of any output, and the gates enforce it:

| what the method is | where it is written |
| :--- | :--- |
| discovery with no bounds; verification once, after; never mixed | `collatz/.agents/rules/collatz_operating_contract.md` §2–3 |
| *"the material is the offsets"* — for each symmetry, the exact amount by which it fails | same file, §2, the symmetry/offset inventory |
| no summarizing; no evaluating during intake | same file, line 1; `OEIS/admin/WORKING_PRACTICE.md`, "No-Motivation Intake" |
| a supplied description may never enter its own proof chain; a discovered fitted premise invalidates every dependent conclusion | `OEIS/admin/WORKING_PRACTICE.md`, "Structural Prevention Of Fitting", rules 1–10 |
| the ten proof routes, including the three derived here | ibid., "Accountable Mathematical Dogfooding" |
| every law carries a `Reason:` and a `Failing Twin:` | all 23 compendia in `AXIOMS/relations/` |
| a held-out effectivity test before any physical attribution | `OEIS/admin/WORKING_PRACTICE.md`, physical-source return obligations |

Dated, predating the artifacts built under them, and prescriptive rather than
descriptive: they say what must happen, and the release gates fail when it does
not. Two of the errors found in this body of work were caught by exactly those
rules — a tolerance fitted to the result it was testing, and a table hand-copied
out of agreement with the code that generated it. Both are recorded with their
grounds rather than quietly corrected.

*One author, named on approved print editions of the papers and not in this repository.*
