# Which rows can still win?

One C99 file with `<stddef.h>` and `<stdint.h>` only. It calls nothing from libc or libm. Unlike the other headers here it uses double-precision arithmetic, and it carries the rounding error of every step into its bounds.

[The example](../examples/argmax_prescreen_example.c) checks the screen and exact comparison on synthetic data. [The model measurement](../tools/measure_argmax.c) counts the products saved on a particular set of inputs.

## What it does

A language model's last step multiplies its hidden state `x` by a `V × d` matrix `W`, one row per vocabulary entry, and greedy decoding keeps only the row with the largest score. For row `v`, once the columns `S` have been read and `R` are left,

```text
W_v · x  =  W_v,S · x_S  +  m_R · x_R  +  (W_v,R − m_R) · x_R
         ≤  p_v  +  c  +  ‖W_v,R − m_R‖ ‖x_R‖           (Cauchy–Schwarz, for any vector m)
```

With `m` the column mean of `W`, shared structure can make the final norm small. Reading the largest `|x|` first reduces `‖x_R‖`. A row is excluded only when its upper bound falls strictly below a lower bound for a full score. The example reads 44% of the columns, extends survivors to 67%, then bounds the rest of each remaining row.

**When is the winner known?** With one survivor, every other row has already been excluded. With several, compare the unrounded sums in [`tier_gemv.h`](tier_gemv.md). Consider rows (1,0,0) and (1,1,0) against (1,2⁻⁸⁰,0). Row 1 wins. Returning a 40-bit significand for each dot turns both scores into 1. Widening those rounded values to double still selects row 0 under a lowest-index tie rule. Even a comparison against every row missed this error because both scans rounded. The example checks the known winner directly, reverses the order, changes the sign and includes a genuine tie.

**Can the smallest weight decide which row survives?** Try rows $(2^{-133},0,0)$ and $(0,2^{-126},0)$ with input $(1,2^{-8},0)$. Their scores are $2^{-133}$ and $2^{-134}$. The first weight is the smallest positive BF16 value. Replacing it with zero makes the second row win. An exact comparison of the survivors cannot recover a row already excluded.

Now keep both weights normal. Try $(2^{-24},0,0)$ and $(0,1,0)$ against $(2^{-126},2^{-149},0)$. The smallest positive binary32 input wins for row two, $2^{-149}$ against $2^{-150}$. Negating the input reverses each decision.

**Where do those bits survive?** A subnormal binary32 value is a sign and an integer fraction times $2^{-149}$. Its nonzero magnitude is normal in binary64. The screen reads that fraction directly, including for a BF16 weight whose seven fraction bits occupy the high end of the binary32 fraction. This avoids a hardware conversion that can flush the input to zero. Once the caller has already supplied zero, widening cannot tell what came before.

**How much rounding is allowed?** A finite BF16 × binary32 product is exact in binary64. For $n$ terms the code budgets absolute summation error using $g=(n+8)u/(1-(n+8)u)$ times the sum of their magnitudes, with $u=2^{-53}$. It bounds this sum by norms, inflates the squared norms and adds a relative $2^{-48}$ margin after six Newton steps for the square root. Use round-to-nearest and strict floating-point evaluation. The preparation step requires fewer than $2^{20}$ columns and row indices representable in `uint32_t`.

**Where it comes from.** The same cascade was measured in the author's research code, with float32 bounds and a fixed slack of `1e-5`. That slack is not a certificate: the last part of the run below builds scores near `2e3`, where float32 rounding is ten times the slack, and the research rule drops the winning row in 14 of 40 inputs. This header keeps it in all 40.

The guarantee applies to the matrix supplied to the screen. For example, two rows initially score $1+1/128$ and $1$. After [in-place BF16 encoding](bf16_secded_inplace.md), their exact scores can be $1$ and $1+3/128$. A column multiplied by zero in the dot product supplied the second row's new low bits during encoding. The BF16 example runs both matrices through the unrounded comparison. Prepare the screen after the final encoding of its weights.

## What do the missing rows tell us?

All four scores below round to 1 even in binary64. Which rows win if you can see only the winners of smaller selections? Keep **every tied label** in each report.

| Row | Weights | Exact score minus 1, in units of $2^{-80}$ |
|---|---|---|
| A | 1,0,0 | 0 |
| B | 1,1,0 | $i$ |
| C | 1,0,1 | $j$ |
| D | 1,1,1 | $i+j$ |

The input is $(1,i\,2^{-80},j\,2^{-80})$. With all rows available each positive coordinate selects its 1, each negative coordinate selects its 0 and each zero permits both. The winning labels therefore express all nine sign patterns.

**Omit A, then omit B.** Suppose the winners are B alone and A alone. For $(i,j)=(1,-2)$ the full winner is B. For $(-1,-2)$ it is A. Both reports agree even though the direction of the first difference reverses. At $(0,-2)$ the same reports hide a tie.

What disallows that reversal in [the original question](https://github.com/TheCosmicPattern/kernels/issues/1)? There $i,j$ range over $-1,0,1$. A sole winner, when absent, leaves its **two** neighbours tied. This makes any two distinct single omissions sufficient. If the reports overlap, their union recovers the winners. If disjoint, two singletons are the endpoints of a winning edge. A singleton opposite a report of two identifies the sole winner. These cases exhaust the possibilities since the four rows form a square of independent choices. With unequal gaps opposite omissions still suffice. A missing sole winner can only leave a neighbour in its place, and opposite vertices cannot constitute a winning edge. Adjacent omissions can fail as above.

**Three different single omissions suffice for arbitrary fixed scores.** Every true winner wins at least twice. Every other label can win at most once, when the sole winner is absent. This holds in any radix and for any finite number of rows admitting those omissions.

More generally, for at least two rows and arbitrary fixed scores, exact recovery for every score assignment requires and suffices that every two labels occur together somewhere. Keep the labels that win everywhere they participate. Each lesser score loses wherever it meets any full winner. Conversely, two labels that never meet could hold the top two ranks in either order with identical reports. The selections can have any sizes. If the scores themselves change between selections, that argument needs a common ranking or other evidence connecting them.

The example uses independent integer offsets for the expected ties, checks the actual survivor list and verifies the index in the presented order. There are 64 nonempty ordered selections, six simultaneous column orders and 25 choices with $-2\le i,j\le2$. The original nine settings occupy 3,456 of those 9,600 cases. A single returned index would erase the distinction between winning alone and sharing a maximum.

**Which whole winning sets are still possible?** For arbitrary fixed real scores, retain *every* winning label in each observed nonempty selection. Each report identifies scores of its tied winning labels and requires each of them to exceed every selected losing score. Merge all specified equalities; draw a strict comparison relation between the resulting classes from greater to lesser. The reports are compatible iff this relation has no directed cycle (including a strict self-comparison): a cycle is impossible, while an acyclic finite relation admits scores by assigning strictly decreasing values along a topological arrangement.

In a compatible scene, call a class unbeaten if no strict comparison enters it. Every full winner must belong to an unbeaten class. Conversely **every nonempty collection of unbeaten classes** can be the entire set of full winners: give its classes one common highest score and assign all remaining classes strictly lower scores compatible with the acyclic comparisons. The true full winning label set consists of the entire labels in the chosen classes. This gives the exact family, not just the union of possible winners. If there are $d$ unbeaten classes, there are $2^d-1$ distinct full winning sets. For example reports $\{A,B\}\mapsto\{A\}$ and $\{B,C,D\}\mapsto\{C,D\}$ allow exactly $\{A\}$, $\{C,D\}$ and $\{A,C,D\}$. The tied labels C and D cannot be separately chosen. Any additional score relations (such as the two-variable dot products above) restrict these possibilities further; impose them in the actual comparison equations rather than assume arbitrary scores. The selection reports do not create an intrinsic order in unrelated labels.

## When only score intervals are available

Suppose every row score may vary independently anywhere in its closed interval $[\ell_i,u_i]$. For any nonempty proposed full winning set $W$, precisely the following values of the common winning score are admitted:

$$\left(\bigcap_{i\in W}[\ell_i,u_i]\right)\cap
  \bigcap_{j\notin W}(\ell_j,\infty).$$

Necessity is the actual equality among winners and strict inequality for all other rows. Conversely pick any admitted common value $t$, give every winning row that score and give each remaining row its lower endpoint. This realizes exactly $W$. For instance three intervals $[0,2],[1,3],[2,4]$ allow all three labels to tie at 2, but the first alone cannot win: it cannot strictly exceed the third row's lower endpoint. Individual upper and lower comparisons determine exclusion, while the full intersection distinguishes the admitted tied sets.

The screen's dot-product intervals are generally **not** independent: all rows share the same remaining input. The above family is therefore an outer possibility family until the common-input relations are imposed. Even two rows with intervals $[0,1]$ can be forced to tie when their actual linear forms coincide. This is why an interval admitting a winner is not a witness of a realizable winning input. Compare the [common-answer criterion](https://github.com/TheCosmicPattern/axioms/blob/main/axioms/residual_closure.md#when-does-a-common-answer-exist-without-a-common-description).

For the four rows in the worked example with $i,j$ in $\{-1,0,1\}$, the score offsets have ranges $[0,0],[-1,1],[-1,1],[-2,2]$. With independent scores, **all 15 nonempty winning sets occur**. If A wins, put its fellow winners at zero and the other scores below zero. If A loses, put the winners at one and the other scores at zero.

With one shared input there are **nine** winning sets. The offsets satisfy $A+D=B+C$. If A and D both attain the maximum, their sum is twice that maximum. B and C must both attain it too. The same argument applies with the diagonals exchanged. This excludes exactly the two diagonal ties and all four three-way ties. The four single winners, four edge ties and the all-row tie are realized by the nine sign patterns above. The C example compares the actual winning labels for every subset with the alternatives admitted by independent scores.

## Try it

```bash
make examples
```

or, by hand,

```bash
cc -std=c99 -O2 -Wall -Wextra -Werror -Iinclude -o argmax_prescreen_example examples/argmax_prescreen_example.c && ./argmax_prescreen_example
```

The example needs no model file. Its output includes

```text
  ok      smallest BF16 weight and binary32 input decide both signed comparisons
  ok      signed gaps of 2^-80, exact ties and the deciding column 1537
  ok      9600 selections and orders: every exact winner survives, including ties
  ok      a 4096 x 256 matrix prepared
300 inputs: the rows kept and settled exactly give the exact argmax over all 4096 rows 300 times
  rows kept on average: 140.3 after stage 1, 2.13 after stage 2, 1.000 after stage 3 (at most 1), sole survivors need no extra dot; products of a weight and an input: 45.00% of the full product
  ok      the exact argmax is among the rows kept, every time, and settling them finds it
  ok      and finding it took under half the products of the full matrix-vector product
  ok      three rows with exactly the same score are all kept; the caller chooses among equals
  ok      an input that is zero in a third of its places: still the exact argmax
  ok      a float32 infinity in the input is refused
40 inputs with scores near 2e3: this header kept the exact winner 40 times; the float32 rule with slack 1e-5 dropped it 14 times
  ok      with rigorous bounds the winner is never dropped
  ok      with float32 bounds and a fixed slack it is: the slack is not a certificate
PASS  every line above holds.
```

## On a real model

The input vectors depend on how the model represents token positions. In the generator's split-half rotary convention, a linear scale of two makes adjacent positions half a step apart in the attention angles. SmolLM2 below uses ordinary positions. The file-tool test checks both conventions against independently calculated hidden states.

`SmolLM2-135M-Instruct` shares its output matrix with its token embedding. [hidden_states.py](../tools/hidden_states.py) uses NumPy to produce the final hidden states for token IDs 1000 through 1255. The original December 2 check compared rounded scores. In the December 17 replay, every input had one survivor. An exhaustive scan of the unrounded scores checked all 256 answers. The product counts exclude that verification scan.

```sh
python3 tools/hidden_states.py "$MODEL_DIR" hidden.f32
cc -std=c99 -O2 -Wall -Wextra -Werror -Iinclude -o measure_argmax tools/measure_argmax.c
./measure_argmax "$MODEL_DIR/model.safetensors" hidden.f32
```

To choose the two screening widths, append both counts with `1 <= k1 < k2 < D`, where `D` is the matrix width. The final `--no-full` option skips the independent all-row comparison. The default performs it.

```text
matrix 49152 x 576, 256 inputs, k1 = 253, k2 = 386
rows kept: 18298.5 after stage 1, 281.14 after stage 2, 1.000 after stage 3 on average (at most 1), sole survivors need no extra dot
products of a weight and an input, screen and exact settlement together: 52.71% of the full product (47.29% skipped)
answers equal to the exact argmax over all 49152 rows: 256 of 256
```

Other stage widths were tried on the same inputs (`k1, k2` = 120/300, 160/330, 200/300, 200/360, 230/400, 280/420, 320/450): each skipped between 41.2% and 46.9%, so the defaults stand. The research code reported `48.98%` to `51.26%` on hidden states from natural text; these inputs are a fixed run of token ids, chosen so that no tokenizer is needed, and the two figures are not of the same inputs.

Screening can also cost products. With two identical rows of three ones and input `(1, 2, 3)`, both scores are exactly six. Both rows survive. The screen uses six products across the rows and another six for its two lower bounds. Exact settlement uses six more. The tool reports 18 products against the exhaustive six, or 200% extra. The independent verification scan is excluded from both counts, just as in the model measurement above.

## Use it

```c
#include "argmax_prescreen.h"
#include "tier_gemv.h"
#include <string.h>

apre_table_t T;
if (apre_prepare(&T, W, V, d, mean, cnorm2, wnorm) != APRE_OK) return 1;

size_t n, winner;
if (apre_screen(&T, x, k1, k2, xd, ord, p, rem, cand, &n, &stats) != APRE_OK) return 1;
if (n == 1) winner = cand[0];
else {
    /* bits is caller-provided scratch for d uint32_t values. */
    memcpy(bits, x, d * sizeof(*bits));
    if (tier_gemv_best_row_bits(W, V, d, bits, cand, n, &winner) != TG_OK) return 1;
}
```

## The edges

Each row is a line of the run above.

| | what happens | what that asks of the caller |
| :--- | :--- | :--- |
| **Exact ties** | Rows with exactly the same score are all kept. | Choose among equals by your own rule (the example takes the lowest index). |
| **Zeros in the input** | Handled like any value; the answer is still the exact argmax. | Nothing. |
| **Infinities and NaN** | A float32 one in the input, or a bfloat16 one in the matrix, is refused with `APRE_ERR_NONFINITE`. | Screen non-finite values out first. |
| **Product count** | The example skips 55% and the model measurement skips 47%. With identical rows, screening and settling the tie can cost more than an exhaustive scan. | Measure on your own matrix and inputs with `tools/measure_argmax.c`. |
| **Memory** | Prepare with `d + 2V` doubles. Each screen needs `d + 2V` doubles, `d` column indices and `V` candidate indices. | Reuse this storage. The raw input bits above use another `d` words. |
| **Arithmetic environment** | The header rejects fast math, finite-only assumptions and reassociation when the compiler advertises them through the checked macros. It cannot inspect the runtime rounding mode. | Use strict binary64 arithmetic with `FE_TONEAREST`. Keep the original input bits for integer settlement with `tier_gemv_best_row_bits`. See [the workshop comparison](https://github.com/TheCosmicPattern/TheCosmicPattern/blob/main/ATLAS.md#navigating-across-charts-chains-and-primordial-cleaves). |

## Licence

Apache-2.0, like the rest of this repository. The header carries its own licence line, so it can travel alone.
