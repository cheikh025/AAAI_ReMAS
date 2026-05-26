# Tasks for the ReMAS paper revision

Three reviewer-driven items that require code-side data the paper author does not currently have access to. Each task has: **Inputs you need**, **Steps**, **Output deliverable**, and **Where it goes in the paper**.

Paper file: `overleaf_paper/latex/acl_latex.tex`. Reference the line numbers below against the current revision (i.e. the version with `\methodname{}` defined as `ReMAS`).

---

## Task 1 (W10) — Release seeder / mutator / refiner prompt templates

### Why
Reviewer comment: LLM-guided evolutionary search is sensitive to mutator prompt design. The current paper at line ~1284 says "The full prompt templates will be released with the code accompanying the camera-ready version." That defers the central design choice and invites the criticism "we cannot evaluate the search behavior." Including the prompts in the appendix makes the search reproducible from the paper alone.

### Inputs you need
- The three prompt template files used in the ReMAS pipeline:
  - **Seeder** prompt — used to generate the initial population of DSL topologies.
  - **Mutator** prompt — used to propose modified topologies in each generation.
  - **Refiner** prompt — used in Stage 2 to revise node roles, prompts, and contracts from trace feedback.
- If the prompts are templated (e.g. `{task_description}`, `{dsl_spec}`, `{parent_topology}`, ...) keep the templates with placeholder names intact; do NOT substitute values.

### Steps
1. Locate the three prompt files in the code repo. Common locations to check: `prompts/`, `templates/`, `configs/prompts/`, inline strings in `seeder.py` / `mutator.py` / `refiner.py`.
2. For each prompt, strip:
   - API keys, credentials, paths inside private home dirs.
   - Long lists of "few-shot examples" if they exceed ~30 lines (truncate with `[...]` and a note).
3. Add a new appendix subsection at the end of Appendix A (after `\subsection{Dataset Splits}`) with this skeleton:

```latex
\subsection{Prompt Templates}
\label{app:prompt_templates}

The seeder, mutator, and refiner prompts used in the LLM-guided
topology evolution are listed below. Placeholders in curly braces
(e.g. \texttt{\{task\_description\}}) are filled at call time.

\paragraph{Seeder prompt.}
\begin{verbatim}
<paste seeder template here>
\end{verbatim}

\paragraph{Mutator prompt.}
\begin{verbatim}
<paste mutator template here>
\end{verbatim}

\paragraph{Refiner prompt.}
\begin{verbatim}
<paste refiner template here>
\end{verbatim}
```

4. Remove the deferral sentence at line ~1284: `"The full prompt templates will be released with the code accompanying the camera-ready version."` — replace with `"The seeder, mutator, and refiner prompt templates are provided in Appendix~\ref{app:prompt_templates}."`.
5. Compile and verify the verbatim blocks render correctly. If any prompt contains characters that break `verbatim` (very rare — usually only literal `\end{verbatim}` inside the prompt), switch that block to `\begin{lstlisting}` with `listings` package added to the preamble.

### Output deliverable
- A patch to `acl_latex.tex` that:
  - Adds the new `\subsection{Prompt Templates}` block to Appendix A.
  - Updates the deferral sentence to point to the new appendix.
- A short note in the PR description confirming what (if anything) was redacted from each prompt and why.

### Verification
- `grep -nE 'will be released with the code' acl_latex.tex` returns 0 hits.
- `grep -nE 'app:prompt_templates' acl_latex.tex` shows both the `\label{}` and the new `\ref{}` in the text.
- The PDF compiles and the three prompt blocks are readable (no overfull boxes; if any block overflows the column, switch its environment to `lstlisting` with `breaklines=true`).

---

## Task 2 (B2) — DSL combinator-utilization table + add MMLU-Pro and MATH topologies

### Why
Reviewer comment M4: the DSL advertises `seq`, `par`, `spawn`, `loop`, `route`, `debate`, `residual`, `END`, but the only topology shown in the paper is the CODE workflow `seq(par(cot, residual(predict)), reduce)`. Reader cannot tell whether the larger primitives are unused, rarely selected, or only useful for scenarios we don't show. A frequency table over the final search populations plus the best topologies for MMLU-Pro and MATH closes the loop.

### Inputs you need
- Saved topology-search populations for all three task families (MMLU-Pro, FullStackBench, MATH). The paper author confirmed these exist. Common formats:
  - One JSON / pickle per generation containing the population as DSL strings, with per-program fitness, OR
  - One log file per task family with the final-generation programs serialized.
- The best-found topology per task family (the one used for evaluation in the main tables). For CODE this is already in §6.8 / App D: `seq(par(node(N1,cot), residual(node(N2,custom))), node(N3,reduce))`. We need the analogous strings for MMLU-Pro and MATH.

### Steps

**Step A — Combinator-frequency table (Appendix B).**

1. Load the **final-generation population** for each task family. If you have multiple generations saved, use only the last one.
2. For each combinator $h \in \{\texttt{seq}, \texttt{par}, \texttt{spawn}, \texttt{loop}, \texttt{route}, \texttt{debate}, \texttt{residual}\}$:
   - Count the number of programs in the final population that **contain at least one occurrence** of $h$.
   - Compute the fraction $|programs\ containing\ h| / |final\ population|$.
   - Also report the **average count per program** as a secondary number (mean number of occurrences of $h$ across the final population).
3. Repeat for each of the three task families separately. **Do not** aggregate across families — the table should have one column per task family.
4. Add the table to Appendix B, immediately after the existing `tab:dsl_primitives` table. Skeleton:

```latex
\begin{table}[t]
\centering
\caption{Combinator utilization in the final-generation populations of
the topology search, per task family. ``Frac.\ pop.''\ is the fraction
of programs in the final population that contain at least one
occurrence of the combinator; ``avg.\ count''\ is the mean number of
occurrences per program.}
\label{tab:combinator_utilization}
\renewcommand{\arraystretch}{1.08}
\setlength{\tabcolsep}{3.0pt}
\scriptsize
\resizebox{\columnwidth}{!}{
\begin{tabular}{@{}lcccccc@{}}
\toprule
\rowcolor{gray!10}
 & \multicolumn{2}{c}{\textbf{MMLU-Pro}} & \multicolumn{2}{c}{\textbf{CODE}} & \multicolumn{2}{c}{\textbf{MATH}} \\
\textbf{Combinator} & Frac.\ pop. & avg.\ count & Frac.\ pop. & avg.\ count & Frac.\ pop. & avg.\ count \\
\midrule
\texttt{seq}      & X.XX & X.XX & X.XX & X.XX & X.XX & X.XX \\
\texttt{par}      & X.XX & X.XX & X.XX & X.XX & X.XX & X.XX \\
\texttt{spawn}    & X.XX & X.XX & X.XX & X.XX & X.XX & X.XX \\
\texttt{loop}     & X.XX & X.XX & X.XX & X.XX & X.XX & X.XX \\
\texttt{route}    & X.XX & X.XX & X.XX & X.XX & X.XX & X.XX \\
\texttt{debate}   & X.XX & X.XX & X.XX & X.XX & X.XX & X.XX \\
\texttt{residual} & X.XX & X.XX & X.XX & X.XX & X.XX & X.XX \\
\bottomrule
\end{tabular}
}
\end{table}
```

5. Add a one-paragraph discussion right after the table summarizing the pattern: which combinators saturate (likely `seq`, `par`, `residual`), which are rarely selected, and one honest sentence on whether the rare ones are still kept in the DSL because removing them would constrain future tasks.

**Step B — Best topologies for MMLU-Pro and MATH (Appendix D).**

6. Extract the **single best-found topology** per task family (the one used to produce the in-distribution main-table numbers). Format as a DSL string in the same style as the existing CODE example.
7. Append two new subsections to Appendix D, one for MMLU-Pro and one for MATH, with this skeleton (using the existing CODE block as a template):

```latex
\subsection{Best topology for MMLU-Pro}
\label{app:topology_mmlu}
The best-found topology for MMLU-Pro is
\[
\scriptsize
\begin{array}{l}
<paste DSL here, broken across lines as needed>
\end{array}
\]
<one sentence noting which combinators it uses and how Stage 2 specializes the nodes per scenario.>

\subsection{Best topology for MATH Level-5}
\label{app:topology_math}
The best-found topology for MATH Level-5 is
\[
\scriptsize
\begin{array}{l}
<paste DSL here>
\end{array}
\]
<one sentence noting which combinators it uses.>
```

### Output deliverable
- A patch to `acl_latex.tex` adding `tab:combinator_utilization` to Appendix B and two new subsections to Appendix D.
- A short note in the PR description summarizing the high-level pattern (e.g. "across all three families, `seq` appears in 100% of programs, `par` in ~85%, `loop` and `route` in <5%, `spawn` and `debate` in 0%").

### Verification
- The combinator-frequency table reports a row for **every** combinator listed in Table 8 (`\texttt{seq}` through `\texttt{residual}`), including any that appear in 0% of programs. Empty rows are informative.
- The two new DSL listings parse under the same DSL grammar as the existing CODE example (rough check: balanced parentheses, only operators in `\mathcal{O}` and combinators in `\mathcal{H}`).
- A one-line forward reference is added to §5.1 or §5.3 pointing readers to `Table~\ref{tab:combinator_utilization}` so the table is not orphaned.

---

## Task 3 (B3) — Bootstrap robustness check on the 20-query validation split

### Why
Reviewer comment R1/M2: the same 20 validation queries per scenario drive both (i) inner-loop refinement of node configurations and (ii) the outer-loop fitness $\widehat{F}(G)$. This double use risks selecting a topology fit to the noise of one small split. The test set is held out, so test numbers are valid, but the *gap* between ReMAS and baselines on validation likely overestimates selection quality. A small bootstrap analysis quantifies whether the selected topology is stable under resampling of the 20 queries.

### Inputs you need
This task is **only feasible if** the search logs contain **per-query validation scores** for each candidate topology. Specifically, for each task family you need a record of the form:

```
for each candidate topology G evaluated during the search:
    for each scenario s in the task family:
        per_query_scores[G][s] = [score_1, score_2, ..., score_20]  # one per validation item
```

If only the per-scenario *mean* score $q_s^{(t^\star)}$ is saved (not the per-query array), B3 cannot run without re-evaluating each candidate; **in that case, stop here and tell the paper author so they can drop B3 and rely on the W2 acknowledgement of double-use in §5.2**.

If the per-query arrays exist, you also need the **ranked list of candidates** the search ultimately produced (or at least the top-1 / top-2 for each task family), so you know what "the selected topology" is in each run.

### Steps
1. Load the per-query validation scores for every candidate topology evaluated during the search, for every scenario in the task family, for each of the three task families.
2. For one task family at a time (recommend MMLU-Pro since it has four scenarios):
   1. Compute the true mean fitness $\widehat{F}(G) = \frac{1}{N \cdot 20} \sum_s \sum_x f_s(x, \pi_{G, \Theta_s^\star}(x))$ for every candidate, using the un-resampled scores. Confirm that the top-1 ranking matches what the search actually selected. (Sanity check; if not, there is a record mismatch and you should debug before continuing.)
   2. Set $B = 1000$. For $b = 1 \ldots B$:
      1. For each scenario $s$, draw a bootstrap sample $\mathcal{D}^{\mathrm{val}, b}_s$ of 20 indices **with replacement** from $\{1, \ldots, 20\}$. **Use the same bootstrap indices across all candidate topologies** in the same draw (paired bootstrap), so that the resample affects all candidates the same way.
      2. Recompute the bootstrapped fitness $\widehat{F}^{(b)}(G)$ for every candidate using only the resampled queries.
      3. Record which candidate is top-1 under $\widehat{F}^{(b)}$.
   3. After all $B$ draws, compute:
      - **Top-1 stability:** the fraction of bootstrap draws in which the originally selected top-1 candidate is still top-1. Call this $p_1$.
      - **Top-2 inclusion:** the fraction of draws in which the originally selected top-1 candidate is in the top 2 of the resample. Call this $p_2$.
      - The **bootstrap CI on the top-1 candidate's fitness**: 2.5th and 97.5th percentiles of $\widehat{F}^{(b)}(G^\star)$.
3. Repeat for the other two task families. Report all three sets of numbers.
4. Add a short subsection at the end of Appendix A:

```latex
\subsection{Bootstrap robustness of topology selection}
\label{app:bootstrap_selection}

The validation set used for both inner-loop refinement and outer-loop
topology selection contains 20 queries per scenario, so the same split
drives two decisions (\S\ref{subsec:node_refinement},
\S\ref{subsec:first_stage}). To gauge whether topology selection is
stable under resampling of this split, we draw $B = 1000$ paired
bootstrap resamples of the 20 validation queries (with replacement,
same indices across all candidates within a draw) and recompute
$\widehat{F}(G)$. We report the fraction of resamples in which the
selected top-1 topology remains top-1 ($p_1$), the fraction in which
it remains in the top-2 ($p_2$), and a 95\% bootstrap CI on its
fitness, for each task family.

\begin{table}[t]
\centering
\caption{Bootstrap selection stability over $B = 1000$ paired resamples
of the 20-query validation split.}
\label{tab:bootstrap_selection}
\setlength{\tabcolsep}{4pt}
\scriptsize
\begin{tabular}{@{}lccc@{}}
\toprule
Task family & $p_1$ & $p_2$ & 95\% CI on $\widehat{F}(G^\star)$ \\
\midrule
MMLU-Pro       & X.XX & X.XX & [X.XX, X.XX] \\
FullStackBench & X.XX & X.XX & [X.XX, X.XX] \\
MATH Level-5   & X.XX & X.XX & [X.XX, X.XX] \\
\bottomrule
\end{tabular}
\end{table}
```

5. Add a one-sentence forward reference in §5.3 (after the survival paragraph): "Bootstrap selection stability over resamples of the 20-query validation split is reported in Appendix~\ref{app:bootstrap_selection}."

### Output deliverable
- A patch to `acl_latex.tex` adding `app:bootstrap_selection` (and its table) plus the forward reference in §5.3.
- The bootstrap analysis script (committed alongside the paper for reproducibility, or attached to the PR).
- A short note in the PR description summarizing the interpretation: e.g. "Across all three task families, $p_1 \ge 0.8$ and $p_2 = 1.0$, so topology selection is robust to resampling of the 20-query split." If $p_1$ is low for any family, **report it honestly** and add a sentence to §7 (Limitations) acknowledging that selection on that family is borderline.

### Verification
- The script uses **paired** bootstrap (same indices across all candidates within a draw), not independent resampling per candidate. Independent resampling overstates instability.
- The script confirms it reproduces the original top-1 ranking on the un-resampled scores (the sanity check in step 2.1) before running the 1000 draws.
- The table reports rounded numbers consistent with the rest of the paper (two decimals for fractions, two decimals for the fitness CI).

### Fallback if per-query validation scores are not saved
- Drop B3 entirely.
- Tell the paper author so they can keep the W2 acknowledgement in §5.2 as the only fix for the double-use concern.
- Do **not** approximate the bootstrap with per-scenario means: that does not stress-test the noise pattern within scenarios, which is what R1 is asking about.

---

## Coordination

- Paper author handles W1–W9 (writing-only changes) and writes the §7 Limitations sentence for B3 if the bootstrap result lands within combined noise.
- Collaborator handles Tasks 1–3 above.
- Final merge: paper author runs `latexmk -pdf acl_latex.tex` once both branches land and skims the PDF for layout regressions, especially around the new appendix subsections and the combinator table.