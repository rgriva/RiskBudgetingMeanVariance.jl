# `rb_ws` solver-status and feasibility issue: investigation and PR brief

## Purpose

This document is a self-contained handoff for a coding agent working on
`RiskBudgetingMeanVariance.jl`. The agent should reproduce and diagnose the
issue, propose a backward-compatible fix, add regression coverage, run the
package tests, and—after user authorization—prepare and submit a pull request
to the upstream repository.

Do not depend on the downstream RBMV paper repository or any private/generated
research data. The reproduction below is entirely synthetic.

## Repository and remote context

At the time this brief was written:

- local fork: `/home/raul/RiskBudgetingMeanVariance.jl`;
- local branch: `main`;
- fork remote: `origin`, `https://github.com/rgriva/RiskBudgetingMeanVariance.jl.git`;
- upstream remote: `upstream`, `https://github.com/bfpc/RiskBudgetingMeanVariance.jl.git`;
- upstream base branch: `main`;
- package version: `0.1.0`;
- current local commit: `8da5d4d` (`Add compat section for PackageRegistry`); and
- there was no repository-local `AGENTS.md` when this file was created.

Recheck the branch, remotes, working tree, upstream state, and repository
instructions before making changes. Do not rewrite shared history.

## Executive summary

The exported `rb_ws` function is currently an alias for `rb_ws_cvx`:

```julia
rb_ws = rb_ws_cvx
```

`rb_ws_cvx` formulates the risk-budgeting problem with Convex.jl and calls
ECOS silently. It then reads `w.value`, normalizes it, and returns it without
checking the termination status, primal status, or the requested return and
volatility constraints.

For some feasible constrained problems, ECOS terminates with
`NUMERICAL_ERROR` but leaves a last iterate in `w.value`. The package returns
that iterate as if it were a valid solution. It can be fully invested and
positive while still violating `min_ret` or `max_vol`.

The package also contains `rb_ws_jump`, an equivalent JuMP/Ipopt formulation.
On all problematic cases examined downstream, that implementation satisfied
the constraints accurately. It also currently returns values without checking
solver status, so the general status/feasibility policy should be considered
for both implementations.

This appears to be a solver robustness and error-handling problem, not an
error in the mathematical risk-budgeting formulation.

## Relevant source

The main code is in:

- `src/RiskBudgetingMeanVariance.jl`;
- `src/gauss_rb.jl`; and
- `test/runtests.jl`.

Important current behavior in `src/gauss_rb.jl`:

```julia
solve!(pb, ECOS.Optimizer; silent=true)
w_rb = w.value[:]
return w_rb ./ sum(w_rb)
```

There is already a nearby source comment:

```julia
# TODO: check solution for feasibility
```

Ipopt is used by the package's JuMP models, including Markowitz routines and
`rb_ws_jump`. The presence of an Ipopt startup banner does **not** mean that
the exported `rb_ws` call is using Ipopt: its current alias uses ECOS.

## Downstream impact observed

A downstream rolling-portfolio application solved 1,911 independent
method/date problems, using eleven assets and annualized moments. With the
default constrained `rb_ws` implementation:

- 1,819 tasks passed downstream feasibility validation;
- 92 tasks failed validation across 68 distinct dates;
- 90 first failed a minimum-return check;
- 2 first failed a maximum-volatility check; and
- no failure was caused by malformed moments, a non-positive-definite
  covariance matrix, non-finite weights, weight sums, or long-only bounds.

Reconstructing the constrained Convex/ECOS model exposed `NUMERICAL_ERROR` in
80 of those 92 cases. Some fresh re-solves of the remaining cases succeeded,
which indicates numerical sensitivity; the original package call did not save
the solver status, so its status could not be recovered afterward.

The targets were demonstrably feasible. In each failed case, the Markowitz and
risk-parity portfolios both respected the volatility ceiling, and the target
return was a convex combination of their returns. The same convex combination
of their weights therefore provides an explicit feasible point.

As a downstream workaround, the three constrained portfolios were switched to
the package's existing `rb_ws_jump` Ipopt implementation while retaining strict
post-solve validation. All 1,911 tasks then completed. On the original 92
failures, the worst Ipopt return shortfall was approximately `6.1e-10`, and no
Ipopt portfolio exceeded the volatility ceiling.

These aggregate facts provide context only. They must not become a dependency
or data fixture in this package.

## Self-contained synthetic reproduction

The following example uses a seeded synthetic factor covariance matrix. It was
verified with:

- Julia `1.12.7`;
- Convex `0.16.4`;
- ECOS `1.1.3`;
- Ipopt `1.11.0`; and
- JuMP `1.29.1`.

The package's compatibility declarations may resolve other compatible versions,
so record the resolved environment when reproducing.

From the repository root, instantiate the package environment and run the code
below in Julia. It can initially be saved outside the repository or adapted
directly into a regression test after the intended behavior is agreed.

```julia
using RiskBudgetingMeanVariance
using LinearAlgebra
using Random
using Test

const RBMV = RiskBudgetingMeanVariance

# Generate a deterministic, synthetic eleven-asset instance.
rng = MersenneTwister(10)
n_assets = 11
loadings = randn(rng, n_assets, 3)
raw_covariance = loadings * transpose(loadings) +
    Diagonal(0.02 .+ 0.08 .* rand(rng, n_assets))
asset_volatilities = 0.08 .+ 0.10 .* rand(rng, n_assets)
scaler = Diagonal(asset_volatilities ./ sqrt.(diag(raw_covariance)))
covariance = scaler * raw_covariance * scaler
covariance = (covariance + transpose(covariance)) / 2
expected_returns = 0.01 .+ 0.17 .* rand(rng, n_assets)

budgets = ones(n_assets)
volatility_ceiling = 0.20

markowitz = RBMV.mmv_vol(
    expected_returns, covariance, volatility_ceiling; positive=true
)
risk_parity = RBMV.rb_ws(-expected_returns, covariance, budgets)
target_return = 0.8 * dot(expected_returns, markowitz) +
    0.2 * dot(expected_returns, risk_parity)

# Current exported implementation: Convex.jl + ECOS.
ecos_weights = RBMV.rb_ws(
    -expected_returns,
    covariance,
    budgets;
    min_ret=target_return,
    max_vol=volatility_ceiling,
)

# Existing package alternative: JuMP + Ipopt.
ipopt_weights = RBMV.rb_ws_jump(
    -expected_returns,
    covariance,
    budgets;
    min_ret=target_return,
    max_vol=volatility_ceiling,
)

portfolio_return(weights) = dot(expected_returns, weights)
portfolio_volatility(weights) = sqrt(dot(weights, covariance * weights))

println((
    target_return,
    ecos_return=portfolio_return(ecos_weights),
    ecos_shortfall=target_return - portfolio_return(ecos_weights),
    ecos_volatility=portfolio_volatility(ecos_weights),
    ipopt_return=portfolio_return(ipopt_weights),
    ipopt_shortfall=target_return - portfolio_return(ipopt_weights),
    ipopt_volatility=portfolio_volatility(ipopt_weights),
))

tolerance = 1e-6

@testset "constrained rb_ws feasibility" begin
    # This test fails under the current exported ECOS implementation.
    @test portfolio_return(ecos_weights) >= target_return - tolerance
    @test portfolio_volatility(ecos_weights) <= volatility_ceiling + tolerance

    # This equivalent package implementation passes on the same input.
    @test portfolio_return(ipopt_weights) >= target_return - tolerance
    @test portfolio_volatility(ipopt_weights) <= volatility_ceiling + tolerance
end
```

Representative output from the current implementation is:

```text
target_return     = 0.13825863461652244
ecos_return       = 0.13815415347487353
ecos_shortfall    = 0.00010448114164890443
ecos_volatility   = 0.06655816153746888
ipopt_return      = 0.1382586444596749
ipopt_shortfall   = -9.843152459776405e-9
ipopt_volatility  = 0.06294094233515278
```

Thus, the ECOS result misses the requested annual return floor by about
`1.04e-4`, much more than the `1e-6` validation tolerance, even though the
problem is feasible.

### Optional: expose the ECOS status directly

`rb_ws_cvx` does not return its Convex problem, so its status is not visible to
callers. Reconstructing the same model for this synthetic case and inspecting
`problem.status` produces:

```text
termination = NUMERICAL_ERROR
primal      = OTHER_RESULT_STATUS
dual        = OTHER_RESULT_STATUS
```

A regression test does not necessarily need to reconstruct package internals;
testing the public function's promised constraints is the essential behavior.
The status observation explains why the invalid point is returned.

## Expected behavior

The package must not silently return a portfolio as a valid solution when the
solver did not produce an acceptable feasible point.

For every returned normalized portfolio with optional constraints:

- all weights should be finite;
- the weight sum should be approximately one;
- weights should satisfy the documented domain/positivity behavior;
- achieved return should satisfy `min_ret` within a documented tolerance;
- achieved volatility should satisfy `max_vol` within a documented tolerance;
  and
- solver termination and primal-result statuses should be compatible with
  returning a usable solution.

If these conditions do not hold, the function should follow an explicit,
documented failure policy rather than returning the solver's last iterate.

## Fix design considerations

The coding agent should inspect current JuMP, Convex, ECOS, and package APIs and
propose the smallest maintainable public design. Do not assume that the
downstream workaround—calling the unexported `rb_ws_jump` directly—is the ideal
package API.

Questions to resolve explicitly:

1. Should `rb_ws` keep ECOS as its default, switch to Ipopt, retry with Ipopt
   only after an ECOS failure, or accept a public backend/optimizer keyword?
2. Should an unsuccessful solve throw a descriptive exception, return
   `nothing` as some Markowitz functions currently do, or expose an optional
   result object with diagnostics while preserving the weight-vector default?
3. What termination and primal statuses are acceptable for each backend?
4. What feasibility tolerances should be public/configurable, and how should
   constraints be checked after normalization?
5. Should `rb_ws_jump` and `rb_ws_cvx` become documented/exported backend
   functions, or remain implementation details behind `rb_ws`?
6. How can backward compatibility be preserved for existing callers that
   expect `rb_ws(...)::Vector` on successful problems?

Do not paper over the issue by merely loosening downstream tolerances. In the
observed workload, accepting every first-reported failure would have required a
constraint tolerance around `1.3e-3`, and it would still mean accepting points
returned after numerical solver failures.

## Suggested test coverage and acceptance criteria

At minimum, the proposed PR should:

1. Add a deterministic regression test based on the synthetic instance above.
2. Verify return and volatility constraints using the normalized returned
   weights, not only solver-reported feasibility.
3. Verify finite weights, positivity/domain behavior, and weight sum.
4. Test the selected failure policy for a deliberately infeasible problem.
5. Test status handling for any supported backend.
6. Retain or update the existing JuMP-versus-Convex equivalence tests.
7. Preserve existing successful `rb_ws` usage unless an intentional API change
   is clearly documented.
8. Update docstrings and `README.md` for backend selection, tolerances, and
   failure behavior as applicable.
9. Run the complete package test suite successfully:

   ```bash
   julia --project=. -e 'using Pkg; Pkg.instantiate(); Pkg.test()'
   ```

10. Run the synthetic reproducer separately and report before/after metrics.

Avoid committing a machine-specific `Manifest.toml`, generated output, or data
from the downstream research project.

## Scope boundaries

Keep the PR focused on solver selection/status handling, feasibility validation,
tests, and directly related documentation. Do not include downstream RBMV
pipeline changes, empirical data, unrelated formatting, or broad refactors.

If resolving the issue requires a breaking API decision, stop and ask the user
and upstream maintainer before implementing it.

## Suggested branch and PR workflow

Recheck that the fork is clean, then synchronize and branch without rewriting
history. A reasonable branch name is `fix-rb-ws-solver-status`.

```bash
git fetch upstream
git switch -c fix-rb-ws-solver-status upstream/main
```

After implementation and validation:

```bash
git status --short
git diff --check
julia --project=. -e 'using Pkg; Pkg.test()'
git add <intentional files>
git commit -m "Handle constrained rb_ws solver failures"
git push -u origin fix-rb-ws-solver-status
```

Only after explicit user authorization, open the pull request against
`bfpc/RiskBudgetingMeanVariance.jl:main`, for example:

```bash
gh pr create \
  --repo bfpc/RiskBudgetingMeanVariance.jl \
  --base main \
  --head rgriva:fix-rb-ws-solver-status \
  --title "Handle constrained rb_ws solver failures" \
  --body-file <prepared-pr-body.md>
```

The final branch name, commit message, and PR title may be adjusted to match the
actual fix.

## Suggested PR narrative

The PR description should be concise and include:

- **Problem:** `rb_ws_cvx` can return the last ECOS iterate after a numerical
  failure without checking status or post-normalization constraints.
- **Reproduction:** the deterministic synthetic eleven-asset case in this
  document violates `min_ret` under the current exported implementation.
- **Cause:** solver status and returned-point feasibility are not checked.
- **Fix:** describe the selected backend/status/failure policy and why it is
  backward-compatible.
- **Tests:** name the regression and failure-policy tests and include the full
  `Pkg.test()` result.
- **Compatibility:** identify any API or numerical-output implications.

Do not characterize the underlying risk-budgeting mathematics as incorrect.
The evidence supports a numerical solver-handling issue, and the package's
equivalent Ipopt formulation solves the same cases accurately.
