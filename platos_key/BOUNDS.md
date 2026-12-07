# What the bounds say about the width of a key

Rows are activations; centering always uses the training means. `A` and
`B` have `d` orthonormal columns on the donor and recipient respectively.
The predicted centered recipient is `s x A R B^T`, `R` orthogonal.
These bounds are about vectors, **not** task accuracy, semantic capacity
or parameter count.

**Necessary width (real-arithmetic theorem; paper proof).** For any fixed
evaluation matrix `Y`, the entire matrix of centered predictions has rank at
most `d`. Its relative residual is at least
`L(d) = sqrt(sum_{j>d} sigma_j(Y)^2 / ||Y||_F^2)` if `Y` is nonzero.
Indeed, for any output row space, orthogonal projection minimizes each
row's error. In the eigenbasis of `Y^T Y`, the captured energy is
`sum lambda_j w_j`, `0 <= w_j <= 1`, `sum w_j <= d`, hence at most the sum
of the `d` largest eigenvalues. The corresponding principal subspace attains
this reconstruction floor ([Eckart & Young](https://doi.org/10.1007/BF02288367)).
Mapped donor keys need not attain it. A *training* tail is a predictor, not
a deterministic lower bound on *test* error. The test tail is retrospective.
If `L(d)>epsilon`, rank `d` cannot meet the tolerance on those rows.

**Probabilistic projection (paper proof).** For `N` fixed nonzero vectors
(include pairwise differences if distances matter), independent of a Haar
`D`-by-`d` basis `A`, `0<rho<1`, set `t=rho/(2+rho)`,
`h=t^2/4-t^3/6`. With failure probability at most
`min(1,2N[exp(-d h)+exp(-D h)])`, all scaled squared projected norms
`(D/d)||x A||^2` are within factors `1+-rho` of `||x||^2`.
For one vector the norm ratio has distribution `S_d/S_D`, with `S_k` the
sum of the first `k` squared independent standard normal variates. The
chi-square Chernoff tails give `P(|S_k/k-1|>t)<=2 exp(-k h)`. A union
bound (no independence between `S_d` and `S_D` required) puts their ratio
between `(1-t)/(1+t)` and `(1+t)/(1-t)`, then union over vectors.
See [Dasgupta & Gupta](https://doi.org/10.1002/rsa.10073).
Apply separately on both sides and add failure probabilities; for multiple
widths union over widths too. Near-isometry in **scaled projected space**
does not imply accurate lifting back to the original space.

**Conditional end-to-end upper bound (paper proof).** Let `X` and `V` be
the projected, centered training matrices. Assume `X` has full column
rank; fix an orthogonal reference `R0` and scale `s0>0`; define training
mismatch `N0=V-s0 X R0`. The empirical Procrustes solution maximizes
`tr(R^T X^T V)`. Write `C0=s0 X^T X R0`, `Delta=X^T N0`.
Optimality gives `tr((R0-R)^T C0)<=tr((R-R0)^T Delta)`.
The left equals `s0 ||X(R-R0)||_F^2/2` by orthogonality and cyclicity;
the right is at most `||R-R0||_F ||Delta||_F`.
Thus `||R-R0||_2 <= P = min(2, 2||Delta||_F/(s0 sigma_min(X)^2))`.
If rank-deficient only the trivial `2` bound is guaranteed.

For centered held-out matrices `H,Y`, set `U=H A`, `W=Y B`,
`M=||W-s0 U R0||_F`, `T=||Y(I-BB^T)||_F`. Pythagoras and the triangle
inequality now give an explicit full-space bound:

```
E <= sqrt(T^2 + (M + ||U||_F (|s-s0| + s0 P))^2) / ||Y||_F .
```

To compose with JL, substitute `T^2 <= [1-(1-rho)d/D_y]||Y||_F^2`
and `||U||_F^2 <= (1+rho)d/D_x ||H||_F^2` on the joint projection event.
The unscaled bases here match the code. Fit scale `s` and mismatch are not
silently set to one and zero. A useful predictive upper bound requires
independent limits on `M`, conditioning, and scale error; random projection
alone supplies none. With PCA there is no Haar probability guarantee.
At small `d` the stated probability bound can be vacuous.

**Assurance boundary.** The Verus obligation for `diag(3,1)` clears
denominators over every rational unit direction, with a matching direction
attaining 1. Its companion asserts the false lower bound 2. This is not a
machine proof of SVD, JL, Procrustes or floating-point refinement. Sampled
key residuals and numerical inequality checks are empirical. A downstream
logit-margin/Lipschitz premise would be needed to convert a vector error
bound into a guaranteed token decision; H04 does not establish one.
