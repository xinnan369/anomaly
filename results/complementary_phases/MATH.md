# TASK-019: complementary phase design

At a fixed lamp and aligned node, write the four scores as
`(μ+h+v+w, μ−h+v−w, μ+h−v−w, μ−h−v+w)` in O,H,V,D order.
The four sign vectors are orthogonal; this is a change of coordinates on four
numbers, not an assumption on the image, encoder or interpolation. The OD
and HV averages are μ+w and μ−w. With one OD and one HV lamp per pair,
the equal-weight 20-slice mean differs from the full mean by
`(1/10) Σ εᵢⱼ(wᵢ−wⱼ)`. Independent fair signs have zero mean; all cross
products have expectation zero, giving variance `Σ(wᵢ−wⱼ)²/100`.
An edge occurs with probability 1/9 under a uniform matching; independent
fair directions on that matching induce uniform five-positive compositions.
This gives the latter variance `Σᵢ<ⱼ(wᵢ−wⱼ)²/900`. Averaging the
matched-edge terms at fit proves why minimizing their sum over 945 perfect
matchings is optimal in this restricted design family. Ties use lexicographic
edge order. It is not a guarantee for the single frozen sign vector.

If all ten interaction fields are identical, any balanced direction exactly
cancels them. If exactly one is nonzero, every matching uses it once and
all designs have the same expected squared error. If ranking initially
puts the true positive above a negative by 0.01, an error of only ±0.01 can
reverse them; the opposite perturbation can recover an initially wrong
rank. The tests explicitly exhibit AP increasing and decreasing even if
absolute score changes are small. Fit optimality, score approximation,
anomaly ranking and normal false alarms are separate claims.
