# Lean proofs

The mathematical statements of the paper, proved in Lean 4 with Mathlib. With
[elan](https://github.com/leanprover/elan) installed:

```bash
lake exe cache get             # prebuilt Mathlib
lake build                     # all proofs
lake build AxiomAudit          # lists the axioms: propext, Classical.choice, and Quot.sound alone
```

| Paper | Lean theorem | File |
|---|---|---|
| Section 3.1, convexity of the network | `convexOn_layer` | `InputConvex` |
| Section 3.2, derivative of softplus | `hasDerivAt_softplus`, `grad_softplus`, `tendsto_deriv_softplus_div` | `Softplus` |
| Section 4, summary and parameters | `summary_perm`, `card_parameters`, `weights_of_lastLayer_eq_zero` | `UpdateFactor` |
| Proposition 1, Update of the weights | `update_weights` | `UpdateFactor` |
| Section 5.1, decrease of the loss | `posSemidef_layers`, `loss_decrease` | `UpdateFactor` |
| Corollary 1, Constant summary | `constant_summary` | `UpdateFactor` |
| Theorem 1, Variance of the update | `variance_update`, `variance_lt` | `UpdateCovariance` |
| Theorem 2, Time to cross a barrier | `time_to_cross`, `crosses_sooner`, `exponent_div` | `KramersExitTime` |
| Proposition 2, Preconditioned steps | `variance_update_precond`, `time_to_cross_precond` | `PreconditionedSteps`, `KramersExitTime` |
| Proposition 3, Requirements of the covariance term | `requirements`, `cov_eq_zero_of_indepFun`, `jacobian_offset` | `UpdateCovariance` |
| Appendix A.1, gradients and another mini-batch | `grad_offset`, `grad_lastLayer`, `grad_layers`, `weightsAll_sgdStep`, `update_weights_other` | `UpdateFactor` |
| Corollary 2, Constant summary under Adam | `constant_summary_adam` | `UpdateFactor` |
| Appendix A.1, factor of Corollary 2 | `adamFactor_bounds`, `adamFactor_le`, `tendsto_adamFactor_eps`, `tendsto_adamFactor_average`, `adam_averages_of_constant_gradient` | `UpdateFactor` |
| Appendix A.2, covariance matrix | `covMatrix_add` | `UpdateCovariance` |
| Appendix A.3, integral and bounds | `dynkinFormula_meanExitTime`, `eq_meanExitTime`, `meanExitTime_bounds` | `KramersExitTime` |
| Appendix A.3, ratio of the variances | `hessian_softplus`, `variance_terms`, `variance_ratio_bounds` | `Softplus` |
| Appendix A.3, stationary density | `stationary_density`, `densityExponent_const`, `densityExponent_eq_log` | `StationaryDensity` |
| Proposition 4, Variance that changes across the barrier | `varying_variance`, `densityExponent_lt` | `StationaryDensity` |
| Appendix A.4, mean and variance of a step, normalization of Adam | `condExp_condVar_step`, `adamExponent_ratio`, `adamExponent_lt`, `hasDerivAt_normalized_variance` | `PreconditionedSteps` |
| Appendix A.5, noise added to the weights | `covariance_noise`, `variance_noise`, `variance_noise_isBigO`, `covariance_term_smul` | `UpdateCovariance` |
| Proposition 5, Steps at zero | `steps_at_zero`, `stepsAtZero_eq_iff_pgd` | `ProjectedGradient` |
| Appendix B, after Proposition 5 | `prob_neg`, `steps_at_zero_cond`, `mean_steps_at_zero`, `strictMono_mean`, `ae_stepsAtZero_lt_top`, `ae_leaves_and_returns` | `ProjectedGradient` |
| Appendix B, no covariance term | `covariance_term_of_constant` | `UpdateCovariance` |
| Appendix C, weights near zero | `deriv_softplus_le_iff` | `Softplus` |
| Section 6.2, log-concave posterior | `posterior_logConcave` | `ProbitPosterior` |

Three steps are hypotheses, as in the paper. The diffusion approximation (Assumption 1) replaces the iterations by a
diffusion, whose drift and variance the theorems take as given. Dynkin's formula (Assumption 3) gives the time to cross
the barrier as a solution of a boundary-value problem, `DynkinFormula`. The densities of Appendix A.3 are those that
solve the equation of a stationary density without a net flow of probability, which is not derived from the diffusion.
As in Section 5.2, `crosses_sooner` compares two variances that are constant on the interval, under the same loss.
