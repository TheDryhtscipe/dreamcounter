//! Cost growth estimation (spec §9, decision D5).
//!
//! A program is run at a sweep of input sizes `n` (by default
//! `16, 32, ..., 1024`), several seeded inputs per size. Step counts are exact
//! integers. This module turns such a sweep into an estimate of how cost grows
//! with `n`, so that programs can be compared on computational cost.
//!
//! Three estimators sit behind the [`GrowthEstimator`] trait:
//!
//! * [`LogLogSlope`] (estimator A, the default): ordinary least squares of
//!   `ln steps` on `ln n`, reporting the slope `α̂` and R².
//! * [`PowerLogGrid`] (estimator B): `steps ≈ c · n^α · (ln n)^γ` with
//!   `γ ∈ {0, 1, 2}` and `α` continuous, choosing the `γ` with the smallest
//!   residual sum of squares.
//! * [`ClassSelect`] (estimator C): `steps ≈ c · (f(n) + r · g(n))` for `f`
//!   one of the [`GrowthClass`]es `1, log n, n, n log n, n log² n, n², n³, 2ⁿ`
//!   and `g` its lower-order term (or `c₀ + c · f(n)` for a non-negative
//!   constant setup cost), naming a class only when exactly one fits within
//!   a tolerance and the spread between seeds cannot bring another within
//!   reach. It refuses rather than guess.
//!
//! Each fits over a [`Window`] of the sweep: by default its upper half for A
//! and B, and the whole sweep for C.
//!
//! # How decisive estimator B's `γ` is
//!
//! Neighbouring `γ` differ only by the `ln ln n` term, which is nearly linear
//! in `ln n` over a short sweep. Over the default window
//! `n ∈ {128, ..., 1024}`, moving `γ` one step from the truth raises B's RSS
//! by only about `2.0e-4`. So B's choice holds only for low noise in the
//! median step counts. [`PowerLogFit::gamma_stability`] reports the exact
//! margin: any change of at most that much to each `ln` median (a relative
//! change of about the same size to each step count) leaves `γ` unchanged,
//! and a worst-case change slightly larger flips it. For an exact `n log n`
//! series on the default sweep it is about `0.0035`, so B separates
//! `n log n` from `n^1.17` only when each median is accurate to about
//! 0.35 %. Deterministic step counts on fixed inputs meet that; medians that
//! vary by around 1 % with the seeded inputs may not. Check the reported
//! stability before relying on `γ`, or use estimator C, which fixes the
//! exponent and so separates the classes by much more (below).
//!
//! # How estimator C decides
//!
//! Each class `f` has a lower-order term `g`
//! ([`GrowthClass::lower_order_term`]): `1` for `log n` and `n`, `n` for
//! `n log n`, `n²` and `2ⁿ`, `n log n` for `n log² n`, and `n²` for `n³`.
//! The class `1` has none. C
//! fits `c · (f(n) + r · g(n))` in the Chebyshev (minimax) sense: with
//! `d_i = ln steps_i − ln(f(n_i) + r · g(n_i))` over the window, `ln c` is
//! the midpoint of the `d_i`, and `r` is chosen to make their range as small
//! as possible. The class's *misfit* is half that range, so every median
//! step count is within a factor `e^misfit` of the model. The bisection that
//! finds `r` is exact up to rounding (see `minimax_r`).
//!
//! For the polynomial and polylog classes (`n` through `n³`), C also fits a
//! second two-term model with a non-negative constant setup cost,
//! `c₀ + c · f(n)`, keeping whichever of the two models has the smaller
//! misfit (the standard lower-order model on ties). The setup cost is
//! bounded at the largest size in the window by
//! [`ClassSelect::constant_offset_ratio`] (`κ`, default 1):
//! `0 ≤ c₀ ≤ κ · c · f(n_max)`, so at least `1 / (1 + κ)` (half by default)
//! of the steps at `n_max` come from `f(n_max)` and a constant series cannot
//! be shadowed by a growing class. `1`, `log n`, and `2ⁿ` do not use the
//! constant-setup model (`2ⁿ` grows so fast on doubling sweeps that
//! `c₀ + c · 2ⁿ` collapses to a one-point step function at `n_max`). This
//! covers programs that allocate a fixed-capacity array sized to a task's
//! stated maximum input length. Both submodels have two parameters and
//! minimise the half-range in `ln` space, so the noise bound below holds
//! unchanged.
//!
//! The term is bounded: `r · g(n)` is at most [`ClassSelect::lower_order_ratio`]
//! (`ρ`, default 1) times `f(n)`, and at least `−½ f(n)`, at every size in
//! the window. So `n log₂ n + 4n` (in natural logarithms `n ln n` plus a
//! term as large as it at `n = 16`) is named `n log n`, but
//! `n log₂ n + 8n` is not. Without the bound, `n log n + r n` could follow
//! growth such as `n^1.1` over a short sweep.
//!
//! The *tolerance* `τ` is [`ClassSelect::tolerance`], an absolute 0.01 by
//! default: every median within about 1 % of the model. C fits the whole
//! sweep by default, because over the upper half alone (`128..1024`)
//! `n log n + r n` follows `n^1.1` to within 0.003.
//!
//! The *noise margin* `m` is [`ClassSelect::noise_z`] (default 3) times the
//! seed noise: the largest standard error of a size's median `ln` step count,
//! `√(π/2) · s / √k` for `k` seeds with sample standard deviation `s` of
//! their `ln` steps (the large-sample standard error of a median). For a
//! sweep in seed order, `s` is measured after centring (below). How the
//! noise is found is set by [`ClassSelect::noise_model`]. C names a class if
//! its misfit is at most `τ` and no other class's is at most `τ + m`. If
//! some class's misfit is at most `τ + m` but that does not hold, the verdict
//! is [`ClassVerdict::TooNoisy`]; if none is, it is [`ClassVerdict::NoFit`]
//! (`n^1.5`, `n² log n`). With the medians fixed, raising the noise can
//! therefore only turn a verdict into `TooNoisy`, never name a class or
//! change which class is named.
//!
//! Moving each median by at most `m` in `ln` moves every misfit by at most
//! `m`. So if each median is off by at most `m`, C names a class whose true
//! medians are within `τ − m` of it and more than `τ + 2m` from every other
//! class. That needs `m < τ`. A class within `τ` of the true medians but not
//! within `τ − m` can be refused: exact `1000 · n` with each median moved by
//! 0.015, alternately up and down, and three seeds 0.01 apart in `ln` at each
//! size (`m ≈ 0.022`) has misfit 0.015 against `n` and is `TooNoisy`.
//!
//! A sweep in seed order ([`Sweep::in_seed_order`], as the harness builds
//! it) lists seed `k`'s step count `k`-th at every size. C then takes out
//! each seed's level before it finds the medians and the noise. A seed whose
//! inputs cost a fixed factor more than another's at every size moves all
//! its `ln` steps by the same amount. That says nothing about the shape of
//! growth: adding a constant to every median leaves every misfit unchanged.
//! Over the `N` sizes of the window, seed `j`'s level `b_j` is the mean of
//! its `ln` steps minus the mean over all seeds, so the levels sum to 0. C
//! fits the median of the centred `ln` steps `ln steps − b_j` at each size,
//! by the same lower-median rule. The noise uses their sample variance at
//! each size times `N / (N − 1)`. The factor makes up for estimating the
//! levels from the same counts, so each size's variance is unbiased for
//! independent noise. The noise C uses is the largest square root over the
//! sizes, and centring makes the sizes' variances vary less, so with few
//! seeds the centred noise runs a little below the per-size one: about 0.98
//! of it at two seeds and 0.99 at five, over the seven default sizes, and
//! close to 1 at forty. Seeds whose offsets change from size to size still
//! spread after centring, so that change stays in the noise C measures. C
//! centres only if every size in the window has at least two seeds;
//! [`ClassFit::seed_centred`] says whether it did. Step counts in any order
//! ([`Sweep::new`]) are never centred: lining up counts from different seeds
//! would hide noise.
//!
//! In practice this makes C refuse often under seed noise. With five seeds
//! per size whose `ln` steps vary independently with standard deviation `σ` about exact
//! `n`, `n log n` or `n²`, C named the class in about 95 % of 3000 random
//! sweeps at `σ = 0.01`, about 30 % at `σ = 0.02` and under 1 % at
//! `σ = 0.05`, and refused the rest as `TooNoisy`.
//!
//! One seed at a size says nothing about the noise there. If any size in the
//! window has one seed, then under the default [`NoiseModel::FromSeeds`] C
//! refuses with [`ClassVerdict::NoiseUnknown`]: a single noisy seed can sit
//! closer to a neighbouring class than to its own, and the spread at other
//! sizes does not bound its noise. A caller whose step counts are exact
//! says so with [`NoiseModel::Exact`]; one that knows the noise from
//! elsewhere (for example, one seed of a sweep whose other seeds measured
//! it) passes [`NoiseModel::Known`].
//!
//! Centring depends on the sweep, not on the noise model. A sweep in seed
//! order with at least two seeds at every size in the window is fitted on
//! its centred medians under [`NoiseModel::Exact`] and
//! [`NoiseModel::Known`] too; the model sets only the noise margin.
//!
//! # What a verdict means
//!
//! A named class says that over the window every median step count is
//! within a factor `e^τ` of `c · (f(n) + r · g(n))` (with a lower-order term
//! no larger than the main term) or, for `n` through `n³`, of
//! `c₀ + c · f(n)` (with `0 ≤ c₀ ≤ κ · c · f(n_max)`). On a sweep in seed
//! order the medians are those of the centred counts. It is a statement
//! about the window, not a proof of asymptotic growth. Over the default
//! sweep `16..1024`, exact `n^a` is named `n` for `a` from 0.99 to 1.01,
//! `n²` from 1.99 to 2.01 and `n³` from 2.99 to 3.01, and never `n log n`
//! or `n log² n`: the closest to `n log n` is `n^1.173` (misfit 0.012 via
//! the constant-setup submodel; `n^1.135` has misfit 0.019 via the
//! lower-order submodel), and the closest to `n log² n` is `n^1.358`
//! (misfit 0.028). Exact `n · (ln n)^b` is named `n log n` for `b` from
//! 0.74 to 1.16 and `n log² n` for `b` from 1.74 to 2.16. On shorter
//! six-size sweeps (`16..512`), exact `n^1.18` falls just inside `τ` of
//! `c₀ + c · n log n`. On both `16..512` and `16..1024`, a quadratic
//! series whose linear term dominates `n²` over the window (such as
//! `c₀ + 1600 n + n²` on `16..512` or `c₀ + 4000 n + n²` on `16..1024`),
//! or a fractional power with a constant offset (`c₀ + c · n^a`), can fit
//! `c₀ + c · n log n` or `n log² n` because both are convex in `ln n`.
//! These bands are for exact series. Under seed noise a power near a class
//! is occasionally named that class: on `16..1024` with five independent
//! seeds per size and `σ = 0.01` to `0.02`, `n^1.173` was named `n log n`
//! in about 5 to 8 % of random sweeps (about 0.4 % for `n^1.135` with
//! `constant_offset_ratio = 0`).
//!
//! The tolerance is below the noise of programs whose step counts vary much
//! with their inputs. Insertion sort's seeds vary by about 12 % in steps,
//! which leaves its medians about 0.05 from `n²` (0.04 without centring);
//! C refuses them as
//! `TooNoisy` rather than name a class. The noise of a median falls as
//! `1/√k` with the number of seeds `k`, so more seeds bring such medians
//! closer to their class.
//!
//! # Conventions
//!
//! * **Median over seeds.** Each size's step count is the median of its seed
//!   counts. For an even number of seeds the *lower* median is used (the
//!   `(k/2)`-th smallest of `k` values, counting from 1), so the result is
//!   always an exact step count that was actually observed. See
//!   [`median_steps`]. On a sweep in seed order, estimator C instead takes
//!   the same order statistic of the centred `ln` step counts, which need
//!   not be an observed count.
//! * **Upper half.** For a sweep of `k` sizes sorted by `n`, the upper half is
//!   the last `⌈k/2⌉` sizes, so for odd `k` the middle size is included. On
//!   the default 7-size sweep A and B therefore fit over
//!   `n ∈ {128, 256, 512, 1024}`, the
//!   window the spec's `n log n` remark refers to. The window is chosen from
//!   all sizes in the sweep, completed or not, so two programs run on the same
//!   sweep are always compared over the same sizes.
//! * **Timeouts and errors.** A size that timed out or failed is recorded in
//!   the [`Sweep`] (spec §9: a timeout is recorded, not a failure). If such a
//!   size falls inside the fit window the estimators refuse with
//!   [`GrowthError::IncompleteWindow`] rather than fit over the remaining
//!   sizes, because dropping the largest, most expensive sizes would bias the
//!   slope downwards exactly for the programs that grow fastest. Incomplete
//!   sizes below the window do not affect the fit and are reported in
//!   [`FitWindow::incomplete_below`].
//! * **No NaN.** Every float in a returned fit is finite. An R² that is
//!   undefined because the step counts do not vary is reported as
//!   [`FitQuality::ZeroVariance`], not as NaN.

use std::fmt;

/// The default sweep of sizes, `16, 32, ..., 1024` (spec §9).
pub const DEFAULT_SIZES: [u64; 7] = [16, 32, 64, 128, 256, 512, 1024];

/// The outcome of running a program at one size.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum SizeOutcome {
    /// Every seeded input finished; one exact step count per seed.
    Completed {
        /// Step counts, one per seed. In any order, unless the sweep was
        /// built with [`Sweep::in_seed_order`]: then the `k`-th count at
        /// every completed size comes from seed `k`.
        steps: Vec<u64>,
    },
    /// The run exhausted its fuel at this size.
    TimedOut,
    /// The run failed at this size for a reason other than fuel.
    Errored,
}

/// The observations for one size of a sweep.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SizeObservation {
    /// The input size.
    pub n: u64,
    /// What happened at that size.
    pub outcome: SizeOutcome,
}

impl SizeObservation {
    /// A size at which every seed completed with the given step counts.
    pub fn completed(n: u64, steps: Vec<u64>) -> Self {
        Self {
            n,
            outcome: SizeOutcome::Completed { steps },
        }
    }

    /// A size at which the run timed out.
    pub fn timed_out(n: u64) -> Self {
        Self {
            n,
            outcome: SizeOutcome::TimedOut,
        }
    }

    /// A size at which the run failed.
    pub fn errored(n: u64) -> Self {
        Self {
            n,
            outcome: SizeOutcome::Errored,
        }
    }
}

/// A validated sweep: sizes strictly increasing, all positive, and every
/// completed size has at least one seed.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Sweep {
    observations: Vec<SizeObservation>,
    /// Whether the `k`-th step count at every completed size comes from
    /// seed `k` (see [`Sweep::in_seed_order`]).
    seed_order: bool,
}

impl Sweep {
    /// Validates and sorts the observations by `n`.
    ///
    /// # Errors
    ///
    /// [`GrowthError::ZeroSize`] if some `n` is 0, [`GrowthError::DuplicateSize`]
    /// if two observations share an `n`, and [`GrowthError::NoSeeds`] if a
    /// completed size has an empty list of step counts.
    pub fn new(mut observations: Vec<SizeObservation>) -> Result<Self, GrowthError> {
        observations.sort_by_key(|o| o.n);
        for (i, o) in observations.iter().enumerate() {
            if o.n == 0 {
                return Err(GrowthError::ZeroSize);
            }
            if i > 0 && observations[i - 1].n == o.n {
                return Err(GrowthError::DuplicateSize { n: o.n });
            }
            if let SizeOutcome::Completed { steps } = &o.outcome {
                if steps.is_empty() {
                    return Err(GrowthError::NoSeeds { n: o.n });
                }
            }
        }
        Ok(Self {
            observations,
            seed_order: false,
        })
    }

    /// Validates and sorts the observations as [`Sweep::new`] does, and
    /// records that their step counts are in seed order: the `k`-th count at
    /// every completed size comes from seed `k`, so every completed size has
    /// the same number of seeds. Estimator C then takes out each seed's
    /// level before it compares the sizes (see the module comment). Only a
    /// producer that ran the same seeds at every size can say this; counts
    /// in any other order would hide noise.
    ///
    /// # Errors
    ///
    /// As for [`Sweep::new`], and [`GrowthError::UnequalSeeds`] if two
    /// completed sizes have different numbers of step counts.
    pub fn in_seed_order(observations: Vec<SizeObservation>) -> Result<Self, GrowthError> {
        let mut sweep = Self::new(observations)?;
        let mut first: Option<(u64, usize)> = None;
        for o in &sweep.observations {
            if let SizeOutcome::Completed { steps } = &o.outcome {
                match first {
                    None => first = Some((o.n, steps.len())),
                    Some((first_n, seeds)) if steps.len() != seeds => {
                        return Err(GrowthError::UnequalSeeds {
                            first_n,
                            seeds,
                            n: o.n,
                            found: steps.len(),
                        });
                    }
                    Some(_) => {}
                }
            }
        }
        sweep.seed_order = true;
        Ok(sweep)
    }

    /// Builds a sweep with one seed per size from a step function, as used for
    /// synthetic series.
    ///
    /// # Errors
    ///
    /// As for [`Sweep::new`].
    pub fn from_fn(sizes: &[u64], steps: impl Fn(u64) -> u64) -> Result<Self, GrowthError> {
        Self::new(
            sizes
                .iter()
                .map(|&n| SizeObservation::completed(n, vec![steps(n)]))
                .collect(),
        )
    }

    /// The observations, sorted by strictly increasing `n`.
    pub fn observations(&self) -> &[SizeObservation] {
        &self.observations
    }

    /// Whether the sweep was built with [`Sweep::in_seed_order`]: the `k`-th
    /// step count at every completed size comes from seed `k`.
    pub fn is_in_seed_order(&self) -> bool {
        self.seed_order
    }

    /// The median step count at each completed size, as `(n, median)`, in
    /// increasing `n`. Timed-out and failed sizes are omitted.
    pub fn medians(&self) -> Vec<(u64, u64)> {
        self.observations
            .iter()
            .filter_map(|o| match &o.outcome {
                SizeOutcome::Completed { steps } => median_steps(steps).map(|m| (o.n, m)),
                SizeOutcome::TimedOut | SizeOutcome::Errored => None,
            })
            .collect()
    }
}

/// The median of the seed step counts: the lower median for an even count
/// (the `(k/2)`-th smallest of `k` values, counting from 1), so the result is
/// an observed value. `None` for an empty slice.
pub fn median_steps(steps: &[u64]) -> Option<u64> {
    if steps.is_empty() {
        return None;
    }
    let mut sorted = steps.to_vec();
    sorted.sort_unstable();
    Some(sorted[(sorted.len() - 1) / 2])
}

/// Which sizes of the sweep a fit uses.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum Window {
    /// The last `⌈k/2⌉` of the `k` sizes (the default, spec §9).
    #[default]
    UpperHalf,
    /// Every size.
    All,
}

impl Window {
    /// The index of the first size in the window, for a sweep of `k` sizes.
    fn start(self, k: usize) -> usize {
        match self {
            // k - ceil(k/2) == floor(k/2)
            Window::UpperHalf => k / 2,
            Window::All => 0,
        }
    }
}

/// Why a growth fit could not be produced.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum GrowthError {
    /// An observation had `n == 0`.
    ZeroSize,
    /// Two observations had the same `n`.
    DuplicateSize {
        /// The repeated size.
        n: u64,
    },
    /// A completed size had no seed step counts.
    NoSeeds {
        /// The size concerned.
        n: u64,
    },
    /// A sweep in seed order has two completed sizes with different numbers
    /// of step counts.
    UnequalSeeds {
        /// The first completed size.
        first_n: u64,
        /// Its number of step counts.
        seeds: usize,
        /// A later completed size with another number.
        n: u64,
        /// Its number of step counts.
        found: usize,
    },
    /// The fit window has too few sizes for the estimator.
    TooFewPoints {
        /// The number of sizes in the window.
        points: usize,
        /// The number the estimator needs.
        needed: usize,
    },
    /// Sizes inside the fit window timed out or failed; the fit refuses rather
    /// than drop them.
    IncompleteWindow {
        /// Sizes in the window that timed out.
        timed_out: Vec<u64>,
        /// Sizes in the window that failed.
        errored: Vec<u64>,
    },
    /// A size in the window has a median step count of 0, whose logarithm is
    /// undefined.
    ZeroSteps {
        /// The size concerned.
        n: u64,
    },
    /// Estimator B needs `ln ln n`, which is undefined at `n = 1`.
    SizeTooSmall {
        /// The size concerned.
        n: u64,
        /// The smallest size the estimator accepts.
        min: u64,
    },
    /// The sizes in the window have no spread in `ln n`, so no slope exists.
    DegenerateSizes,
    /// A computed quantity was not finite.
    NonFinite,
    /// Estimator B cannot tell `γ` values apart: over the window, `ln ln n`
    /// is (to rounding) a linear function of `ln n`, so every `γ` fits
    /// equally well.
    GammaUnidentifiable,
    /// An estimator parameter is out of its documented range.
    BadParameter {
        /// The parameter's field name.
        name: &'static str,
    },
}

impl fmt::Display for GrowthError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            GrowthError::ZeroSize => write!(f, "sweep contains size n = 0"),
            GrowthError::DuplicateSize { n } => write!(f, "sweep contains size n = {n} twice"),
            GrowthError::NoSeeds { n } => write!(f, "size n = {n} has no seed step counts"),
            GrowthError::UnequalSeeds {
                first_n,
                seeds,
                n,
                found,
            } => write!(
                f,
                "sweep in seed order has {seeds} step count(s) at n = {first_n} \
                 but {found} at n = {n}"
            ),
            GrowthError::TooFewPoints { points, needed } => {
                write!(
                    f,
                    "fit window has {points} size(s); at least {needed} are needed"
                )
            }
            GrowthError::IncompleteWindow { timed_out, errored } => write!(
                f,
                "fit window has incomplete sizes: timed out {timed_out:?}, errored {errored:?}"
            ),
            GrowthError::ZeroSteps { n } => write!(f, "median step count at n = {n} is 0"),
            GrowthError::SizeTooSmall { n, min } => {
                write!(
                    f,
                    "size n = {n} is below the minimum {min} for this estimator"
                )
            }
            GrowthError::DegenerateSizes => write!(f, "sizes in the fit window do not vary"),
            GrowthError::NonFinite => write!(f, "fit produced a non-finite value"),
            GrowthError::BadParameter { name } => {
                write!(f, "estimator parameter {name} is out of range")
            }
            GrowthError::GammaUnidentifiable => {
                write!(
                    f,
                    "ln ln n is linear in ln n over the window; gamma is unidentifiable"
                )
            }
        }
    }
}

impl std::error::Error for GrowthError {}

/// The sizes a fit used.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FitWindow {
    /// The smallest size in the window.
    pub n_min: u64,
    /// The largest size in the window.
    pub n_max: u64,
    /// The number of sizes fitted.
    pub points: usize,
    /// Sizes below the window that timed out or failed. They do not affect the
    /// fit; they are reported so that nothing is dropped silently.
    pub incomplete_below: Vec<u64>,
}

/// The quality of a least-squares fit.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum FitQuality {
    /// The coefficient of determination, in `[0, 1]`. Rounding can push the
    /// computed value a hair outside that range; it is clamped.
    RSquared(f64),
    /// The fitted response has zero variance (every median step count in the
    /// window is equal), so R² is undefined. The fit is then exact.
    ZeroVariance,
}

/// The result of estimator A.
#[derive(Debug, Clone, PartialEq)]
pub struct LogLogFit {
    /// The fitted slope `α̂` of `ln steps` on `ln n`.
    pub alpha: f64,
    /// The fitted intercept, `ln` of the constant factor.
    pub ln_c: f64,
    /// R², or a note that it is undefined.
    pub quality: FitQuality,
    /// The sizes fitted.
    pub window: FitWindow,
}

/// The fit of estimator B at one value of `γ`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GammaFit {
    /// The exponent of `ln n`.
    pub gamma: u8,
    /// The fitted exponent of `n`.
    pub alpha: f64,
    /// The fitted `ln c`.
    pub ln_c: f64,
    /// The residual sum of squares, in `ln steps` units.
    pub rss: f64,
}

/// The result of estimator B: the chosen `γ` and every candidate's fit.
#[derive(Debug, Clone, PartialEq)]
pub struct PowerLogFit {
    /// The fit with the smallest residual sum of squares. Ties go to the
    /// smaller `γ`.
    pub best: GammaFit,
    /// The fits for `γ = 0, 1, 2`, in that order.
    pub candidates: [GammaFit; 3],
    /// The least-squares `γ` if `γ` were continuous. Each candidate's RSS is
    /// `RSS(γ̂) + r · (γ − γ̂)²`, where `r` is the RSS of `ln ln n` regressed
    /// on `ln n`, so the chosen `γ` is the grid point nearest `γ̂`.
    pub gamma_hat: f64,
    /// The largest `δ` such that changing each window size's `ln` median step
    /// count by less than `δ` cannot change the chosen `γ`. It is the
    /// distance from `γ̂` to the nearest decision boundary (0.5 or 1.5) times
    /// `r / Σ|p_i|`, where `p` are the residuals of `ln ln n` on `ln n`: a
    /// change `ε` moves `γ̂` by `Σ ε_i p_i / r`, at most `δ · Σ|p_i| / r`.
    /// The bound is tight: `ε = ±δ · sign(p)` reaches it. In ln units, so
    /// `0.0035` means about 0.35 % per step count. Always finite and `≥ 0`.
    pub gamma_stability: f64,
    /// The sizes fitted.
    pub window: FitWindow,
}

impl PowerLogFit {
    /// The constant factor `c = exp(ln c)` of the best fit. It can overflow to
    /// infinity for extreme fits; [`GammaFit::ln_c`] is always finite.
    pub fn c(&self) -> f64 {
        self.best.ln_c.exp()
    }

    /// The RSS of the runner-up `γ` minus the RSS of the best: how much worse
    /// the next-best candidate fits. Always `≥ 0`.
    pub fn rss_margin(&self) -> f64 {
        self.candidates
            .iter()
            .filter(|c| c.gamma != self.best.gamma)
            .map(|c| c.rss - self.best.rss)
            .fold(f64::INFINITY, f64::min)
            .max(0.0)
    }
}

/// The result of any growth estimator.
#[derive(Debug, Clone, PartialEq)]
pub enum GrowthFit {
    /// From estimator A.
    LogLog(LogLogFit),
    /// From estimator B.
    PowerLog(PowerLogFit),
    /// From estimator C, boxed because it is several times the size of the
    /// others.
    Class(Box<ClassFit>),
}

impl GrowthFit {
    /// The fitted exponent of `n`: `α̂` for A, the best fit's `α` for B.
    /// `None` for C, which fits classes, not an exponent.
    pub fn alpha(&self) -> Option<f64> {
        match self {
            GrowthFit::LogLog(f) => Some(f.alpha),
            GrowthFit::PowerLog(f) => Some(f.best.alpha),
            GrowthFit::Class(_) => None,
        }
    }

    /// The sizes fitted.
    pub fn window(&self) -> &FitWindow {
        match self {
            GrowthFit::LogLog(f) => &f.window,
            GrowthFit::PowerLog(f) => &f.window,
            GrowthFit::Class(f) => &f.window,
        }
    }
}

/// A swappable way of estimating cost growth from a sweep (D5).
pub trait GrowthEstimator {
    /// A short name for logs and results tables.
    fn name(&self) -> &'static str;

    /// Fits the sweep.
    ///
    /// # Errors
    ///
    /// See [`GrowthError`]; an estimator never panics on bad input.
    fn estimate(&self, sweep: &Sweep) -> Result<GrowthFit, GrowthError>;
}

/// Estimator A: OLS slope of `ln steps` on `ln n` (the default, spec §9).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct LogLogSlope {
    /// The sizes to fit over.
    pub window: Window,
}

impl LogLogSlope {
    /// Fits the sweep and returns the estimator's own result type.
    ///
    /// # Errors
    ///
    /// See [`GrowthError`].
    pub fn fit(&self, sweep: &Sweep) -> Result<LogLogFit, GrowthError> {
        let (points, window) = window_points(sweep, self.window, 2, 1)?;
        let xs: Vec<f64> = points.iter().map(|&(n, _)| ln_u64(n)).collect();
        let ys: Vec<f64> = points.iter().map(|&(_, s)| ln_u64(s)).collect();
        let ols = ols(&xs, &ys)?;
        let quality = if ols.syy == 0.0 {
            FitQuality::ZeroVariance
        } else {
            FitQuality::RSquared((1.0 - ols.rss / ols.syy).clamp(0.0, 1.0))
        };
        Ok(LogLogFit {
            alpha: ols.slope,
            ln_c: ols.intercept,
            quality,
            window,
        })
    }
}

impl GrowthEstimator for LogLogSlope {
    fn name(&self) -> &'static str {
        "A:loglog-slope"
    }

    fn estimate(&self, sweep: &Sweep) -> Result<GrowthFit, GrowthError> {
        self.fit(sweep).map(GrowthFit::LogLog)
    }
}

/// Estimator B: `steps ≈ c · n^α · (ln n)^γ`, `γ ∈ {0, 1, 2}`, `α` continuous.
///
/// For each `γ` it fits `ln steps − γ · ln ln n` on `ln n` by OLS and keeps
/// the `γ` with the smallest residual sum of squares. It uses the same window
/// as estimator A by default, so small-`n` transients (such as the `+5` in
/// `3n + 5`) do not push it towards a spurious `γ`, and so the two estimators
/// see the same data. Every size in the window must be at least 2, since
/// `ln ln 1` is undefined.
///
/// B needs at least [`PowerLogGrid::MIN_POINTS`] = 3 sizes in the window.
/// Each candidate has two free parameters, so on two points every `γ` fits
/// exactly and the choice of `γ` would be decided by rounding noise.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct PowerLogGrid {
    /// The sizes to fit over.
    pub window: Window,
}

/// The grid of `γ` values estimator B searches.
pub const GAMMAS: [u8; 3] = [0, 1, 2];

impl PowerLogGrid {
    /// The fewest sizes in the window for which `γ` can be chosen.
    pub const MIN_POINTS: usize = 3;

    /// Fits the sweep and returns the estimator's own result type.
    ///
    /// # Errors
    ///
    /// See [`GrowthError`].
    pub fn fit(&self, sweep: &Sweep) -> Result<PowerLogFit, GrowthError> {
        let (points, window) = window_points(sweep, self.window, Self::MIN_POINTS, 2)?;
        let xs: Vec<f64> = points.iter().map(|&(n, _)| ln_u64(n)).collect();
        let lnln: Vec<f64> = xs.iter().map(|x| x.ln()).collect();
        let ln_steps: Vec<f64> = points.iter().map(|&(_, s)| ln_u64(s)).collect();
        let lnln_fit = ols(&xs, &lnln)?;
        let mut gamma0_residuals = Vec::new();
        let mut candidates = [GammaFit {
            gamma: 0,
            alpha: 0.0,
            ln_c: 0.0,
            rss: 0.0,
        }; 3];
        for (slot, &gamma) in candidates.iter_mut().zip(GAMMAS.iter()) {
            let g = f64::from(gamma);
            let ys: Vec<f64> = ln_steps.iter().zip(&lnln).map(|(y, l)| y - g * l).collect();
            let fit = ols(&xs, &ys)?;
            if gamma == 0 {
                gamma0_residuals = fit.residuals.clone();
            }
            *slot = GammaFit {
                gamma,
                alpha: fit.slope,
                ln_c: fit.intercept,
                rss: fit.rss,
            };
        }
        let best = select_best(&candidates);
        let (gamma_hat, gamma_stability) =
            gamma_decision(best.gamma, &gamma0_residuals, &lnln_fit.residuals)?;
        Ok(PowerLogFit {
            best,
            candidates,
            gamma_hat,
            gamma_stability,
            window,
        })
    }
}

impl GrowthEstimator for PowerLogGrid {
    fn name(&self) -> &'static str {
        "B:power-log-grid"
    }

    fn estimate(&self, sweep: &Sweep) -> Result<GrowthFit, GrowthError> {
        self.fit(sweep).map(GrowthFit::PowerLog)
    }
}

/// A growth class of estimator C (spec §9): `steps ≈ c · f(n)`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum GrowthClass {
    /// `f(n) = 1`.
    Constant,
    /// `f(n) = ln n`.
    Log,
    /// `f(n) = n`.
    Linear,
    /// `f(n) = n ln n`.
    NLogN,
    /// `f(n) = n (ln n)²`.
    NLog2N,
    /// `f(n) = n²`.
    Quadratic,
    /// `f(n) = n³`.
    Cubic,
    /// `f(n) = 2ⁿ`.
    Exponential,
}

impl GrowthClass {
    /// Every class, in order of growth. A class's position here is its index
    /// in [`ClassFit::candidates`].
    pub const ALL: [GrowthClass; 8] = [
        GrowthClass::Constant,
        GrowthClass::Log,
        GrowthClass::Linear,
        GrowthClass::NLogN,
        GrowthClass::NLog2N,
        GrowthClass::Quadratic,
        GrowthClass::Cubic,
        GrowthClass::Exponential,
    ];

    /// `ln f(n)`, for `n ≥ 2` (`ln ln 1` is undefined).
    pub fn ln_f(self, n: u64) -> f64 {
        let ln_n = ln_u64(n);
        match self {
            GrowthClass::Constant => 0.0,
            GrowthClass::Log => ln_n.ln(),
            GrowthClass::Linear => ln_n,
            GrowthClass::NLogN => ln_n + ln_n.ln(),
            GrowthClass::NLog2N => ln_n + 2.0 * ln_n.ln(),
            GrowthClass::Quadratic => 2.0 * ln_n,
            GrowthClass::Cubic => 3.0 * ln_n,
            // n ≤ 2^64, so n ln 2 is exact to a few ulps.
            GrowthClass::Exponential => n as f64 * std::f64::consts::LN_2,
        }
    }

    /// The class's lower-order term `g` in estimator C's model
    /// `c · (f(n) + r · g(n))`: `1` for `log n` and `n`, `n` for `n log n`
    /// and `n²`, `n log n` for `n log² n`, `n²` for `n³`, and `n` for `2ⁿ`.
    /// `None` for `1`, which has no lower-order term.
    ///
    /// For `2ⁿ` the term is `n`, not `n³`: a recurrence
    /// `T(n) = 2 T(n − 1) + p(n)` gives `c · 2ⁿ − q(n)` with `q` of the
    /// degree of `p`, usually 0 or 1.
    pub fn lower_order_term(self) -> Option<GrowthClass> {
        match self {
            GrowthClass::Constant => None,
            GrowthClass::Log | GrowthClass::Linear => Some(GrowthClass::Constant),
            GrowthClass::NLogN | GrowthClass::Quadratic | GrowthClass::Exponential => {
                Some(GrowthClass::Linear)
            }
            GrowthClass::NLog2N => Some(GrowthClass::NLogN),
            GrowthClass::Cubic => Some(GrowthClass::Quadratic),
        }
    }
}

impl fmt::Display for GrowthClass {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            GrowthClass::Constant => "1",
            GrowthClass::Log => "log n",
            GrowthClass::Linear => "n",
            GrowthClass::NLogN => "n log n",
            GrowthClass::NLog2N => "n log^2 n",
            GrowthClass::Quadratic => "n^2",
            GrowthClass::Cubic => "n^3",
            GrowthClass::Exponential => "2^n",
        })
    }
}

/// Estimator C's fit of one class: either `steps ≈ c · (f(n) + r · g(n))`
/// with `g` the class's [`GrowthClass::lower_order_term`], or
/// `steps ≈ c₀ + c · f(n)` with `c₀ = constant_ratio · c · f(n_max)`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ClassCandidate {
    /// The class.
    pub class: GrowthClass,
    /// The coefficient `r` of the lower-order term, chosen with `c` to
    /// minimise the misfit. Within `[−min(½, ρ) q, ρ q]`, where `q` is the smallest
    /// `f(n) / g(n)` over the window and `ρ` is
    /// [`ClassSelect::lower_order_ratio`]. 0 for the class `1`, and 0 when
    /// the constant-setup model ([`ClassCandidate::constant_ratio`]) gave a
    /// smaller misfit.
    pub r: f64,
    /// `c₀ / (c · f(n_max))` when the constant-setup model `c₀ + c · f(n)`
    /// gave a strictly smaller misfit than the lower-order-term model, in
    /// `[0, constant_offset_ratio]`; `0.0` otherwise.
    pub constant_ratio: f64,
    /// The minimax `ln c`: the midpoint of `ln steps − ln(model(n) / c)`
    /// over the window.
    pub ln_c: f64,
    /// Half the range of `ln steps − ln(model(n))` over the window:
    /// every median step count is within a factor `e^misfit` of the fitted
    /// model. In `ln` units, `≥ 0`.
    pub misfit: f64,
}

/// What estimator C concludes.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ClassVerdict {
    /// The class's misfit is within the tolerance, and no other class's is
    /// within the tolerance plus the noise margin.
    Class(GrowthClass),
    /// Some class is within the tolerance plus the noise margin, but not as
    /// [`ClassVerdict::Class`] requires: the medians are too noisy to say
    /// which class, or whether any. Either two classes are within reach, or
    /// the one class within reach is outside the tolerance by no more than
    /// the noise margin.
    TooNoisy,
    /// Some size in the window has one seed, so the noise is unknown, and
    /// the [`NoiseModel`] does not supply it.
    NoiseUnknown,
    /// No class is within the tolerance plus the noise margin: the growth
    /// lies between classes (such as `n^1.5` or `n^1.2`) or outside them.
    NoFit,
}

/// The result of estimator C.
#[derive(Debug, Clone, PartialEq)]
pub struct ClassFit {
    /// The conclusion.
    pub verdict: ClassVerdict,
    /// Every class's fit, in the order of [`GrowthClass::ALL`].
    pub candidates: [ClassCandidate; 8],
    /// The largest misfit at which a class is named, in `ln` units:
    /// [`ClassSelect::tolerance`].
    pub tolerance: f64,
    /// How far noise could move a misfit: [`ClassSelect::noise_z`] times
    /// the noise, in `ln` units; 0 if the noise is unknown.
    pub noise_margin: f64,
    /// The largest standard error of a median `ln` step count over the
    /// window, as the [`NoiseModel`] gives it. `None` if it is unknown
    /// (verdict [`ClassVerdict::NoiseUnknown`]).
    pub noise: Option<f64>,
    /// Whether each seed's level was taken out before the medians and the
    /// seed noise were found: the sweep is in seed order
    /// ([`Sweep::is_in_seed_order`]) and every size in the window has at
    /// least two seeds. See the module comment.
    pub seed_centred: bool,
    /// The sizes fitted.
    pub window: FitWindow,
}

impl ClassFit {
    /// The class with the smallest misfit; on a tie, the slower-growing.
    pub fn best(&self) -> ClassCandidate {
        let mut best = self.candidates[0];
        for c in &self.candidates[1..] {
            if c.misfit < best.misfit {
                best = *c;
            }
        }
        best
    }

    /// The named class, if the verdict names one.
    pub fn class(&self) -> Option<GrowthClass> {
        match self.verdict {
            ClassVerdict::Class(c) => Some(c),
            ClassVerdict::TooNoisy | ClassVerdict::NoiseUnknown | ClassVerdict::NoFit => None,
        }
    }
}

/// How estimator C finds the noise in the median step counts.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum NoiseModel {
    /// From the spread between seeds at the sizes in the window. If some
    /// size in the window has one seed, C refuses with
    /// [`ClassVerdict::NoiseUnknown`]. For a sweep in seed order, the spread
    /// is measured after each seed's level is taken out (see the module
    /// comment).
    FromSeeds,
    /// The step counts are exact: noise 0. For deterministic programs on
    /// fixed inputs, and for closed-form series. A sweep in seed order with
    /// at least two seeds at every size in the window is still fitted on
    /// its centred medians.
    Exact,
    /// The standard error of each median `ln` step count is at most this;
    /// finite and `≥ 0`. As with [`NoiseModel::Exact`], a sweep in seed
    /// order with at least two seeds at every size in the window is fitted
    /// on its centred medians, and this is taken as their standard error.
    Known(f64),
}

/// Estimator C: class selection among [`GrowthClass::ALL`] (spec §9). See the
/// module comment for how it decides.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ClassSelect {
    /// The sizes to fit over. The default is the whole sweep
    /// ([`Window::All`]): over the upper half alone, `n log n` with a
    /// lower-order term follows `n^1.1` to within 0.003.
    pub window: Window,
    /// The largest misfit at which a class is named, in `ln` units; finite
    /// and `≥ 0`. The default 0.01 lets each median step count differ from
    /// the class's model by about 1%.
    pub tolerance: f64,
    /// `ρ`: how large the lower-order term may be against the main term,
    /// `r · g(n) ≤ ρ · f(n)` at every size in the window; finite and `≥ 0`.
    /// A negative term is bounded by `min(½, ρ)` times the main term, so the
    /// model stays positive. 0 fits `c · f(n)` alone (unless
    /// [`ClassSelect::constant_offset_ratio`] is positive).
    pub lower_order_ratio: f64,
    /// `κ`: how large a non-negative constant setup cost `c₀` may be in the
    /// alternative two-term model `c₀ + c · f(n)` for the polynomial and
    /// polylog classes (`n` through `n³`), measured against the main term at
    /// the largest size in the window: `0 ≤ c₀ ≤ κ · c · f(n_max)`; finite
    /// and `≥ 0`. 0 disables the constant-setup model.
    pub constant_offset_ratio: f64,
    /// How many standard errors of noise the noise margin allows; finite
    /// and `≥ 0`.
    pub noise_z: f64,
    /// How the noise is found.
    pub noise_model: NoiseModel,
}

impl Default for ClassSelect {
    fn default() -> Self {
        Self {
            window: Window::All,
            tolerance: 0.01,
            lower_order_ratio: 1.0,
            constant_offset_ratio: 1.0,
            noise_z: 3.0,
            noise_model: NoiseModel::FromSeeds,
        }
    }
}

impl ClassSelect {
    /// The fewest sizes in the window: the model has two parameters, `c`
    /// and `r`, and the misfit should have two sizes beyond them to test
    /// the shape of growth.
    pub const MIN_POINTS: usize = 4;

    /// The most a negative lower-order term can take off the main term, as
    /// a fraction of it: `r · g(n) ≥ −½ f(n)` over the window (or
    /// `−ρ f(n)` if [`ClassSelect::lower_order_ratio`] is smaller).
    pub const MAX_NEGATIVE_RATIO: f64 = 0.5;

    /// Fits the sweep and returns the estimator's own result type.
    ///
    /// # Errors
    ///
    /// See [`GrowthError`]. Besides the medians, every seed's step count in
    /// the window must be positive ([`GrowthError::ZeroSteps`]), since the
    /// noise is estimated from their logarithms. [`GrowthError::BadParameter`]
    /// if `tolerance`, `lower_order_ratio`, `constant_offset_ratio`, `noise_z`
    /// or a [`NoiseModel::Known`] noise is out of range.
    pub fn fit(&self, sweep: &Sweep) -> Result<ClassFit, GrowthError> {
        let finite_non_negative = |v: f64| v.is_finite() && v >= 0.0;
        if !finite_non_negative(self.tolerance) {
            return Err(GrowthError::BadParameter { name: "tolerance" });
        }
        if !finite_non_negative(self.lower_order_ratio) {
            return Err(GrowthError::BadParameter {
                name: "lower_order_ratio",
            });
        }
        if !finite_non_negative(self.constant_offset_ratio) {
            return Err(GrowthError::BadParameter {
                name: "constant_offset_ratio",
            });
        }
        if !finite_non_negative(self.noise_z) {
            return Err(GrowthError::BadParameter { name: "noise_z" });
        }
        if let NoiseModel::Known(v) = self.noise_model {
            if !finite_non_negative(v) {
                return Err(GrowthError::BadParameter {
                    name: "noise_model",
                });
            }
        }
        let (points, window) = window_points(sweep, self.window, Self::MIN_POINTS, 2)?;
        // Checked whatever the model, so that a zero seed is always an error.
        let from_seeds = seed_noise(sweep, window.n_min)?;
        let centred = if sweep.is_in_seed_order() {
            seed_centred(sweep, window.n_min)
        } else {
            None
        };
        let seed_centred = centred.is_some();
        let (ln_steps, from_seeds) = match centred {
            Some(c) => (c.ln_medians, Some(c.noise)),
            None => (
                points.iter().map(|&(_, s)| ln_u64(s)).collect::<Vec<f64>>(),
                from_seeds,
            ),
        };
        let n_min = points[0].0;
        let n_max = points[points.len() - 1].0;
        let candidates = std::array::from_fn(|i| {
            let class = GrowthClass::ALL[i];
            // base_i = ln steps_i − ln f(n_i); h_i = g(n_i) / f(n_i).
            let base: Vec<f64> = ln_steps
                .iter()
                .zip(&points)
                .map(|(y, &(n, _))| y - class.ln_f(n))
                .collect();
            let h: Vec<f64> = match class.lower_order_term() {
                Some(g) => points
                    .iter()
                    .map(|&(n, _)| (g.ln_f(n) - class.ln_f(n)).exp())
                    .collect(),
                None => vec![0.0; points.len()],
            };
            let mut r = minimax_r(&base, &h, self.lower_order_ratio);
            let mut constant_ratio = 0.0;
            let (mut ln_c, mut misfit) = midpoint_and_half_range(&two_term_residuals(&base, &h, r));
            if self.constant_offset_ratio > 0.0
                && !matches!(
                    class,
                    GrowthClass::Constant | GrowthClass::Log | GrowthClass::Exponential
                )
            {
                let top_ln = class.ln_f(n_max);
                let deltas: Vec<f64> = points
                    .iter()
                    .map(|&(n, _)| top_ln - class.ln_f(n))
                    .collect();
                // For Linear, lower_order_term is already Constant over
                // [0, ρ · n_min]; start the constant-setup search strictly
                // above that range so small linear offsets stay in `r` with
                // `constant_ratio = 0` even on 1-ULP rounding ties.
                let w_lo = if class == GrowthClass::Linear {
                    self.lower_order_ratio * (n_min as f64) / (n_max as f64)
                } else {
                    0.0
                };
                if w_lo < self.constant_offset_ratio {
                    let (w, c_ln_c, c_misfit) =
                        minimax_constant_ratio(&base, &deltas, w_lo, self.constant_offset_ratio);
                    if c_misfit < misfit && (class != GrowthClass::Linear || w > w_lo) {
                        r = 0.0;
                        constant_ratio = w;
                        ln_c = c_ln_c;
                        misfit = c_misfit;
                    }
                }
            }
            ClassCandidate {
                class,
                r,
                constant_ratio,
                ln_c,
                misfit,
            }
        });
        let noise = match self.noise_model {
            NoiseModel::FromSeeds => from_seeds,
            NoiseModel::Exact => Some(0.0),
            NoiseModel::Known(v) => Some(v),
        };
        let tolerance = self.tolerance;
        let noise_margin = self.noise_z * noise.unwrap_or(0.0);
        let verdict = match noise {
            None => ClassVerdict::NoiseUnknown,
            Some(_) => {
                let within = |limit: f64| candidates.iter().filter(move |c| c.misfit <= limit);
                match within(tolerance).next() {
                    Some(c) if within(tolerance + noise_margin).count() == 1 => {
                        ClassVerdict::Class(c.class)
                    }
                    _ if within(tolerance + noise_margin).next().is_some() => {
                        ClassVerdict::TooNoisy
                    }
                    _ => ClassVerdict::NoFit,
                }
            }
        };
        let finite = [noise_margin, noise.unwrap_or(0.0)]
            .iter()
            .chain(
                candidates
                    .iter()
                    .flat_map(|c: &ClassCandidate| [&c.r, &c.constant_ratio, &c.ln_c, &c.misfit]),
            )
            .all(|v| v.is_finite());
        if !finite {
            return Err(GrowthError::NonFinite);
        }
        Ok(ClassFit {
            verdict,
            candidates,
            tolerance,
            noise_margin,
            noise,
            seed_centred,
            window,
        })
    }
}

/// `base_i − ln(1 + r · h_i)`: with `base_i = ln steps_i − ln f(n_i)` and
/// `h_i = g(n_i) / f(n_i)`, the residuals `ln steps_i − ln(f + r g)`.
fn two_term_residuals(base: &[f64], h: &[f64], r: f64) -> Vec<f64> {
    base.iter()
        .zip(h)
        .map(|(b, h)| b - (r * h).ln_1p())
        .collect()
}

/// The midpoint and half the range of a non-empty slice.
fn midpoint_and_half_range(d: &[f64]) -> (f64, f64) {
    let (lo, hi) = min_max(d);
    (lo + (hi - lo) / 2.0, (hi - lo) / 2.0)
}

/// The `r` in `[−min(½, ρ) / max h, ρ / max h]` that minimises the range of
/// [`two_term_residuals`]; 0 if every `h_i` is equal (the term cannot
/// change the range) or none is positive.
///
/// The range is the largest `e_ij(r) = d_i(r) − d_j(r)` over pairs of
/// points. On the interval `1 + r h > 0` for every point, and
/// `d e_ij / d r = h_j / (1 + r h_j) − h_i / (1 + r h_i)` has the sign of
/// `h_j − h_i`, because `h / (1 + r h)` increases with `h`. So `I(r)`, the
/// largest `e_ij` over pairs with `h_j > h_i`, never falls, and `D(r)`, the
/// largest over pairs with `h_j < h_i`, never rises; pairs with equal `h`
/// are constant. The range is `max(I, D, constant pairs)`, which is
/// smallest where `I − D` changes sign, or at an end of the interval. That
/// point is found by bisection, which is exact up to rounding and
/// deterministic.
fn minimax_r(base: &[f64], h: &[f64], ratio: f64) -> f64 {
    let h_max = h.iter().copied().fold(0.0, f64::max);
    let distinct = h.iter().any(|&v| v != h[0]);
    if !(h_max > 0.0 && h_max.is_finite() && distinct) {
        return 0.0;
    }
    let mut lo = -ClassSelect::MAX_NEGATIVE_RATIO.min(ratio) / h_max;
    let mut hi = ratio / h_max;
    // I(r) − D(r), which never falls as r rises.
    let gap = |r: f64| {
        let d = two_term_residuals(base, h, r);
        let (mut rising, mut falling) = (f64::NEG_INFINITY, f64::NEG_INFINITY);
        for i in 0..d.len() {
            for j in 0..d.len() {
                if h[j] > h[i] {
                    rising = rising.max(d[i] - d[j]);
                } else if h[j] < h[i] {
                    falling = falling.max(d[i] - d[j]);
                }
            }
        }
        rising - falling
    };
    if gap(lo) >= 0.0 {
        return lo;
    }
    if gap(hi) <= 0.0 {
        return hi;
    }
    // gap(lo) < 0 < gap(hi). Halve until the bracket stops shrinking; a
    // bracket of doubles cannot be halved more than about 2100 times.
    for _ in 0..2200 {
        let mid = lo + (hi - lo) / 2.0;
        if mid <= lo || mid >= hi {
            break;
        }
        if gap(mid) < 0.0 {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    let range = |r: f64| midpoint_and_half_range(&two_term_residuals(base, h, r)).1;
    if range(lo) <= range(hi) {
        lo
    } else {
        hi
    }
}

/// `ln(1 + w · exp(delta))` without overflow for `w ≥ 0` and `delta ≥ 0`.
fn ln_1p_scaled_exp(w: f64, delta: f64) -> f64 {
    if w == 0.0 {
        return 0.0;
    }
    let x = w.ln() + delta;
    if x > 40.0 {
        // exp(-40) < 5e-18 < f64::EPSILON / 2, so ln(1 + e^x) == x to f64 precision.
        x
    } else {
        x.exp().ln_1p()
    }
}

/// `base_i − ln(1 + w · exp(deltas_i))`: with `base_i = ln steps_i − ln f(n_i)`
/// and `deltas_i = ln f(n_max) − ln f(n_i)`, the residuals
/// `ln steps_i − ln(f(n_i) + w · f(n_max))`.
fn constant_offset_residuals(base: &[f64], deltas: &[f64], w: f64) -> Vec<f64> {
    base.iter()
        .zip(deltas)
        .map(|(&b, &d)| b - ln_1p_scaled_exp(w, d))
        .collect()
}

/// The `w` in `[lo, hi]` that minimises the range of
/// [`constant_offset_residuals`], together with its minimax `(ln_c, misfit)`.
///
/// The derivative of `d_i(w) − d_j(w)` with respect to `w` is
/// `1 / (e^{-Δ_j} + w) − 1 / (e^{-Δ_i} + w)`, which has the sign of
/// `Δ_j − Δ_i`, so bisection is exact up to rounding just as in [`minimax_r`].
fn minimax_constant_ratio(
    base: &[f64],
    deltas: &[f64],
    mut lo: f64,
    mut hi: f64,
) -> (f64, f64, f64) {
    let distinct = deltas.iter().any(|&v| v != deltas[0]);
    if !distinct || lo >= hi {
        let (ln_c, misfit) = midpoint_and_half_range(&constant_offset_residuals(base, deltas, lo));
        return (lo, ln_c, misfit);
    }
    let gap = |w: f64| {
        let d = constant_offset_residuals(base, deltas, w);
        let (mut rising, mut falling) = (f64::NEG_INFINITY, f64::NEG_INFINITY);
        for i in 0..d.len() {
            for j in 0..d.len() {
                if deltas[j] > deltas[i] {
                    rising = rising.max(d[i] - d[j]);
                } else if deltas[j] < deltas[i] {
                    falling = falling.max(d[i] - d[j]);
                }
            }
        }
        rising - falling
    };
    let w = if gap(lo) >= 0.0 {
        lo
    } else if gap(hi) <= 0.0 {
        hi
    } else {
        for _ in 0..2200 {
            let mid = lo + (hi - lo) / 2.0;
            if mid <= lo || mid >= hi {
                break;
            }
            if gap(mid) < 0.0 {
                lo = mid;
            } else {
                hi = mid;
            }
        }
        let r_lo = midpoint_and_half_range(&constant_offset_residuals(base, deltas, lo)).1;
        let r_hi = midpoint_and_half_range(&constant_offset_residuals(base, deltas, hi)).1;
        if r_lo <= r_hi {
            lo
        } else {
            hi
        }
    };
    let (ln_c, misfit) = midpoint_and_half_range(&constant_offset_residuals(base, deltas, w));
    (w, ln_c, misfit)
}

impl GrowthEstimator for ClassSelect {
    fn name(&self) -> &'static str {
        "C:class-select"
    }

    fn estimate(&self, sweep: &Sweep) -> Result<GrowthFit, GrowthError> {
        self.fit(sweep).map(|f| GrowthFit::Class(Box::new(f)))
    }
}

/// The smallest and largest of a non-empty slice.
fn min_max(v: &[f64]) -> (f64, f64) {
    v.iter()
        .fold((f64::INFINITY, f64::NEG_INFINITY), |(lo, hi), &x| {
            (lo.min(x), hi.max(x))
        })
}

/// The largest standard error of a median `ln` step count over the completed
/// sizes from `n_min` up: `√(π/2) · s / √k` for `k ≥ 2` seeds whose `ln`
/// steps have sample standard deviation `s`. `None` if some size has one
/// seed, which says nothing about its noise: the spread at other sizes
/// does not bound it. The caller has already checked that those sizes
/// completed.
fn seed_noise(sweep: &Sweep, n_min: u64) -> Result<Option<f64>, GrowthError> {
    let mut noise: Option<f64> = None;
    let mut single_seed = false;
    for o in sweep.observations().iter().filter(|o| o.n >= n_min) {
        let SizeOutcome::Completed { steps } = &o.outcome else {
            continue;
        };
        if steps.contains(&0) {
            return Err(GrowthError::ZeroSteps { n: o.n });
        }
        if steps.len() < 2 {
            single_seed = true;
            continue;
        }
        let ys: Vec<f64> = steps.iter().map(|&s| ln_u64(s)).collect();
        let k = ys.len() as f64;
        let mean = ys.iter().sum::<f64>() / k;
        let var = ys.iter().map(|y| (y - mean) * (y - mean)).sum::<f64>() / (k - 1.0);
        let se = (std::f64::consts::FRAC_PI_2 * var / k).sqrt();
        noise = Some(noise.map_or(se, |m| m.max(se)));
    }
    Ok(if single_seed { None } else { noise })
}

/// The seed-centred `ln` medians and seed noise of a sweep in seed order.
struct SeedCentred {
    /// The median centred `ln` step count at each size from `n_min` up.
    ln_medians: Vec<f64>,
    /// The largest standard error of those medians.
    noise: f64,
}

/// Takes each seed's level out of the `ln` step counts at the completed
/// sizes from `n_min` up, for a sweep in seed order, and returns the
/// medians and noise of what is left. `None` if some such size has fewer
/// than two seeds or there are fewer than two sizes; C then uses the raw
/// medians and [`seed_noise`]. The caller has already checked that those
/// sizes completed, with no zero step counts, and that the sweep is in seed
/// order, so every size has the same number of seeds.
///
/// With `y_nj = ln steps` of seed `j` at size `n`, over `N` sizes and `k`
/// seeds, seed `j`'s level is `b_j = mean_n y_nj − mean_n mean_j y_nj`, so
/// `Σ b_j = 0`, and the centred count is `z_nj = y_nj − b_j`. Each size's
/// median is the lower median of its `z_nj`. Its noise is
/// `√(π/2 · v_n / k)` with `v_n` the sample variance of `z_n·` (divisor
/// `k − 1`) times `N / (N − 1)`: estimating the `b_j` from the same counts
/// takes `1 / N` of the variance of independent noise out of each size, and
/// the factor puts it back.
fn seed_centred(sweep: &Sweep, n_min: u64) -> Option<SeedCentred> {
    let ys: Vec<Vec<f64>> = sweep
        .observations()
        .iter()
        .filter(|o| o.n >= n_min)
        .filter_map(|o| match &o.outcome {
            SizeOutcome::Completed { steps } => Some(steps.iter().map(|&s| ln_u64(s)).collect()),
            SizeOutcome::TimedOut | SizeOutcome::Errored => None,
        })
        .collect();
    let k = ys.first()?.len();
    if ys.len() < 2 || k < 2 || ys.iter().any(|row| row.len() != k) {
        return None;
    }
    let sizes = ys.len() as f64;
    let seeds = k as f64;
    let row_means: Vec<f64> = ys
        .iter()
        .map(|row| row.iter().sum::<f64>() / seeds)
        .collect();
    let grand_mean = row_means.iter().sum::<f64>() / sizes;
    let levels: Vec<f64> = (0..k)
        .map(|j| ys.iter().map(|row| row[j]).sum::<f64>() / sizes - grand_mean)
        .collect();
    let mut ln_medians = Vec::with_capacity(ys.len());
    let mut noise: f64 = 0.0;
    for (row, mean) in ys.iter().zip(&row_means) {
        let mut z: Vec<f64> = row.iter().zip(&levels).map(|(y, b)| y - b).collect();
        // Σ b_j = 0, so the centred mean is the raw mean.
        let var = z.iter().map(|v| (v - mean) * (v - mean)).sum::<f64>() / (seeds - 1.0) * sizes
            / (sizes - 1.0);
        noise = noise.max((std::f64::consts::FRAC_PI_2 * var / seeds).sqrt());
        z.sort_by(f64::total_cmp);
        ln_medians.push(z[(k - 1) / 2]);
    }
    Some(SeedCentred { ln_medians, noise })
}

/// The candidate with the smallest RSS; on a tie, the earliest (smallest `γ`,
/// the simpler model).
fn select_best(candidates: &[GammaFit; 3]) -> GammaFit {
    let mut best = candidates[0];
    for c in &candidates[1..] {
        if c.rss < best.rss {
            best = *c;
        }
    }
    best
}

/// The continuous least-squares `γ̂` and the stability radius of the chosen
/// `best` (see [`PowerLogFit::gamma_stability`]).
///
/// `py` are the residuals of `ln steps` on `ln n` (the `γ = 0` fit) and `pl`
/// the residuals of `ln ln n` on `ln n`. The `γ` fit's residuals are
/// `py − γ · pl`, so its RSS is a quadratic in `γ` minimised at
/// `γ̂ = ⟨py, pl⟩ / ‖pl‖²`.
fn gamma_decision(best: u8, py: &[f64], pl: &[f64]) -> Result<(f64, f64), GrowthError> {
    let r: f64 = pl.iter().map(|p| p * p).sum();
    let l1: f64 = pl.iter().map(|p| p.abs()).sum();
    if r <= 0.0 || l1 <= 0.0 {
        return Err(GrowthError::GammaUnidentifiable);
    }
    let dot: f64 = py.iter().zip(pl).map(|(y, p)| y * p).sum();
    let gamma_hat = dot / r;
    let g = f64::from(best);
    let lo = if best == GAMMAS[0] {
        f64::NEG_INFINITY
    } else {
        g - 0.5
    };
    let hi = if best == GAMMAS[GAMMAS.len() - 1] {
        f64::INFINITY
    } else {
        g + 0.5
    };
    // Rounding can put γ̂ a hair outside the chosen γ's band at a near-tie;
    // the choice is then as fragile as it gets, so the radius is 0.
    let distance = (gamma_hat - lo).min(hi - gamma_hat).max(0.0);
    let stability = distance * r / l1;
    if gamma_hat.is_finite() && stability.is_finite() {
        Ok((gamma_hat, stability))
    } else {
        Err(GrowthError::NonFinite)
    }
}

/// `ln` of a positive integer.
fn ln_u64(v: u64) -> f64 {
    // u64 -> f64 is exact up to 2^53 and correctly rounded above; step counts
    // and sizes are far below the range where that matters for a logarithm.
    let f = v as f64;
    f.ln()
}

/// Selects the window and checks it: at least `min_points` sizes, none
/// incomplete, no zero medians, every size at least `min_n`.
fn window_points(
    sweep: &Sweep,
    window: Window,
    min_points: usize,
    min_n: u64,
) -> Result<(Vec<(u64, u64)>, FitWindow), GrowthError> {
    let obs = sweep.observations();
    let start = window.start(obs.len());
    let in_window = &obs[start..];
    if in_window.len() < min_points {
        return Err(GrowthError::TooFewPoints {
            points: in_window.len(),
            needed: min_points,
        });
    }
    let mut timed_out = Vec::new();
    let mut errored = Vec::new();
    let mut points = Vec::with_capacity(in_window.len());
    for o in in_window {
        match &o.outcome {
            SizeOutcome::Completed { steps } => {
                let m = median_steps(steps).ok_or(GrowthError::NoSeeds { n: o.n })?;
                points.push((o.n, m));
            }
            SizeOutcome::TimedOut => timed_out.push(o.n),
            SizeOutcome::Errored => errored.push(o.n),
        }
    }
    if !timed_out.is_empty() || !errored.is_empty() {
        return Err(GrowthError::IncompleteWindow { timed_out, errored });
    }
    for &(n, s) in &points {
        if n < min_n {
            return Err(GrowthError::SizeTooSmall { n, min: min_n });
        }
        if s == 0 {
            return Err(GrowthError::ZeroSteps { n });
        }
    }
    let incomplete_below = obs[..start]
        .iter()
        .filter(|o| !matches!(o.outcome, SizeOutcome::Completed { .. }))
        .map(|o| o.n)
        .collect();
    let fw = FitWindow {
        n_min: in_window[0].n,
        n_max: in_window[in_window.len() - 1].n,
        points: points.len(),
        incomplete_below,
    };
    Ok((points, fw))
}

/// An ordinary least-squares line `y = intercept + slope · x`.
#[derive(Debug, Clone)]
struct Ols {
    slope: f64,
    intercept: f64,
    rss: f64,
    syy: f64,
    /// `y_i − (intercept + slope · x_i)`, computed in centred form.
    residuals: Vec<f64>,
}

/// Fits `ys` on `xs` by OLS.
///
/// Both series are shifted by their first value before the means are taken.
/// That keeps the sums well conditioned, and it makes a constant series give
/// a slope, RSS and variance of exactly 0 rather than rounding noise, which is
/// what lets [`FitQuality::ZeroVariance`] be detected exactly.
fn ols(xs: &[f64], ys: &[f64]) -> Result<Ols, GrowthError> {
    debug_assert_eq!(xs.len(), ys.len());
    if xs.len() < 2 {
        return Err(GrowthError::TooFewPoints {
            points: xs.len(),
            needed: 2,
        });
    }
    let (x0, y0) = (xs[0], ys[0]);
    let dx: Vec<f64> = xs.iter().map(|x| x - x0).collect();
    let dy: Vec<f64> = ys.iter().map(|y| y - y0).collect();
    let m = xs.len() as f64;
    let xbar = dx.iter().sum::<f64>() / m;
    let ybar = dy.iter().sum::<f64>() / m;
    let mut sxx = 0.0;
    let mut sxy = 0.0;
    let mut syy = 0.0;
    for (x, y) in dx.iter().zip(&dy) {
        let (cx, cy) = (x - xbar, y - ybar);
        sxx += cx * cx;
        sxy += cx * cy;
        syy += cy * cy;
    }
    if sxx == 0.0 {
        return Err(GrowthError::DegenerateSizes);
    }
    let slope = sxy / sxx;
    let residuals: Vec<f64> = dx
        .iter()
        .zip(&dy)
        .map(|(x, y)| (y - ybar) - slope * (x - xbar))
        .collect();
    let rss = residuals.iter().map(|r| r * r).sum::<f64>();
    let intercept = (y0 + ybar) - slope * (x0 + xbar);
    let out = Ols {
        slope,
        intercept,
        rss,
        syy,
        residuals,
    };
    if [out.slope, out.intercept, out.rss, out.syy]
        .iter()
        .chain(&out.residuals)
        .all(|v| v.is_finite())
    {
        Ok(out)
    } else {
        Err(GrowthError::NonFinite)
    }
}

#[cfg(test)]
mod tests;
