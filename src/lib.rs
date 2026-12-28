#![forbid(missing_docs)]
//! Safe rust binding to the [HiGHS](https://highs.dev) linear programming solver.
//!
//! ## Usage example
//!
//! ### Building a problem constraint by constraint with [RowProblem]
//!
//! Useful for traditional problem modelling where you first declare your variables, then add
//!constraints one by one.
//!
//! ```
//! use highs::{Sense, Model, HighsModelStatus, RowProblem};
//! // max: x + 2y + z
//! // under constraints:
//! // c1: 3x +  y      <= 6
//! // c2:       y + 2z <= 7
//! let mut pb = RowProblem::default();
//! // Create a variable named x, with a coefficient of 1 in the objective function,
//! // that is bound between 0 and +∞.
//! let x = pb.add_column(1., 0..);
//! let y = pb.add_column(2., 0..);
//! let z = pb.add_column(1., 0..);
//! // constraint c1: x*3 + y*1 is bound to ]-∞; 6]
//! pb.add_row(..=6, &[(x, 3.), (y, 1.)]);
//! // constraint c2: y*1 +  z*2 is bound to ]-∞; 7]
//! pb.add_row(..=7, &[(y, 1.), (z, 2.)]);
//!
//! let solved = pb.optimise(Sense::Maximise).solve();
//!
//! assert_eq!(solved.status(), HighsModelStatus::Optimal);
//!
//! let solution = solved.get_solution();
//! // The expected solution is x=0  y=6  z=0.5
//! assert_eq!(solution.columns(), vec![0., 6., 0.5]);
//! // All the constraints are at their maximum
//! assert_eq!(solution.rows(), vec![6., 7.]);
//! ```
//!
//! ### Building a problem variable by variable with [ColProblem]
//!
//! Useful for resource allocation problems and other problems when you know in advance the number
//! of constraints and their bounds, but dynamically add new variables to the problem.
//!
//! This is slightly more efficient than building the problem constraint by constraint.
//!
//! ```
//! use highs::{ColProblem, Sense};
//! let mut pb = ColProblem::new();
//! // We cannot use more then 5 units of sugar in total.
//! let sugar = pb.add_row(..=5);
//! // We cannot use more then 3 units of milk in total.
//! let milk = pb.add_row(..=3);
//! // We have a first cake that we can sell for 2€. Baking it requires 1 unit of milk and 2 of sugar.
//! pb.add_integer_column(2., 0.., &[(sugar, 2.), (milk, 1.)]);
//! // We have a second cake that we can sell for 8€. Baking it requires 2 units of milk and 3 of sugar.
//! pb.add_integer_column(8., 0.., &[(sugar, 3.), (milk, 2.)]);
//! // Find the maximal possible profit
//! let solution = pb.optimise(Sense::Maximise).solve().get_solution();
//! // The solution is to bake 1 cake of each sort
//! assert_eq!(solution.columns(), vec![1., 1.]);
//! ```
//!
//! ```
//! use highs::{Sense, Model, HighsModelStatus, ColProblem};
//! // max: x + 2y + z
//! // under constraints:
//! // c1: 3x +  y      <= 6
//! // c2:       y + 2z <= 7
//! let mut pb = ColProblem::default();
//! let c1 = pb.add_row(..6.);
//! let c2 = pb.add_row(..7.);
//! // x
//! pb.add_column(1., 0.., &[(c1, 3.)]);
//! // y
//! pb.add_column(2., 0.., &[(c1, 1.), (c2, 1.)]);
//! // z
//! pb.add_column(1., 0.., vec![(c2, 2.)]);
//!
//! let solved = pb.optimise(Sense::Maximise).solve();
//!
//! assert_eq!(solved.status(), HighsModelStatus::Optimal);
//!
//! let solution = solved.get_solution();
//! // The expected solution is x=0  y=6  z=0.5
//! assert_eq!(solution.columns(), vec![0., 6., 0.5]);
//! // All the constraints are at their maximum
//! assert_eq!(solution.rows(), vec![6., 7.]);
//! ```
//!
//! ### Integer variables
//!
//! HiGHS supports mixed integer-linear programming.
//! You can use `add_integer_column` to add an integer variable to the problem,
//! and the solution is then guaranteed to contain a whole number as a value for this variable.
//!
//! ```
//! use highs::{Sense, Model, HighsModelStatus, ColProblem};
//! // maximize: x + 2y under constraints x + y <= 3.5 and x - y >= 1
//! let mut pb = ColProblem::default();
//! let c1 = pb.add_row(..3.5);
//! let c2 = pb.add_row(1..);
//! // x (continuous variable)
//! pb.add_column(1., 0.., &[(c1, 1.), (c2, 1.)]);
//! // y (integer variable)
//! pb.add_integer_column(2., 0.., &[(c1, 1.), (c2, -1.)]);
//! let solved = pb.optimise(Sense::Maximise).solve();
//! // The expected solution is x=2.5  y=1
//! assert_eq!(solved.get_solution().columns(), vec![2.5, 1.]);
//! ```

use std::convert::{TryFrom, TryInto};
use std::ffi::{c_void, CStr, CString};
use std::num::{NonZeroU32, TryFromIntError};
use std::ops::{Bound, Index, RangeBounds};
use std::os::raw::c_int;
use std::ptr::{null, null_mut};

use highs_sys::*;

pub use matrix_col::{ColMatrix, Row};
pub use matrix_row::{Col, RowMatrix};
pub use options::{HighsOptionValue, TrySetOptionError};
pub use status::{HighsModelStatus, HighsSolutionStatus, HighsStatus};

/// A problem where variables are declared first, and constraints are then added dynamically.
/// See [`Problem<RowMatrix>`](Problem#impl-1).
pub type RowProblem = Problem<RowMatrix>;
/// A problem where constraints are declared first, and variables are then added dynamically.
/// See [`Problem<ColMatrix>`](Problem#impl).
pub type ColProblem = Problem<ColMatrix>;

mod matrix_col;
mod matrix_row;
mod options;
mod status;

/// A complete optimization problem.
/// Depending on the `MATRIX` type parameter, the problem will be built
/// constraint by constraint (with [ColProblem]), or
/// variable by variable (with [RowProblem])
#[derive(Debug, Clone, PartialEq, Default)]
pub struct Problem<MATRIX = ColMatrix> {
    // columns
    colcost: Vec<f64>,
    collower: Vec<f64>,
    colupper: Vec<f64>,
    // rows
    rowlower: Vec<f64>,
    rowupper: Vec<f64>,
    integrality: Option<Vec<HighsInt>>,
    linear_objectives: Vec<LinearObjective>,
    matrix: MATRIX,
}

impl<MATRIX: Default> Problem<MATRIX>
where
    Problem<ColMatrix>: From<Problem<MATRIX>>,
{
    /// Number of variables in the problem
    pub fn num_cols(&self) -> usize {
        self.colcost.len()
    }

    /// Number of constraints in the problem
    pub fn num_rows(&self) -> usize {
        self.rowlower.len()
    }

    fn add_row_inner<N: Into<f64> + Copy, B: RangeBounds<N>>(&mut self, bounds: B) -> Row {
        let r = Row(self.num_rows().try_into().expect("too many rows"));
        let low = bound_value(bounds.start_bound()).unwrap_or(f64::NEG_INFINITY);
        let high = bound_value(bounds.end_bound()).unwrap_or(f64::INFINITY);
        self.rowlower.push(low);
        self.rowupper.push(high);
        r
    }

    fn add_column_inner<N: Into<f64> + Copy, B: RangeBounds<N>>(
        &mut self,
        col_factor: f64,
        bounds: B,
        integrality: Integrality,
    ) {
        let raw = integrality.as_raw();
        // Only allocate the integrality vector once a non-continuous column
        // appears. A pure-LP problem keeps it `None` and uses `Highs_passLp`.
        if raw != VAR_TYPE_CONTINUOUS && self.integrality.is_none() {
            self.integrality = Some(vec![VAR_TYPE_CONTINUOUS; self.num_cols()]);
        }
        if let Some(existing) = &mut self.integrality {
            existing.push(raw);
        }
        self.colcost.push(col_factor);
        let low = bound_value(bounds.start_bound()).unwrap_or(f64::NEG_INFINITY);
        let high = bound_value(bounds.end_bound()).unwrap_or(f64::INFINITY);
        self.collower.push(low);
        self.colupper.push(high);
    }

    /// Create a model based on this problem. Don't solve it yet.
    /// If the problem is a [RowProblem], it will have to be converted to a [ColProblem] first,
    /// which takes an amount of time proportional to the size of the problem.
    /// If the problem is invalid (according to HiGHS), this function will panic.
    pub fn optimise(self, sense: Sense) -> Model {
        self.try_optimise(sense).expect("invalid problem")
    }

    /// Create a model based on this problem. Don't solve it yet.
    /// If the problem is a [RowProblem], it will have to be converted to a [ColProblem] first,
    /// which takes an amount of time proportional to the size of the problem.
    pub fn try_optimise(self, sense: Sense) -> Result<Model, HighsStatus> {
        let mut m = Model::try_new(self)?;
        m.set_sense(sense);
        Ok(m)
    }

    /// Create a new problem instance
    pub fn new() -> Self {
        Self::default()
    }

    /// Updates the cost of a column
    pub fn change_column_cost(&mut self, col: Col, cost: f64) {
        self.colcost[col.index()] = cost
    }

    /// Updates the bounds of a column
    pub fn change_column_bounds<N: Into<f64> + Copy, B: RangeBounds<N>>(
        &mut self,
        col: Col,
        bounds: B,
    ) {
        let low = bound_value(bounds.start_bound()).unwrap_or(f64::NEG_INFINITY);
        let high = bound_value(bounds.end_bound()).unwrap_or(f64::INFINITY);
        self.collower[col.index()] = low;
        self.colupper[col.index()] = high;
    }

    /// The bounds `(lower, upper)` of a column
    pub fn get_column_bounds(&self, col: Col) -> (f64, f64) {
        (self.collower[col.index()], self.colupper[col.index()])
    }

    /// The objective coefficient of a column
    pub fn get_column_cost(&self, col: Col) -> f64 {
        self.colcost[col.index()]
    }

    /// Adds a linear objective, see [`Model::try_add_linear_objective`].
    pub fn try_add_linear_objective(
        &mut self,
        objective: LinearObjective,
    ) -> Result<(), LinearObjectiveError> {
        objective.validate(self.num_cols())?;
        self.linear_objectives.push(objective);

        Ok(())
    }

    /// Same as [`Problem::try_add_linear_objective`], but panics on error.
    pub fn add_linear_objective(&mut self, objective: LinearObjective) {
        self.try_add_linear_objective(objective)
            .unwrap_or_else(|e| panic!("{e}"))
    }

    /// Removes all linear objectives.
    pub fn clear_linear_objectives(&mut self) {
        self.linear_objectives.clear();
    }
}

fn bound_value<N: Into<f64> + Copy>(b: Bound<&N>) -> Option<f64> {
    match b {
        Bound::Included(v) | Bound::Excluded(v) => Some((*v).into()),
        Bound::Unbounded => None,
    }
}

fn c(n: usize) -> HighsInt {
    n.try_into().expect("size too large for HiGHS")
}

macro_rules! highs_call {
    ($function_name:ident ($($param:expr),+)) => {
        try_handle_status(
            $function_name($($param),+),
            stringify!($function_name)
        )
    }
}

/// A model to solve
#[derive(Debug)]
pub struct Model {
    highs: HighsPtr,
    linear_objective_cache: Vec<LinearObjective>,
    base_objective: Option<BaseObjective>,
}

/// The column costs, sense and offset of a model with linear objectives.
#[derive(Debug)]
struct BaseObjective {
    costs: Vec<f64>,
    sense: HighsInt,
    offset: f64,
}

/// A linear objective to add to a [`Model`] or a [`Problem`].
///
/// Linear objectives replace the column costs and the [`Sense`] of the model.
/// The `blend_multi_objectives` option selects how they are combined:
///
/// - `true` (default): minimize their weighted sum.
/// - `false`: optimize them one by one, by decreasing priority (lexicographic optimization).
///   Priorities must be distinct and weights non-zero.
///
/// ```
/// use highs::{LinearObjective, RowProblem, Sense};
///
/// let mut problem = RowProblem::new();
/// let x = problem.add_column(0.0, 0.0..=10.0);
/// let y = problem.add_column(0.0, 0.0..=10.0);
/// problem.add_row(..=10.0, [(x, 1.0), (y, 1.0)]);
///
/// // Maximize x, then y
/// let mut max_x = LinearObjective::new(vec![1.0, 0.0]);
/// max_x.weight = -1.0;
/// max_x.priority = 1;
/// let mut max_y = LinearObjective::new(vec![0.0, 1.0]);
/// max_y.weight = -1.0;
/// problem.add_linear_objective(max_x);
/// problem.add_linear_objective(max_y);
///
/// let mut model = problem.optimise(Sense::Minimise);
/// model.set_option("blend_multi_objectives", false);
/// let solved = model.solve();
/// assert_eq!(solved.linear_objective_values(), Some(vec![10.0, 0.0]));
/// ```
#[derive(Clone, Debug, PartialEq)]
pub struct LinearObjective {
    /// One coefficient for each column in the model.
    pub coefficients: Vec<f64>,
    /// Multiplier used when HiGHS blends multiple objectives. Its absolute
    /// value multiplies its contribution to the weighted sum, so a larger
    /// absolute weight gives it more influence for objective values on the same
    /// scale. A positive weight minimizes this objective and a negative weight
    /// maximizes it. Weight does not set lexicographic priority.
    pub weight: f64,
    /// Constant term of the objective.
    pub offset: f64,
    /// How much this objective may degrade when optimizing the lower-priority ones.
    /// Lexicographic only, disabled if negative.
    ///
    /// The tightest tolerance applies: set [`rel_tolerance`](Self::rel_tolerance) to a
    /// negative value to use only this one.
    pub abs_tolerance: f64,
    /// Same as [`abs_tolerance`](Self::abs_tolerance), relative to the optimal value.
    pub rel_tolerance: f64,
    /// Higher priorities are optimized first. Lexicographic only.
    pub priority: HighsInt,
}

impl LinearObjective {
    /// Create a linear objective with weight 1, and zero offset, tolerances and priority.
    pub fn new(coefficients: Vec<f64>) -> Self {
        Self {
            coefficients,
            weight: 1.0,
            offset: 0.0,
            abs_tolerance: 0.0,
            rel_tolerance: 0.0,
            priority: 0,
        }
    }

    fn validate(&self, num_cols: usize) -> Result<(), LinearObjectiveError> {
        if self.coefficients.len() != num_cols {
            return Err(LinearObjectiveError::WrongCoefficientCount {
                expected: num_cols,
                actual: self.coefficients.len(),
            });
        }
        for (field, values) in [
            ("coefficients", self.coefficients.as_slice()),
            ("weight", &[self.weight]),
            ("offset", &[self.offset]),
            ("abs_tolerance", &[self.abs_tolerance]),
            ("rel_tolerance", &[self.rel_tolerance]),
        ] {
            if values.iter().any(|v| !v.is_finite()) {
                return Err(LinearObjectiveError::NonFinite { field });
            }
        }
        Ok(())
    }

    /// Give a zero coefficient to the columns added after the objective
    fn extend_to(&mut self, num_cols: usize) {
        if self.coefficients.len() < num_cols {
            self.coefficients.resize(num_cols, 0.0);
        }
    }

    fn add_to(&self, highs: &mut HighsPtr) -> Result<(), HighsStatus> {
        // HiGHS reads one coefficient per column
        if self.coefficients.len() != highs.num_cols()? {
            return Err(HighsStatus::Error);
        }
        unsafe {
            highs_call!(Highs_addLinearObjective(
                highs.mut_ptr(),
                self.weight,
                self.offset,
                self.coefficients.as_ptr(),
                self.abs_tolerance,
                self.rel_tolerance,
                self.priority
            ))
        }?;
        Ok(())
    }
}

/// An error while adding a linear objective.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LinearObjectiveError {
    /// Coefficients do not match the model's number of columns.
    WrongCoefficientCount {
        /// Number of coefficients required by the model.
        expected: usize,
        /// Number of coefficients supplied by the objective.
        actual: usize,
    },
    /// A value is infinite or NaN.
    NonFinite {
        /// The invalid [`LinearObjective`] field.
        field: &'static str,
    },
    /// HiGHS rejected the objective, e.g. because the model is quadratic or, in lexicographic
    /// mode, because its priority is already used.
    Highs(HighsStatus),
}

impl std::fmt::Display for LinearObjectiveError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::WrongCoefficientCount { expected, actual } => write!(
                f,
                "linear objective has {actual} coefficients; expected {expected}"
            ),
            Self::NonFinite { field } => write!(f, "linear objective has a non-finite {field}"),
            Self::Highs(status) => write!(f, "HiGHS rejected the linear objective: {status:?}"),
        }
    }
}

impl std::error::Error for LinearObjectiveError {}

/// A solved model
#[derive(Debug)]
pub struct SolvedModel {
    highs: HighsPtr,
    linear_objective_cache: Vec<LinearObjective>,
    base_objective: Option<BaseObjective>,
}

/// The kind of values a variable (column) may take.
///
/// For [`SemiContinuous`](Integrality::SemiContinuous) and
/// [`SemiInteger`](Integrality::SemiInteger) variables, the value is either `0`
/// or lies within the column's `[lower, upper]` bounds.
#[derive(Clone, Copy, Eq, PartialEq, Hash, Debug, Default)]
pub enum Integrality {
    /// Any real value within the column bounds.
    #[default]
    Continuous,
    /// Any integer value within the column bounds.
    Integer,
    /// Either `0` or any real value within the column bounds.
    SemiContinuous,
    /// Either `0` or any integer value within the column bounds.
    SemiInteger,
}

impl Integrality {
    fn as_raw(self) -> HighsInt {
        match self {
            Integrality::Continuous => VAR_TYPE_CONTINUOUS,
            Integrality::Integer => VAR_TYPE_INTEGER,
            Integrality::SemiContinuous => VAR_TYPE_SEMI_CONTINUOUS,
            Integrality::SemiInteger => VAR_TYPE_SEMI_INTEGER,
        }
    }
}

impl From<bool> for Integrality {
    /// `true` maps to [`Integrality::Integer`] and `false` to
    /// [`Integrality::Continuous`].
    fn from(is_integer: bool) -> Self {
        if is_integer {
            Integrality::Integer
        } else {
            Integrality::Continuous
        }
    }
}

/// Whether to maximize or minimize the objective function
#[repr(C)]
#[derive(Clone, Copy, Eq, PartialEq, Debug)]
pub enum Sense {
    /// max
    Maximise = OBJECTIVE_SENSE_MAXIMIZE as isize,
    /// min
    Minimise = OBJECTIVE_SENSE_MINIMIZE as isize,
}

/// Storage layout of a quadratic objective Hessian passed to
/// [`Model::pass_hessian`].
#[derive(Clone, Copy, Eq, PartialEq, Debug)]
pub enum HessianFormat {
    /// Only the lower triangle of the symmetric Hessian is stored, in
    /// compressed sparse column form. This is the usual way to give the
    /// Hessian of `0.5 x' Q x`.
    Triangular,
    /// The full square Hessian is stored in compressed sparse column form.
    Square,
}

impl HessianFormat {
    fn as_raw(self) -> HighsInt {
        match self {
            HessianFormat::Triangular => kHighsHessianFormatTriangular,
            HessianFormat::Square => kHighsHessianFormatSquare,
        }
    }
}

/// Reason a Hessian could not be uploaded by [`Model::try_pass_hessian`].
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum HessianError {
    /// The dimension of `Q` (its number of columns) does not fit in HiGHS'
    /// integer type.
    DimensionTooLarge {
        /// The dimension that was requested.
        dim: usize,
    },
    /// The number of stored nonzero coefficients does not fit in HiGHS'
    /// integer type.
    TooManyNonZeros {
        /// The number of nonzeros that was requested.
        nnz: usize,
    },
    /// A row index does not fit in HiGHS' integer type.
    IndexTooLarge {
        /// Position, among the stored coefficients, of the offending entry.
        entry: usize,
    },
    /// HiGHS rejected the Hessian and returned this status.
    Highs(HighsStatus),
}

impl std::fmt::Display for HessianError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let max = HighsInt::MAX;
        match *self {
            HessianError::DimensionTooLarge { dim } => write!(
                f,
                "the dimension of the quadratic objective matrix (Hessian Q) is too large: \
                 got {dim} but HiGHS supports at most {max}"
            ),
            HessianError::TooManyNonZeros { nnz } => write!(
                f,
                "the Hessian Q has too many nonzero coefficients: \
                 got {nnz} but HiGHS supports at most {max}"
            ),
            HessianError::IndexTooLarge { entry } => write!(
                f,
                "the row index of Hessian coefficient {entry} is too large \
                 for HiGHS' integer type (at most {max})"
            ),
            HessianError::Highs(status) => write!(f, "HiGHS rejected the Hessian: {status:?}"),
        }
    }
}

impl std::error::Error for HessianError {}

impl From<HighsStatus> for HessianError {
    fn from(status: HighsStatus) -> Self {
        HessianError::Highs(status)
    }
}

impl Model {
    /// Return pointer to underlying HiGHS model
    pub fn as_ptr(&self) -> *const c_void {
        self.highs.ptr()
    }

    /// Return mutable pointer to underlying HiGHS model
    pub fn as_mut_ptr(&mut self) -> *mut c_void {
        self.highs.mut_ptr()
    }

    /// Set the optimization sense (minimize by default)
    pub fn set_sense(&mut self, sense: Sense) {
        let ret = unsafe { Highs_changeObjectiveSense(self.highs.mut_ptr(), sense as c_int) };
        assert_eq!(ret, STATUS_OK, "changeObjectiveSense failed");
        if let Some(base) = &mut self.base_objective {
            base.sense = sense as HighsInt;
        }
    }

    /// Gets the number of columns in the model
    pub fn num_cols(&self) -> usize {
        self.highs.num_cols().expect("num cols does not fit usize")
    }

    /// Gets the number of rows in the model
    pub fn num_rows(&self) -> usize {
        self.highs.num_rows().expect("num rows does not fit usize")
    }

    /// Gets the number of non-zero coefficients in the constraint matrix
    pub fn num_nz(&self) -> usize {
        let n = unsafe { Highs_getNumNz(self.as_ptr()) };
        n.try_into().expect("num nz does not fit usize")
    }

    /// Create a Highs model to be optimized (but don't solve it yet).
    /// If the given problem is a [RowProblem], it will have to be converted to a [ColProblem] first,
    /// which takes an amount of time proportional to the size of the problem.
    /// Panics if the problem is incoherent
    pub fn new<P: Into<Problem<ColMatrix>>>(problem: P) -> Self {
        Self::try_new(problem).expect("incoherent problem")
    }

    /// Create a Highs model to be optimized (but don't solve it yet).
    /// If the given problem is a [RowProblem], it will have to be converted to a [ColProblem] first,
    /// which takes an amount of time proportional to the size of the problem.
    /// Returns an error if the problem is incoherent
    pub fn try_new<P: Into<Problem<ColMatrix>>>(problem: P) -> Result<Self, HighsStatus> {
        let mut highs = HighsPtr::default();
        highs.make_quiet();
        let mut model = Self {
            highs,
            linear_objective_cache: vec![],
            base_objective: None,
        };
        model.pass_problem(problem.into())?;
        Ok(model)
    }

    /// Replaces the model with the given problem, but keeps the HiGHS instance and its options.
    ///
    /// As with [`Model::new`], the objective sense is reset to minimisation
    /// (see [`Model::set_sense`]), and a [RowProblem] is first converted to a [ColProblem].
    ///
    /// # Panics
    ///
    /// If the problem is incoherent.
    pub fn overwrite<P: Into<Problem<ColMatrix>>>(&mut self, problem: P) {
        self.try_overwrite(problem).expect("incoherent problem")
    }

    /// Tries to replace the model with the given problem, but keeps the HiGHS instance and its options.
    ///
    /// As with [`Model::try_new`], the objective sense is reset to minimisation
    /// (see [`Model::set_sense`]), and a [RowProblem] is first converted to a [ColProblem].
    ///
    /// Returns an error if the problem is incoherent.
    /// In this case, the model is left empty (as the previous problem is cleared first).
    pub fn try_overwrite<P: Into<Problem<ColMatrix>>>(
        &mut self,
        problem: P,
    ) -> Result<(), HighsStatus> {
        let problem = problem.into();
        self.try_clear_model()?;
        if let Err(e) = self.pass_problem(problem) {
            // The variables and constraints may be there already if an objective is rejected
            self.try_clear_model()?;
            return Err(e);
        }
        Ok(())
    }

    /// Removes all variables and constraints, but keeps the HiGHS instance and its options.
    ///
    /// # Panics
    ///
    /// If HIGHS returns an error status value.
    pub fn clear_model(&mut self) {
        self.try_clear_model()
            .unwrap_or_else(|e| panic!("HiGHS error: {e:?}"))
    }

    /// Tries to remove all variables and constraints, but keeps the HiGHS instance and its options.
    ///
    /// Returns the error status value if HIGHS returned an error status.
    pub fn try_clear_model(&mut self) -> Result<(), HighsStatus> {
        self.linear_objective_cache.clear();
        self.base_objective = None;
        unsafe { highs_call!(Highs_clearModel(self.highs.mut_ptr())) }?;
        Ok(())
    }

    /// Resets the solver state (basis and solution) but keeps the problem data,
    /// so that the next solve starts from scratch.
    ///
    /// # Panics
    ///
    /// If HIGHS returns an error status value.
    pub fn clear_solver(&mut self) {
        self.try_clear_solver()
            .unwrap_or_else(|e| panic!("HiGHS error: {e:?}"))
    }

    /// Tries to reset the solver state (basis and solution) but keeps the problem data,
    /// so that the next solve starts from scratch.
    ///
    /// Returns the error status value if HIGHS returned an error status.
    pub fn try_clear_solver(&mut self) -> Result<(), HighsStatus> {
        unsafe { highs_call!(Highs_clearSolver(self.highs.mut_ptr())) }?;
        Ok(())
    }

    /// Pass the problem data to an empty model
    fn pass_problem(&mut self, problem: Problem<ColMatrix>) -> Result<(), HighsStatus> {
        log::debug!(
            "Adding a problem with {} variables and {} constraints to HiGHS",
            problem.num_cols(),
            problem.num_rows()
        );
        let offset = 0.0;
        let highs = &mut self.highs;
        unsafe {
            if let Some(integrality) = &problem.integrality {
                highs_call!(Highs_passMip(
                    highs.mut_ptr(),
                    c(problem.num_cols()),
                    c(problem.num_rows()),
                    c(problem.matrix.avalue.len()),
                    MATRIX_FORMAT_COLUMN_WISE,
                    OBJECTIVE_SENSE_MINIMIZE,
                    offset,
                    problem.colcost.as_ptr(),
                    problem.collower.as_ptr(),
                    problem.colupper.as_ptr(),
                    problem.rowlower.as_ptr(),
                    problem.rowupper.as_ptr(),
                    problem.matrix.astart.as_ptr(),
                    problem.matrix.aindex.as_ptr(),
                    problem.matrix.avalue.as_ptr(),
                    integrality.as_ptr()
                ))
            } else {
                highs_call!(Highs_passLp(
                    highs.mut_ptr(),
                    c(problem.num_cols()),
                    c(problem.num_rows()),
                    c(problem.matrix.avalue.len()),
                    MATRIX_FORMAT_COLUMN_WISE,
                    OBJECTIVE_SENSE_MINIMIZE,
                    offset,
                    problem.colcost.as_ptr(),
                    problem.collower.as_ptr(),
                    problem.colupper.as_ptr(),
                    problem.rowlower.as_ptr(),
                    problem.rowupper.as_ptr(),
                    problem.matrix.astart.as_ptr(),
                    problem.matrix.aindex.as_ptr(),
                    problem.matrix.avalue.as_ptr()
                ))
            }
        }?;
        let num_cols = problem.num_cols();
        for mut objective in problem.linear_objectives {
            objective.extend_to(num_cols);
            objective.add_to(&mut self.highs)?;
            self.linear_objective_cache.push(objective);
        }
        Ok(())
    }

    /// Prevents writing anything to the standard output or to files when solving the model
    pub fn make_quiet(&mut self) {
        self.highs.make_quiet()
    }

    /// Set a custom parameter on the model.
    /// For the list of available options and their documentation, see:
    /// <https://ergo-code.github.io/HiGHS/dev/options/definitions/>
    ///
    /// ```
    /// # use highs::ColProblem;
    /// # use highs::Sense::Maximise;
    /// let mut model = ColProblem::default().optimise(Maximise);
    /// model.set_option("presolve", "off"); // disable the presolver
    /// model.set_option("solver", "ipm"); // use the ipm solver
    /// model.set_option("time_limit", 30.0); // stop after 30 seconds
    /// model.set_option("parallel", "on"); // use multiple cores
    /// model.set_option("threads", 4); // solve on 4 threads
    /// ```
    pub fn set_option<STR: Into<Vec<u8>>, V: HighsOptionValue>(&mut self, option: STR, value: V) {
        self.try_set_option(option, value).unwrap()
    }

    /// Try to set a custom parameter on the model, returning an error if it fails.
    /// For the list of available options and their documentation, see:
    /// <https://ergo-code.github.io/HiGHS/dev/options/definitions/>
    ///
    /// It will fail if the option does not exist or the value is invalid.
    ///
    /// ```
    /// # use highs::ColProblem;
    /// # use highs::Sense::Maximise;
    /// let mut model = ColProblem::default().optimise(Maximise);
    /// assert!(model.try_set_option("presolve", "off").is_ok()); // disable the presolver
    /// assert!(model.try_set_option("made_up_option", true).is_err());
    /// ```
    pub fn try_set_option<STR: Into<Vec<u8>>, V: HighsOptionValue>(
        &mut self,
        option: STR,
        value: V,
    ) -> Result<(), TrySetOptionError> {
        self.highs.try_set_option(option, value)
    }

    /// Set the number of threads to use when solving the model.
    ///
    /// ```
    /// # use highs::ColProblem;
    /// # use highs::Sense::Maximise;
    /// # use std::num::NonZeroU32;
    /// let mut model = ColProblem::default().optimise(Maximise);
    /// model.set_threads(NonZeroU32::new(1).unwrap());
    /// ```
    pub fn set_threads(&mut self, threads: NonZeroU32) {
        self.set_option("threads", threads.get() as i32);
    }

    /// Find the optimal value for the problem, panic if the problem is incoherent
    pub fn solve(self) -> SolvedModel {
        self.try_solve().expect("HiGHS error: invalid problem")
    }

    /// Find the optimal value for the problem, return an error if the problem is incoherent
    pub fn try_solve(mut self) -> Result<SolvedModel, HighsStatus> {
        self.run()?;
        Ok(SolvedModel {
            highs: self.highs,
            linear_objective_cache: self.linear_objective_cache,
            base_objective: self.base_objective,
        })
    }

    fn run(&mut self) -> Result<(), HighsStatus> {
        if !self.linear_objective_cache.is_empty() {
            self.prepare_linear_objectives()?;
        }
        unsafe { highs_call!(Highs_run(self.highs.mut_ptr())) }?;
        Ok(())
    }

    /// Find the optimal value for the problem, keeping the model alive.
    ///
    /// Unlike [`Model::solve`], this does not consume the model: it can be modified and solved
    /// again, and HiGHS warm-starts from the previous basis.
    ///
    /// Returns the resulting model status.
    ///
    /// # Panics
    ///
    /// If HIGHS returns an error status value.
    pub fn solve_in_place(&mut self) -> HighsModelStatus {
        self.try_solve_in_place()
            .unwrap_or_else(|e| panic!("HiGHS error: {e:?}"))
    }

    /// Find the optimal value for the problem, keeping the model alive.
    ///
    /// Unlike [`Model::try_solve`], this does not consume the model: it can be modified and
    /// solved again, and HiGHS warm-starts from the previous basis.
    ///
    /// Returns the resulting model status, or the error status value if HIGHS returned an error status.
    pub fn try_solve_in_place(&mut self) -> Result<HighsModelStatus, HighsStatus> {
        self.run()?;
        Ok(self.status())
    }

    /// The model status after the last solve ([`HighsModelStatus::NotSet`] before any solve).
    pub fn status(&self) -> HighsModelStatus {
        self.highs.status()
    }

    /// The objective value after the last solve.
    ///
    /// If an error occurs (e.g. the model is infeasible) then the returned value may be zero.
    /// It is also zero when there is no current solution: before the first solve, after
    /// [`Model::clear_solver`], or after any change to the model. Check [`Model::status`] first.
    ///
    /// Always zero with several lexicographic objectives:
    /// use [`Model::linear_objective_values`] instead.
    pub fn objective_value(&self) -> f64 {
        self.highs.objective_value()
    }

    /// The value of each linear objective after the last solve,
    /// see [`SolvedModel::linear_objective_values`].
    pub fn linear_objective_values(&self) -> Option<Vec<f64>> {
        self.highs
            .linear_objective_values(&self.linear_objective_cache)
    }

    /// The solution found by the last solve.
    ///
    /// When there is no current solution (before the first solve, after [`Model::clear_solver`],
    /// or after any change to the model), every value is zero. Check [`Model::status`] first.
    pub fn get_solution(&self) -> Solution {
        self.highs.get_solution()
    }

    /// Adds a new constraint to the highs model.
    ///
    /// Returns the added row index.
    ///
    /// # Panics
    ///
    /// If HIGHS returns an error status value.
    pub fn add_row<N: Into<f64> + Copy, B: RangeBounds<N>>(
        &mut self,
        bounds: B,
        row_factors: impl IntoIterator<Item = (Col, f64)>,
    ) -> Row {
        self.try_add_row(bounds, row_factors)
            .unwrap_or_else(|e| panic!("HiGHS error: {e:?}"))
    }

    /// Tries to add a new constraint to the highs model.
    ///
    /// Returns the added row index, or the error status value if HIGHS returned an error status.
    pub fn try_add_row<N: Into<f64> + Copy, B: RangeBounds<N>>(
        &mut self,
        bounds: B,
        row_factors: impl IntoIterator<Item = (Col, f64)>,
    ) -> Result<Row, HighsStatus> {
        let (cols, factors): (Vec<_>, Vec<_>) = row_factors.into_iter().unzip();

        unsafe {
            highs_call!(Highs_addRow(
                self.highs.mut_ptr(),
                bound_value(bounds.start_bound()).unwrap_or(f64::NEG_INFINITY),
                bound_value(bounds.end_bound()).unwrap_or(f64::INFINITY),
                cols.len().try_into().unwrap(),
                cols.into_iter()
                    .map(|c| c.0.try_into().unwrap())
                    .collect::<Vec<_>>()
                    .as_ptr(),
                factors.as_ptr()
            ))
        }?;

        Ok(Row((self.highs.num_rows()? - 1) as c_int))
    }

    /// Add a linear objective to the model.
    ///
    /// Columns added later get a zero coefficient in it.
    ///
    /// The objective's weight scales its contribution to the blended objective.
    /// For example, a negative weight maximizes that objective while the model
    /// minimizes the weighted sum:
    ///
    /// ```
    /// use highs::{LinearObjective, RowProblem, Sense};
    ///
    /// let mut problem = RowProblem::new();
    /// let x = problem.add_column(0.0, 0.0..=1.0);
    /// let y = problem.add_column(0.0, 0.0..=1.0);
    /// problem.add_row(1.0.., [(x, 1.0), (y, 1.0)]);
    ///
    /// let mut model = problem.optimise(Sense::Minimise);
    /// let mut maximize_x = LinearObjective::new(vec![1.0, 0.0]);
    /// maximize_x.weight = -2.0;
    /// model.try_add_linear_objective(maximize_x).unwrap();
    /// model
    ///     .try_add_linear_objective(LinearObjective::new(vec![0.0, 1.0]))
    ///     .unwrap();
    /// model.set_option("blend_multi_objectives", true);
    ///
    /// let solved = model.solve();
    /// assert_eq!(solved.get_solution().columns(), &[1.0, 0.0]);
    /// ```
    pub fn try_add_linear_objective(
        &mut self,
        objective: LinearObjective,
    ) -> Result<(), LinearObjectiveError> {
        objective.validate(self.num_cols())?;
        objective
            .add_to(&mut self.highs)
            .map_err(LinearObjectiveError::Highs)?;
        self.linear_objective_cache.push(objective);

        Ok(())
    }

    /// Same as [`Model::try_add_linear_objective`], but panics on error.
    pub fn add_linear_objective(&mut self, objective: LinearObjective) {
        self.try_add_linear_objective(objective)
            .unwrap_or_else(|e| panic!("{e}"))
    }

    /// Removes all linear objectives and restores the column costs and sense of the model.
    ///
    /// # Panics
    ///
    /// If HIGHS returns an error status value.
    pub fn clear_linear_objectives(&mut self) {
        self.try_clear_linear_objectives()
            .unwrap_or_else(|e| panic!("HiGHS error: {e:?}"))
    }

    /// Tries to remove all linear objectives and restore the column costs and sense of the model.
    ///
    /// Returns the error status value if HIGHS returned an error status.
    pub fn try_clear_linear_objectives(&mut self) -> Result<(), HighsStatus> {
        unsafe { highs_call!(Highs_clearLinearObjectives(self.highs.mut_ptr())) }?;
        self.linear_objective_cache.clear();
        if let Some(base) = self.base_objective.take() {
            let highs = self.highs.mut_ptr();
            unsafe {
                highs_call!(Highs_changeObjectiveSense(highs, base.sense))?;
                highs_call!(Highs_changeObjectiveOffset(highs, base.offset))?;
                if !base.costs.is_empty() {
                    highs_call!(Highs_changeColsCostByRange(
                        highs,
                        0,
                        c(base.costs.len() - 1),
                        base.costs.as_ptr()
                    ))?;
                }
            }
        }

        Ok(())
    }

    /// To be called before solving a model with linear objectives
    fn prepare_linear_objectives(&mut self) -> Result<(), HighsStatus> {
        let mut blend: HighsInt = 0;
        unsafe {
            highs_call!(Highs_getBoolOptionValue(
                self.as_ptr(),
                c"blend_multi_objectives".as_ptr(),
                &mut blend
            ))
        }?;

        if blend == 0 && self.linear_objective_cache.iter().any(|o| o.weight == 0.) {
            log::error!("lexicographic optimization requires non-zero objective weights");
            return Err(HighsStatus::Error);
        }

        let num_cols = self.highs.num_cols()?;
        if self
            .linear_objective_cache
            .iter()
            .any(|o| o.coefficients.len() < num_cols)
        {
            let mut objectives = self.linear_objective_cache.clone();
            unsafe { highs_call!(Highs_clearLinearObjectives(self.highs.mut_ptr())) }?;
            for objective in &mut objectives {
                objective.extend_to(num_cols);
                objective.add_to(&mut self.highs)?;
            }
            self.linear_objective_cache = objectives;
        }

        self.save_base_objective()
    }

    /// Save the parts of the base objective that are only in HiGHS
    fn save_base_objective(&mut self) -> Result<(), HighsStatus> {
        let num_cols = self.highs.num_cols()?;
        let mut base = match self.base_objective.take() {
            Some(base) => base,
            None => {
                let (mut sense, mut offset) = (0, 0.);
                unsafe {
                    highs_call!(Highs_getObjectiveSense(self.as_ptr(), &mut sense))?;
                    highs_call!(Highs_getObjectiveOffset(self.as_ptr(), &mut offset))?;
                }
                BaseObjective {
                    costs: vec![],
                    sense,
                    offset,
                }
            }
        };

        let num_saved = base.costs.len();
        if num_saved < num_cols {
            base.costs.resize(num_cols, 0.);
            let (mut num_col, mut num_nz) = (0, 0);
            unsafe {
                highs_call!(Highs_getColsByRange(
                    self.as_ptr(),
                    c(num_saved),
                    c(num_cols - 1),
                    &mut num_col,
                    base.costs[num_saved..].as_mut_ptr(),
                    null_mut(),
                    null_mut(),
                    &mut num_nz,
                    null_mut(),
                    null_mut(),
                    null_mut()
                ))
            }?;
        }

        self.base_objective = Some(base);
        Ok(())
    }

    /// Adds a new variable to the highs model.
    ///
    /// Returns the added column index.
    ///
    /// # Panics
    ///
    /// If HIGHS returns an error status value.
    pub fn add_col<N: Into<f64> + Copy, B: RangeBounds<N>>(
        &mut self,
        col_factor: f64,
        bounds: B,
        row_factors: impl IntoIterator<Item = (Row, f64)>,
    ) -> Col {
        self.try_add_column_with_integrality(col_factor, bounds, row_factors, false)
            .unwrap_or_else(|e| panic!("HiGHS error: {e:?}"))
    }

    /// Tries to add a new variable to the highs model.
    ///
    /// Returns the added column index, or the error status value if HIGHS returned an error status.
    pub fn try_add_column<N: Into<f64> + Copy, B: RangeBounds<N>>(
        &mut self,
        col_factor: f64,
        bounds: B,
        row_factors: impl IntoIterator<Item = (Row, f64)>,
    ) -> Result<Col, HighsStatus> {
        self.try_add_column_with_integrality(col_factor, bounds, row_factors, false)
    }

    /// Same as [`Model::add_column`], but adds an _integer_ column
    pub fn add_integer_column<N: Into<f64> + Copy, B: RangeBounds<N>>(
        &mut self,
        col_factor: f64,
        bounds: B,
        row_factors: impl IntoIterator<Item = (Row, f64)>,
    ) -> Col {
        self.try_add_column_with_integrality(col_factor, bounds, row_factors, true)
            .unwrap_or_else(|e| panic!("HiGHS error: {e:?}"))
    }

    /// Same as [`Model::add_column`], but adds an _integer_ column
    pub fn try_add_integer_column<N: Into<f64> + Copy, B: RangeBounds<N>>(
        &mut self,
        col_factor: f64,
        bounds: B,
        row_factors: impl IntoIterator<Item = (Row, f64)>,
    ) -> Result<Col, HighsStatus> {
        self.try_add_column_with_integrality(col_factor, bounds, row_factors, true)
    }

    /// Same as [`Model::add_column`], but lets you define whether the new variable should be
    /// integral or continuous.
    #[inline]
    pub fn add_column_with_integrality<N: Into<f64> + Copy, B: RangeBounds<N>>(
        &mut self,
        col_factor: f64,
        bounds: B,
        row_factors: impl IntoIterator<Item = (Row, f64)>,
        is_integer: bool,
    ) -> Col {
        self.try_add_column_with_integrality(col_factor, bounds, row_factors, is_integer)
            .unwrap_or_else(|e| panic!("HiGHS error: {e:?}"))
    }

    /// Same as [`Model::try_add_column`] but lets you define whether the new variable should be
    /// integral or continuous.
    pub fn try_add_column_with_integrality<N, B>(
        &mut self,
        col_factor: f64,
        bounds: B,
        row_factors: impl IntoIterator<Item = (Row, f64)>,
        is_integer: bool,
    ) -> Result<Col, HighsStatus>
    where
        N: Into<f64> + Copy,
        B: RangeBounds<N>,
    {
        self.try_add_column_with_integrality_kind(
            col_factor,
            bounds,
            row_factors,
            is_integer.into(),
        )
    }

    /// Same as [`Model::try_add_column`] but lets you set the column's
    /// [`Integrality`] (continuous, integer, semicontinuous, or semi-integer).
    pub fn try_add_column_with_integrality_kind<N, B>(
        &mut self,
        col_factor: f64,
        bounds: B,
        row_factors: impl IntoIterator<Item = (Row, f64)>,
        integrality: Integrality,
    ) -> Result<Col, HighsStatus>
    where
        N: Into<f64> + Copy,
        B: RangeBounds<N>,
    {
        let (rows, factors): (Vec<_>, Vec<_>) = row_factors.into_iter().unzip();
        unsafe {
            highs_call!(Highs_addCol(
                self.highs.mut_ptr(),
                col_factor,
                bound_value(bounds.start_bound()).unwrap_or(f64::NEG_INFINITY),
                bound_value(bounds.end_bound()).unwrap_or(f64::INFINITY),
                rows.len().try_into().unwrap(),
                rows.into_iter().map(|r| r.0).collect::<Vec<_>>().as_ptr(),
                factors.as_ptr()
            ))?;
        }
        let raw = integrality.as_raw();
        if raw != VAR_TYPE_CONTINUOUS {
            unsafe {
                highs_call!(Highs_changeColIntegrality(
                    self.highs.mut_ptr(),
                    (self.highs.num_cols()? - 1).try_into().unwrap(),
                    raw
                ))?;
            }
        }

        Ok(Col(self.highs.num_cols()? - 1))
    }

    /// Same as [`Model::add_column`] but lets you set the column's
    /// [`Integrality`] (continuous, integer, semicontinuous, or semi-integer).
    ///
    /// # Panics
    ///
    /// If HiGHS returns an error status value.
    #[inline]
    pub fn add_column_with_integrality_kind<N: Into<f64> + Copy, B: RangeBounds<N>>(
        &mut self,
        col_factor: f64,
        bounds: B,
        row_factors: impl IntoIterator<Item = (Row, f64)>,
        integrality: Integrality,
    ) -> Col {
        self.try_add_column_with_integrality_kind(col_factor, bounds, row_factors, integrality)
            .unwrap_or_else(|e| panic!("HiGHS error: {e:?}"))
    }

    /// Add a semicontinuous variable: its value is `0` or within `bounds`.
    ///
    /// # Panics
    ///
    /// If HiGHS returns an error status value.
    pub fn add_semi_continuous_column<N: Into<f64> + Copy, B: RangeBounds<N>>(
        &mut self,
        col_factor: f64,
        bounds: B,
        row_factors: impl IntoIterator<Item = (Row, f64)>,
    ) -> Col {
        self.try_add_semi_continuous_column(col_factor, bounds, row_factors)
            .unwrap_or_else(|e| panic!("HiGHS error: {e:?}"))
    }

    /// Add a semicontinuous variable: its value is `0` or within `bounds`.
    pub fn try_add_semi_continuous_column<N: Into<f64> + Copy, B: RangeBounds<N>>(
        &mut self,
        col_factor: f64,
        bounds: B,
        row_factors: impl IntoIterator<Item = (Row, f64)>,
    ) -> Result<Col, HighsStatus> {
        self.try_add_column_with_integrality_kind(
            col_factor,
            bounds,
            row_factors,
            Integrality::SemiContinuous,
        )
    }

    /// Add a semi-integer variable: its value is `0` or an integer within `bounds`.
    ///
    /// # Panics
    ///
    /// If HiGHS returns an error status value.
    pub fn add_semi_integer_column<N: Into<f64> + Copy, B: RangeBounds<N>>(
        &mut self,
        col_factor: f64,
        bounds: B,
        row_factors: impl IntoIterator<Item = (Row, f64)>,
    ) -> Col {
        self.try_add_semi_integer_column(col_factor, bounds, row_factors)
            .unwrap_or_else(|e| panic!("HiGHS error: {e:?}"))
    }

    /// Add a semi-integer variable: its value is `0` or an integer within `bounds`.
    pub fn try_add_semi_integer_column<N: Into<f64> + Copy, B: RangeBounds<N>>(
        &mut self,
        col_factor: f64,
        bounds: B,
        row_factors: impl IntoIterator<Item = (Row, f64)>,
    ) -> Result<Col, HighsStatus> {
        self.try_add_column_with_integrality_kind(
            col_factor,
            bounds,
            row_factors,
            Integrality::SemiInteger,
        )
    }

    /// Adds several constraints to the model at once.
    ///
    /// Each item of `rows` holds the bounds of a new row, as in [`Model::add_row`],
    /// and its `(column, coefficient)` pairs.
    /// Rows with different kinds of bounds can be mixed with `(Bound, Bound)` pairs,
    /// e.g. `(Bound::Unbounded, Bound::Included(1.))` for `<= 1`.
    ///
    /// The new rows are numbered in order, from the [`Model::num_rows`] before the call.
    ///
    /// # Panics
    ///
    /// If HIGHS returns an error status value.
    pub fn add_rows<N, B, R>(&mut self, rows: impl IntoIterator<Item = (B, R)>)
    where
        N: Into<f64> + Copy,
        B: RangeBounds<N>,
        R: IntoIterator<Item = (Col, f64)>,
    {
        self.try_add_rows(rows)
            .unwrap_or_else(|e| panic!("HiGHS error: {e:?}"))
    }

    /// Tries to add several constraints to the model at once.
    ///
    /// Each item of `rows` holds the bounds of a new row, as in [`Model::add_row`],
    /// and its `(column, coefficient)` pairs.
    /// Rows with different kinds of bounds can be mixed with `(Bound, Bound)` pairs,
    /// e.g. `(Bound::Unbounded, Bound::Included(1.))` for `<= 1`.
    ///
    /// The new rows are numbered in order, from the [`Model::num_rows`] before the call.
    ///
    /// Returns the error status value if HIGHS returned an error status.
    pub fn try_add_rows<N, B, R>(
        &mut self,
        rows: impl IntoIterator<Item = (B, R)>,
    ) -> Result<(), HighsStatus>
    where
        N: Into<f64> + Copy,
        B: RangeBounds<N>,
        R: IntoIterator<Item = (Col, f64)>,
    {
        let mut lower = Vec::new();
        let mut upper = Vec::new();
        let mut starts = Vec::new();
        let mut index = Vec::new();
        let mut value = Vec::new();
        for (bounds, row) in rows {
            lower.push(bound_value(bounds.start_bound()).unwrap_or(f64::NEG_INFINITY));
            upper.push(bound_value(bounds.end_bound()).unwrap_or(f64::INFINITY));
            starts.push(c(index.len()));
            for (col, factor) in row {
                index.push(c(col.index()));
                value.push(factor);
            }
        }
        unsafe {
            highs_call!(Highs_addRows(
                self.highs.mut_ptr(),
                c(lower.len()),
                lower.as_ptr(),
                upper.as_ptr(),
                c(value.len()),
                starts.as_ptr(),
                index.as_ptr(),
                value.as_ptr()
            ))
        }?;
        Ok(())
    }

    /// Adds several continuous variables to the model at once, with a zero cost
    /// and no coefficient in the existing constraints.
    ///
    /// Each item of `bounds` holds the bounds of a new column, as in [`Model::add_col`].
    ///
    /// The new columns are numbered in order, from the [`Model::num_cols`] before the call.
    ///
    /// # Panics
    ///
    /// If HIGHS returns an error status value.
    pub fn add_columns<N, B>(&mut self, bounds: impl IntoIterator<Item = B>)
    where
        N: Into<f64> + Copy,
        B: RangeBounds<N>,
    {
        self.try_add_columns(bounds)
            .unwrap_or_else(|e| panic!("HiGHS error: {e:?}"))
    }

    /// Tries to add several continuous variables to the model at once, with a zero cost
    /// and no coefficient in the existing constraints.
    ///
    /// Each item of `bounds` holds the bounds of a new column, as in [`Model::add_col`].
    ///
    /// The new columns are numbered in order, from the [`Model::num_cols`] before the call.
    ///
    /// Returns the error status value if HIGHS returned an error status.
    pub fn try_add_columns<N, B>(
        &mut self,
        bounds: impl IntoIterator<Item = B>,
    ) -> Result<(), HighsStatus>
    where
        N: Into<f64> + Copy,
        B: RangeBounds<N>,
    {
        let (lower, upper): (Vec<f64>, Vec<f64>) = bounds
            .into_iter()
            .map(|bounds| {
                (
                    bound_value(bounds.start_bound()).unwrap_or(f64::NEG_INFINITY),
                    bound_value(bounds.end_bound()).unwrap_or(f64::INFINITY),
                )
            })
            .unzip();
        unsafe {
            highs_call!(Highs_addVars(
                self.highs.mut_ptr(),
                c(lower.len()),
                lower.as_ptr(),
                upper.as_ptr()
            ))
        }?;
        Ok(())
    }

    /// Updates the cost of a column
    pub fn change_column_cost(&mut self, col: Col, cost: f64) {
        unsafe {
            highs_call!(Highs_changeColCost(
                self.highs.mut_ptr(),
                col.index() as c_int,
                cost
            ))
            .unwrap_or_else(|e| panic!("HiGHS error: {e:?}"));
        }
        if let Some(saved) = self.saved_cost_mut(col) {
            *saved = cost;
        }
    }

    fn saved_cost_mut(&mut self, col: Col) -> Option<&mut f64> {
        self.base_objective.as_mut()?.costs.get_mut(col.index())
    }

    /// Updates the bounds of a column
    pub fn change_column_bounds<N: Into<f64> + Copy, B: RangeBounds<N>>(
        &mut self,
        col: Col,
        bounds: B,
    ) {
        let low = bound_value(bounds.start_bound()).unwrap_or(f64::NEG_INFINITY);
        let high = bound_value(bounds.end_bound()).unwrap_or(f64::INFINITY);
        unsafe {
            highs_call!(Highs_changeColBounds(
                self.highs.mut_ptr(),
                col.index() as c_int,
                low,
                high
            ))
            .unwrap_or_else(|e| panic!("HiGHS error: {e:?}"));
        }
    }

    /// The current bounds `(lower, upper)` of a column.
    ///
    /// # Panics
    ///
    /// If the column does not exist.
    pub fn get_column_bounds(&self, col: Col) -> (f64, f64) {
        let (_, lower, upper) = self.column_data(col);
        (lower, upper)
    }

    /// The current objective coefficient of a column.
    ///
    /// # Panics
    ///
    /// If the column does not exist.
    pub fn get_column_cost(&self, col: Col) -> f64 {
        let saved = self.base_objective.as_ref();
        match saved.and_then(|base| base.costs.get(col.index())) {
            Some(&cost) => cost,
            None => self.column_data(col).0,
        }
    }

    /// `(cost, lower, upper)` of a column
    fn column_data(&self, col: Col) -> (f64, f64, f64) {
        let index = c(col.index());
        let mut num_col: HighsInt = 0;
        let mut num_nz: HighsInt = 0;
        let (mut cost, mut lower, mut upper) = (0., 0., 0.);
        unsafe {
            highs_call!(Highs_getColsByRange(
                self.as_ptr(),
                index,
                index,
                &mut num_col,
                &mut cost,
                &mut lower,
                &mut upper,
                &mut num_nz,
                null_mut(),
                null_mut(),
                null_mut()
            ))
        }
        .unwrap_or_else(|e| panic!("HiGHS error: {e:?}"));
        (cost, lower, upper)
    }

    /// Hot-starts at the initial guess. See HIGHS documentation for further details.
    ///
    /// # Panics
    ///
    /// If HIGHS returns an error status value.
    ///
    /// If the data passed in do not have the correct lengths.
    /// `cols` and `col_duals` should have the lengths of `num_cols`.
    /// `rows` and `row_duals` should have the lengths of `num_rows`.
    pub fn set_solution(
        &mut self,
        cols: Option<&[f64]>,
        rows: Option<&[f64]>,
        col_duals: Option<&[f64]>,
        row_duals: Option<&[f64]>,
    ) {
        self.try_set_solution(cols, rows, col_duals, row_duals)
            .unwrap_or_else(|e| panic!("HiGHS error: {e:?}"))
    }

    /// Tries to hot-start using an initial guess by passing the column and row primal and dual solution values.
    /// See highs_c_api.h for further details.
    ///
    /// If the data passed in do not have the correct lengths, an `Err` is returned.
    /// `cols` and `col_duals` should have the lengths of `num_cols`.
    /// `rows` and `row_duals` should have the lengths of `num_rows`.
    pub fn try_set_solution(
        &mut self,
        cols: Option<&[f64]>,
        rows: Option<&[f64]>,
        col_duals: Option<&[f64]>,
        row_duals: Option<&[f64]>,
    ) -> Result<(), HighsStatus> {
        let num_cols = self.highs.num_cols()?;
        let num_rows = self.highs.num_rows()?;
        if let Some(cols) = cols {
            if cols.len() != num_cols {
                return Err(HighsStatus::Error);
            }
        }
        if let Some(rows) = rows {
            if rows.len() != num_rows {
                return Err(HighsStatus::Error);
            }
        }
        if let Some(col_duals) = col_duals {
            if col_duals.len() != num_cols {
                return Err(HighsStatus::Error);
            }
        }
        if let Some(row_duals) = row_duals {
            if row_duals.len() != num_rows {
                return Err(HighsStatus::Error);
            }
        }
        unsafe {
            highs_call!(Highs_setSolution(
                self.highs.mut_ptr(),
                cols.map(|x| { x.as_ptr() }).unwrap_or(null()),
                rows.map(|x| { x.as_ptr() }).unwrap_or(null()),
                col_duals.map(|x| { x.as_ptr() }).unwrap_or(null()),
                row_duals.map(|x| { x.as_ptr() }).unwrap_or(null())
            ))
        }?;
        Ok(())
    }

    /// Upload a quadratic objective Hessian `Q`, turning the model into a QP
    /// with objective `c'x + 0.5 x' Q x` (where `c` is the linear objective
    /// already set on the columns).
    ///
    /// `Q` is provided column by column: `columns` yields one item per column
    /// of `Q` and each column yields its stored `(row index, coefficient)` pairs.
    /// For [`HessianFormat::Triangular`] store only the lower triangle.
    /// For [`HessianFormat::Square`] store the full matrix.
    /// Both levels can be anything iterable and the indices may be any integer type
    /// that converts to HiGHS' integer type.
    ///
    /// HiGHS solves **convex** QPs only: `Q` should be positive semidefinite.
    /// HiGHS does not check this:
    /// on an indefinite `Q` it may return a wrong or
    /// non-optimal solution.
    /// HiGHS, however, does test for negative diagonal values.
    /// Verify convexity yourself if `Q` is not PSD by construction.
    ///
    /// # Panics
    ///
    /// If HiGHS returns an error status value, or an index/size does not fit in
    /// HiGHS' integer type. Use [`Model::try_pass_hessian`] to handle these as
    /// a [`HessianError`] instead.
    pub fn pass_hessian<C, E, I>(&mut self, format: HessianFormat, columns: C)
    where
        C: IntoIterator<Item = E>,
        E: IntoIterator<Item = (I, f64)>,
        I: TryInto<HighsInt>,
    {
        self.try_pass_hessian(format, columns)
            .unwrap_or_else(|e| panic!("pass_hessian failed: {e}"))
    }

    /// Same as [`Model::pass_hessian`], but returns a [`HessianError`] instead
    /// of panicking. An empty Hessian (no coefficients) is a no-op and leaves
    /// the model linear.
    ///
    /// ```
    /// use highs::{RowProblem, Sense, HessianFormat, HighsModelStatus};
    /// // min x^2 + y^2  s.t.  x + y = 1,  x, y in [-10, 10]
    /// let mut pb = RowProblem::new();
    /// let x = pb.add_column(0.0, -10.0..=10.0);
    /// let y = pb.add_column(0.0, -10.0..=10.0);
    /// pb.add_row(1.0..=1.0, [(x, 1.0), (y, 1.0)]);
    /// let mut model = pb.optimise(Sense::Minimise);
    /// // Q = diag(2, 2): one column per variable, each with its diagonal entry.
    /// model
    ///     .try_pass_hessian(HessianFormat::Triangular, [[(0, 2.0)], [(1, 2.0)]])
    ///     .unwrap();
    /// let solved = model.solve();
    /// assert_eq!(solved.status(), HighsModelStatus::Optimal);
    /// let cols = solved.get_solution().columns().to_vec();
    /// assert!((cols[0] - 0.5).abs() < 1e-6);
    /// assert!((cols[1] - 0.5).abs() < 1e-6);
    /// ```
    pub fn try_pass_hessian<C, E, I>(
        &mut self,
        format: HessianFormat,
        columns: C,
    ) -> Result<(), HessianError>
    where
        C: IntoIterator<Item = E>,
        E: IntoIterator<Item = (I, f64)>,
        I: TryInto<HighsInt>,
    {
        // Build the compressed-sparse-column arrays from the per-column
        // iterators.
        let mut start: Vec<HighsInt> = Vec::new();
        let mut index: Vec<HighsInt> = Vec::new();
        let mut value: Vec<f64> = Vec::new();
        for column in columns {
            let offset = index.len();
            start.push(
                offset
                    .try_into()
                    .map_err(|_| HessianError::TooManyNonZeros { nnz: offset })?,
            );
            for (i, v) in column {
                let i: HighsInt = i
                    .try_into()
                    .map_err(|_| HessianError::IndexTooLarge { entry: index.len() })?;
                index.push(i);
                value.push(v);
            }
        }
        if value.is_empty() {
            return Ok(());
        }
        let dim: HighsInt = start
            .len()
            .try_into()
            .map_err(|_| HessianError::DimensionTooLarge { dim: start.len() })?;
        let nnz: HighsInt = value
            .len()
            .try_into()
            .map_err(|_| HessianError::TooManyNonZeros { nnz: value.len() })?;
        unsafe {
            highs_call!(Highs_passHessian(
                self.highs.mut_ptr(),
                dim,
                nnz,
                format.as_raw(),
                start.as_ptr(),
                index.as_ptr(),
                value.as_ptr()
            ))
        }
        .map(|_| ())
        .map_err(HessianError::from)
    }
}

impl From<SolvedModel> for Model {
    fn from(solved: SolvedModel) -> Self {
        Self {
            highs: solved.highs,
            linear_objective_cache: solved.linear_objective_cache,
            base_objective: solved.base_objective,
        }
    }
}

/// Cloning a model copies its problem data (variables, constraints, integrality, Hessian,
/// linear objectives, objective sense and offset) and, when it has a valid basis, that basis,
/// so that solving the clone warm-starts from it.
/// A model modified since its last solve has no valid basis.
///
/// Solver options (including `blend_multi_objectives`) are **not** copied:
/// set them again on the clone.
impl Clone for Model {
    fn clone(&self) -> Self {
        let num_col = self.num_cols();
        let num_row = self.num_rows();
        let num_nz: usize = unsafe { Highs_getNumNz(self.as_ptr()) }
            .try_into()
            .expect("num nz does not fit usize");
        let q_num_nz: usize = unsafe { Highs_getHessianNumNz(self.as_ptr()) }
            .try_into()
            .expect("hessian num nz does not fit usize");

        let (mut out_num_col, mut out_num_row, mut out_num_nz, mut out_q_num_nz) = (0, 0, 0, 0);
        let mut sense: HighsInt = 0;
        let mut offset = 0.;
        let mut col_cost = vec![0.; num_col];
        let mut col_lower = vec![0.; num_col];
        let mut col_upper = vec![0.; num_col];
        let mut row_lower = vec![0.; num_row];
        let mut row_upper = vec![0.; num_row];
        let mut a_start: Vec<HighsInt> = vec![0; num_col];
        let mut a_index: Vec<HighsInt> = vec![0; num_nz];
        let mut a_value = vec![0.; num_nz];
        let mut q_start: Vec<HighsInt> = vec![0; num_col];
        let mut q_index: Vec<HighsInt> = vec![0; q_num_nz];
        let mut q_value = vec![0.; q_num_nz];
        // left untouched by HiGHS when the model has no integrality information
        let mut integrality = vec![VAR_TYPE_CONTINUOUS; num_col];
        unsafe {
            highs_call!(Highs_getModel(
                self.as_ptr(),
                MATRIX_FORMAT_COLUMN_WISE,
                kHighsHessianFormatTriangular,
                &mut out_num_col,
                &mut out_num_row,
                &mut out_num_nz,
                &mut out_q_num_nz,
                &mut sense,
                &mut offset,
                col_cost.as_mut_ptr(),
                col_lower.as_mut_ptr(),
                col_upper.as_mut_ptr(),
                row_lower.as_mut_ptr(),
                row_upper.as_mut_ptr(),
                a_start.as_mut_ptr(),
                a_index.as_mut_ptr(),
                a_value.as_mut_ptr(),
                q_start.as_mut_ptr(),
                q_index.as_mut_ptr(),
                q_value.as_mut_ptr(),
                integrality.as_mut_ptr()
            ))
        }
        .expect("Highs_getModel failed");
        if let Some(base) = &self.base_objective {
            sense = base.sense;
            offset = base.offset;
            col_cost[..base.costs.len()].copy_from_slice(&base.costs);
        }

        let mut highs = HighsPtr::default();
        highs.make_quiet();
        let is_mip = integrality.iter().any(|&i| i != VAR_TYPE_CONTINUOUS);
        unsafe {
            highs_call!(Highs_passModel(
                highs.mut_ptr(),
                out_num_col,
                out_num_row,
                out_num_nz,
                0,
                MATRIX_FORMAT_COLUMN_WISE,
                kHighsHessianFormatTriangular,
                sense,
                offset,
                col_cost.as_ptr(),
                col_lower.as_ptr(),
                col_upper.as_ptr(),
                row_lower.as_ptr(),
                row_upper.as_ptr(),
                a_start.as_ptr(),
                a_index.as_ptr(),
                a_value.as_ptr(),
                null(),
                null(),
                null(),
                if is_mip { integrality.as_ptr() } else { null() }
            ))
        }
        .expect("Highs_passModel failed");

        // Before the Hessian HiGHS refuses to add a linear objective to a QP,
        // but accepts a Hessian on a model with linear objectives.
        let mut linear_objective_cache = self.linear_objective_cache.clone();
        for objective in &mut linear_objective_cache {
            objective.extend_to(num_col);
            objective
                .add_to(&mut highs)
                .expect("Highs_addLinearObjective failed");
        }

        if out_q_num_nz > 0 {
            unsafe {
                highs_call!(Highs_passHessian(
                    highs.mut_ptr(),
                    out_num_col,
                    out_q_num_nz,
                    kHighsHessianFormatTriangular,
                    q_start.as_ptr(),
                    q_index.as_ptr(),
                    q_value.as_ptr()
                ))
            }
            .expect("Highs_passHessian failed");
        }

        // An invalid basis (e.g. after a modification of the model) is not worth copying
        let mut validity = kHighsBasisValidityInvalid;
        let status = unsafe {
            Highs_getIntInfoValue(self.as_ptr(), c"basis_validity".as_ptr(), &mut validity)
        };
        if status == STATUS_OK && validity == kHighsBasisValidityValid {
            let mut col_status: Vec<HighsInt> = vec![0; num_col];
            let mut row_status: Vec<HighsInt> = vec![0; num_row];
            unsafe {
                Highs_getBasis(
                    self.as_ptr(),
                    col_status.as_mut_ptr(),
                    row_status.as_mut_ptr(),
                );
                // An inconsistent basis is rejected by HiGHS: the clone then starts from scratch.
                Highs_setBasis(highs.mut_ptr(), col_status.as_ptr(), row_status.as_ptr());
            }
        }

        Self {
            highs,
            linear_objective_cache,
            base_objective: None,
        }
    }
}

#[derive(Debug)]
struct HighsPtr(*mut c_void);

impl Drop for HighsPtr {
    fn drop(&mut self) {
        unsafe { Highs_destroy(self.0) }
    }
}

impl Default for HighsPtr {
    fn default() -> Self {
        Self(unsafe { Highs_create() })
    }
}

impl HighsPtr {
    // To be used instead of unsafe_mut_ptr wherever possible
    #[allow(dead_code)]
    const fn ptr(&self) -> *const c_void {
        self.0
    }

    // Needed until https://github.com/ERGO-Code/HiGHS/issues/479 is fixed
    unsafe fn unsafe_mut_ptr(&self) -> *mut c_void {
        self.0
    }

    fn mut_ptr(&mut self) -> *mut c_void {
        self.0
    }

    /// Prevents writing anything to the standard output when solving the model
    pub fn make_quiet(&mut self) {
        // setting log_file seems to cause a double free in Highs.
        // See https://github.com/rust-or/highs/issues/3
        // self.set_option(&b"log_file"[..], "");
        self.try_set_option(&b"output_flag"[..], false).unwrap();
        self.try_set_option(&b"log_to_console"[..], false).unwrap();
    }

    /// Set a custom parameter on the model
    pub fn try_set_option<STR: Into<Vec<u8>>, V: HighsOptionValue>(
        &mut self,
        option: STR,
        value: V,
    ) -> Result<(), TrySetOptionError> {
        let c_str = CString::new(option).map_err(|_| TrySetOptionError {})?;
        let status = unsafe { value.apply_to_highs(self.mut_ptr(), c_str.as_ptr()) };
        match try_handle_status(status, "Highs_setOptionValue") {
            Ok(_) => Ok(()),
            Err(_) => Err(TrySetOptionError {}),
        }
    }

    /// Number of variables
    fn num_cols(&self) -> Result<usize, TryFromIntError> {
        let n = unsafe { Highs_getNumCols(self.0) };
        n.try_into()
    }

    /// Number of constraints
    fn num_rows(&self) -> Result<usize, TryFromIntError> {
        let n = unsafe { Highs_getNumRows(self.0) };
        n.try_into()
    }

    fn status(&self) -> HighsModelStatus {
        let s = unsafe { Highs_getModelStatus(self.unsafe_mut_ptr()) };
        HighsModelStatus::from_raw_or_unknown(s)
    }

    fn objective_value(&self) -> f64 {
        unsafe { Highs_getObjectiveValue(self.ptr()) }
    }

    /// Evaluate linear objectives in the current solution, if it is feasible
    fn linear_objective_values(&self, objectives: &[LinearObjective]) -> Option<Vec<f64>> {
        let mut solution_status = SOLUTION_STATUS_NONE;
        let status = unsafe {
            Highs_getIntInfoValue(
                self.ptr(),
                c"primal_solution_status".as_ptr(),
                &mut solution_status,
            )
        };

        if status != STATUS_OK || solution_status != SOLUTION_STATUS_FEASIBLE {
            return None;
        }

        let solution = self.get_solution();
        let value = |objective: &LinearObjective| {
            let terms = objective.coefficients.iter().zip(solution.columns());
            objective.offset + terms.map(|(c, x)| c * x).sum::<f64>()
        };

        Some(objectives.iter().map(value).collect())
    }

    fn get_solution(&self) -> Solution {
        let cols = self.num_cols().expect("invalid number of columns");
        let rows = self.num_rows().expect("invalid number of rows");
        let mut colvalue: Vec<f64> = vec![0.; cols];
        let mut coldual: Vec<f64> = vec![0.; cols];
        let mut rowvalue: Vec<f64> = vec![0.; rows];
        let mut rowdual: Vec<f64> = vec![0.; rows];

        // Get the primal and dual solution
        unsafe {
            Highs_getSolution(
                self.unsafe_mut_ptr(),
                colvalue.as_mut_ptr(),
                coldual.as_mut_ptr(),
                rowvalue.as_mut_ptr(),
                rowdual.as_mut_ptr(),
            );
        }

        Solution {
            colvalue,
            coldual,
            rowvalue,
            rowdual,
        }
    }
}

impl SolvedModel {
    /// Return pointer to underlying HiGHS model
    pub fn as_ptr(&self) -> *const c_void {
        self.highs.ptr()
    }

    /// Return mutable pointer to underlying HiGHS model
    pub fn as_mut_ptr(&mut self) -> *mut c_void {
        self.highs.mut_ptr()
    }

    /// Get the objective value for the solution.
    ///
    /// If an error occurs (e.g. the model is infeasible) then the returned value may be zero.
    ///
    /// Always zero with several lexicographic objectives,
    /// use [`SolvedModel::linear_objective_values`] instead.
    pub fn objective_value(&self) -> f64 {
        self.highs.objective_value()
    }

    /// The value of each linear objective (with offset, without weight), in insertion order.
    ///
    /// Returns `None` if there is no feasible solution.
    pub fn linear_objective_values(&self) -> Option<Vec<f64>> {
        self.highs
            .linear_objective_values(&self.linear_objective_cache)
    }

    /// The model status of the solution. Should be Optimal if everything went well.
    pub fn status(&self) -> HighsModelStatus {
        self.highs.status()
    }

    /// The mip gap of the solution. Should be 0.0 if an optimal solution was
    /// found. Will be INFINITY if no variables have an integer constraint.
    pub fn mip_gap(&self) -> f64 {
        self.double_info_value(c"mip_gap")
            .expect("mip_gap is a known double info key")
    }

    /// The primal solution status, reflecting if a solution was found or not.
    pub fn primal_solution_status(&self) -> HighsSolutionStatus {
        let value = self
            .int_info_value(c"primal_solution_status")
            .expect("primal_solution_status is a known HighsInt info key");
        HighsSolutionStatus::try_from(value as HighsInt)
            .expect("HiGHS returned an unrecognized primal solution status")
    }

    /// Get the solution to the problem
    pub fn get_solution(&self) -> Solution {
        self.highs.get_solution()
    }

    /// Read a `HighsInt`-typed solution info value by name and widen it to
    /// `i64`.
    ///
    /// `name` must be a key that HiGHS exposes as a `HighsInt`-typed info value.
    ///
    /// # Errors
    ///
    /// Returns the failing [`HighsStatus`] when `name` is not a known
    /// `HighsInt`-typed info key.
    pub fn int_info_value(&self, name: &CStr) -> Result<i64, HighsStatus> {
        let value: &mut HighsInt = &mut -1;
        let status =
            unsafe { Highs_getIntInfoValue(self.highs.unsafe_mut_ptr(), name.as_ptr(), value) };
        try_handle_status(status, "Highs_getIntInfoValue").map(|_| i64::from(*value))
    }

    /// Read an `int64_t`-typed solution info value by name.
    ///
    /// `name` must be a key that HiGHS exposes as an `int64_t`-typed info value.
    ///
    /// # Errors
    ///
    /// Returns the failing [`HighsStatus`] when `name` is not a known
    /// `int64_t`-typed info key.
    pub fn int64_info_value(&self, name: &CStr) -> Result<i64, HighsStatus> {
        let value: &mut i64 = &mut -1;
        let status =
            unsafe { Highs_getInt64InfoValue(self.highs.unsafe_mut_ptr(), name.as_ptr(), value) };
        try_handle_status(status, "Highs_getInt64InfoValue").map(|_| *value)
    }

    /// Read a `double`-typed solution info value by name.
    ///
    /// `name` must be a key that HiGHS exposes as a `double`-typed info value.
    ///
    /// # Errors
    ///
    /// Returns the failing [`HighsStatus`] when `name` is not a known
    /// `double`-typed info key.
    pub fn double_info_value(&self, name: &CStr) -> Result<f64, HighsStatus> {
        let value: &mut f64 = &mut -1.0;
        let status =
            unsafe { Highs_getDoubleInfoValue(self.highs.unsafe_mut_ptr(), name.as_ptr(), value) };
        try_handle_status(status, "Highs_getDoubleInfoValue").map(|_| *value)
    }

    /// The number of simplex iterations performed for this solution
    /// (`0` when the interior-point method was not used).
    pub fn simplex_iteration_count(&self) -> i64 {
        self.int_info_value(c"simplex_iteration_count")
            .expect("simplex_iteration_count is a known HighsInt info key")
    }

    /// The number of interior-point (IPM) iterations performed for this solution
    /// (`0` when the interior-point method was not used).
    pub fn ipm_iteration_count(&self) -> i64 {
        self.int_info_value(c"ipm_iteration_count")
            .expect("ipm_iteration_count is a known HighsInt info key")
    }

    /// The number of QP solver iterations performed for this solution (`0` when
    /// the model was not a quadratic program).
    pub fn qp_iteration_count(&self) -> i64 {
        self.int_info_value(c"qp_iteration_count")
            .expect("qp_iteration_count is a known HighsInt info key")
    }

    /// The number of first-order (PDLP) iterations performed for this solution
    /// (`0` when the PDLP solver was not used).
    pub fn pdlp_iteration_count(&self) -> i64 {
        self.int_info_value(c"pdlp_iteration_count")
            .expect("pdlp_iteration_count is a known HighsInt info key")
    }

    /// The number of crossover iterations performed for this solution
    /// (`0` when no crossover ran).
    pub fn crossover_iteration_count(&self) -> i64 {
        self.int_info_value(c"crossover_iteration_count")
            .expect("crossover_iteration_count is a known HighsInt info key")
    }

    /// Number of variables
    pub fn num_cols(&self) -> usize {
        self.highs.num_cols().expect("invalid number of columns")
    }

    /// Number of constraints
    pub fn num_rows(&self) -> usize {
        self.highs.num_rows().expect("invalid number of rows")
    }
}

/// Concrete values of the solution
#[derive(Clone, Debug)]
pub struct Solution {
    colvalue: Vec<f64>,
    coldual: Vec<f64>,
    rowvalue: Vec<f64>,
    rowdual: Vec<f64>,
}

impl Solution {
    /// The optimal values for each variables (in the order they were added)
    pub fn columns(&self) -> &[f64] {
        &self.colvalue
    }
    /// The optimal values for each variables in the dual problem (in the order they were added)
    pub fn dual_columns(&self) -> &[f64] {
        &self.coldual
    }
    /// The value of the constraint functions
    pub fn rows(&self) -> &[f64] {
        &self.rowvalue
    }
    /// The value of the constraint functions in the dual problem
    pub fn dual_rows(&self) -> &[f64] {
        &self.rowdual
    }
}

impl Index<Col> for Solution {
    type Output = f64;
    fn index(&self, col: Col) -> &f64 {
        &self.colvalue[col.0]
    }
}

fn try_handle_status(status: c_int, msg: &str) -> Result<HighsStatus, HighsStatus> {
    let status_enum = HighsStatus::try_from(status)
        .expect("HiGHS returned an unexpected status value. Please report it as a bug to https://github.com/rust-or/highs/issues");
    match status_enum {
        status @ HighsStatus::OK => Ok(status),
        status @ HighsStatus::Warning => {
            log::warn!("HiGHS emitted a warning: {msg}");
            Ok(status)
        }
        error => Err(error),
    }
}

#[cfg(test)]
mod test {
    use super::*;

    fn test_coefs(coefs: [f64; 2]) {
        // See: https://github.com/rust-or/highs/issues/5
        let mut problem = RowProblem::new();
        // Minimize x + y subject to x ≥ 0, y ≥ 0.
        let x = problem.add_column(1., -1..);
        let y = problem.add_column(1., 0..);
        problem.add_row(..1, [x, y].iter().copied().zip(coefs)); // 1 ≥ x + c y.
        let solution = problem.optimise(Sense::Minimise).solve().get_solution();
        assert_eq!([-1., 0.], solution.columns());
    }

    #[test]
    fn test_single_zero_coef() {
        test_coefs([1.0, 0.0]);
        test_coefs([0.0, 1.0]);
    }

    #[test]
    fn test_all_zero_coefs() {
        test_coefs([0.0, 0.0])
    }

    #[test]
    fn test_no_zero_coefs() {
        test_coefs([1.0, 1.0])
    }

    #[test]
    fn test_infeasible_empty_row() {
        let mut problem = RowProblem::new();
        let row_factors: &[(Col, f64)] = &[];
        problem.add_row(2..3, row_factors);
        let _ = problem.optimise(Sense::Minimise).try_solve();
    }

    #[test]
    fn test_add_row_and_col() {
        let mut model = Model::new::<Problem<ColMatrix>>(Problem::default());
        let col = model.add_col(1., 1.0.., vec![]);
        model.add_row(..1.0, vec![(col, 1.0)]);
        let solved = model.solve();
        assert_eq!(solved.status(), HighsModelStatus::Optimal);
        let solution = solved.get_solution();
        assert_eq!(solution.columns(), vec![1.0]);

        let mut model = Model::from(solved);
        let new_col = model.add_col(1., ..1.0, vec![]);
        model.add_row(2.0.., vec![(new_col, 1.0)]);
        let solved = model.solve();
        assert_eq!(solved.status(), HighsModelStatus::Infeasible);
    }

    #[test]
    fn test_initial_solution() {
        use crate::status::HighsModelStatus::Optimal;
        use crate::{Model, RowProblem, Sense};
        let mut p = RowProblem::default();
        p.add_column(1., 0..50);
        let mut m = Model::new(p);
        m.make_quiet();
        m.set_sense(Sense::Maximise);
        m.set_option("time_limit", 0);
        m.set_solution(Some(&[50.0]), Some(&[]), Some(&[1.0]), Some(&[]));
        let solved = m.solve();
        assert_eq!(solved.status(), Optimal);
        assert_eq!(solved.get_solution().columns(), &[50.0]);
    }

    #[test]
    fn test_mip_gap() {
        use crate::status::HighsModelStatus::Optimal;
        use crate::{Model, RowProblem, Sense};
        let mut p = RowProblem::default();
        p.add_integer_column(1., 0..50);
        let mut m = Model::new(p);
        m.make_quiet();
        m.set_sense(Sense::Maximise);
        let solved = m.solve();
        println!("{:?}", solved.get_solution());
        assert_eq!(solved.status(), Optimal);
        assert_eq!(solved.mip_gap(), 0.0);
        assert_eq!(solved.get_solution().columns(), &[50.0]);
    }

    #[test]
    fn test_int64_info_value() {
        let mut problem = RowProblem::default();
        problem.add_integer_column(1., 0..50);
        let solved = problem.optimise(Sense::Maximise).solve();

        assert!(solved.int64_info_value(c"mip_node_count").is_ok());
    }

    #[test]
    fn test_inf_mip_gap() {
        use crate::status::HighsModelStatus::Optimal;
        use crate::{Model, RowProblem, Sense};
        let mut p = RowProblem::default();
        p.add_column(1., 0..50);
        let mut m = Model::new(p);
        m.make_quiet();
        m.set_sense(Sense::Maximise);
        let solved = m.solve();
        println!("{:?}", solved.get_solution());
        assert_eq!(solved.status(), Optimal);
        assert_eq!(solved.mip_gap(), f64::INFINITY);
        assert_eq!(solved.get_solution().columns(), &[50.0]);
    }

    #[test]
    fn test_objective_value() {
        use crate::status::HighsModelStatus::Optimal;
        use crate::{Model, RowProblem, Sense};
        let mut p = RowProblem::default();
        p.add_column(1., 0..50);
        let mut m = Model::new(p);
        m.make_quiet();
        m.set_sense(Sense::Maximise);
        let solved = m.solve();
        assert_eq!(solved.status(), Optimal);
        assert_eq!(solved.objective_value(), 50.0);
    }

    #[test]
    fn test_objective_value_empty_model() {
        use crate::{Model, RowProblem};
        let m = Model::new(RowProblem::default());
        let solved = m.solve();
        assert_eq!(solved.objective_value(), 0.0);
    }

    #[test]
    fn test_adding_integer_column() {
        let mut model = RowProblem::new().optimise(Sense::Minimise);
        let a = model.add_integer_column(1., 0..1, []);
        let b = model.add_integer_column(1., 0..1, []);
        model.add_row(1.5.., [(a, 1.), (b, 1.)]);
        let solved = model.solve();
        assert_eq!(solved.objective_value(), 2.0);
    }

    #[test]
    fn test_problem_change_column_cost() {
        let mut problem = RowProblem::new();
        let x = problem.add_column(1., 1..);
        let solved = problem.clone().optimise(Sense::Minimise).solve();
        assert_eq!(solved.objective_value(), 1.0);
        problem.change_column_cost(x, 2.);
        let solved = problem.optimise(Sense::Minimise).solve();
        assert_eq!(solved.objective_value(), 2.0);
    }

    #[test]
    fn test_model_change_column_cost() {
        let mut problem = RowProblem::new();
        let x = problem.add_column(1., 1..);
        let solved = problem.optimise(Sense::Minimise).solve();
        assert_eq!(solved.objective_value(), 1.0);
        let mut model: crate::Model = solved.into();
        model.change_column_cost(x, 2.);
        let solved = model.solve();
        assert_eq!(solved.objective_value(), 2.0);
    }

    #[test]
    fn test_num_cols_and_rows() {
        let mut problem = RowProblem::new();
        let x = problem.add_column(1., -1..);
        let y = problem.add_column(1., 0..);
        problem.add_row(..1, [(x, 1.), (y, 1.)]);
        let model = problem.optimise(Sense::Minimise);
        assert_eq!(model.num_cols(), 2);
        assert_eq!(model.num_rows(), 1);
    }

    #[test]
    fn test_problem_change_column_bounds() {
        let mut problem = RowProblem::new();
        let x = problem.add_column(1., 0..);
        let solved = problem.clone().optimise(Sense::Minimise).solve();
        assert_eq!(solved.objective_value(), 0.0);
        problem.change_column_bounds(x, 1..);
        let solved = problem.optimise(Sense::Minimise).solve();
        assert_eq!(solved.objective_value(), 1.0);
    }

    #[test]
    fn test_model_change_column_bounds() {
        let mut problem = RowProblem::new();
        let x = problem.add_column(1., 0..);
        let solved = problem.optimise(Sense::Minimise).solve();
        assert_eq!(solved.objective_value(), 0.0);
        let mut model: crate::Model = solved.into();
        model.change_column_bounds(x, 1..);
        let solved = model.solve();
        assert_eq!(solved.objective_value(), 1.0);
    }

    // Only the feature-on direction: highs-sys <= 1.16.1 builds without HiPO can still load
    // a system libhighs_extras at runtime and accept "hipo".
    #[cfg(feature = "hipo")]
    #[test]
    fn test_hipo_solver() {
        // max 2x + 3y  s.t.  y <= 6,  10 <= x + 2y <= 14,  8 <= 2x + y,  0 <= x <= 3,  1 <= y
        let mut pb = RowProblem::new();
        let x = pb.add_column(2., 0..=3);
        let y = pb.add_column(3., 1..);
        pb.add_row(..=6, [(y, 1.)]);
        pb.add_row(10..=14, [(x, 1.), (y, 2.)]);
        pb.add_row(8.., [(x, 2.), (y, 1.)]);
        let mut model = pb.optimise(Sense::Maximise);
        model.make_quiet();
        assert!(model.try_set_option("solver", "hipo").is_ok());
        // Presolve could solve this small LP without calling HiPO.
        model.set_option("presolve", "off");
        let solved = model.solve();
        assert_eq!(solved.status(), HighsModelStatus::Optimal);
        assert!((solved.objective_value() - 22.5).abs() < 1e-6);
    }

    #[test]
    fn test_set_threads() {
        // Verify that the option is accepted by the solver by reading it back
        // via the raw C API after setting it.
        use std::num::NonZeroU32;
        let mut model = Model::new(RowProblem::default());
        model.set_threads(NonZeroU32::new(2).unwrap());
        let mut value: i32 = 0;
        let option = std::ffi::CString::new("threads").unwrap();
        let status = unsafe {
            highs_sys::Highs_getIntOptionValue(model.as_mut_ptr(), option.as_ptr(), &mut value)
        };
        assert_eq!(status, highs_sys::STATUS_OK);
        assert_eq!(value, 2);
    }

    #[test]
    fn test_pass_hessian_convex_qp() {
        use crate::status::HighsModelStatus::Optimal;
        // min x^2 + y^2  s.t.  x + y = 1,  x, y in [-10, 10]. Optimum at (0.5, 0.5).
        let mut pb = RowProblem::new();
        let x = pb.add_column(0., -10.0..=10.0);
        let y = pb.add_column(0., -10.0..=10.0);
        pb.add_row(1.0..=1.0, [(x, 1.), (y, 1.)]);
        let mut model = pb.optimise(Sense::Minimise);
        model.make_quiet();
        // Q = diag(2, 2) for the 0.5 x'Qx convention: one column per variable.
        model
            .try_pass_hessian(HessianFormat::Triangular, [[(0, 2.0)], [(1, 2.0)]])
            .unwrap();
        let solved = model.solve();
        assert_eq!(solved.status(), Optimal);
        let cols = solved.get_solution().columns().to_vec();
        assert!((cols[0] - 0.5).abs() < 1e-6, "x = {}", cols[0]);
        assert!((cols[1] - 0.5).abs() < 1e-6, "y = {}", cols[1]);
        assert!((solved.objective_value() - 0.5).abs() < 1e-6);
    }

    #[test]
    fn test_pass_hessian_index_overflow_is_error() {
        let mut model = RowProblem::default().optimise(Sense::Minimise);
        let err = model.try_pass_hessian(
            HessianFormat::Triangular,
            [vec![(0usize, 2.0)], vec![(usize::MAX, 2.0)]],
        );
        assert!(matches!(err, Err(HessianError::IndexTooLarge { entry: 1 })));
    }

    #[test]
    fn test_pass_hessian_accepts_lazy_iterators() {
        use crate::status::HighsModelStatus::Optimal;
        let mut pb = RowProblem::new();
        let x = pb.add_column(0., -10.0..=10.0);
        let y = pb.add_column(0., -10.0..=10.0);
        pb.add_row(1.0..=1.0, [(x, 1.), (y, 1.)]);
        let mut model = pb.optimise(Sense::Minimise);
        model.make_quiet();
        model
            .try_pass_hessian(
                HessianFormat::Triangular,
                (0..2).map(|j| std::iter::once((j, 2.0))),
            )
            .unwrap();
        let solved = model.solve();
        assert_eq!(solved.status(), Optimal);
        let cols = solved.get_solution().columns().to_vec();
        assert!((cols[0] - 0.5).abs() < 1e-6, "x = {}", cols[0]);
        assert!((cols[1] - 0.5).abs() < 1e-6, "y = {}", cols[1]);
    }

    #[test]
    fn test_semi_continuous_column() {
        use crate::status::HighsModelStatus::Optimal;
        // min x  s.t.  x >= 3,  x in {0} U [5, 10].
        let mut pb = RowProblem::new();
        let x = pb.add_semi_continuous_column(1., 5.0..=10.0);
        pb.add_row(3.., [(x, 1.)]);
        let solved = pb.optimise(Sense::Minimise).solve();
        assert_eq!(solved.status(), Optimal);
        let cols = solved.get_solution().columns().to_vec();
        assert!((cols[0] - 5.0).abs() < 1e-6, "x = {}", cols[0]);
    }

    #[test]
    fn test_semi_continuous_column_off() {
        use crate::status::HighsModelStatus::Optimal;
        // min x with x in {0} U [5, 10] and nothing forcing it on => x = 0.
        let mut pb = RowProblem::new();
        let _x = pb.add_semi_continuous_column(1., 5.0..=10.0);
        let solved = pb.optimise(Sense::Minimise).solve();
        assert_eq!(solved.status(), Optimal);
        assert!(
            solved.objective_value().abs() < 1e-9,
            "obj = {}",
            solved.objective_value()
        );
    }

    #[test]
    fn test_semi_integer_column() {
        use crate::status::HighsModelStatus::Optimal;
        // max x  s.t.  x <= 7.5,  x in {0} U {5, 6, ..., 10}.
        let mut pb = RowProblem::new();
        let x = pb.add_semi_integer_column(1., 5.0..=10.0);
        pb.add_row(..=7.5, [(x, 1.)]);
        let solved = pb.optimise(Sense::Maximise).solve();
        assert_eq!(solved.status(), Optimal);
        let cols = solved.get_solution().columns().to_vec();
        assert!((cols[0] - 7.0).abs() < 1e-6, "x = {}", cols[0]);
    }

    #[test]
    fn test_semi_continuous_col_problem() {
        use crate::status::HighsModelStatus::Optimal;
        let mut pb = ColProblem::new();
        let c = pb.add_row(3..); // x >= 3
        pb.add_semi_continuous_column(1., 5.0..=10.0, [(c, 1.)]);
        let solved = pb.optimise(Sense::Minimise).solve();
        assert_eq!(solved.status(), Optimal);
        let cols = solved.get_solution().columns().to_vec();
        assert!((cols[0] - 5.0).abs() < 1e-6, "x = {}", cols[0]);
    }

    #[test]
    fn test_semi_integer_col_incremental() {
        use crate::status::HighsModelStatus::Optimal;
        let mut model = ColProblem::new().optimise(Sense::Maximise);
        let x = model.add_semi_integer_column(1., 5.0..=10.0, vec![]);
        model.add_row(..=7.5, [(x, 1.)]);
        let solved = model.solve();
        assert_eq!(solved.status(), Optimal);
        let cols = solved.get_solution().columns().to_vec();
        assert!((cols[0] - 7.0).abs() < 1e-6, "x = {}", cols[0]);
    }

    #[test]
    fn test_try_add_semi_continuous_column() {
        use crate::status::HighsModelStatus::Optimal;
        let mut model = ColProblem::new().optimise(Sense::Minimise);
        let x = model
            .try_add_semi_continuous_column(1., 5.0..=10.0, vec![])
            .expect("add semi-continuous column");
        model.add_row(3.., [(x, 1.)]);
        let solved = model.solve();
        assert_eq!(solved.status(), Optimal);
        let cols = solved.get_solution().columns().to_vec();
        assert!((cols[0] - 5.0).abs() < 1e-6, "x = {}", cols[0]);
    }
}
