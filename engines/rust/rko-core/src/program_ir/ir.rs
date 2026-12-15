//! Typed, versioned Programmable Decoder IR definitions for native Rust execution.
//!
//! Objective:
//! - Define immutable, statically typed expression, statement, pure-function, scratch,
//!   and program plan structures representing general bounded constructive decoders.
//!
//! Technical approach:
//! - Separate numeric types (`f64`, `i64`, `bool`) explicitly in both expressions and
//!   local/scratch slots so the VM executes without runtime type-tag branching.
//! - Include reusable native operations (`SortKeyIndices`, `SortByScore`, `ArgMinMasked`),
//!   bounded `ForRange` and `WhileBounded` loops, conditionals, acyclic pure functions,
//!   and explicit feasibility violation recording.
//!
//! Flow (pseudocode):
//! 1. Construct `ProgramPlan` from validated Python builder output or JSON IR.
//! 2. Validate types, slot bounds, acyclic call graph, and fuel limits in `validate`.
//! 3. Execute deterministically with thread-local scratch in `vm`.
//!
//! Important criteria:
//! - `unsafe` code is forbidden; zero `//` comments.
//! - Every loop carries an explicit positive `max_steps` bound; every program declares
//!   a finite `max_fuel` execution limit.
//!
//! Inputs/Outputs:
//! - Input: validated `ProgramPlan` with immutable numeric tables and typed AST.
//! - Output: compiled `ProgramPlan` ready for `CompiledDecoderProgram`.

use std::fmt;

/// Runtime payload version for `DecoderProgramIR`, independent of benchmark fixture versions.
pub const PROGRAM_IR_SCHEMA_VERSION: u32 = 1;

/// Validation or runtime error produced by the programmable decoder VM.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ProgramError {
    /// Stable uppercase diagnostic code.
    pub code: &'static str,
    /// Human-readable error detail.
    pub message: String,
}

impl ProgramError {
    /// Construct a coded `ProgramError`.
    #[must_use]
    pub fn new(code: &'static str, message: impl Into<String>) -> Self {
        Self {
            code,
            message: message.into(),
        }
    }
}

impl fmt::Display for ProgramError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "[{}] {}", self.code, self.message)
    }
}

impl std::error::Error for ProgramError {}

/// Binary floating-point arithmetic operator.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BinOpF64 {
    /// Addition `a + b`.
    Add,
    /// Subtraction `a - b`.
    Sub,
    /// Multiplication `a * b`.
    Mul,
    /// Division `a / b` (checked finite at runtime).
    Div,
    /// Minimum `a.min(b)`.
    Min,
    /// Maximum `a.max(b)`.
    Max,
}

/// Binary integer arithmetic operator.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BinOpI64 {
    /// Wrapping-checked addition `a + b`.
    Add,
    /// Wrapping-checked subtraction `a - b`.
    Sub,
    /// Wrapping-checked multiplication `a * b`.
    Mul,
    /// Checked floor/truncating division `a / b`.
    Div,
    /// Checked remainder `a % b`.
    Mod,
    /// Minimum `a.min(b)`.
    Min,
    /// Maximum `a.max(b)`.
    Max,
}

/// Relational comparison operator.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CmpOp {
    /// Equality `==`.
    Eq,
    /// Inequality `!=`.
    Ne,
    /// Less than `<`.
    Lt,
    /// Less than or equal `<=`.
    Le,
    /// Greater than `>`.
    Gt,
    /// Greater than or equal `>=`.
    Ge,
}

/// Logical binary operator.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LogicOp {
    /// Logical conjunction `a && b`.
    And,
    /// Logical disjunction `a || b`.
    Or,
}

/// Typed floating-point expression.
#[derive(Clone, Debug, PartialEq)]
pub enum ExprF64 {
    /// Constant finite `f64`.
    Const(f64),
    /// Read local `f64` scalar slot.
    Var(usize),
    /// Read pure-function `f64` parameter slot.
    Param(usize),
    /// Read random-key coordinate `keys[index]`.
    KeyAt(Box<ExprI64>),
    /// Read immutable `f64` instance array `data[array][index]`.
    DataAt {
        /// Instance `f64` array slot.
        array: usize,
        /// Element index expression.
        index: Box<ExprI64>,
    },
    /// Read mutable scratch `f64` array `scratch[array][index]`.
    ScratchAt {
        /// Scratch `f64` array slot.
        array: usize,
        /// Element index expression.
        index: Box<ExprI64>,
    },
    /// Unary negation `-x`.
    Neg(Box<ExprF64>),
    /// Absolute value `|x|`.
    Abs(Box<ExprF64>),
    /// Convert `i64` expression to `f64`.
    FromI64(Box<ExprI64>),
    /// Binary `f64` operation.
    Binary {
        /// Binary operator.
        op: BinOpF64,
        /// Left operand.
        lhs: Box<ExprF64>,
        /// Right operand.
        rhs: Box<ExprF64>,
    },
    /// Conditional expression `if cond { then_val } else { else_val }`.
    Select {
        /// Condition expression.
        cond: Box<ExprBool>,
        /// Value when condition is true.
        then_val: Box<ExprF64>,
        /// Value when condition is false.
        else_val: Box<ExprF64>,
    },
    /// Call a pure user-defined function returning `f64`.
    CallPure {
        /// Pure function table index.
        func_id: usize,
        /// `f64` arguments in declared parameter order.
        f64_args: Vec<ExprF64>,
        /// `i64` arguments in declared parameter order.
        i64_args: Vec<ExprI64>,
    },
}

/// Typed 64-bit integer expression.
#[derive(Clone, Debug, PartialEq)]
pub enum ExprI64 {
    /// Constant `i64`.
    Const(i64),
    /// Read local `i64` scalar slot.
    Var(usize),
    /// Read pure-function `i64` parameter slot.
    Param(usize),
    /// Read immutable `i64` instance array `data[array][index]`.
    DataAt {
        /// Instance `i64` array slot.
        array: usize,
        /// Element index expression.
        index: Box<ExprI64>,
    },
    /// Read mutable scratch `i64` array `scratch[array][index]`.
    ScratchAt {
        /// Scratch `i64` array slot.
        array: usize,
        /// Element index expression.
        index: Box<ExprI64>,
    },
    /// Unary negation `-x`.
    Neg(Box<ExprI64>),
    /// Absolute value `|x|`.
    Abs(Box<ExprI64>),
    /// Floor of `f64` expression converted to `i64`.
    FloorF64(Box<ExprF64>),
    /// Binary `i64` operation.
    Binary {
        /// Binary operator.
        op: BinOpI64,
        /// Left operand.
        lhs: Box<ExprI64>,
        /// Right operand.
        rhs: Box<ExprI64>,
    },
    /// Conditional expression `if cond { then_val } else { else_val }`.
    Select {
        /// Condition expression.
        cond: Box<ExprBool>,
        /// Value when condition is true.
        then_val: Box<ExprI64>,
        /// Value when condition is false.
        else_val: Box<ExprI64>,
    },
    /// Call a pure user-defined function returning `i64`.
    CallPure {
        /// Pure function table index.
        func_id: usize,
        /// `f64` arguments in declared parameter order.
        f64_args: Vec<ExprF64>,
        /// `i64` arguments in declared parameter order.
        i64_args: Vec<ExprI64>,
    },
}

/// Typed boolean expression.
#[derive(Clone, Debug, PartialEq)]
pub enum ExprBool {
    /// Constant `bool`.
    Const(bool),
    /// Read local `bool` scalar slot.
    Var(usize),
    /// Logical negation `!x`.
    Not(Box<ExprBool>),
    /// Logical binary operation.
    Logic {
        /// Logical operator (`And` or `Or`).
        op: LogicOp,
        /// Left operand.
        lhs: Box<ExprBool>,
        /// Right operand.
        rhs: Box<ExprBool>,
    },
    /// Floating-point comparison.
    CmpF64 {
        /// Comparison operator.
        op: CmpOp,
        /// Left operand.
        lhs: Box<ExprF64>,
        /// Right operand.
        rhs: Box<ExprF64>,
    },
    /// Integer comparison.
    CmpI64 {
        /// Comparison operator.
        op: CmpOp,
        /// Left operand.
        lhs: Box<ExprI64>,
        /// Right operand.
        rhs: Box<ExprI64>,
    },
}

/// Return body of a pure user-defined function.
#[derive(Clone, Debug, PartialEq)]
pub enum PureBody {
    /// Pure expression returning `f64`.
    F64(ExprF64),
    /// Pure expression returning `i64`.
    I64(ExprI64),
}

/// Side-effect-free user-defined helper function.
#[derive(Clone, Debug, PartialEq)]
pub struct PureFunction {
    /// Function identifier for diagnostics.
    pub name: String,
    /// Number of `f64` parameters.
    pub n_f64_params: usize,
    /// Number of `i64` parameters.
    pub n_i64_params: usize,
    /// Pure return expression.
    pub body: PureBody,
}

/// Reusable native operations callable as single statements.
#[derive(Clone, Debug, PartialEq)]
pub enum NativeOp {
    /// Sort `0..len` by ascending `(keys[key_offset + i], i)` into `out_scratch_i64`.
    SortKeyIndices {
        /// Starting key offset in `keys`.
        key_offset: usize,
        /// Number of elements to sort.
        len: usize,
        /// Target scratch `i64` array slot.
        out_scratch_i64: usize,
    },
    /// Sort `0..len` by ascending `(scratch_f64[score_array][i], i)` into `out_scratch_i64`.
    SortByScore {
        /// Number of elements to sort.
        len: usize,
        /// Source scratch `f64` array slot containing scores.
        score_scratch_f64: usize,
        /// Target scratch `i64` array slot.
        out_scratch_i64: usize,
    },
    /// Find index `0..len` minimizing `score_scratch_f64[i]` where `mask_scratch_i64[i] != 0`.
    ArgMinMasked {
        /// Number of candidates to inspect.
        len: usize,
        /// Source scratch `f64` array slot.
        score_scratch_f64: usize,
        /// Source scratch `i64` mask array slot (nonzero = eligible).
        mask_scratch_i64: usize,
        /// Target local `i64` variable slot (receives `-1` if no eligible candidate).
        out_var_i64: usize,
    },
}

/// Typed imperative statement with bounded execution and explicit state transitions.
#[derive(Clone, Debug, PartialEq)]
pub enum Stmt {
    /// Assign local `f64` scalar slot.
    SetF64 {
        /// Target `f64` scalar slot.
        slot: usize,
        /// Value expression.
        value: ExprF64,
    },
    /// Assign local `i64` scalar slot.
    SetI64 {
        /// Target `i64` scalar slot.
        slot: usize,
        /// Value expression.
        value: ExprI64,
    },
    /// Assign local `bool` scalar slot.
    SetBool {
        /// Target `bool` scalar slot.
        slot: usize,
        /// Value expression.
        value: ExprBool,
    },
    /// Write mutable scratch `f64` array element.
    ScratchSetF64 {
        /// Target scratch `f64` array slot.
        array: usize,
        /// Element index expression.
        index: ExprI64,
        /// Value expression.
        value: ExprF64,
    },
    /// Write mutable scratch `i64` array element.
    ScratchSetI64 {
        /// Target scratch `i64` array slot.
        array: usize,
        /// Element index expression.
        index: ExprI64,
        /// Value expression.
        value: ExprI64,
    },
    /// Conditional branch.
    If {
        /// Branch condition.
        cond: ExprBool,
        /// Statements executed when `cond` is true.
        then_body: Vec<Stmt>,
        /// Statements executed when `cond` is false.
        else_body: Vec<Stmt>,
    },
    /// Bounded counted loop `for var_slot in start..end` capped at `max_steps`.
    ForRange {
        /// Loop induction variable `i64` scalar slot.
        var_slot: usize,
        /// Inclusive start expression.
        start: ExprI64,
        /// Exclusive end expression.
        end: ExprI64,
        /// Positive hard iteration cap.
        max_steps: usize,
        /// Loop body statements.
        body: Vec<Stmt>,
    },
    /// Bounded `while cond` loop capped at `max_steps`.
    WhileBounded {
        /// Loop continuation condition.
        cond: ExprBool,
        /// Positive hard iteration cap.
        max_steps: usize,
        /// Loop body statements.
        body: Vec<Stmt>,
    },
    /// Invoke a reusable native kernel.
    Native(NativeOp),
    /// Accumulate a nonnegative feasibility violation amount.
    RecordViolation {
        /// Nonnegative violation magnitude (positive marks candidate infeasible).
        amount: ExprF64,
    },
    /// Set the candidate's unpenalized original objective value.
    SetObjective {
        /// Objective expression.
        value: ExprF64,
    },
    /// Explicitly override the candidate's scalar minimization score.
    SetScore {
        /// Score expression.
        value: ExprF64,
    },
}

/// Complete compiled decoder program plan transferred once from Python to Rust.
#[derive(Clone, Debug)]
pub struct ProgramPlan {
    /// Schema version (must equal `PROGRAM_IR_SCHEMA_VERSION`).
    pub schema_version: u32,
    /// Number of random keys expected in `[0, 1]^key_dimension`.
    pub key_dimension: usize,
    /// Maximum runtime fuel steps permitted per evaluation.
    pub max_fuel: u64,
    /// Penalty multiplier applied to `total_violation` when `SetScore` is not used.
    pub infeasibility_penalty: f64,
    /// Immutable `f64` instance arrays.
    pub data_f64: Vec<Vec<f64>>,
    /// Immutable `i64` instance arrays.
    pub data_i64: Vec<Vec<i64>>,
    /// Number of local `f64` scalar slots.
    pub n_vars_f64: usize,
    /// Number of local `i64` scalar slots.
    pub n_vars_i64: usize,
    /// Number of local `bool` scalar slots.
    pub n_vars_bool: usize,
    /// Fixed lengths of mutable scratch `f64` arrays.
    pub scratch_f64_lens: Vec<usize>,
    /// Fixed lengths of mutable scratch `i64` arrays.
    pub scratch_i64_lens: Vec<usize>,
    /// Optional scratch `i64` array slot returned as integer phenotype output.
    pub output_i64_array: Option<usize>,
    /// Optional scratch `f64` array slot returned as float phenotype output.
    pub output_f64_array: Option<usize>,
    /// Acyclic pure helper functions.
    pub functions: Vec<PureFunction>,
    /// Top-level program statement list.
    pub body: Vec<Stmt>,
}

/// Detailed witness returned by `CompiledDecoderProgram::decode`.
#[derive(Clone, Debug, PartialEq)]
pub struct DecodedProgramOutcome {
    /// Original unpenalized objective value.
    pub objective: f64,
    /// Scalar minimization score returned to the search engine.
    pub score: f64,
    /// Whether zero positive violations were recorded.
    pub feasible: bool,
    /// Maximum recorded violation amount.
    pub max_violation: f64,
    /// Sum of recorded violation amounts.
    pub total_violation: f64,
    /// Fuel steps consumed during execution.
    pub fuel_used: u64,
    /// Integer phenotype output (if `output_i64_array` was declared).
    pub output_i64: Vec<i64>,
    /// Float phenotype output (if `output_f64_array` was declared).
    pub output_f64: Vec<f64>,
}
