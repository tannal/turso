//! The runtime side of a typed dialect: the functions that core calls to compute values.
//!
//! Core asks the dialect for these functions when it prepares a statement, and stores each one
//! in the instruction that calls it. Core never looks inside a value. It only assumes that NULL is
//! [Value::Null] and that a boolean is the integer 0 or 1.

use std::cmp::Ordering;
use std::fmt::Debug;
use std::sync::Arc;

use crate::types::{KeyInfo, ValueRef};
use crate::vdbe::Register;
use crate::{ast, Connection, IOResult, Result, Value};

/// What is known about a call when the statement is prepared.
/// Example: for `lower(name)`, the function `lower`, a text argument, a text result and the
/// collation of `name`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CallSite {
    /// None for an operation that has no function, such as `ARRAY[1, 2]`.
    pub function: Option<ast::FunctionId>,
    pub arguments: Vec<ast::ValueType>,
    pub result: ast::ValueType,
    pub input_collation: ast::CollationId,
}

/// What a call can read besides its arguments.
pub struct CallContext<'a> {
    pub site: &'a CallSite,
    /// For session settings and the frontend's own state ([Connection::context]).
    /// Example: the `TimeZone` setting, which `now()::text` reads.
    pub connection: &'a Arc<Connection>,
    /// When the statement and its transaction started (`statement_timestamp()`, `now()`).
    pub times: super::StatementTimes,
}

/// A scalar function, or an operation that has no function.
/// Example: `lower(x)`, or `ARRAY[1, 2]`.
pub trait DialectScalarFunc: Debug + Send + Sync {
    /// Computes the result. The arguments and the result are in stored form.
    /// Not called for a strict function when an argument is NULL.
    fn call(&self, context: &CallContext<'_>, args: &[Register]) -> Result<Value>;
}

/// The comparison function of a [super::KeyOrder]. Sorts and index keys call it.
/// It gets no connection, because an index must sort the same way on every connection.
pub trait DialectCompareFunc: Debug + Send + Sync {
    /// Compares two keys. Neither is NULL.
    fn compare(&self, site: &CallSite, lhs: ValueRef<'_>, rhs: ValueRef<'_>) -> Result<Ordering>;

    /// True when [Self::compare] never fails. Workaround for the MVCC index, which compares
    /// keys through `Ord` and cannot return an error. False is always safe: MVCC then refuses
    /// the key.
    fn infallible(&self, site: &CallSite) -> bool;
}

/// An aggregate function, such as `sum(x)`.
/// Core does the grouping, FILTER, DISTINCT and ORDER BY itself.
pub trait DialectAggFunc: Debug + Send + Sync {
    /// Creates the state of a new group that has no rows yet.
    fn start(&self, context: &CallContext<'_>) -> Result<Box<dyn AggregateState>>;
}

/// The argument of [super::DialectTyper::agg_func].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AggregateRequest {
    Function(ast::FunctionId),
    /// Builds the array of `ARRAY(subquery)`. `column` is the subquery's column type.
    ArraySubLink {
        column: ast::ValueType,
    },
}

/// The running state of one aggregate call for one group.
/// Example: the sum so far.
pub trait AggregateState: Debug + Send + Sync {
    /// Adds one row. Also called when an argument is NULL, because the aggregate decides what
    /// NULL does. Example: `count(x)` skips a NULL and `array_agg(x)` keeps it.
    fn step(&mut self, context: &CallContext<'_>, args: &[Register]) -> Result<()>;

    /// The aggregate's value for the group. Called once, after the last row.
    fn finish(&mut self, context: &CallContext<'_>) -> Result<Value>;

    /// The aggregate's value for the rows so far. Keeps the state, so that core can add rows
    /// and ask again. Core calls it for `sum(x) OVER (ORDER BY y)` each time a frame is complete.
    fn value(&mut self, context: &CallContext<'_>) -> Result<Value>;
}

/// The rows of one call of a function in FROM.
/// An item can be IO to wait for. The engine passes it to the caller and asks for the
/// next item when the statement resumes. A reset or drop during a wait drops the iterator.
pub type TableFuncRows = Box<dyn Iterator<Item = Result<IOResult<Vec<Value>>>> + Send>;

/// A dialect window function, such as PostgreSQL's `rank()` (a pg_proc row with prokind `w`).
/// Core keeps the partitions, the row order, the peers (rows that are equal in the window's
/// ORDER BY) and the frames. The dialect computes the value. Core copies only the rows that
/// the variant reads.
#[derive(Debug, Clone)]
pub enum DialectWindowFunc {
    /// A partition function: it reads any row of its partition and ignores the frame.
    /// Example: `lag(x)` reads the row before the current row, whatever the frame is.
    Partition(Arc<dyn PartitionWindowFunc>),
    /// A frame function: it reads the rows of the current row's frame.
    /// Example: `first_value(x) OVER (ORDER BY a ROWS 1 PRECEDING)` reads the row before.
    Frame(Arc<dyn FrameWindowFunc>),
}

/// A window function that reads rows of its partition ([DialectWindowFunc::Partition]).
pub trait PartitionWindowFunc: Debug + Send + Sync {
    /// Creates the state for a new partition, before its first row.
    fn start(&self, context: &CallContext<'_>) -> Result<Box<dyn WindowState>>;

    /// True when a wrong frame offset is an error, although the function ignores the frame.
    /// Example: in PostgreSQL, `ROWS -1 PRECEDING` is an error for `lag(x)` but not for `rank()`.
    fn needs_valid_frame_offsets(&self) -> bool;
}

/// The state of one window call for one partition.
pub trait WindowState: Debug + Send + Sync {
    /// Returns the value for the current row of `partition`. Core calls it once per row,
    /// in the window's order.
    fn value(
        &mut self,
        context: &CallContext<'_>,
        partition: &dyn WindowPartition,
    ) -> Result<Value>;
}

/// The rows of a partition as a window function reads them (PostgreSQL's WindowObject without
/// its frame). Core implements it.
pub trait WindowPartition {
    /// The current row's position in the partition, from 0.
    fn current_position(&self) -> i64;

    fn row_count(&self) -> i64;

    /// True when the rows at `first` and `second` are equal in every ORDER BY key.
    /// All rows are peers when the window has no ORDER BY.
    fn rows_are_peers(&self, first: i64, second: i64) -> bool;

    /// Argument `index` of the call for the current row, in its type's stored form.
    fn argument(&self, index: usize) -> &Value;

    /// Argument `index` for the row at `position`, from 0. None when the partition has no row
    /// there, as for `lag(x)` on the first row.
    fn argument_at(&self, index: usize, position: i64) -> Option<&Value>;
}

/// A frame function ([DialectWindowFunc::Frame]). It has no state between two rows, so core
/// can give it a new copy of the frame for each row.
pub trait FrameWindowFunc: Debug + Send + Sync {
    /// Returns the value for the current row, whose frame is `frame`.
    fn value(&self, context: &CallContext<'_>, frame: &dyn WindowFrame) -> Result<Value>;
}

/// The frame of the current row as a window function reads it (PostgreSQL's WindowObject
/// without its partition). Core implements it. The rows are in the window's order, without the
/// rows that EXCLUDE removes.
pub trait WindowFrame {
    /// Argument `index` for the current row, which can be outside its frame.
    fn argument(&self, index: usize) -> &Value;

    fn row_count(&self) -> i64;

    /// Argument `index` for the row at `position`, from 0 at the frame start. None when the
    /// frame has no row there, as for `nth_value(x, 5)` in a frame of 3 rows.
    fn argument_at(&self, index: usize, position: i64) -> Option<&Value>;
}

/// A function that returns rows, such as `generate_series(1, 3)`.
pub trait DialectTableFunc: Debug + Send + Sync {
    /// Returns the rows of one call. The engine reads only the rows that it needs.
    /// - `columns`: the type of each result column.
    /// - `definitions`: the column names of `AS t(a int, ..)`, when the call has that list.
    fn rows(
        &self,
        context: &CallContext<'_>,
        columns: &[ast::ValueType],
        definitions: Option<&[String]>,
        args: &[Value],
    ) -> Result<TableFuncRows>;
}

/// Splits an array into its elements and builds an array from elements.
/// Example: `x = ANY(arr)` reads the elements, and `arr::text[]` casts each one.
pub trait DialectArrayOps: Debug + Send + Sync {
    /// The element type.
    fn element(&self) -> ast::ValueType;

    /// The elements of a non-NULL array in stored order, across all dimensions.
    fn elements(&self, context: &CallContext<'_>, array: &Value) -> Result<Vec<Value>>;

    /// A copy of `source` with `elements` in place of its elements.
    fn with_elements(
        &self,
        context: &CallContext<'_>,
        source: &Value,
        elements: Vec<Value>,
    ) -> Result<Value>;
}

/// The argument of [super::DialectTyper::scalar_func].
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ScalarRequest {
    Function(ast::FunctionId),
    /// An operation that has no function.
    Node(NodeOp),
}

/// An operation that has no function, so only the dialect can run it.
/// Example: `ARRAY[1, 2]`, `a[1]`, `ROW(1, 'x')`.
/// Core calls the dialect's function also when an argument is NULL.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum NodeOp {
    /// [ast::Typed::Array]: builds an array. With `multidims`, each element is an array.
    Array {
        ty: ast::TypeId,
        element: ast::TypeId,
        multidims: bool,
    },
    /// [ast::Typed::SubscriptingRef]. Arguments: the container, the upper bounds, the lower bounds.
    /// `upper` and `lower` say which bounds are given. `lower` is empty for an element.
    Subscript {
        container: ast::TypeId,
        element: ast::TypeId,
        upper: Vec<bool>,
        lower: Vec<bool>,
    },
    /// [ast::Typed::Row]: builds a row from its fields.
    Row { ty: ast::TypeId },
    /// [ast::Typed::RowNullTest]: IS NULL or IS NOT NULL on a row.
    RowNullTest { is_null: bool },
    /// [ast::Typed::SqlValueFunction]. No arguments.
    SqlValue {
        function: ast::SqlValueFunction,
        ty: ast::DialectType,
    },
    /// Checks a LIMIT or OFFSET value. Returns a non-negative count, or NULL for no limit.
    LimitOffsetCheck { clause: &'static str },
    /// Checks a window frame offset, as PostgreSQL's calculate_frame_offsets does. Runs once
    /// per query, also for NULL. Returns a non-negative row or group count for ROWS and GROUPS,
    /// and the offset for [NodeOp::RangeBound] for RANGE.
    /// Example: `ROWS -1 PRECEDING` fails with 22013 in PostgreSQL.
    FrameOffset {
        mode: ast::FrameMode,
        bound: FrameBoundPosition,
    },
    /// Tests a row against a RANGE frame bound with an offset, with the key type's in_range
    /// function. Arguments: the row's ORDER BY value (type `key`), the current row's ORDER BY
    /// value, and the offset (type `offset`). Returns true when the row is inside the bound.
    /// Example: `RANGE BETWEEN 2 PRECEDING AND CURRENT ROW` over an int key.
    RangeBound {
        bound: FrameBoundPosition,
        preceding: bool,
        order: ast::SortOrder,
        nulls: Option<ast::NullsOrder>,
        key: ast::TypeId,
        offset: ast::TypeId,
    },
    /// [ast::Typed::Relabel] to `ty`. See [super::DialectTyper::relabel_changes_stored_form].
    Relabel { ty: ast::TypeId },
    /// Fails when the value of an [ast::Typed::CoerceToDomain] is NULL.
    DomainNotNull { domain: ast::TypeId },
    /// Fails when a domain's CHECK condition is false. The argument is the condition's result.
    DomainCheck {
        domain: ast::TypeId,
        constraint: String,
    },
}

/// The two functions of a cast through text ([ast::Typed::CoerceViaIo]). `output` prints the
/// source value and `input` parses the text. A NULL source gives NULL when `input` is strict.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct IoCoercion {
    pub output: ast::FunctionId,
    /// The type of the text between the two functions (cstring in PostgreSQL).
    pub text: ast::ValueType,
    pub input: ast::FunctionId,
    /// The constant arguments of `input` after the text.
    pub input_arguments: Vec<(ast::Datum, ast::ValueType)>,
}

/// One call of a dialect's function, as an instruction stores it.
#[derive(Debug)]
pub struct DialectCall {
    pub site: CallSite,
    pub func: Arc<dyn DialectScalarFunc>,
    /// Skip the call and give NULL when an argument is NULL.
    pub(crate) strict: bool,
}

/// A sort order for keys that core cannot compare itself, such as numeric.
/// Core places the NULL keys, and the dialect's comparison function orders the rest.
#[derive(Debug)]
pub struct DialectOrdering {
    pub ty: ast::ValueType,
    pub(crate) order: super::KeyOrder,
    site: CallSite,
    func: Arc<dyn DialectCompareFunc>,
    /// The answer of [DialectCompareFunc::infallible].
    total: bool,
}

impl DialectOrdering {
    /// None when the type has no comparison function.
    pub(crate) fn new(
        typer: &dyn super::DialectTyper,
        ty: ast::ValueType,
        order: super::KeyOrder,
    ) -> Result<Option<Self>> {
        let Some(function) = order.compare else {
            return Ok(None);
        };
        let site = CallSite {
            function: Some(function),
            arguments: vec![ty, ty],
            // Nothing reads the result type of a comparison. [ast::Typed::MinMax] does the same.
            result: ty,
            input_collation: order.collation,
        };
        let code = typer.compare_func(function)?;
        let total = code.infallible(&site);
        Ok(Some(Self {
            ty,
            order,
            site,
            func: code,
            total,
        }))
    }

    /// See [DialectCompareFunc::infallible].
    pub(crate) fn is_infallible(&self) -> bool {
        self.total
    }

    /// Orders two keys. NULL sorts first here, and the caller applies NULLS FIRST or LAST.
    pub(crate) fn compare(&self, lhs: ValueRef<'_>, rhs: ValueRef<'_>) -> Result<Ordering> {
        match (lhs, rhs) {
            (ValueRef::Null, ValueRef::Null) => Ok(Ordering::Equal),
            (ValueRef::Null, _) => Ok(Ordering::Less),
            (_, ValueRef::Null) => Ok(Ordering::Greater),
            _ => self.func.compare(&self.site, lhs, rhs),
        }
    }

    /// What makes two orders the same: the key type, the comparison function and the collation.
    fn identity(&self) -> (u32, i32, u32, Option<u32>, u32) {
        (
            self.ty.ty.id.0,
            self.ty.ty.modifier.0,
            self.ty.collation.0,
            self.order.compare.map(|function| function.0),
            self.order.collation.0,
        )
    }
}

impl PartialEq for DialectOrdering {
    fn eq(&self, other: &Self) -> bool {
        self.identity() == other.identity()
    }
}

impl Eq for DialectOrdering {}

impl std::hash::Hash for DialectOrdering {
    fn hash<H: std::hash::Hasher>(&self, state: &mut H) {
        self.identity().hash(state);
    }
}

impl PartialOrd for DialectOrdering {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

impl Ord for DialectOrdering {
    fn cmp(&self, other: &Self) -> Ordering {
        self.identity().cmp(&other.identity())
    }
}

/// One dialect aggregate call, as its instructions store it.
#[derive(Debug)]
pub struct DialectAggregate {
    pub site: CallSite,
    pub func: Arc<dyn DialectAggFunc>,
}

/// The state of one aggregate call for one group, as a register stores it.
#[derive(Debug)]
pub struct DialectAggregateState(pub(crate) Box<dyn AggregateState>);

impl PartialEq for DialectAggregateState {
    fn eq(&self, other: &Self) -> bool {
        std::ptr::eq(self.0.as_ref(), other.0.as_ref())
    }
}

/// Which bound of a window frame an offset belongs to.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FrameBoundPosition {
    Start,
    End,
}

/// One dialect window call, as its window's plan and instructions store it.
#[derive(Debug)]
pub struct DialectWindowCall {
    pub site: CallSite,
    pub func: DialectWindowFunc,
    /// The sort order and collation of each ORDER BY key, which core uses to find peers. The
    /// emitter fills it in only in the AggStep instruction of a partition function.
    pub(crate) peer_keys: Vec<KeyInfo>,
    /// The first register of the call's arguments for the window's current row. The emitter
    /// fills it in for the instruction that reads a frame function's value. The plan's call has
    /// none.
    pub(crate) current_row: Option<usize>,
}

/// The rows of one partition that a partition function reads, and the function's state.
/// The call's accumulator register holds it.
///
/// FIXME(pg-window-spill): PostgreSQL keeps the rows in a tuplestore, a row store that moves to
/// a temporary file when it is large. This copy stays in memory, because a dialect function
/// cannot wait for I/O in the middle of a read. It holds only peer groups and arguments.
#[derive(Debug)]
pub struct DialectWindowPartition {
    state: Box<dyn WindowState>,
    rows: PartitionRows,
}

/// The in-memory copy of one partition's rows, in the window's order.
#[derive(Debug)]
struct PartitionRows {
    /// The peer group number of each row. Two rows are peers when they have the same number.
    peer_groups: Vec<i64>,
    /// The ORDER BY keys of the last row.
    last_keys: Vec<Value>,
    /// The call's arguments for each row.
    arguments: DialectWindowFrame,
    argument_count: usize,
    /// The current row's position. -1 before the first value.
    position: i64,
}

impl DialectWindowPartition {
    pub(crate) fn start(func: &dyn PartitionWindowFunc, context: &CallContext<'_>) -> Result<Self> {
        Ok(Self {
            state: func.start(context)?,
            rows: PartitionRows {
                peer_groups: Vec::new(),
                last_keys: Vec::new(),
                arguments: DialectWindowFrame::default(),
                argument_count: context.site.arguments.len(),
                position: -1,
            },
        })
    }

    /// Adds the partition's next row. `row` holds the ORDER BY keys, which `peer_keys`
    /// compares, and then the call's arguments.
    pub(crate) fn add_row(&mut self, row: &[Register], peer_keys: &[KeyInfo]) -> Result<()> {
        let rows = &mut self.rows;
        let (keys, arguments) = row.split_at(peer_keys.len());
        assert_eq!(arguments.len(), rows.argument_count);
        let keys = keys.iter().map(Register::get_value);
        let group = match rows.peer_groups.last() {
            None => 0,
            Some(last) => {
                let order = crate::types::compare_immutable(
                    rows.last_keys.iter(),
                    keys.clone(),
                    peer_keys,
                )?;
                last + i64::from(order != Ordering::Equal)
            }
        };
        rows.peer_groups.push(group);
        rows.last_keys.clear();
        rows.last_keys.extend(keys.cloned());
        rows.arguments.add_row(arguments);
        Ok(())
    }

    /// Returns the value for the partition's next row. Core adds every row of the partition
    /// before the first call.
    pub(crate) fn next_value(&mut self, context: &CallContext<'_>) -> Result<Value> {
        self.rows.position += 1;
        assert!(
            self.rows.position < self.rows.row_count(),
            "a window function has a value for each row of its partition"
        );
        self.state.value(context, &self.rows)
    }
}

impl PartialEq for DialectWindowPartition {
    fn eq(&self, other: &Self) -> bool {
        std::ptr::eq(self, other)
    }
}

impl WindowPartition for PartitionRows {
    fn current_position(&self) -> i64 {
        self.position
    }

    fn row_count(&self) -> i64 {
        self.arguments.row_count
    }

    fn rows_are_peers(&self, first: i64, second: i64) -> bool {
        self.peer_groups[first as usize] == self.peer_groups[second as usize]
    }

    fn argument(&self, index: usize) -> &Value {
        self.argument_at(index, self.position)
            .expect("the current row is a row of the partition")
    }

    fn argument_at(&self, index: usize, position: i64) -> Option<&Value> {
        self.arguments
            .argument_at(index, self.argument_count, position)
    }
}

/// The rows of one row's frame that a frame function reads ([DialectWindowFunc::Frame]).
/// The call's accumulator register holds it. It has the call's arguments for each row that
/// core added to the frame, one row after the other, and no frame rules of its own.
/// [PartitionRows] keeps the arguments of a partition in one too.
///
/// FIXME(pg-window-spill): this copy is in memory, for the reason that [DialectWindowPartition]
/// gives.
#[derive(Debug, Default)]
pub struct DialectWindowFrame {
    arguments: Vec<Value>,
    row_count: i64,
}

impl DialectWindowFrame {
    /// Adds the next row.
    pub(crate) fn add_row(&mut self, arguments: &[Register]) {
        self.row_count += 1;
        self.arguments.extend(
            arguments
                .iter()
                .map(|argument| argument.get_value().clone()),
        );
    }

    /// Argument `index` of the row at `position`, from 0, when each row has `argument_count`
    /// arguments. None when there is no row there.
    fn argument_at(&self, index: usize, argument_count: usize, position: i64) -> Option<&Value> {
        assert!(index < argument_count);
        (0..self.row_count)
            .contains(&position)
            .then(|| &self.arguments[position as usize * argument_count + index])
    }

    /// Returns the function's value for the current row, whose arguments are `current_row`.
    pub(crate) fn value(
        &self,
        func: &dyn FrameWindowFunc,
        context: &CallContext<'_>,
        current_row: &[Register],
    ) -> Result<Value> {
        func.value(
            context,
            &FrameRows {
                rows: self,
                current_row,
            },
        )
    }
}

impl PartialEq for DialectWindowFrame {
    fn eq(&self, other: &Self) -> bool {
        std::ptr::eq(self, other)
    }
}

/// The current row's frame and the call's arguments for the current row.
struct FrameRows<'a> {
    rows: &'a DialectWindowFrame,
    current_row: &'a [Register],
}

impl WindowFrame for FrameRows<'_> {
    fn argument(&self, index: usize) -> &Value {
        self.current_row[index].get_value()
    }

    fn row_count(&self) -> i64 {
        self.rows.row_count
    }

    fn argument_at(&self, index: usize, position: i64) -> Option<&Value> {
        self.rows
            .argument_at(index, self.current_row.len(), position)
    }
}

/// The array operations of one node, as its instructions store them.
#[derive(Debug)]
pub struct DialectArray {
    pub site: CallSite,
    pub ops: Arc<dyn DialectArrayOps>,
}
