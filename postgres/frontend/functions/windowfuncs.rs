//! Ports of `src/backend/utils/adt/windowfuncs.c`.
//!
//! A window function reads its rows and arguments from [Call::window_object], not from the
//! call's arguments.

use turso_core::{Result, Value};

use crate::functions::error::{ereport, ERRCODE_INVALID_ARGUMENT_FOR_NTILE};
use crate::functions::{datum, ports, Call, Port, WindowObject};

pub(super) const PORTS: &[Port] = ports![
    window_row_number,
    window_rank,
    window_dense_rank,
    window_percent_rank,
    window_cume_dist,
    window_ntile,
];

/// `rank_context`: what the rank functions keep for a partition.
#[derive(Default)]
struct RankContext {
    /// The current rank. 0 before the first row.
    rank: i64,
}

/// `ntile_context`: what ntile keeps for a partition.
#[derive(Default)]
struct NtileContext {
    /// The current result. 0 before the first row.
    ntile: i32,
    /// The number of the current row in its bucket.
    rows_per_bucket: i64,
    /// How many rows the bucket has.
    boundary: i64,
    /// The partition's row count modulo the bucket count.
    remainder: i64,
}

/// `rank_up`: true when the rank goes up at the current row.
fn rank_up(winobj: WindowObject<'_>) -> bool {
    let mut up = false;
    let curpos = winobj.current_position();
    let mut context = winobj.partition_local_memory::<RankContext>();
    if context.rank == 0 {
        // The first call: the rank of the first row is always 1.
        assert_eq!(curpos, 0);
        context.rank = 1;
    } else {
        assert!(curpos > 0);
        // Do the current row and the row before it match by ORDER BY?
        if !winobj.rows_are_peers(curpos - 1, curpos) {
            up = true;
        }
    }
    up
}

/// `row_number()`: the row's number in its partition, from 1.
fn window_row_number(call: &Call<'_>) -> Result<Value> {
    let winobj = call.window_object();
    let curpos = winobj.current_position();
    Ok(datum::int64(curpos + 1))
}

/// `rank()`: when the ORDER BY keys change, the rank becomes the row number.
fn window_rank(call: &Call<'_>) -> Result<Value> {
    let winobj = call.window_object();
    let up = rank_up(winobj);
    let mut context = winobj.partition_local_memory::<RankContext>();
    if up {
        context.rank = winobj.current_position() + 1;
    }
    Ok(datum::int64(context.rank))
}

/// `dense_rank()`: the rank increases by 1 when the ORDER BY keys change.
fn window_dense_rank(call: &Call<'_>) -> Result<Value> {
    let winobj = call.window_object();
    let up = rank_up(winobj);
    let mut context = winobj.partition_local_memory::<RankContext>();
    if up {
        context.rank += 1;
    }
    Ok(datum::int64(context.rank))
}

/// `percent_rank()`: (rank - 1) / (partition row count - 1).
fn window_percent_rank(call: &Call<'_>) -> Result<Value> {
    let winobj = call.window_object();
    let totalrows = winobj.partition_row_count();
    assert!(totalrows > 0);
    let up = rank_up(winobj);
    let mut context = winobj.partition_local_memory::<RankContext>();
    if up {
        context.rank = winobj.current_position() + 1;
    }
    // Zero if there is only one row, per spec.
    if totalrows <= 1 {
        return Ok(datum::float8(0.0));
    }
    Ok(datum::float8(
        (context.rank - 1) as f64 / (totalrows - 1) as f64,
    ))
}

/// `cume_dist()`: (rows before the current row and its peers) / (partition row count).
fn window_cume_dist(call: &Call<'_>) -> Result<Value> {
    let winobj = call.window_object();
    let totalrows = winobj.partition_row_count();
    assert!(totalrows > 0);
    let up = rank_up(winobj);
    let mut context = winobj.partition_local_memory::<RankContext>();
    if up || context.rank == 1 {
        // The current row is not a peer of the row before it, or it is the
        // first row. Count the rows that are peers of the current row.
        context.rank = winobj.current_position() + 1;
        // Start from the current row + 1.
        let mut row = context.rank;
        while row < totalrows {
            if !winobj.rows_are_peers(row - 1, row) {
                break;
            }
            context.rank += 1;
            row += 1;
        }
    }
    Ok(datum::float8(context.rank as f64 / totalrows as f64))
}

/// `ntile(int4)`: the row's bucket number, from 1 to the argument.
fn window_ntile(call: &Call<'_>) -> Result<Value> {
    let winobj = call.window_object();
    let mut context = winobj.partition_local_memory::<NtileContext>();
    if context.ntile == 0 {
        // The first call.
        let total = winobj.partition_row_count();
        let nbuckets = winobj.func_arg_current(0);
        // Per spec: if NT is the null value, then the result is the null
        // value.
        if matches!(nbuckets, Value::Null) {
            return Ok(Value::Null);
        }
        let nbuckets = datum::get_int32(nbuckets);
        // Per spec: if NT is less than or equal to 0 (zero), then an
        // exception condition is raised.
        if nbuckets <= 0 {
            return Err(ereport(
                ERRCODE_INVALID_ARGUMENT_FOR_NTILE,
                "argument of ntile must be greater than zero",
            ));
        }
        let nbuckets = i64::from(nbuckets);
        context.ntile = 1;
        context.rows_per_bucket = 0;
        context.boundary = total / nbuckets;
        if context.boundary <= 0 {
            context.boundary = 1;
        } else {
            // If the total number is not divisible, add 1 row to the
            // leading buckets.
            context.remainder = total % nbuckets;
            if context.remainder != 0 {
                context.boundary += 1;
            }
        }
    }
    context.rows_per_bucket += 1;
    if context.boundary < context.rows_per_bucket {
        // ntile up.
        if context.remainder != 0 && i64::from(context.ntile) == context.remainder {
            context.remainder = 0;
            context.boundary -= 1;
        }
        context.ntile += 1;
        context.rows_per_bucket = 1;
    }
    Ok(datum::int32(context.ntile))
}
