// Translated from PostgreSQL 18.4, src/backend/parser/parse_clause.c and src/backend/utils/cache/lsyscache.c. See licenses/postgres-license.md.

//! Ports of the window definition checks in `transformWindowDefinitions` and
//! `transformFrameOffset`. Core binds the window and copies a named window's parts. These
//! methods reject what PostgreSQL rejects and cast each frame offset.

use turso_ast::typed::WindowDefinition;
use turso_ast::{ColumnTypes, Expr, FrameBound, FrameClause, FrameMode};
use turso_pg_catalog::errcodes;

use crate::functions::error::Report;
use crate::functions::lsyscache::{
    format_type_be, BTINRANGE_PROC, BTREE_AM_OID, BT_GREATER_STRATEGY_NUMBER,
    BT_LESS_STRATEGY_NUMBER, INT8OID, UNKNOWNOID,
};
use crate::functions::INVALID_OID;
use crate::typing::catalog::Oid;
use crate::typing::coerce::CoercionContext;
use crate::typing::typer::{ParseState, StatementTyperState, TyperState};
use turso_core::Result;

impl StatementTyperState {
    /// Checks what a window definition copies from a named window, as
    /// `transformWindowDefinitions` does. Example: `OVER (w ORDER BY b)` fails when w has an
    /// ORDER BY.
    pub(crate) fn window_definition(&self, definition: &WindowDefinition<'_>) -> Result<()> {
        if let Some((name, true)) = definition.name {
            return Err(Report::new(
                errcodes::ERRCODE_WINDOWING_ERROR,
                format!("window \"{name}\" is already defined"),
            )
            .into());
        }
        let Some(base) = definition.base else {
            return Ok(());
        };
        let Some(parts) = base.parts else {
            return Err(Report::new(
                errcodes::ERRCODE_UNDEFINED_OBJECT,
                format!("window \"{}\" does not exist", base.name),
            )
            .into());
        };
        if definition.is_name {
            // `OVER w` is the window w itself, with its frame.
            return Ok(());
        }
        if definition.partition_by {
            return Err(Report::new(
                errcodes::ERRCODE_WINDOWING_ERROR,
                format!(
                    "cannot override PARTITION BY clause of window \"{}\"",
                    base.name
                ),
            )
            .into());
        }
        if definition.order_by && parts.order_by {
            return Err(Report::new(
                errcodes::ERRCODE_WINDOWING_ERROR,
                format!(
                    "cannot override ORDER BY clause of window \"{}\"",
                    base.name
                ),
            )
            .into());
        }
        if parts.frame {
            let error = Report::new(
                errcodes::ERRCODE_WINDOWING_ERROR,
                format!(
                    "cannot copy window \"{}\" because it has a frame clause",
                    base.name
                ),
            );
            // The hint is only for `OVER (w)`.
            if definition.name.is_some() || definition.order_by || definition.frame {
                return Err(error.into());
            }
            return Err(error
                .hint("Omit the parentheses in this OVER clause.")
                .into());
        }
        Ok(())
    }

    /// Checks a frame against the window's ORDER BY keys and casts each offset, as
    /// `transformWindowDefinitions` and `transformFrameOffset` do.
    /// Example: `GROUPS 1 PRECEDING` without ORDER BY fails with 42P20.
    // FIXME(pg-window): PostgreSQL rejects an offset that reads a column (42P10) right after it
    // casts that offset. The typer cannot tell this query's column from an outer one, so core
    // checks later (`check_row_count_column`). With `ROWS BETWEEN a PRECEDING AND true
    // FOLLOWING`, PostgreSQL reports the column and tursopg the boolean.
    pub(crate) fn window_frame(
        &mut self,
        frame: &mut FrameClause,
        order_by: &[&Expr],
        context: &dyn ColumnTypes,
    ) -> Result<()> {
        let mut parse = self.parse_state(context);
        let has_offset = std::iter::once(&frame.start)
            .chain(frame.end.as_ref())
            .any(|bound| matches!(bound, FrameBound::Preceding(_) | FrameBound::Following(_)));
        // RANGE with an offset needs exactly one ORDER BY column. A key written twice counts
        // once: `ORDER BY a, a RANGE 1 PRECEDING` works.
        let mut range_family = None;
        if frame.mode == FrameMode::Range && has_offset {
            let [key] = distinct_keys(order_by)[..] else {
                return Err(Report::new(
                    errcodes::ERRCODE_WINDOWING_ERROR,
                    "RANGE with offset PRECEDING/FOLLOWING requires exactly one ORDER BY column",
                )
                .into());
            };
            range_family = Some(parse.ordering_family_of_type(parse.expr_type(key)?)?);
        }
        if frame.mode == FrameMode::Groups && order_by.is_empty() {
            return Err(Report::new(
                errcodes::ERRCODE_WINDOWING_ERROR,
                "GROUPS mode requires an ORDER BY clause",
            )
            .into());
        }
        for bound in std::iter::once(&mut frame.start).chain(frame.end.as_mut()) {
            if let FrameBound::Preceding(offset) | FrameBound::Following(offset) = bound {
                let node = std::mem::take(&mut **offset);
                **offset = parse.transform_frame_offset(frame.mode, range_family, node)?;
                parse.assign_expr_collations(offset)?;
            }
        }
        Ok(())
    }
}

impl TyperState {
    /// Returns the in_range function for an ORDER BY key of type `key` and an offset of type
    /// `offset` (WindowClause.startInRangeFunc). `transform_frame_offset` picked it when it cast
    /// the offset. Example: `in_range(date, date, interval, bool, bool)` for a date key.
    pub(crate) fn in_range_function(&self, key: Oid, offset: Oid) -> Result<Oid> {
        let (rangeopfamily, rangeopcintype) = self.ordering_family_of_type(key)?;
        self.catalog
            .amproc(rangeopfamily, rangeopcintype, offset, BTINRANGE_PROC)
            .ok_or_else(|| {
                Report::internal(format!(
                    "no in_range function of family {rangeopfamily} for types {rangeopcintype} and {offset}"
                ))
                .into()
            })
    }

    /// Returns the btree operator family and input type of the `<` operator of `restype`
    /// (`get_ordering_op_properties`). `<` and `>` are in the same family, so ASC or DESC does
    /// not matter.
    fn ordering_family_of_type(&self, restype: Oid) -> Result<(Oid, Oid)> {
        let sortop = self
            .get_sort_group_operators(restype, true, false, false)?
            .lt_opr;
        // PostgreSQL scans the index on (amopopr, amoppurpose, amopfamily), so the smallest
        // family oid wins.
        self.catalog
            .amops_of_operator(sortop)
            .into_iter()
            .find(|amop| {
                amop.amopmethod == BTREE_AM_OID
                    && matches!(
                        amop.amopstrategy,
                        BT_LESS_STRATEGY_NUMBER | BT_GREATER_STRATEGY_NUMBER
                    )
                    && amop.amoplefttype == amop.amoprighttype
            })
            .map(|amop| (amop.amopfamily, amop.amoplefttype))
            .ok_or_else(|| {
                Report::internal(format!(
                    "operator {sortop} is not a valid ordering operator"
                ))
                .into()
            })
    }
}

impl ParseState<'_> {
    /// Port of `transformFrameOffset`: casts a typed frame offset. `range_family` is the RANGE
    /// key's operator family and input type.
    fn transform_frame_offset(
        &mut self,
        mode: FrameMode,
        range_family: Option<(Oid, Oid)>,
        node: Expr,
    ) -> Result<Expr> {
        match mode {
            // As for LIMIT, the offset is an int8.
            FrameMode::Rows => self.coerce_to_specific_type(node, INT8OID, "ROWS"),
            FrameMode::Groups => self.coerce_to_specific_type(node, INT8OID, "GROUPS"),
            FrameMode::Range => {
                let (rangeopfamily, rangeopcintype) =
                    range_family.expect("a RANGE frame with an offset has its ORDER BY key");
                let node_type = self.expr_type(&node)?;
                // With several candidates, the one with the offset's type wins. For an unknown
                // offset, as in `ORDER BY int4_col RANGE '1' PRECEDING`, the key's type wins.
                let preferred_type = if node_type != UNKNOWNOID {
                    node_type
                } else {
                    rangeopcintype
                };
                let candidates = self.catalog.amprocs_of_left_type(
                    rangeopfamily,
                    rangeopcintype,
                    BTINRANGE_PROC,
                );
                let mut nmatches = 0;
                let mut selected_type = INVALID_OID;
                for (right_type, _function) in &candidates {
                    // Skip a function whose offset type the value cannot be cast to.
                    if !self.can_coerce_type(
                        &[node_type],
                        &[*right_type],
                        CoercionContext::Implicit,
                    )? {
                        continue;
                    }
                    nmatches += 1;
                    if selected_type != preferred_type {
                        selected_type = *right_type;
                    }
                }
                let column_type = format_type_be(self, rangeopcintype)?;
                if candidates.is_empty() {
                    return Err(Report::unsupported(format!(
                        "RANGE with offset PRECEDING/FOLLOWING is not supported for column type {column_type}"
                    )).into());
                }
                if nmatches == 0 {
                    return Err(Report::unsupported(format!(
                        "RANGE with offset PRECEDING/FOLLOWING is not supported for column type {column_type} and offset type {}",
                        format_type_be(self, node_type)?
                    ))
                    .hint("Cast the offset value to an appropriate type.").into());
                }
                if nmatches != 1 && selected_type != preferred_type {
                    return Err(Report::unsupported(format!(
                        "RANGE with offset PRECEDING/FOLLOWING has multiple interpretations for column type {column_type} and offset type {}",
                        format_type_be(self, node_type)?
                    ))
                    .hint("Cast the offset value to the exact intended type.").into());
                }
                self.coerce_to_specific_type(node, selected_type, "RANGE")
            }
        }
    }
}

/// Returns `order_by` without the keys that repeat an earlier key.
fn distinct_keys<'a>(order_by: &[&'a Expr]) -> Vec<&'a Expr> {
    let mut keys: Vec<&Expr> = Vec::new();
    for key in order_by {
        if !keys.contains(key) {
            keys.push(key);
        }
    }
    keys
}
