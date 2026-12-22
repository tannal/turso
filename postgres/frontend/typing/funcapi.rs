// Translated from PostgreSQL 18.4, src/backend/utils/fmgr/funcapi.c and src/backend/parser/parse_relation.c. See licenses/postgres-license.md.

//! Port of `addRangeTableEntryForFunction`: the columns of a function call in FROM.
//! Example: `SELECT * FROM generate_series(1, 3) AS g` has one integer column named `g`.

use turso_ast::{
    CollationId, ColumnConstraint, ColumnTypes, DialectType, Expr, Name, Typed, ValueType,
};
use turso_pg_catalog::errcodes;

use crate::functions::error::Report;
use crate::functions::lsyscache::{
    format_type_be, get_typtype, type_is_rowtype, CSTRINGOID, INT8OID, RECORDARRAYOID, RECORDOID,
    TYPTYPE_COMPOSITE, TYPTYPE_DOMAIN, TYPTYPE_PSEUDO,
};
use crate::typing::catalog::{Oid, ProcRow};
use crate::typing::nodes::{as_typed, dialect_type};
use crate::typing::oids::*;
use crate::typing::typer::StatementTyperState;
use turso_core::dialect::{CallColumns, FunctionItemCall};
use turso_core::Result;

/// The argument modes (OUT, INOUT, TABLE) whose arguments are result columns.
const OUTPUT_ARGUMENT_MODES: [char; 3] = ['o', 'b', 't'];

/// Port of `TypeFuncClass`.
enum TypeFuncClass {
    Scalar,
    /// A row whose columns come from the OUT parameters.
    Composite(Vec<(String, Oid)>),
    /// A `record` row, whose columns the call must list.
    /// Example: `FROM json_to_record('{"a":1}') AS r(a int)`.
    Record,
    /// A type that a function in FROM cannot return.
    Other,
}

impl StatementTyperState {
    /// The table name and the columns of each call of a function item in FROM, and with
    /// WITH ORDINALITY a last list with the ordinality column.
    /// - `calls`: each typed call node, with its collations, its function name as written and
    ///   its column definition list.
    /// - `aliases`: the column alias list, across the columns of all calls.
    pub(crate) fn function_columns(
        &self,
        calls: &[FunctionItemCall<'_>],
        alias: Option<&str>,
        ordinality: bool,
        aliases: &[Name],
        context: &dyn ColumnTypes,
    ) -> Result<(String, Vec<CallColumns>)> {
        // The function names without their schema.
        let funcnames: Vec<&str> = calls
            .iter()
            .map(|call| {
                call.name
                    .rsplit_once('.')
                    .map_or(call.name, |(_, name)| name)
            })
            .collect();
        let mut tupdescs = Vec::with_capacity(calls.len() + usize::from(ordinality));
        for (call, funcname) in calls.iter().zip(&funcnames) {
            tupdescs.push(self.function_tupdesc(
                call.call,
                funcname,
                alias,
                calls.len(),
                call.definitions,
                context,
            )?);
        }
        if ordinality {
            tupdescs.push(vec![(
                "ordinality".to_string(),
                ValueType {
                    ty: dialect_type(INT8OID, -1),
                    collation: CollationId::NONE,
                },
            )]);
        }
        let totalatts: usize = tupdescs.iter().map(Vec::len).sum();
        if (calls.len() > 1 || ordinality) && totalatts > MAX_TUPLE_ATTRIBUTE_NUMBER {
            return Err(Report::new(
                errcodes::ERRCODE_TOO_MANY_COLUMNS,
                format!(
                    "functions in FROM can return at most {MAX_TUPLE_ATTRIBUTE_NUMBER} columns"
                ),
            )
            .into());
        }

        // The aliases rename the first columns.
        let eref = alias.unwrap_or(funcnames[0]).to_string();
        if aliases.len() > totalatts {
            return Err(Report::new(
                errcodes::ERRCODE_INVALID_COLUMN_REFERENCE,
                format!(
                    "table \"{eref}\" has {totalatts} columns available but {} columns specified",
                    aliases.len()
                ),
            )
            .into());
        }
        for ((name, _), alias) in tupdescs.iter_mut().flatten().zip(aliases) {
            *name = alias.as_str().to_string();
        }
        Ok((eref, tupdescs))
    }

    /// The columns of one call of a function item in FROM, of `nfuncs` calls.
    fn function_tupdesc(
        &self,
        call: &Expr,
        funcname: &str,
        alias: Option<&str>,
        nfuncs: usize,
        coldeflist: &[turso_ast::ColumnDefinition],
        context: &dyn ColumnTypes,
    ) -> Result<Vec<(String, ValueType)>> {
        let Some(Typed::Func { function, .. }) = as_typed(call) else {
            unreachable!(
                "core writes a Func node for a call in FROM, also for one that returns a set"
            );
        };
        let procform = self.typer.proc_row(function.0)?;
        let result = self.value_type(call, context)?;
        let functypclass = self.get_expr_result_type(&procform, result.ty.id.0)?;

        if !coldeflist.is_empty() {
            match functypclass {
                TypeFuncClass::Record => {}
                TypeFuncClass::Composite(_) => {
                    let message = if procform.prorettype == RECORDOID {
                        "a column definition list is redundant for a function with OUT parameters"
                    } else {
                        "a column definition list is redundant for a function returning a named composite type"
                    };
                    return Err(Report::new(errcodes::ERRCODE_SYNTAX_ERROR, message).into());
                }
                TypeFuncClass::Scalar | TypeFuncClass::Other => {
                    return Err(Report::new(
                        errcodes::ERRCODE_SYNTAX_ERROR,
                        "a column definition list is only allowed for functions returning \"record\"",
                    ).into());
                }
            }
        } else if matches!(functypclass, TypeFuncClass::Record) {
            return Err(Report::new(
                errcodes::ERRCODE_SYNTAX_ERROR,
                "a column definition list is required for functions returning \"record\"",
            )
            .into());
        }

        Ok(match functypclass {
            TypeFuncClass::Composite(out) => out
                .into_iter()
                .map(|(name, ty)| {
                    let collation = CollationId(self.typer.get_typcollation(ty));
                    (
                        name,
                        ValueType {
                            ty: DialectType::plain(turso_ast::TypeId(ty)),
                            collation,
                        },
                    )
                })
                .collect(),
            TypeFuncClass::Scalar => {
                vec![(
                    self.choose_scalar_function_alias(&procform, funcname, alias, nfuncs),
                    result,
                )]
            }
            TypeFuncClass::Record => self.column_definition_types(coldeflist)?,
            TypeFuncClass::Other => {
                return Err(Report::new(
                    errcodes::ERRCODE_DATATYPE_MISMATCH,
                    format!(
                        "function \"{funcname}\" in FROM has unsupported return type {}",
                        format_type_be(&self.typer, result.ty.id.0)?
                    ),
                )
                .into());
            }
        })
    }

    /// Port of `get_expr_result_type`, after the call's polymorphic types are resolved.
    fn get_expr_result_type(&self, procform: &ProcRow, rettype: Oid) -> Result<TypeFuncClass> {
        if let Some(out) = self.build_function_result_tupdesc(procform)? {
            return Ok(TypeFuncClass::Composite(out));
        }
        Ok(match get_typtype(&self.typer, rettype)? {
            TYPTYPE_COMPOSITE => {
                // FIXME(pg-composite): needs pg_attribute. No catalog function returns a named
                // composite type.
                return Err(Report::unsupported(
                    "a function in FROM that returns a composite type is not supported",
                )
                .into());
            }
            TYPTYPE_DOMAIN if type_is_rowtype(&self.typer, rettype)? => {
                return Err(Report::unsupported(
                    "a function in FROM that returns a domain over a composite type is not supported",
                ).into());
            }
            TYPTYPE_PSEUDO if rettype == RECORDOID => TypeFuncClass::Record,
            TYPTYPE_PSEUDO if rettype == VOIDOID || rettype == CSTRINGOID => TypeFuncClass::Scalar,
            TYPTYPE_PSEUDO => TypeFuncClass::Other,
            _ => TypeFuncClass::Scalar,
        })
    }

    /// Port of `build_function_result_tupdesc_t`. None for fewer than two OUT parameters.
    fn build_function_result_tupdesc(
        &self,
        procform: &ProcRow,
    ) -> Result<Option<Vec<(String, Oid)>>> {
        let (Some(all_types), Some(modes)) = (&procform.proallargtypes, &procform.proargmodes)
        else {
            return Ok(None);
        };
        let mut out = Vec::new();
        for (i, (ty, mode)) in all_types.iter().zip(modes.iter()).enumerate() {
            if !OUTPUT_ARGUMENT_MODES.contains(mode) {
                continue;
            }
            let name = procform
                .proargnames
                .as_ref()
                .and_then(|names| names.get(i))
                .filter(|name| !name.is_empty())
                .map_or_else(
                    || format!("column{}", out.len() + 1),
                    |name| name.to_string(),
                );
            out.push((name, *ty));
        }
        if out.len() < 2 {
            return Ok(None);
        }
        if out.iter().any(|(_, ty)| is_polymorphic_type(*ty)) {
            // FIXME(pg-catalog): a polymorphic OUT parameter needs resolve_polymorphic_tupdesc.
            // No pg_catalog function that Turso runs in FROM has one.
            return Err(Report::unsupported(
                "a function in FROM with a polymorphic OUT parameter is not supported",
            )
            .into());
        }
        Ok(Some(out))
    }

    /// Port of `chooseScalarFunctionAlias` for a call of an item with `nfuncs` calls.
    fn choose_scalar_function_alias(
        &self,
        procform: &ProcRow,
        funcname: &str,
        alias: Option<&str>,
        nfuncs: usize,
    ) -> String {
        if let Some(name) = get_func_result_name(procform) {
            return name.to_string();
        }
        match alias {
            Some(alias) if nfuncs == 1 => alias.to_string(),
            _ => funcname.to_string(),
        }
    }

    /// The columns of a column definition list, each with its declared type and collation.
    fn column_definition_types(
        &self,
        coldeflist: &[turso_ast::ColumnDefinition],
    ) -> Result<Vec<(String, ValueType)>> {
        let mut columns: Vec<(String, ValueType)> = Vec::with_capacity(coldeflist.len());
        for definition in coldeflist {
            let name = definition.col_name.as_str().to_string();
            let ty = definition
                .col_type
                .as_ref()
                .expect("the grammar gives each column of a column definition list a type");
            let collation = definition
                .constraints
                .iter()
                .find_map(|constraint| match &constraint.constraint {
                    ColumnConstraint::Collate { collation_name } => Some(collation_name),
                    _ => None,
                });
            let value_type = self.typer.type_of_declaration(ty, collation)?;
            columns.push((name, value_type));
        }
        // Check the names first, then the types, as PostgreSQL does.
        for (i, (name, _)) in columns.iter().enumerate() {
            if columns[..i].iter().any(|(earlier, _)| earlier == name) {
                return Err(Report::new(
                    errcodes::ERRCODE_DUPLICATE_COLUMN,
                    format!("column name \"{name}\" specified more than once"),
                )
                .into());
            }
        }
        for (name, value_type) in &columns {
            let type_oid = value_type.ty.id.0;
            if get_typtype(&self.typer, type_oid)? == TYPTYPE_PSEUDO
                && type_oid != RECORDOID
                && type_oid != RECORDARRAYOID
            {
                return Err(Report::new(
                    errcodes::ERRCODE_INVALID_TABLE_DEFINITION,
                    format!(
                        "column \"{name}\" has pseudo-type {}",
                        format_type_be(&self.typer, type_oid)?
                    ),
                )
                .into());
            }
        }
        Ok(columns)
    }
}

/// Port of `get_func_result_name`.
fn get_func_result_name(procform: &ProcRow) -> Option<&str> {
    let modes = procform.proargmodes.as_ref()?;
    let names = procform.proargnames.as_ref()?;
    let mut result = None;
    for (i, mode) in modes.iter().enumerate() {
        if !OUTPUT_ARGUMENT_MODES.contains(mode) {
            continue;
        }
        if result.is_some() {
            return None;
        }
        result = Some(names.get(i)?.as_ref());
    }
    result.filter(|name| !name.is_empty())
}
