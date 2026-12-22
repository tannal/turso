//! What all connections of an open database share about enum labels: the sort order of each
//! label, and which labels a running transaction added.
//!
//! Example: an index has keys of the enum `('sad', 'ok')`, and then
//! `ALTER TYPE mood ADD VALUE 'meh' BEFORE 'ok'` runs. Each key in memory has the
//! comparison function that was made with it, and its [crate::type_catalog::PgCatalog]
//! has no `meh`. The next INSERT of `meh` compares it with those keys. So all
//! comparison functions of a database read one [EnumLabels], which gets each new
//! label. PostgreSQL does the same: `compare_values_of_enum` reads pg_enum again
//! when its type cache does not have a label.

use std::collections::{HashMap, HashSet};

use parking_lot::RwLock;

use crate::typing::Oid;

/// [crate::PostgresDialect] owns it, because a database keeps its dialect value while it is
/// open. A schema is built again many times.
#[derive(Debug, Default)]
pub(crate) struct EnumLabels {
    /// `enumsortorder` by label oid. It keeps the labels of dropped types, because an index can
    /// still hold a deleted key.
    sort_orders: RwLock<HashMap<Oid, f32>>,
    /// `uncommitted_enum_types` and `uncommitted_enum_values` of `pg_enum.c`: the enums that a
    /// running transaction created, and the labels that it added to an older enum. The oid of a
    /// rolled-back row stays here until a new row gets the oid. No catalog has it, so no one
    /// asks for it.
    uncommitted: RwLock<HashSet<Oid>>,
}

impl EnumLabels {
    pub(crate) fn add_label(&self, label: Oid, sort_order: f32) {
        self.sort_orders.write().insert(label, sort_order);
    }

    pub(crate) fn sort_order(&self, label: Oid) -> Option<f32> {
        self.sort_orders.read().get(&label).copied()
    }

    /// `oid` is the oid of an enum or of a label.
    pub(crate) fn set_uncommitted(&self, oid: Oid, uncommitted: bool) {
        let mut oids = self.uncommitted.write();
        if uncommitted {
            oids.insert(oid);
        } else {
            oids.remove(&oid);
        }
    }

    pub(crate) fn is_uncommitted(&self, oid: Oid) -> bool {
        self.uncommitted.read().contains(&oid)
    }

    /// Makes each oid for which `committed` returns true a committed one.
    pub(crate) fn commit(&self, committed: impl Fn(Oid) -> bool) {
        if !self.uncommitted.read().is_empty() {
            self.uncommitted.write().retain(|oid| !committed(*oid));
        }
    }
}

/// Always equal, so that [crate::user_types::TypeCatalog] compares only its rows.
impl PartialEq for EnumLabels {
    fn eq(&self, _other: &Self) -> bool {
        true
    }
}
