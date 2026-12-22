//! What all connections of an open database share about enum labels: the order of the
//! labels, and which labels a running transaction added.
//!
//! Example: an index has keys of the enum `('sad', 'ok')`, and then
//! `ALTER TYPE mood ADD VALUE 'meh' BEFORE 'ok'` runs. Each key in memory has the
//! comparison function that was made with it, and its [crate::type_catalog::PgCatalog]
//! has no `meh`. The next INSERT of `meh` compares it with those keys. So all
//! comparison functions of a database read one [EnumLabels], which gets each new
//! label. PostgreSQL does the same: `compare_values_of_enum` reads pg_enum again
//! when its type cache does not have a label.

use std::cmp::Ordering;
use std::collections::{HashMap, HashSet};

use parking_lot::RwLock;

use crate::typing::Oid;

/// [crate::PostgresDialect] owns it, because a database keeps its dialect value while it is
/// open. A schema is built again many times.
#[derive(Debug, Default)]
pub(crate) struct EnumLabels {
    /// The place of each label among the labels of its enum. It is not `enumsortorder`: ALTER
    /// TYPE can give all labels a new `enumsortorder`, and a rollback takes them back.
    /// It keeps the labels of dropped types, because an index can still hold a deleted key.
    places: RwLock<HashMap<Oid, usize>>,
    /// `uncommitted_enum_types` and `uncommitted_enum_values` of `pg_enum.c`: the enums that a
    /// running transaction created, and the labels that it added to an older enum. The oid of a
    /// rolled-back row stays here until a new row gets the oid. No catalog has it, so no one
    /// asks for it.
    uncommitted: RwLock<HashSet<Oid>>,
}

impl EnumLabels {
    /// `labels` are all labels of one enum in a schema version, in their order.
    ///
    /// Two labels never change their order. So an old schema version has nothing new, and must
    /// not remove the place of a newer label. When a label is new, no other label of the enum is
    /// missing from `labels`, except a rolled-back one, which no key has.
    pub(crate) fn set_order(&self, labels: &[Oid]) {
        let mut places = self.places.write();
        let known: Vec<_> = labels.iter().map(|label| places.get(label)).collect();
        if known.iter().all(Option::is_some) && known.is_sorted_by(|a, b| a < b) {
            return;
        }
        places.extend(labels.iter().copied().zip(0..));
    }

    /// The order of two labels of one enum. None when a label is not known. It reads both places
    /// under one lock, because [Self::set_order] can change both.
    pub(crate) fn compare(&self, a: Oid, b: Oid) -> Option<Ordering> {
        let places = self.places.read();
        Some(places.get(&a)?.cmp(places.get(&b)?))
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
