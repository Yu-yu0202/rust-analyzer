//! Experimental replay of a crate's definition map from source-anchored declarations.

use std::collections::BTreeMap;

use base_db::{Crate, CrateOrigin, SourceDatabase, TargetKind};
use cfg::CfgAtom;
use rustc_hash::FxHashMap;
use serde::{Deserialize, Serialize};
use syntax::ast::{HasAttrs, HasModuleItem, HasName, HasVisibility, VisibilityKind};

use super::{
    DefMap, DefMapCrateData, LocalDefMap, ModuleData, ModuleOrigin, ModulesMap,
    crate_local_def_map, mod_resolution::ModDir,
};
use crate::{
    AdtId, AstId, EnumLoc, ImplLoc, Intern, Lookup, ModuleDefId, ModuleId, ModuleIdLt, StructLoc,
    TraitLoc, UseLoc,
    item_scope::{ImportId, ImportOrExternCrate, ItemScope, PerNsGlobImports},
    item_tree::TreeId,
    per_ns::PerNs,
    visibility::{Visibility, VisibilityExplicitness},
};
use hir_expand::{EditionedFileId, HirFileId, name::Name};
use la_arena::{Idx, RawIdx};
use syntax::{AstNode, TextRange, ast};

const FORMAT: &str = "rustable-root-def-map-v2";

/// Trusted experimental snapshot of a single library's supported module scopes.
#[derive(Debug, Serialize, Deserialize)]
pub struct RootScopeSnapshot {
    format: String,
    key: ScopeKey,
    scope: Scope,
    children: BTreeMap<String, Child>,
    reexports: Vec<Reexport>,
}

#[derive(Debug, Serialize, Deserialize)]
struct Scope {
    declarations: Vec<Declaration>,
    impls: Vec<Impl>,
}

#[derive(Debug, Serialize, Deserialize)]
struct Child {
    range: [u32; 2],
    source: SourceKey,
    scope: Scope,
}

#[derive(Debug, PartialEq, Eq, Serialize, Deserialize)]
struct Reexport {
    range: [u32; 2],
    child: String,
    item: String,
    alias: String,
}

#[derive(Debug, PartialEq, Eq, Serialize, Deserialize)]
struct ScopeKey {
    source: SourceKey,
    edition: String,
    cfg: Vec<(String, Option<String>)>,
    env: Vec<(String, String)>,
}

#[derive(Debug, PartialEq, Eq, Serialize, Deserialize)]
struct SourceKey {
    path: String,
    source: String,
}

#[derive(Debug, Serialize, Deserialize)]
struct Declaration {
    name: String,
    range: [u32; 2],
    kind: Kind,
}

#[derive(Debug, Serialize, Deserialize)]
enum Kind {
    Record,
    Enum,
    Trait,
    Child,
}

#[derive(Debug, Serialize, Deserialize)]
struct Impl {
    range: [u32; 2],
    is_trait_impl: bool,
}

#[salsa::input(singleton)]
struct InstalledSnapshot {
    #[returns(ref)]
    snapshot: RootScopeSnapshot,
}

/// Installs a trusted snapshot before the fresh database runs any semantic queries.
pub fn install(db: &mut dyn SourceDatabase, snapshot: RootScopeSnapshot) {
    _ = InstalledSnapshot::new(db, snapshot);
}

/// Returns whether the crate's definition map was supplied by the replay path.
pub fn was_restored(db: &dyn SourceDatabase, krate: Crate) -> bool {
    crate_local_def_map(db, krate).def_map(db).restored
}

/// Exports a snapshot only when replay reproduces the entire collected module graph.
pub fn export(db: &dyn SourceDatabase, krate: Crate) -> Option<RootScopeSnapshot> {
    let key = scope_key(db, krate)?;
    let pair = crate_local_def_map(db, krate);
    let map = pair.def_map(db);
    if map.block.is_some()
        || map.prelude.is_some()
        || !map.macro_use_prelude.is_empty()
        || !map.derive_helpers_in_scope.is_empty()
        || !map.macro_def_to_macro_id.is_empty()
        || !map.diagnostics.is_empty()
        || *map.data != DefMapCrateData::new(krate.data(db).edition)
        || pair.local(db) != LocalDefMap::EMPTY
    {
        return None;
    }
    let module = &map[map.root];
    let ModuleOrigin::CrateRoot { definition } = module.origin else { return None };
    let scope = export_scope(db, definition.into(), &module.scope, true)?;
    let mut children = BTreeMap::new();
    for (name, child) in &module.children {
        let child = &map[*child];
        let ModuleOrigin::File { definition: file, .. } = child.origin else { return None };
        if !child.children.is_empty() {
            return None;
        }
        _ = children.insert(
            name.as_str().to_owned(),
            Child {
                range: pack_range(child.declaration_source_range(db)?.value),
                source: source_key(db, file.file_id(db))?,
                scope: export_scope(db, file.into(), &child.scope, false)?,
            },
        );
    }
    let mut reexports = Vec::new();
    for (name, item) in module.scope.types() {
        let Some(import) = item.import else { continue };
        let loc = import.import()?.use_.lookup(db);
        if loc.container != map.root || loc.id.file_id != HirFileId::from(definition) {
            return None;
        }
        let reexport = reexport_from_ast(&loc.id.to_node(db))?;
        if name.as_str() != reexport.alias {
            return None;
        }
        reexports.push(reexport);
    }
    reexports.sort_unstable_by_key(|reexport| reexport.range);
    let snapshot = RootScopeSnapshot { format: FORMAT.into(), key, scope, children, reexports };
    // Compare the entire module graph and scopes, including import origins.
    // Reuse existing tracked module IDs during this check.
    (snapshot.build_modules(db, map, true)? == map.modules).then_some(snapshot)
}

fn export_scope(
    db: &dyn SourceDatabase,
    file: HirFileId,
    scope: &ItemScope,
    allow_children: bool,
) -> Option<Scope> {
    let names: FxHashMap<_, _> = scope
        .types()
        .filter(|(_, item)| item.import.is_none())
        .map(|(name, item)| (item.def, name))
        .collect();
    let mut declarations = Vec::new();
    for def in scope.declarations() {
        let (kind, range) = match def {
            ModuleDefId::AdtId(AdtId::StructId(id)) => {
                let id = id.lookup(db).id;
                if id.file_id != file {
                    return None;
                }
                (Kind::Record, id.to_range(db))
            }
            ModuleDefId::AdtId(AdtId::EnumId(id)) => {
                let id = id.lookup(db).id;
                if id.file_id != file {
                    return None;
                }
                (Kind::Enum, id.to_range(db))
            }
            ModuleDefId::TraitId(id) => {
                let id = id.lookup(db).id;
                if id.file_id != file {
                    return None;
                }
                (Kind::Trait, id.to_range(db))
            }
            ModuleDefId::ModuleId(id) if allow_children => {
                let declaration = id.def_map(db)[id].origin.declaration()?;
                if declaration.file_id != file {
                    return None;
                }
                (Kind::Child, declaration.to_range(db))
            }
            _ => return None,
        };
        declarations.push(Declaration {
            name: names.get(&def)?.as_str().to_owned(),
            range: pack_range(range),
            kind,
        });
    }
    let trait_impls: rustc_hash::FxHashSet<_> = scope.trait_impls().collect();
    let mut impls = Vec::new();
    for id in scope.impls() {
        let loc = id.lookup(db);
        if loc.id.file_id != file {
            return None;
        }
        impls.push(Impl {
            range: pack_range(loc.id.to_range(db)),
            is_trait_impl: trait_impls.contains(&id),
        });
    }
    Some(Scope { declarations, impls })
}

pub(super) fn restore(db: &dyn SourceDatabase, map: &mut DefMap) -> bool {
    let Some(input) = InstalledSnapshot::try_get(db) else { return false };
    let snapshot = input.snapshot(db);
    if snapshot.format != FORMAT || !scope_key(db, map.krate).is_some_and(|key| snapshot.key == key)
    {
        return false;
    }
    let Some(modules) = snapshot.build_modules(db, map, false) else { return false };
    map.modules = modules;
    true
}

impl RootScopeSnapshot {
    fn build_modules(
        &self,
        db: &dyn SourceDatabase,
        map: &DefMap,
        reuse_ids: bool,
    ) -> Option<ModulesMap> {
        let definition = map.krate.root_file_id(db);
        let file: HirFileId = definition.into();
        let ast_ids = file.ast_id_map(db);
        let root = map.root;
        let mut items = items_by_range(db, definition)?;
        let mut modules = ModulesMap::new();
        let mut root_module =
            ModuleData::new(ModuleOrigin::CrateRoot { definition }, Visibility::Public, None);
        let mut module_declarations = BTreeMap::new();
        for (child_name, child) in &self.children {
            let ast::Item::Module(item) = items.remove(&child.range)? else { return None };
            if item.attrs().next().is_some()
                || item.item_list().is_some()
                || item.semicolon_token().is_none()
                || item.name()?.text() != child_name.as_str()
            {
                return None;
            }
            let name = Name::new_root(child_name);
            let visibility = match item.visibility().map(|vis| vis.kind()) {
                None => Visibility::Module(root, VisibilityExplicitness::Implicit),
                Some(VisibilityKind::Pub) => Visibility::Public,
                _ => return None,
            };
            let (child_file, is_mod_rs, _) =
                ModDir::root().resolve_declaration(db, file, &name, None).ok()?;
            if source_key(db, child_file.file_id(db))? != child.source {
                return None;
            }
            let id = if reuse_ids {
                *map[root].children.get(&name)?
            } else {
                // SAFETY: As in the collector, this module is created within the
                // definition-map query and retained only in that database.
                unsafe {
                    ModuleIdLt::new(db, map.krate, None, Some(root), name.clone()).to_static()
                }
            };
            let origin = ModuleOrigin::File {
                is_mod_rs,
                declaration: ast_ids.ast_id(&item),
                declaration_tree_id: TreeId::new(file, None),
                definition: child_file,
            };
            let mut data = ModuleData::new(origin, visibility, Some(root));
            let mut child_items = items_by_range(db, child_file)?;
            data.scope =
                child.scope.build(db, child_file, id, &mut child_items, BTreeMap::new())?;
            if !child_items.is_empty() {
                return None;
            }
            _ = root_module.children.insert(name, id);
            _ = module_declarations.insert(child.range, (child_name.as_str(), id, visibility));
            _ = modules.insert(id, data);
        }
        root_module.scope =
            self.scope.build(db, definition, root, &mut items, module_declarations)?;
        let mut glob_imports = PerNsGlobImports::default();
        for export in &self.reexports {
            let ast::Item::Use(item) = items.remove(&export.range)? else { return None };
            if reexport_from_ast(&item)? != *export {
                return None;
            }
            let child = root_module.children.get(&Name::new_root(&export.child))?;
            let target = modules[*child].scope.get(&Name::new_root(&export.item));
            let def = target
                .types
                .filter(|entry| entry.vis == Visibility::Public && entry.import.is_none())?
                .def;
            let loc = UseLoc { container: root, id: AstId::new(file, ast_ids.ast_id(&item)) };
            // A non-grouped, non-glob use lowers to exactly one use-tree node.
            let import = ImportId { use_: loc.intern(db), idx: Idx::from_raw(RawIdx::from_u32(0)) };
            if !root_module.scope.push_res_with_import(
                &mut glob_imports,
                (root, Name::new_root(&export.alias)),
                PerNs::types(def, Visibility::Public, None),
                Some(ImportOrExternCrate::Import(import)),
            ) {
                return None;
            }
        }
        if !items.is_empty() {
            return None;
        }
        _ = modules.insert(root, root_module);
        Some(modules)
    }
}

type Items = BTreeMap<[u32; 2], ast::Item>;

fn items_by_range(db: &dyn SourceDatabase, file: EditionedFileId) -> Option<Items> {
    let parsed = file.parse(db).tree();
    if parsed.attrs().next().is_some() {
        return None;
    }
    Some(parsed.items().map(|item| (pack_range(item.syntax().text_range()), item)).collect())
}

impl Scope {
    fn build(
        &self,
        db: &dyn SourceDatabase,
        definition: EditionedFileId,
        root: ModuleId,
        items: &mut Items,
        mut modules: BTreeMap<[u32; 2], (&str, ModuleId, Visibility)>,
    ) -> Option<ItemScope> {
        let file: HirFileId = definition.into();
        let ast_ids = file.ast_id_map(db);
        let mut scope = ItemScope::default();
        let mut glob_imports = PerNsGlobImports::default();
        for decl in &self.declarations {
            if matches!(decl.kind, Kind::Child) {
                let (name, id, vis) = modules.remove(&decl.range)?;
                if name != decl.name {
                    return None;
                }
                let def = ModuleDefId::from(id);
                if !scope.push_res_with_import(
                    &mut glob_imports,
                    (root, Name::new_root(name)),
                    PerNs::types(def, vis, None),
                    None,
                ) {
                    return None;
                }
                scope.declare(def);
                continue;
            }
            let (definition, name): (ModuleDefId, _) =
                match (&decl.kind, &items.remove(&decl.range)?) {
                    (Kind::Record, ast::Item::Struct(item))
                        if plain_public(item)
                            && matches!(
                                item.field_list(),
                                Some(ast::FieldList::RecordFieldList(_))
                            ) =>
                    {
                        (
                            StructLoc {
                                container: root,
                                id: AstId::new(file, ast_ids.ast_id(item)),
                            }
                            .intern(db)
                            .into(),
                            item.name()?,
                        )
                    }
                    (Kind::Enum, ast::Item::Enum(item)) if plain_public(item) => (
                        EnumLoc { container: root, id: AstId::new(file, ast_ids.ast_id(item)) }
                            .intern(db)
                            .into(),
                        item.name()?,
                    ),
                    (Kind::Trait, ast::Item::Trait(item)) if plain_public(item) => (
                        TraitLoc { container: root, id: AstId::new(file, ast_ids.ast_id(item)) }
                            .intern(db)
                            .into(),
                        item.name()?,
                    ),
                    _ => return None,
                };
            if name.text() != decl.name {
                return None;
            }
            let name = Name::new_root(&decl.name);
            if !scope.push_res_with_import(
                &mut glob_imports,
                (root, name),
                PerNs::types(definition, Visibility::Public, None),
                None,
            ) {
                return None;
            }
            scope.declare(definition);
        }
        for saved in &self.impls {
            let ast::Item::Impl(item) = items.remove(&saved.range)? else { return None };
            if item.attrs().next().is_some() || item.trait_().is_some() != saved.is_trait_impl {
                return None;
            }
            let loc = ImplLoc { container: root, id: AstId::new(file, ast_ids.ast_id(&item)) };
            scope.define_impl(loc.intern(db), saved.is_trait_impl);
        }
        modules.is_empty().then_some(scope)
    }
}

fn reexport_from_ast(item: &ast::Use) -> Option<Reexport> {
    if !plain_public(item) {
        return None;
    }
    let tree = item.use_tree()?;
    if tree.use_tree_list().is_some() || tree.star_token().is_some() {
        return None;
    }
    let path = tree.path()?;
    if path.first_qualifier_or_self().segment()?.coloncolon_token().is_some() {
        return None;
    }
    let mut segments = path.segments();
    let child = segments.next()?.name_ref()?.text().to_string();
    let name = segments.next()?.name_ref()?.text().to_string();
    if segments.next().is_some() {
        return None;
    }
    let alias = match tree.rename() {
        Some(rename) => rename.name()?.text().to_string(),
        None => name.clone(),
    };
    Some(Reexport { range: pack_range(item.syntax().text_range()), child, item: name, alias })
}

fn plain_public(item: &(impl HasAttrs + HasVisibility)) -> bool {
    item.attrs().next().is_none()
        && item
            .visibility()
            .is_some_and(|visibility| matches!(visibility.kind(), VisibilityKind::Pub))
}

/// Returns the virtual crate root path for supported input configurations.
pub fn root_path(db: &dyn SourceDatabase, krate: Crate) -> Option<String> {
    let data = krate.data(db);
    if !matches!(data.origin, CrateOrigin::Library { .. })
        || !matches!(data.target_kind, TargetKind::Lib { is_proc_macro: false })
        || !data.dependencies.is_empty()
        || !data.crate_attrs.is_empty()
    {
        return None;
    }
    virtual_path(db, data.root_file_id)
}

/// Returns the source path of a file in a virtual library root.
pub fn virtual_path(db: &dyn SourceDatabase, file: base_db::FileId) -> Option<String> {
    let root = db.file_source_root(file).source_root_id(db);
    let sources = db.source_root(root).source_root(db);
    let path = sources.path_for_file(&file)?;
    (sources.is_library && path.as_path().is_none()).then(|| path.to_string())
}

fn source_key(db: &dyn SourceDatabase, file: base_db::FileId) -> Option<SourceKey> {
    Some(SourceKey {
        path: virtual_path(db, file)?,
        source: db.file_text(file).text(db).to_string(),
    })
}

fn scope_key(db: &dyn SourceDatabase, krate: Crate) -> Option<ScopeKey> {
    let path = root_path(db, krate)?;
    let data = krate.data(db);
    let mut cfg = krate
        .cfg_options(db)
        .clone()
        .into_iter()
        .map(|atom| match atom {
            CfgAtom::Flag(name) => (name.to_string(), None),
            CfgAtom::KeyValue { key, value } => (key.to_string(), Some(value.to_string())),
        })
        .collect::<Vec<_>>();
    cfg.sort_unstable();
    let mut env = krate
        .env(db)
        .into_iter()
        .map(|(key, value)| (key.clone(), value.clone()))
        .collect::<Vec<_>>();
    env.sort_unstable();
    Some(ScopeKey {
        source: SourceKey { path, source: db.file_text(data.root_file_id).text(db).to_string() },
        edition: data.edition.to_string(),
        cfg,
        env,
    })
}

fn pack_range(range: TextRange) -> [u32; 2] {
    [range.start().into(), range.end().into()]
}
