//! Local names point to immutable bundles. The workspace owns queued artifacts.
//! Direct training never starts that server or writes to its database.
use super::*;
use rusqlite::{params, Connection, OpenFlags};
use std::collections::BTreeMap;

#[derive(Debug, Clone, Serialize)]
pub struct Artifact {
    pub id: String,
    pub name: String,
    pub base_model: String,
    pub format: String,
    pub sha256: String,
    pub run_id: String,
    pub size_bytes: u64,
    pub selected: bool,
    #[serde(skip)]
    pub path: PathBuf,
    #[serde(skip)]
    created: i64,
}

fn index() -> CliResult<Connection> {
    let c = Connection::open(root()?.join("library.sqlite3")).map_err(err)?;
    init(&c)?;
    Ok(c)
}

fn init(c: &Connection) -> CliResult {
    c.busy_timeout(Duration::from_secs(3)).map_err(err)?;
    c.execute_batch(
        "CREATE TABLE IF NOT EXISTS bundles(
        id TEXT PRIMARY KEY, name TEXT NOT NULL, base TEXT NOT NULL, format TEXT NOT NULL,
        digest TEXT NOT NULL, run TEXT NOT NULL, path TEXT NOT NULL, created INTEGER NOT NULL);
        CREATE TABLE IF NOT EXISTS pins(name TEXT PRIMARY KEY, id TEXT NOT NULL);",
    )
    .map_err(err)?;
    Ok(())
}

pub fn name(raw: &str) -> CliResult<String> {
    let s = workspace_name(raw)?;
    if s.ends_with(".gguf") || s.ends_with(".tar.gz") {
        return Err(CliError::usage(
            "The suffixes .gguf and .tar.gz are reserved for files.",
        ));
    }
    Ok(s)
}

pub fn workspace_name(raw: &str) -> CliResult<String> {
    let s = raw.trim().to_ascii_lowercase();
    if !s.starts_with(|c: char| c.is_ascii_alphanumeric())
        || !s
            .chars()
            .all(|c| c.is_ascii_alphanumeric() || matches!(c, '-' | '_' | '.'))
    {
        return Err(CliError::usage("Use a local model name with letters, digits, dots, underscores or hyphens, starting with a letter or digit. The suffixes .gguf and .tar.gz are reserved for files."));
    }
    Ok(s)
}

pub fn register(raw: &str, base: &str, data: &Value) -> CliResult<String> {
    insert(&index()?, name(raw)?, base, data, false)
}

// A downloaded copy is available by digest. It must not change the default
// or @latest for a locally trained model, even when fetched years later.
pub(super) fn cache(raw: &str, base: &str, data: &Value) -> CliResult<String> {
    insert(&index()?, workspace_name(raw)?, base, data, true)
}

fn insert(
    db: &Connection,
    name: String,
    base: &str,
    data: &Value,
    cached: bool,
) -> CliResult<String> {
    let digest = data["sha256"]
        .as_str()
        .ok_or_else(|| err("Missing bundle checksum"))?;
    let path = Path::new(
        data["artifact"]
            .as_str()
            .ok_or_else(|| err("Missing bundle path"))?,
    )
    .canonicalize()?;
    let run = data["run_id"]
        .as_str()
        .or_else(|| {
            path.parent()
                .and_then(Path::file_name)
                .and_then(|v| v.to_str())
        })
        .unwrap_or_default();
    let id = format!("{name}@{digest}");
    let path = path
        .to_str()
        .ok_or_else(|| err("Bundle path must be UTF-8"))?;
    db.execute(
            "INSERT INTO bundles(id,name,base,format,digest,run,path,created)
         VALUES(?1,?2,?3,?4,?5,?6,?7,CASE WHEN ?8 THEN 0 ELSE CAST(unixepoch('subsec')*1000 AS INTEGER) END)
         ON CONFLICT(id) DO UPDATE SET path=excluded.path,
           rowid=CASE WHEN bundles.created=0 THEN (SELECT max(rowid)+1 FROM bundles) ELSE bundles.rowid END,
           run=CASE WHEN ?8 AND bundles.created<>0 THEN bundles.run ELSE excluded.run END,
           created=CASE WHEN bundles.created=0 THEN excluded.created ELSE bundles.created END",
            params![id, name, base, data["format"].as_str(), digest, run, path, cached],
        )
        .map_err(err)?;
    Ok(id)
}

fn queued(dir: &Path, rows: &mut Vec<Artifact>) -> CliResult {
    let path = dir.join("workspace.sqlite3");
    if !path.try_exists()? {
        return Ok(());
    }
    let db = Connection::open_with_flags(path, OpenFlags::SQLITE_OPEN_READ_ONLY).map_err(err)?;
    // Read a single SQLite snapshot. No HTTP, credentials or per-artifact requests.
    let mut q = db
        .prepare(
            "SELECT id,run,body->>'name',body->>'base_model',body->>'format',body->>'sha256',
        CAST(unixepoch(body->>'created_at','subsec')*1000 AS INTEGER)
        FROM artifacts WHERE body->>'format' IN ('peft_lora','merged_safetensors')",
        )
        .map_err(err)?;
    let entries = q
        .query_map([], |r| {
            let run_id: String = r.get(1)?;
            Ok(Artifact {
                id: r.get::<_, String>(0)?.to_ascii_lowercase(),
                name: r.get::<_, String>(2)?.to_ascii_lowercase(),
                base_model: r.get(3)?,
                format: r.get(4)?,
                sha256: r.get(5)?,
                created: r.get(6)?,
                path: dir.join("runs").join(&run_id).join("artifact.grad.tar.gz"),
                run_id,
                size_bytes: 0,
                selected: false,
            })
        })
        .map_err(err)?;
    for item in entries {
        let a = item.map_err(err)?;
        if name(&a.name).is_ok() {
            rows.push(a)
        }
    }
    Ok(())
}

pub fn list() -> CliResult<Vec<Artifact>> {
    let db = index()?;
    let mut q = db
        .prepare(
            "SELECT id,name,base,format,digest,run,path,created FROM bundles ORDER BY rowid DESC",
        )
        .map_err(err)?;
    let mut rows = q
        .query_map([], |r| {
            Ok(Artifact {
                id: r.get(0)?,
                name: r.get(1)?,
                base_model: r.get(2)?,
                format: r.get(3)?,
                sha256: r.get(4)?,
                run_id: r.get(5)?,
                path: PathBuf::from(r.get::<_, String>(6)?),
                created: r.get(7)?,
                selected: false,
                size_bytes: 0,
            })
        })
        .map_err(err)?
        .collect::<Result<Vec<_>, _>>()
        .map_err(err)?;
    queued(&crate::local::data_dir()?.join("workspace"), &mut rows)?;
    let mut pins = db
        .prepare("SELECT name,id FROM pins")
        .map_err(err)?
        .query_map([], |r| Ok((r.get::<_, String>(0)?, r.get::<_, String>(1)?)))
        .map_err(err)?
        .collect::<Result<BTreeMap<_, _>, _>>()
        .map_err(err)?;
    select(&mut rows, &mut pins);
    Ok(rows)
}

fn select(rows: &mut [Artifact], pins: &mut BTreeMap<String, String>) {
    // Stable sort preserves most recently downloaded order within the cache
    // (created = 0), behind all locally produced versions.
    rows.sort_by_key(|row| std::cmp::Reverse(row.created));
    for row in rows {
        row.size_bytes = row
            .path
            .metadata()
            .ok()
            .filter(|m| m.is_file())
            .map_or(0, |m| m.len());
        if row.size_bytes == 0 && !pins.contains_key(&row.name) {
            row.selected = false;
            continue;
        }
        row.selected = *pins
            .entry(row.name.clone())
            .or_insert_with(|| row.id.clone())
            == row.id;
    }
}

/// Keep missing registrations addressable for inspection and cache cleanup.
/// Model loading separately requires the resolved bundle to exist.
pub fn resolve(raw: &str) -> CliResult<Artifact> {
    let id = raw.trim().to_ascii_lowercase();
    let latest = id.strip_suffix("@latest");
    let mut missing = None;
    for row in list()? {
        if row.id == id
            || (row.name == id && row.selected)
            || (row.size_bytes > 0 && latest == Some(row.name.as_str()))
        {
            return Ok(row);
        }
        if missing.is_none()
            && row.size_bytes == 0
            && (row.name == id || latest == Some(row.name.as_str()))
        {
            missing = Some(row);
        }
    }
    missing.ok_or_else(|| {
        CliError::general("unknown_model", format!("Unknown local model '{id}'"))
            .hint("Run grad models list --local")
    })
}

pub fn use_version(ctx: &Ctx, raw: &str) -> CliResult {
    let db = index()?;
    let normalized = raw.trim().to_ascii_lowercase();
    if let Some(name) = normalized.strip_suffix("@latest") {
        let rows = list()?;
        let latest = rows.iter().find(|a| a.name == name && a.size_bytes > 0);
        let cleared = db
            .execute("DELETE FROM pins WHERE name=?", [name])
            .map_err(err)?;
        if latest.is_none() {
            if cleared == 0 && !rows.iter().any(|a| a.name == name) {
                return Err(CliError::general(
                    "unknown_model",
                    format!("Unknown local model '{name}'"),
                ));
            }
            ctx.out
                .line(format!("{name} will follow the next available version."));
            return ctx.out.done(&json!({"model":name,"version":null}));
        }
        let version = latest.map(|a| &a.id);
        ctx.out
            .line(format!("{name} now follows the latest available version."));
        return ctx.out.done(&json!({"model":name,"version":version}));
    }
    let a = resolve(raw)?;
    if a.size_bytes == 0 {
        return Err(err(
            "This bundle is missing. Restore the original training run first.",
        ));
    }
    db.execute(
        "INSERT OR REPLACE INTO pins VALUES(?,?)",
        params![a.name, a.id],
    )
    .map_err(err)?;
    ctx.out
        .line(format!("{} now selects {} for new sessions.", a.name, a.id));
    ctx.out.done(&json!({"model":a.name,"version":a.id}))
}

#[test]
fn selection_is_per_name_and_never_redirects_a_missing_pin() {
    fn artifact(name: &str, created: i64) -> Artifact {
        Artifact {
            id: format!("{name}@{created}"),
            name: name.into(),
            created,
            base_model: "qwen".into(),
            format: "peft_lora".into(),
            sha256: String::new(),
            run_id: String::new(),
            size_bytes: 0,
            selected: false,
            path: std::env::current_exe().unwrap(),
        }
    }
    let mut entries = [artifact("red", 1), artifact("blue", 3), artifact("red", 2)];
    select(&mut entries, &mut BTreeMap::new());
    assert_eq!(
        entries
            .iter()
            .filter(|a| a.selected)
            .map(|a| a.id.as_str())
            .collect::<Vec<_>>(),
        ["blue@3", "red@2"]
    );
    let mut copies = [artifact("red", 0), artifact("red", 1)];
    let mut downloads = [artifact("blue", 0), artifact("blue", 0)];
    downloads[0].id = "blue@a".to_owned();
    downloads[1].id = "blue@z".to_owned();
    select(&mut downloads, &mut BTreeMap::new());
    assert_eq!(downloads.iter().find(|r| r.selected).unwrap().id, "blue@a");
    select(&mut copies, &mut BTreeMap::new());
    assert_eq!(copies.iter().find(|r| r.selected).unwrap().id, "red@1");
    entries[1].path = PathBuf::new();
    select(&mut entries, &mut BTreeMap::new());
    assert_eq!(
        entries
            .iter()
            .find(|a| a.selected && a.name == "red")
            .unwrap()
            .id,
        "red@1"
    );
    entries[1].path = std::env::current_exe().unwrap();
    entries[2].path = PathBuf::new();
    select(
        &mut entries,
        &mut BTreeMap::from([
            ("red".into(), "red@1".into()),
            ("blue".into(), "blue@0".into()),
        ]),
    );
    assert_eq!(
        entries
            .iter()
            .filter(|a| a.selected)
            .map(|a| a.id.as_str())
            .collect::<Vec<_>>(),
        ["red@1"]
    );
}

#[test]
fn model_names_cannot_shadow_files_or_catalog_ids() {
    for raw in [
        "../dir",
        "qwen/model",
        "file.gguf",
        "adapter.grad.tar.gz",
        "work@version",
        "",
        "name\nline",
    ] {
        assert!(name(raw).is_err());
    }
    assert_eq!(name("My-Tune").unwrap(), "my-tune");
}

#[test]
fn explicit_pull_reorders_cached_digests_without_changing_training_provenance() {
    let c = Connection::open_in_memory().unwrap();
    init(&c).unwrap();
    let put = |digest: &str, cached: bool| {
        let data = json!({"sha256":digest,"artifact":std::env::current_exe().unwrap(),"format":"peft_lora","run_id":if cached{"workspace"}else{"mine"}});
        insert(&c, "support".into(), "tiny", &data, cached).unwrap()
    };
    let newest = || {
        c.query_row(
            "SELECT digest FROM bundles ORDER BY rowid DESC LIMIT 1",
            [],
            |row| row.get::<_, String>(0),
        )
        .unwrap()
    };
    put("a", true);
    put("b", true);
    assert_eq!(newest(), "b");
    put("a", true);
    assert_eq!(newest(), "a");
    put("a", false);
    put("b", true);
    put("a", true);
    assert_eq!(newest(), "b");
    assert_eq!(
        c.query_row("SELECT run FROM bundles WHERE digest='a'", [], |row| row
            .get::<_, String>(
            0
        ))
        .unwrap(),
        "mine"
    );
}
