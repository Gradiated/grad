//! Private, device-local conversation snapshots. Never store authentication or reasoning.
use super::*;
use rusqlite::{params, Connection, OptionalExtension};
use std::cell::Cell;

pub struct Session {
    revision: Cell<i64>,
    pub id: String,
    pub model: String,
    pub binding: Option<String>,
    pub target: String,
    pub messages: Vec<Value>,
}
fn db() -> CliResult<Connection> {
    let c = Connection::open(root()?.join("history.sqlite3")).map_err(err)?;
    initialize(&c)?;
    Ok(c)
}
fn initialize(c: &Connection) -> CliResult {
    c.busy_timeout(Duration::from_secs(3)).map_err(err)?;
    c.execute_batch("PRAGMA journal_mode=WAL;
      CREATE TABLE IF NOT EXISTS chats(id TEXT PRIMARY KEY, model TEXT NOT NULL, target TEXT NOT NULL, messages TEXT NOT NULL, updated INTEGER NOT NULL);").map_err(err)?;
    let tx = rusqlite::Transaction::new_unchecked(c, rusqlite::TransactionBehavior::Immediate)
        .map_err(err)?;
    if !tx.column_exists(None, "chats", "binding").map_err(err)? {
        tx.execute("ALTER TABLE chats ADD COLUMN binding TEXT", [])
            .map_err(err)?;
    }
    tx.commit().map_err(err)?;
    Ok(())
}
impl Session {
    pub fn new(model: String, target: &str) -> CliResult<Self> {
        let mut bytes = [0u8; 12];
        getrandom::getrandom(&mut bytes).map_err(err)?;
        Ok(Self {
            revision: Cell::new(0),
            id: hex::encode(bytes),
            model,
            binding: None,
            target: target.into(),
            messages: vec![],
        })
    }
    pub fn load(id: &str, target: &str) -> CliResult<Self> {
        Self::read(&db()?, id, target)
    }
    fn read(conn: &Connection, id: &str, target: &str) -> CliResult<Self> {
        let (revision, id, model, target, raw, binding): (
            i64,
            String,
            String,
            String,
            String,
            Option<String>,
        ) = conn
            .query_row(
                "SELECT rowid,id,model,target,messages,binding FROM chats
             WHERE (?1='latest' AND target=?2) OR id=?1 ORDER BY rowid DESC LIMIT 1",
                [id, target],
                |r| {
                    Ok((
                        r.get(0)?,
                        r.get(1)?,
                        r.get(2)?,
                        r.get(3)?,
                        r.get(4)?,
                        r.get(5)?,
                    ))
                },
            )
            .optional()
            .map_err(err)?
            .ok_or_else(|| CliError::usage("No matching chat. Run grad chat --list"))?;
        Ok(Self {
            revision: Cell::new(revision),
            id,
            model,
            target,
            binding,
            messages: serde_json::from_str(&raw).map_err(err)?,
        })
    }
    pub fn save(&self, messages: &[Value]) -> CliResult {
        self.write(&db()?, messages)
    }
    fn write(&self, conn: &Connection, messages: &[Value]) -> CliResult {
        // SQLite assigns a fresh rowid to each attempted insert. Move the
        // previous row to that position only if the reader is still current.
        let next=conn.query_row(
            "INSERT INTO chats(id,model,target,messages,updated,binding) VALUES(?1,?2,?3,?4,unixepoch(),?6)
             ON CONFLICT(id) DO UPDATE SET messages=excluded.messages,
                 updated=excluded.updated,rowid=excluded.rowid
             WHERE chats.rowid=?5 RETURNING rowid",
            params![self.id,self.model,self.target,serde_json::to_string(messages).map_err(err)?,self.revision.get(),self.binding],
            |row| row.get::<_,i64>(0)
        ).optional().map_err(err)?.ok_or_else(||CliError::general("chat_conflict","Another session updated this chat. Resume it again to see the latest messages."))?;
        self.revision.set(next);
        Ok(())
    }
}
pub fn list(ctx: &Ctx, search: Option<String>) -> CliResult {
    let c = db()?;
    let mut statement = c
        .prepare(
            "SELECT id,model,target,updated FROM chats WHERE ?1='' OR EXISTS(
        SELECT 1 FROM json_each(chats.messages) AS message
        WHERE instr(lower(json_extract(message.value,'$.content')),lower(?1))>0)
        ORDER BY rowid DESC LIMIT 100",
        )
        .map_err(err)?;
    let mut rows = vec![];
    let mut result = statement.query([search.unwrap_or_default()]).map_err(err)?;
    while let Some(row) = result.next().map_err(err)? {
        let id: String = row.get(0).map_err(err)?;
        let model: String = row.get(1).map_err(err)?;
        let target: String = row.get(2).map_err(err)?;
        let updated: i64 = row.get(3).map_err(err)?;
        ctx.out.line(format!("{id}  {model}  {target}"));
        rows.push(json!({"id":id,"model":model,"target":target,"updated":updated}));
    }
    ctx.out.done(&rows)
}

#[test]
fn stale_writers_cannot_clobber_the_latest_chat() {
    let c = Connection::open_in_memory().unwrap();
    initialize(&c).unwrap();
    let a = Session::new("one".into(), "local").unwrap();
    let b = Session::new("two".into(), "local").unwrap();
    a.write(&c, &[]).unwrap();
    let stale = Session::read(&c, &a.id, "local").unwrap();
    b.write(&c, &[]).unwrap();
    a.write(&c, &[json!({"role":"assistant","content":"new"})])
        .unwrap();
    assert!(stale.write(&c, &[]).is_err());
    let cloud = Session::new("remote".into(), "cloud").unwrap();
    cloud.write(&c, &[]).unwrap();
    let latest = Session::read(&c, "latest", "local").unwrap();
    assert_eq!(latest.id, a.id);
    assert_eq!(latest.messages[0]["content"], "new");
}
