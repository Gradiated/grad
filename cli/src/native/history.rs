//! Private, device-local conversation snapshots. Never store authentication or reasoning.
use super::*;
use rusqlite::{params, Connection};

#[derive(Serialize, Deserialize)]
pub struct Session {
    pub id: String,
    pub model: String,
    pub target: String,
    pub messages: Vec<Value>,
}
fn db() -> CliResult<Connection> {
    let c = Connection::open(root()?.join("history.sqlite3")).map_err(err)?;
    c.busy_timeout(Duration::from_secs(3)).map_err(err)?;
    c.execute_batch("PRAGMA journal_mode=WAL;
      CREATE TABLE IF NOT EXISTS chats(id TEXT PRIMARY KEY, model TEXT NOT NULL, target TEXT NOT NULL, messages TEXT NOT NULL, updated INTEGER NOT NULL);").map_err(err)?;
    Ok(c)
}
impl Session {
    pub fn new(model: String, target: &str) -> CliResult<Self> {
        let mut bytes = [0u8; 12];
        getrandom::getrandom(&mut bytes).map_err(err)?;
        Ok(Self {
            id: hex::encode(bytes),
            model,
            target: target.into(),
            messages: vec![],
        })
    }
    pub fn load(id: &str) -> CliResult<Self> {
        let (id,model,target,raw):(String,String,String,String)=db()?.query_row("SELECT id,model,target,messages FROM chats WHERE ?1='latest' OR id=?1 ORDER BY updated DESC,rowid DESC LIMIT 1",[id],|r|Ok((r.get(0)?,r.get(1)?,r.get(2)?,r.get(3)?))).map_err(|_|CliError::usage("No matching chat. Run grad chat --list"))?;
        Ok(Self {
            id,
            model,
            target,
            messages: serde_json::from_str(&raw).map_err(err)?,
        })
    }
    pub fn save(&self, messages: &[Value]) -> CliResult {
        db()?.execute("INSERT INTO chats VALUES(?1,?2,?3,?4,unixepoch()) ON CONFLICT(id) DO UPDATE SET messages=excluded.messages, updated=excluded.updated",params![self.id,self.model,self.target,serde_json::to_string(messages).map_err(err)?]).map_err(err)?;
        Ok(())
    }
}
pub fn list(ctx: &Ctx, search: Option<String>) -> CliResult {
    let c = db()?;
    let mut statement=c.prepare("SELECT id,model,target,updated FROM chats WHERE instr(lower(messages),lower(?1))>0 ORDER BY updated DESC,rowid DESC LIMIT 100").map_err(err)?;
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
