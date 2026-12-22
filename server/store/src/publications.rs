use crate::projects::{finish, replay};
use crate::{checkpoints::Release, new_id, Store, StoreError};
use serde_json::{json, Value};

type Result<T> = std::result::Result<T, StoreError>;

impl Store {
    pub async fn publications(&self, ws: &str) -> Result<Value> {
        let rows = self
            .db()
            .await?
            .query(
                "SELECT jsonb_build_object('id',id,'run_ids',run_ids,
            'created_at',created_at,'listed',listed,'forkable',checkpoint_id IS NOT NULL,
            'compare_parent',parent_publication IS NOT NULL) FROM grad_publications
            WHERE workspace_id=$1 AND revoked_at IS NULL ORDER BY created_at DESC",
                &[&ws],
            )
            .await?;
        let data = rows
            .iter()
            .map(|r| r.try_get::<_, Value>(0))
            .collect::<std::result::Result<Vec<_>, _>>()?;
        Ok(json!({"data":data}))
    }

    pub async fn public_catalog(&self, ws: &str) -> Result<Value> {
        let rows=self.db().await?.query("SELECT DISTINCT CASE WHEN p.name ~ '^[a-z0-9][a-z0-9._-]{0,63}$' AND left(p.name,4)<>'prj_' THEN p.name ELSE p.id END FROM grad_projects p JOIN grad_publications b
            ON p.id=b.project_id WHERE p.workspace_id=$1 AND b.listed AND b.revoked_at IS NULL ORDER BY 1 LIMIT 500",&[&ws]).await?;
        let data = rows
            .iter()
            .map(|r| r.try_get::<_, String>(0))
            .collect::<std::result::Result<Vec<_>, _>>()?;
        Ok(json!({"data":data}))
    }

    #[allow(clippy::too_many_arguments)]
    pub async fn publish_runs(
        &self,
        ws: &str,
        actor: &str,
        ids: &[String],
        checkpoint: Option<&str>,
        artifact: Option<&str>,
        listed: bool,
        compare_parent: bool,
        key: Option<&str>,
    ) -> Result<(Value, bool)> {
        let mut client = self.db().await?;
        let tx = client.transaction().await?;
        if let Some(saved) = replay(
            &tx,
            ws,
            key,
            &json!([
                "publish",
                actor,
                ids,
                checkpoint,
                artifact,
                listed,
                compare_parent
            ]),
        )
        .await?
        {
            return Ok(saved);
        }
        let id = new_id("pub");
        let row=tx.query_opt(
            "INSERT INTO grad_publications(id,workspace_id,run_ids,project_id,checkpoint_id,final_artifact,actor,listed,checkpoint_metadata,parent_publication)
             SELECT $1,$2,$3,j.project_id,$4,$5,$6,$7,
                 (SELECT manifest->'user_metadata' FROM grad_artifacts WHERE workspace_id=$2 AND id=$4),
                 CASE WHEN $8 THEN parent.id END FROM grad_jobs j
             LEFT JOIN grad_trainers t1 ON t1.id=j.id
             LEFT JOIN grad_fork_grants g ON g.workspace_id=j.workspace_id AND g.checkpoint_id=t1.from_checkpoint_id
             LEFT JOIN grad_publications parent ON parent.id=g.publication_id AND parent.revoked_at IS NULL
             WHERE j.workspace_id=$2 AND j.id=($3::text[])[1] AND j.project_id IS NOT NULL AND (NOT $8 OR parent.id IS NOT NULL)
             AND (SELECT count(*) FROM grad_jobs r WHERE r.workspace_id=$2 AND r.id=ANY($3) AND r.project_id IS NOT NULL)=cardinality($3)
             AND ($4::text IS NULL OR EXISTS(
                 SELECT 1 FROM grad_artifacts a JOIN grad_run_inputs i ON i.job_id=a.trainer_id
                 WHERE a.workspace_id=$2 AND a.trainer_id=j.id AND a.id=$4 AND a.kind='checkpoint'
                 AND a.manifest->>'format'='trainer_state' AND a.expired_at IS NULL
                 AND (a.expires_at IS NULL OR a.expires_at>now()) AND i.launch->'files' ? 'train.py'))
             AND ($5::text IS NULL OR EXISTS(
                 SELECT 1 FROM grad_artifacts a JOIN grad_trainers t ON t.id=j.id
                 WHERE a.workspace_id=$2 AND a.id=$5 AND a.kind='release' AND a.expired_at IS NULL
                   AND a.manifest->>'trainer_id'=j.id AND a.manifest->'step'=to_jsonb(t.step) AND a.format='peft_lora' AND j.status='completed'))
             RETURNING id", &[&id,&ws,&ids,&checkpoint,&artifact,&actor,&listed,&compare_parent]).await?;
        row.ok_or(StoreError::NotFound)?;
        finish(
            tx,
            ws,
            key,
            json!({"id":id,"forkable":checkpoint.is_some(),"listed":listed}),
        )
        .await
    }

    pub async fn revoke_publication(
        &self,
        ws: &str,
        actor: &str,
        id: &str,
        key: Option<&str>,
    ) -> Result<(Value, bool)> {
        let mut client = self.db().await?;
        let tx = client.transaction().await?;
        if let Some(saved) = replay(&tx, ws, key, &json!(["revoke", actor, id])).await? {
            return Ok(saved);
        }
        let changed=tx.execute(
            "UPDATE grad_publications SET revoked_at=coalesce(revoked_at,now()),revoked_by=coalesce(revoked_by,$3)
             WHERE workspace_id=$1 AND id=$2",&[&ws,&id,&actor]).await?;
        if changed == 0 {
            return Err(StoreError::NotFound);
        }
        finish(tx, ws, key, json!({"id":id,"revoked":true})).await
    }

    pub async fn public_project(&self, ws: &str, slug: &str) -> Result<Value> {
        let rows = self
            .db()
            .await?
            .query(
                "SELECT b.id FROM grad_publications b JOIN grad_projects p ON p.id=b.project_id
             WHERE p.workspace_id=$1 AND CASE WHEN left($2,4)='prj_' THEN p.id=$2 ELSE p.name=$2 END AND b.listed AND b.revoked_at IS NULL
             ORDER BY b.created_at DESC LIMIT 100",
                &[&ws, &slug],
            )
            .await?;
        let mut data = Vec::new();
        for row in rows {
            let id: &str = row.try_get(0)?;
            match self.publication(id, false).await {
                Ok(publication) => data.push(publication),
                Err(StoreError::NotFound) => continue,
                Err(err) => return Err(err),
            }
        }
        Ok(json!({"data":data}))
    }

    pub async fn publication(&self, id: &str, source: bool) -> Result<Value> {
        let mut client = self.db().await?;
        let tx = client.transaction().await?;
        let grant=tx.query_opt("SELECT workspace_id,run_ids,checkpoint_id,checkpoint_metadata,parent_publication FROM grad_publications
            WHERE id=$1 AND revoked_at IS NULL FOR SHARE",&[&id]).await?.ok_or(StoreError::NotFound)?;
        let ws: &str = grant.try_get(0)?;
        let ids: Vec<String> = grant.try_get(1)?;
        let checkpoint: Option<&str> = grant.try_get(2)?;
        let mut runs = Vec::new();
        if let Some(parent) = grant.try_get::<_, Option<&str>>(4)?.filter(|_| !source) {
            let owner = tx
                .query_opt(
                    "SELECT workspace_id,run_ids[1] FROM grad_publications
                WHERE id=$1 AND revoked_at IS NULL FOR SHARE",
                    &[&parent],
                )
                .await?
                .ok_or(StoreError::NotFound)?;
            let baseline = tx
                .query_one(
                    include_str!("publication.sql"),
                    &[
                        &owner.try_get::<_, String>(0)?,
                        &owner.try_get::<_, String>(1)?,
                        &None::<String>,
                        &false,
                        &None::<Value>,
                    ],
                )
                .await?;
            runs.push(baseline.try_get::<_, Value>(0)?);
        }
        for run in ids {
            let row = tx
                .query_opt(
                    include_str!("publication.sql"),
                    &[
                        &ws,
                        &run,
                        &checkpoint,
                        &source,
                        &grant.try_get::<_, Option<Value>>(3)?,
                    ],
                )
                .await?
                .ok_or(StoreError::NotFound)?;
            let data: Value = row.try_get(0)?;
            if source && data["source"].is_null() {
                return Err(StoreError::NotFound);
            }
            runs.push(data);
        }
        // Reveal an edge only when the viewer already has both endpoints.
        if runs.len() > 1 {
            let visible: Vec<&str> = runs.iter().filter_map(|r| r["id"].as_str()).collect();
            let edges = tx
                .query(
                    "SELECT t.id, coalesce(a.trainer_id,b.run_ids[1]),a.step FROM grad_trainers t
                 JOIN grad_artifacts a ON a.id=t.from_checkpoint_id AND a.workspace_id=$1
                 LEFT JOIN grad_fork_grants g ON g.workspace_id=$1 AND g.checkpoint_id=a.id
                 LEFT JOIN grad_publications b ON b.id=g.publication_id AND b.revoked_at IS NULL
                 WHERE t.id=ANY($2) AND coalesce(a.trainer_id,b.run_ids[1])=ANY($2)",
                    &[&ws, &visible],
                )
                .await?;
            for edge in edges {
                let child: &str = edge.try_get(0)?;
                if let Some(run) = runs.iter_mut().find(|r| r["id"] == child) {
                    run["parent_id"] = edge.try_get::<_, String>(1)?.into();
                    run["parent_step"] = edge.try_get::<_, i32>(2)?.into();
                }
            }
        }
        tx.commit().await?;
        Ok(json!({"id":id,"runs":runs}))
    }

    pub async fn import_publication(
        &self,
        ws: &str,
        actor: &str,
        project: &str,
        id: &str,
        key: Option<&str>,
    ) -> Result<(Value, bool)> {
        let project = self.project_id(ws, project).await?;
        let mut client = self.db().await?;
        let tx = client.transaction().await?;
        let source = tx
            .query_opt(
                "SELECT b.workspace_id,b.checkpoint_id,b.final_artifact FROM grad_publications b
            JOIN grad_artifacts a ON a.id=b.checkpoint_id AND a.workspace_id=b.workspace_id
            WHERE b.id=$1 AND revoked_at IS NULL AND a.expired_at IS NULL
            AND (a.expires_at IS NULL OR a.expires_at>now()) FOR UPDATE OF b FOR SHARE OF a",
                &[&id],
            )
            .await?
            .ok_or(StoreError::NotFound)?;
        if let Some(saved) = replay(&tx, ws, key, &json!(["fork", actor, project, id])).await? {
            return Ok(saved);
        }
        if let Some(row) = tx
            .query_opt(
                "SELECT checkpoint_id,final_artifact FROM grad_fork_grants
            WHERE project_id=$1 AND publication_id=$2",
                &[&project, &id],
            )
            .await?
        {
            return finish(tx,ws,key,json!({"checkpoint_id":row.try_get::<_,String>(0)?,"final_artifact":row.try_get::<_,Option<String>>(1)?})).await;
        }
        let owner: &str = source.try_get(0)?;
        let original: &str = source.try_get(1)?;
        let copy = new_id("ckpt");
        // New workspace-owned references pin the immutable bytes. Never copy
        // arbitrary manifest fields, original adapter IDs or storage credentials.
        tx.execute("INSERT INTO grad_artifacts(id,workspace_id,kind,step,base_model,recipe_kind,storage_key,sha256,size_bytes,manifest,created_at)
            SELECT $1,$2,'checkpoint',step,base_model,recipe_kind,storage_key,sha256,size_bytes,
             jsonb_build_object('format','trainer_state','adapter',manifest->'adapter'),now()
            FROM grad_artifacts WHERE workspace_id=$3 AND id=$4", &[&copy,&ws,&owner,&original]).await?;
        let mut final_ref = None;
        if let Some(reference) = source.try_get::<_, Option<&str>>(2)? {
            let row=tx.query_opt("SELECT base_model,recipe_kind,format,storage_key,sha256,size_bytes,
                jsonb_build_object('adapter',manifest->'adapter','format',format,'schema','grad.artifact/1')
                FROM grad_artifacts WHERE workspace_id=$1 AND id=$2 AND expired_at IS NULL FOR SHARE",
                &[&owner,&reference]).await?.ok_or(StoreError::NotFound)?;
            let release = Release {
                name: &format!("parent-{}", &copy[5..]),
                model: row.try_get(0)?,
                recipe: row.try_get(1)?,
                format: row.try_get(2)?,
                key: row.try_get(3)?,
                sha: row.try_get(4)?,
                size: row.try_get(5)?,
                manifest: &row.try_get(6)?,
                source: None,
            }
            .insert(&tx, ws)
            .await?;
            final_ref = Some(
                release["id"]
                    .as_str()
                    .ok_or(StoreError::InvalidRecord)?
                    .to_owned(),
            );
        }
        tx.execute("INSERT INTO grad_fork_grants(workspace_id,project_id,publication_id,checkpoint_id,final_artifact,actor)
             VALUES($1,$2,$3,$4,$5,$6)",&[&ws,&project,&id,&copy,&final_ref,&actor]).await?;
        finish(
            tx,
            ws,
            key,
            json!({"checkpoint_id":copy,"final_artifact":final_ref}),
        )
        .await
    }
}

// A small, self-hosted interchange path. Larger objects remain references.
// Cloud workers never accept arbitrary uploaded training state.
impl Store {
    pub async fn export_state(&self, ws: &str, id: &str) -> Result<Value> {
        use base64::{engine::general_purpose::STANDARD, Engine};
        let row=self.db().await?.query_opt(
            "SELECT storage_key,sha256,base_model,step,manifest->'adapter',size_bytes FROM grad_artifacts
             WHERE workspace_id=$1 AND id=$2 AND kind='checkpoint' AND trainer_id IS NOT NULL
             AND manifest->>'format'='trainer_state' AND expired_at IS NULL
             AND (expires_at IS NULL OR expires_at>now())",&[&ws,&id]).await?.ok_or(StoreError::NotFound)?;
        let key: &str = row.try_get(0)?;
        let sha: &str = row.try_get(1)?;
        let size: i64 = row.try_get(5)?;
        if !(1..=20 * 1024 * 1024).contains(&size) {
            return Err(StoreError::Unsupported);
        }
        let data = self.objects()?.get(key).await?;
        if data.len() as i64 != size || crate::blobs::hash(&data) != sha {
            return Err(StoreError::InvalidRecord);
        }
        Ok(
            json!({"format":"grad.trainer-state/1","model":row.try_get::<_,String>(2)?,"adapter":row.try_get::<_,Value>(4)?,
            "step":row.try_get::<_,i32>(3)?,"sha256":sha,"data":STANDARD.encode(data)}),
        )
    }
    pub async fn import_state(
        &self,
        ws: &str,
        body: &Value,
        request_key: Option<&str>,
    ) -> Result<(Value, bool)> {
        use base64::{engine::general_purpose::STANDARD, Engine};
        let get = |k: &str| body[k].as_str().ok_or(StoreError::InvalidFilter);
        let bytes = STANDARD
            .decode(get("data")?)
            .map_err(|_| StoreError::InvalidFilter)?;
        let sha = crate::blobs::hash(&bytes);
        let size = bytes.len() as i64;
        let step = body["step"]
            .as_u64()
            .and_then(|n| i32::try_from(n).ok())
            .ok_or(StoreError::InvalidFilter)?;
        if get("format")? != "grad.trainer-state/1"
            || !(1..=20 * 1024 * 1024).contains(&size)
            || get("sha256")? != sha
        {
            return Err(StoreError::InvalidFilter);
        }
        let mut client = self.db().await?;
        let tx = client.transaction().await?;
        if let Some(saved) = replay(&tx, ws, request_key, body).await? {
            return Ok(saved);
        }
        let model = get("model")?;
        let original = get("parent_id")?;
        let checkpoint = get("parent_checkpoint")?;
        let id = new_id("ckpt");
        let key = format!(
            "workspaces/{}/training-state/{id}/{sha}",
            crate::workspace_key(ws)
        );
        self.objects()?.put(&key, bytes).await?;
        let row=tx.query_one(
            "INSERT INTO grad_artifacts AS a(id,workspace_id,kind,step,base_model,recipe_kind,storage_key,sha256,size_bytes,manifest,created_at,imported_state)
             VALUES($1,$2,'checkpoint',$3,$4,'trainer',$5,$6,$7,$8,now(),true) RETURNING id",
            &[&id,&ws,&step,&model,&key,&sha,&size,&json!({"format":"trainer_state","adapter":body["adapter"],
              "imported_from":{"id":original,"checkpoint":checkpoint}})]).await?;
        finish(
            tx,
            ws,
            request_key,
            json!({"checkpoint_id":row.try_get::<_,String>(0)?}),
        )
        .await
    }
}
