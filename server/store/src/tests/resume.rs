use super::*;

#[tokio::test]
async fn encrypted_resume_preserves_the_latest_step_and_releases_the_queue() {
    let Some(db) = Database::new().await else {
        return;
    };
    let s = &db.store.clone().with_queue_limits(QueueLimits {
        queued: 1,
        ..QueueLimits::default()
    });
    s.migrate().await.unwrap();
    s.push_batch(
        "a",
        "train",
        &[json!({"prompt":"one"})],
        json!({}),
        (None, None),
    )
    .await
    .unwrap();
    let ds = s
        .dataset_records("a", "train", None)
        .await
        .unwrap()
        .unwrap();
    let run = s
        .create_run("a", &ds, &plan("continued"), None, None)
        .await
        .unwrap();
    let id = run["id"].as_str().unwrap();
    let req = json!({"worker_id":"w","worker_key":"key","attempt":1,"status":"abandoned","reason":"compute_reclaimed"});
    let claim = s.worker_claim(&req).unwrap();
    assert_eq!(s.claim_training(&claim).await.unwrap().unwrap()["id"], id);
    let c = s.db().await.unwrap();
    c.execute("INSERT INTO grad_artifacts(id,workspace_id,kind,run_id,attempt,step,base_model,recipe_kind,storage_key,sha256,size_bytes,created_at,expires_at)
        VALUES ('old','a','checkpoint',$1,1,1,'tiny','sft','older','digest',1,now(),now()+interval '1 day'),
               ('latest','a','checkpoint',$1,1,2,'tiny','sft','/encrypted/v1/sample','digest',1,now(),now()+interval '1 day')", &[&id]).await.unwrap();
    // A replay cannot return an encrypted reference or kill the live attempt.
    assert!(s.claim_training(&claim).await.unwrap().is_none());
    s.training_heartbeat(id, &req).await.unwrap();
    s.interrupt_training(id, &req).await.unwrap();
    assert!(s.claim_training(&claim).await.unwrap().is_none());
    let row=c.query_one("SELECT j.status,j.last_error,a.final FROM grad_jobs j JOIN grad_artifacts a ON a.run_id=j.id WHERE j.id=$1 AND a.id='latest'", &[&id]).await.unwrap();
    assert_eq!(row.get::<_, &str>(0), "queued");
    assert!(row.get::<_, &str>(1).contains("latest checkpoint"));
    assert!(row.get::<_, bool>(2));
    let waiting = s.resume_training("a", id, None).await.unwrap();
    assert_eq!(waiting["status"], "queued");
    assert_eq!(waiting["attempt"], 1);
    assert_eq!(waiting["queue_message"], row.get::<_, &str>(1));
    assert!(waiting["error"].is_null());
    assert!(!s.needs_worker().await.unwrap());
    assert!(s.claim_run("local").await.unwrap().is_none());
    let snapshot = s.metrics_snapshot(false).await.unwrap();
    assert_eq!(snapshot.kinds["train"].jobs["blocked"], 1);
    assert_eq!(snapshot.kinds["train"].open, 0);
    // A previous replica may already have queued the run without the hold.
    c.execute(
        "UPDATE grad_jobs SET payload=payload-'encrypted_resume' WHERE id=$1",
        &[&id],
    )
    .await
    .unwrap();
    assert!(s.claim_training(&claim).await.unwrap().is_none());
    assert_eq!(s.run("a", id).await.unwrap().unwrap()["attempt"], 1);
    let next = s
        .create_run("a", &ds, &plan("next"), None, None)
        .await
        .unwrap();
    // Only the runnable job consumes the one available admission slot.
    assert!(matches!(
        s.create_run("a", &ds, &plan("excess"), None, None).await,
        Err(StoreError::QueueLimit { limit: 1 })
    ));
    assert_eq!(
        s.claim_training(&claim).await.unwrap().unwrap()["id"],
        next["id"]
    );
    // Expired leases follow the same path, without consuming another attempt.
    let second = next["id"].as_str().unwrap();
    c.execute("INSERT INTO grad_artifacts(id,workspace_id,kind,run_id,attempt,step,base_model,recipe_kind,storage_key,sha256,size_bytes,created_at)
        VALUES ('expired-lease','a','checkpoint',$1,1,1,'tiny','sft','/encrypted/v1/sample','digest',1,now())", &[&second]).await.unwrap();
    c.execute(
        "UPDATE grad_jobs SET lease_expires_at=now()-interval '1 second' WHERE id=$1",
        &[&second],
    )
    .await
    .unwrap();
    assert!(s.claim_run("local").await.unwrap().is_none());
    assert!(s.claim_training(&claim).await.unwrap().is_none());
    let waiting = s.run("a", second).await.unwrap().unwrap();
    assert_eq!(waiting["status"], "queued");
    assert_eq!(waiting["attempt"], 1);
    assert_eq!(waiting["last_interruption"]["reason"], "lease_lost");
    let cancelled = s.cancel_run("a", id).await.unwrap().unwrap();
    assert_eq!(cancelled["status"], "cancelled");
    assert!(cancelled["queue_message"].is_null());
    assert!(cancelled["error"].is_null());
    drop(c);
    db.cleanup().await;
}

#[tokio::test]
async fn trainer_keeps_encrypted_state_and_adapters_out_of_worker_urls() {
    let Some(db) = Database::new().await else {
        return;
    };
    let s = &db.store;
    s.migrate().await.unwrap();
    let c = s.db().await.unwrap();
    c.batch_execute("INSERT INTO grad_jobs(id,workspace_id,kind,status,max_attempts,created_at,updated_at)
        VALUES ('trainer','a','trainer','queued',3,now(),now());
        INSERT INTO grad_trainers(id,name,model,adapter,max_cost_usd,idle_timeout_s,max_seq_len,price_per_million_tokens)
        VALUES ('trainer','trainer','test/tiny-qwen3','{}',1,60,128,0);").await.unwrap();
    let req = json!({"worker_id":"w","worker_key":"key","attempt":1});
    let claim = s.worker_claim(&req).unwrap();
    assert!(s.claim_trainer(&claim).await.unwrap().is_some());
    c.batch_execute("INSERT INTO grad_artifacts(id,workspace_id,kind,trainer_id,trainer_seq,base_model,recipe_kind,storage_key,sha256,size_bytes,attempt,step,created_at)
        VALUES ('ck','a','checkpoint','trainer',0,'test/tiny-qwen3','trainer','/encrypted/v1/state','digest',1,1,0,now());
        UPDATE grad_trainers SET state_checkpoint_id='ck' WHERE id='trainer';
        INSERT INTO grad_artifacts(id,workspace_id,kind,base_model,recipe_kind,storage_key,sha256,size_bytes,name,version,format,created_at)
        VALUES ('release@1','a','release','test/tiny-qwen3','sft','/encrypted/v1/adapter','digest',1,'release','1','peft_lora',now());").await.unwrap();
    assert!(matches!(
        s.trainer_checkpoint("a", "ck").await,
        Err(StoreError::Unsupported)
    ));
    for (reference, checkpoint) in [("ck", true), ("release@1", false)] {
        assert!(matches!(
            s.trainer_adapter("a", reference, checkpoint).await,
            Err(StoreError::Unsupported)
        ));
    }
    c.batch_execute(
        "UPDATE grad_artifacts SET trainer_id='trainer',storage_key='legacy' WHERE id='release@1'",
    )
    .await
    .unwrap();
    assert_eq!(
        s.trainer_adapter("a", "release@1", false).await.unwrap()["format"],
        "peft_lora"
    );
    assert!(s.claim_trainer(&claim).await.unwrap().is_none());
    s.trainer_heartbeat("trainer", &req).await.unwrap();
    c.batch_execute("UPDATE grad_jobs SET status='queued',worker_id=NULL,worker_key=NULL,lease_expires_at=NULL WHERE id='trainer'").await.unwrap();
    assert!(s.claim_trainer(&claim).await.unwrap().is_none());
    let row = c
        .query_one(
            "SELECT status,last_error FROM grad_jobs WHERE id='trainer'",
            &[],
        )
        .await
        .unwrap();
    assert_eq!(row.get::<_, &str>(0), "failed");
    assert!(row
        .get::<_, &str>(1)
        .contains("cannot currently be delivered"));
    drop(c);
    db.cleanup().await;
}
