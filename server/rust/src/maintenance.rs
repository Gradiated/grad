use grad_store::{Store, Sweep};
use std::{
    sync::{
        atomic::{AtomicU64, Ordering::Relaxed},
        Arc,
    },
    time::Duration,
};

use tokio::time::{interval, sleep, MissedTickBehavior};
use tokio_util::task::AbortOnDropHandle;

#[derive(Default)]
pub(crate) struct Health {
    pub tick: AtomicU64,
    pub jobs: AtomicU64,
    pub trainers: AtomicU64,
    pub storage: AtomicU64,
}

/// Stop both loops with the server. An object store outage must never delay lease recovery.
pub(crate) fn start(
    store: Store,
    period: Duration,
    health: Arc<Health>,
) -> [AbortOnDropHandle<()>; 2] {
    [
        AbortOnDropHandle::new(tokio::spawn(maintain_jobs(
            store.clone(),
            period,
            health.clone(),
        ))),
        AbortOnDropHandle::new(tokio::spawn(collect_objects(store, period, health))),
    ]
}

async fn maintain_jobs(store: Store, period: Duration, health: Arc<Health>) {
    let mut timer = interval(period);
    timer.set_missed_tick_behavior(MissedTickBehavior::Skip);
    loop {
        timer.tick().await;
        let jobs = store.maintain_jobs().await;
        if let Err(e) = &jobs {
            health.jobs.fetch_add(1, Relaxed);
            eprintln!("Job maintenance failed: {e}");
        }
        let trainers = store.maintain_trainers().await;
        if jobs.is_ok() && trainers.is_ok() {
            health.tick.store(
                time::OffsetDateTime::now_utc().unix_timestamp() as u64,
                Relaxed,
            );
        }
        if let Err(e) = trainers {
            health.trainers.fetch_add(1, Relaxed);
            eprintln!("Trainer maintenance failed: {e}");
        }
    }
}

async fn collect_objects(store: Store, period: Duration, health: Arc<Health>) {
    let mut sweep = Sweep::default();
    loop {
        if let Err(e) = store.sweep_objects(&mut sweep).await {
            health.storage.fetch_add(1, Relaxed);
            eprintln!("Storage maintenance failed: {e}");
        }
        sleep(period).await;
    }
}

pub(crate) fn retention(store: Store, cloud: Arc<crate::cloud::Cloud>) -> AbortOnDropHandle<()> {
    AbortOnDropHandle::new(tokio::spawn(async move {
        let mut after = String::new();
        loop {
            match store.next_retention_workspace(&after).await {
                Ok(Some(ws)) => {
                    after = ws;
                    match cloud.retention_days(&after).await {
                        Ok(Some(days)) => {
                            if let Err(e) = store.expire_content(&after, days).await {
                                eprintln!("Workspace retention failed: {e}");
                            }
                        }
                        Ok(None) => (),
                        Err(e) => eprintln!("Workspace retention lookup failed: {e}"),
                    }
                    sleep(Duration::from_millis(250)).await;
                }
                result => {
                    if let Err(e) = result {
                        eprintln!("Workspace retention scan failed: {e}");
                    }
                    after.clear();
                    sleep(Duration::from_secs(60)).await;
                }
            }
        }
    }))
}
