use grad_store::{Store, Sweep};
use std::time::Duration;
use tokio::time::{interval, sleep, MissedTickBehavior};
use tokio_util::task::AbortOnDropHandle;

/// Stop both loops with the server. An object store outage must never delay lease recovery.
pub(crate) fn start(store: Store, period: Duration) -> [AbortOnDropHandle<()>; 2] {
    [
        AbortOnDropHandle::new(tokio::spawn(maintain_jobs(store.clone(), period))),
        AbortOnDropHandle::new(tokio::spawn(collect_objects(store, period))),
    ]
}

async fn maintain_jobs(store: Store, period: Duration) {
    let mut timer = interval(period);
    timer.set_missed_tick_behavior(MissedTickBehavior::Skip);
    loop {
        timer.tick().await;
        if let Err(e) = store.maintain_jobs().await {
            eprintln!("Job maintenance failed: {e}");
        }
        if let Err(e) = store.maintain_trainers().await {
            eprintln!("Trainer maintenance failed: {e}");
        }
    }
}

async fn collect_objects(store: Store, period: Duration) {
    let mut sweep = Sweep::default();
    loop {
        if let Err(e) = store.sweep_objects(&mut sweep).await {
            eprintln!("Storage maintenance failed: {e}");
        }
        sleep(period).await;
    }
}
