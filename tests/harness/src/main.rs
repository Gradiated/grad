use clap::Parser;
use grad_test_stack::{termination, with_stack, Args, Result};
use std::io;

async fn shutdown() {
    let (tx, rx) = tokio::sync::oneshot::channel();
    std::thread::spawn(move || {
        let _ = io::copy(&mut io::stdin().lock(), &mut io::sink());
        let _ = tx.send(());
    });
    tokio::select! {
        _ = rx => (),
        _ = termination() => (),
    }
}

#[tokio::main(worker_threads = 4)]
async fn main() -> Result<()> {
    with_stack(Args::parse(), shutdown(), |record, _| async move {
        println!("{record}");
        std::future::pending().await
    })
    .await
}
