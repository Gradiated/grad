use crate::ServerError;
use axum::{
    extract::State,
    http::{header::CONNECTION, HeaderValue, Version},
    middleware::map_response_with_state,
    response::Response,
    Router,
};
use std::{
    future::Future,
    io::Write,
    sync::{
        atomic::{AtomicBool, Ordering},
        Arc,
    },
    time::Duration,
};
use tokio::{
    net::TcpListener,
    sync::watch,
    task::JoinSet,
    time::{sleep, timeout},
};

// Retire keep-alive connections while the listener is still accepting traffic.
// Otherwise pooled clients can send the next request just as the socket closes.
async fn close_on_drain(
    State(draining): State<Arc<AtomicBool>>,
    version: Version,
    mut response: Response,
) -> Response {
    if draining.load(Ordering::Acquire) && matches!(version, Version::HTTP_10 | Version::HTTP_11) {
        response
            .headers_mut()
            .insert(CONNECTION, HeaderValue::from_static("close"));
    }
    response
}

/// Keep the listener accepting traffic while the load balancer removes this
/// replica, then give requests a bounded interval to finish (including SSE).
pub(crate) async fn serve(
    public: (TcpListener, Router),
    auxiliary: [(&'static str, Option<(u16, Router)>); 2],
    draining: Arc<AtomicBool>,
    grace: Duration,
    shutdown: impl Future<Output = ()>,
) -> Result<(), ServerError> {
    let addr = public.0.local_addr()?;
    let mut listeners = JoinSet::new();
    let (close, signal) = watch::channel(false);
    let mut launch = |listener, app: Router| {
        let app = app.layer(map_response_with_state(draining.clone(), close_on_drain));
        let mut signal = signal.clone();
        listeners.spawn(async move {
            axum::serve(listener, app)
                .with_graceful_shutdown(async move {
                    let _ = signal.changed().await;
                })
                .await
        });
    };
    for (name, listener) in auxiliary {
        if let Some((port, routes)) = listener {
            let private = TcpListener::bind((addr.ip(), port)).await?;
            let _ = writeln!(
                std::io::stderr().lock(),
                "grad-server {name} listener at {}",
                private.local_addr()?
            );
            launch(private, routes);
        }
    }
    launch(public.0, public.1);
    let _ = writeln!(std::io::stderr().lock(), "grad-server listening at {addr}");
    tokio::select! {
        result=listeners.join_next()=>{
            if let Some(result)=result{result.map_err(std::io::Error::other)??;}
            return Ok(())
        },
        _=shutdown=>(),
    }
    draining.store(true, Ordering::Release);
    sleep(grace).await;
    close.send_replace(true);
    let finish = async {
        while let Some(joined) = listeners.join_next().await {
            joined.map_err(std::io::Error::other)??;
        }
        Ok(())
    };
    timeout(Duration::from_secs(20), finish)
        .await
        .unwrap_or(Ok(()))
}

#[cfg(test)]
mod tests {
    use super::*;
    #[tokio::test]
    async fn shutdown_marks_unready_before_stopping_the_listener() {
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let draining = Arc::new(AtomicBool::new(false));
        let flag = draining.clone();
        let router = Router::new().route(
            "/",
            axum::routing::get(move || async move { flag.load(Ordering::Acquire).to_string() }),
        );
        let (stop, stopped) = tokio::sync::oneshot::channel();
        let server = tokio::spawn(serve(
            (listener, router),
            [("a", None), ("b", None)],
            draining.clone(),
            Duration::from_millis(300),
            async move { stopped.await.unwrap() },
        ));
        let url = format!("http://{addr}");
        let client = reqwest::Client::builder().no_proxy().build().unwrap();
        let before = client.get(&url).send().await.unwrap();
        assert!(!before.headers().contains_key(CONNECTION));
        assert_eq!(before.text().await.unwrap(), "false");
        stop.send(()).unwrap();
        while !draining.load(Ordering::Acquire) {
            tokio::task::yield_now().await;
        }
        // The pooled connection gets a final response with an explicit close.
        // New connections must also be served while endpoints are propagating.
        for _ in 0..2 {
            let response = client.get(&url).send().await.unwrap();
            assert_eq!(response.headers()[CONNECTION], "close");
            assert_eq!(response.text().await.unwrap(), "true");
        }
        server.await.unwrap().unwrap();
        // A concurrent fork can briefly retain the listening socket until
        // exec closes inherited descriptors. Still require connection refusal.
        timeout(Duration::from_secs(1), async {
            loop {
                match tokio::net::TcpStream::connect(addr).await {
                    Err(e) if e.kind() == std::io::ErrorKind::ConnectionRefused => break,
                    Err(e) => panic!("unexpected connection error: {e}"),
                    Ok(_) => sleep(Duration::from_millis(10)).await,
                }
            }
        })
        .await
        .expect("listener still accepts connections after shutdown");
    }
}
