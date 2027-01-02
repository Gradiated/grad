use super::*;
use axum::http::Response;
use serde_json::json;

fn object() -> WorkspaceObject {
    WorkspaceObject {
        workspace_id: Uuid::new_v4(),
        kind: ObjectKind::Dataset,
        sha256: hex::encode(Sha256::digest(b"abc")),
        bytes: 3,
    }
}

fn pin() -> ObjectVersion {
    ObjectVersion {
        workspace_key_version: 2,
        version_id: "immutable/2+=".into(),
    }
}

fn transport(admit: Box<Admit>) -> DatasetTransport {
    DatasetTransport {
        client: Client::builder().no_proxy().build().unwrap(),
        admit,
    }
}

#[test]
fn transport_requires_private_trust_and_an_identity() {
    assert!(matches!(
        DatasetTransport::new(
            b"not a CA",
            b"no identity",
            Box::new(|_| panic!("unexpected admission"))
        ),
        Err(StoreError::Configuration)
    ));
}

#[tokio::test]
async fn invalid_bindings_fail_before_admission() {
    let service = transport(Box::new(|_| panic!("unexpected admission")));
    for data in [b"ab".to_vec(), b"abd".to_vec()] {
        assert!(matches!(
            service.put(&object(), data).await,
            Err(StoreError::InvalidPart)
        ));
    }
    for kind in [ObjectKind::Artifact, ObjectKind::Checkpoint] {
        let other = WorkspaceObject { kind, ..object() };
        assert!(matches!(
            service.put(&other, b"abc".to_vec()).await,
            Err(StoreError::InvalidPart)
        ));
        assert!(matches!(
            service.get(&other, &pin()).await,
            Err(StoreError::InvalidPart)
        ));
    }
    for bytes in [0, INLINE + 1] {
        let invalid = WorkspaceObject { bytes, ..object() };
        assert!(matches!(
            service.get(&invalid, &pin()).await,
            Err(StoreError::InvalidPart)
        ));
    }
}

#[tokio::test]
async fn admission_denial_stops_the_exact_read_or_write_before_network_io() {
    let dataset = object();
    for read in [false, true] {
        let mut expected = json!({"object":dataset});
        if read {
            expected["version"] = json!({"workspaceKeyVersion":2, "versionId":"immutable/2+="});
        }
        let service = transport(Box::new(move |target| {
            assert_eq!(serde_json::to_value(target).unwrap(), expected);
            Box::pin(async { Err(StoreError::Conflict) })
        }));
        let result = if read {
            service.get(&dataset, &pin()).await.map(drop)
        } else {
            service.put(&dataset, b"abc".to_vec()).await.map(drop)
        };
        assert!(matches!(result, Err(StoreError::Conflict)));
    }
}

#[tokio::test]
async fn read_requires_a_successful_response_of_exactly_the_pinned_length() {
    for status in [206, 302, 403, 503] {
        let response = Response::builder().status(status).body("abc").unwrap();
        assert!(matches!(
            receive(response.into(), 3, true).await,
            Err(StoreError::Unavailable)
        ));
    }
    for body in ["", "ab", "abcd"] {
        assert!(matches!(
            receive(Response::new(body).into(), 3, true).await,
            Err(StoreError::InvalidPart)
        ));
    }
    let unknown = reqwest::Body::wrap_stream(futures_util::stream::once(async {
        Ok::<_, std::io::Error>(b"abc".to_vec())
    }));
    assert!(matches!(
        receive(Response::new(unknown).into(), 3, true).await,
        Err(StoreError::InvalidPart)
    ));
    assert_eq!(
        receive(Response::new("abc").into(), 3, true).await.unwrap(),
        b"abc"
    );
}

#[tokio::test]
async fn write_receipts_are_bounded_and_use_the_grad_version_format() {
    for size in [0, 8193] {
        let response = Response::new(vec![b'x'; size]);
        assert!(matches!(
            receive(response.into(), 8192, false).await,
            Err(StoreError::InvalidPart)
        ));
    }
    let reply = Response::new(r#"{"workspaceKeyVersion":2,"versionId":"immutable/2+="}"#);
    let bytes = receive(reply.into(), 8192, false).await.unwrap();
    assert_eq!(
        serde_json::from_slice::<ObjectVersion>(&bytes).unwrap(),
        pin()
    );
}
