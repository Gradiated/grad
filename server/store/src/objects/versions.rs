use super::{Objects, S3Clients, StoreError};
use http::Method;
use object_store::{path::Path, signer::Signer};
use std::ops::ControlFlow::{self, Break as Done, Continue as Next};
use std::time::Duration;

#[derive(Debug, PartialEq)]
enum History {
    Live,
    Hidden(Vec<String>),
    Partial(Vec<String>),
}

pub(crate) enum PurgeOutcome {
    Verified,
    Replaced,
    Referenced,
    NullVersion,
    More,
}

// Never delete a marker: even an interrupted purge must leave old data hidden.
// Re-list from the beginning after a batch. Deleting the exact immutable
// versions advances the first page without relying on a stale cursor.
const VERSION_BATCH: usize = 32;
// Bound both requests and elapsed time while the blob lock is held. Exceeding
// either limit leaves the intent queued for retry and surfaces a worker error.
const MAX_HISTORY_PAGES: usize = 10;
const HISTORY_TIMEOUT: Duration = Duration::from_secs(10);

fn history_page(
    xml: &str,
    key: &str,
    continued: bool,
) -> Result<ControlFlow<History, String>, StoreError> {
    let doc = roxmltree::Document::parse(xml).map_err(|_| StoreError::Storage)?;
    let root = doc.root_element();
    // Only follow cursors after seeing the latest exact-key delete marker.
    let mut hidden = continued;
    let mut saw_marker = false;
    let mut live = false;
    let mut versions = Vec::new();
    if root.tag_name().name() != "ListVersionsResult" {
        return Err(StoreError::Storage);
    }
    let field = |name: &str| {
        root.children()
            .find(|e| e.has_tag_name(name))
            .and_then(|e| e.text())
    };
    let truncated = match field("IsTruncated") {
        Some("false") => false,
        Some("true")
            if field("NextKeyMarker") == Some(key)
                && field("NextVersionIdMarker").is_some_and(|id| !id.is_empty()) =>
        {
            true
        }
        _ => return Err(StoreError::Storage),
    };
    for entry in root
        .children()
        .filter(|e| e.has_tag_name("Version") || e.has_tag_name("DeleteMarker"))
    {
        let field = |name: &str| {
            entry
                .children()
                .find(|e| e.has_tag_name(name))
                .and_then(|e| e.text())
                .ok_or(StoreError::Storage)
        };
        if field("Key")? != key {
            continue;
        }
        saw_marker |= entry.has_tag_name("DeleteMarker");
        match (entry.tag_name().name(), field("IsLatest")?) {
            ("DeleteMarker", "true") if !hidden && !live => hidden = true,
            ("Version", "true") if !hidden && !live => live = true,
            ("DeleteMarker", "false") => (),
            ("Version", "false") => {
                let id = field("VersionId")?;
                if id.is_empty() {
                    return Err(StoreError::Storage);
                }
                versions.push(id.to_owned());
            }
            _ => return Err(StoreError::Storage),
        }
    }
    if live {
        return Ok(Done(History::Live));
    }
    if !hidden && (!versions.is_empty() || truncated) {
        return Err(StoreError::Storage);
    }
    // A backend ignoring version-id-marker may skip the entire target key.
    // Only the initial listing can establish absence without an exact match.
    if (continued || truncated) && !saw_marker && versions.is_empty() {
        return Err(StoreError::Storage);
    }
    if truncated && versions.is_empty() {
        return Ok(Next(
            field("NextVersionIdMarker")
                .ok_or(StoreError::Storage)?
                .to_owned(),
        ));
    }
    if truncated || versions.len() > VERSION_BATCH {
        return Ok(Done(History::Partial(versions)));
    }
    Ok(Done(History::Hidden(versions)))
}

impl S3Clients {
    async fn version_request(
        &self,
        method: Method,
        path: &Path,
        params: &[(&str, &str)],
    ) -> Result<reqwest::Response, StoreError> {
        let mut url = self
            .internal
            .signed_url(method.clone(), path, Duration::from_secs(60))
            .await
            .map_err(super::err)?;
        let requester = url
            .query_pairs()
            .any(|(key, _)| key == "x-amz-request-payer");
        url.set_query(None);
        if requester {
            url.query_pairs_mut()
                .append_pair("x-amz-request-payer", "requester");
        }
        url.query_pairs_mut().extend_pairs(params);
        self.sign_query(
            &self.internal,
            method.as_str(),
            &mut url,
            &Default::default(),
            Duration::from_secs(60),
        )
        .await?;
        self.http
            .request(method, url)
            .timeout(Duration::from_secs(10))
            .send()
            .await
            .and_then(reqwest::Response::error_for_status)
            .map_err(|_| StoreError::Storage)
    }

    async fn hidden(&self, key: &str) -> Result<History, StoreError> {
        tokio::time::timeout(HISTORY_TIMEOUT, self.list_hidden(key))
            .await
            .map_err(|_| StoreError::Storage)?
    }

    async fn list_hidden(&self, key: &str) -> Result<History, StoreError> {
        let mut cursors = std::collections::HashSet::new();
        let mut cursor: Option<String> = None;
        for _ in 0..MAX_HISTORY_PAGES {
            let mut params = vec![("versions", ""), ("prefix", key), ("max-keys", "1000")];
            if let Some(id) = cursor.as_deref() {
                params.extend([("key-marker", key), ("version-id-marker", id)]);
            }
            let xml = self
                .version_request(Method::GET, &Path::default(), &params)
                .await?
                .text()
                .await
                .map_err(|_| StoreError::Storage)?;
            match history_page(&xml, key, cursor.is_some())? {
                Done(history) => return Ok(history),
                Next(id) if cursors.insert(id.clone()) => cursor = Some(id),
                Next(_) => return Err(StoreError::Storage),
            }
        }
        Err(StoreError::Storage)
    }

    pub(crate) async fn purge_hidden(
        &self,
        key: &str,
        referenced: bool,
    ) -> Result<PurgeOutcome, StoreError> {
        let (versions, more) = match self.hidden(key).await? {
            History::Live => return Ok(PurgeOutcome::Replaced),
            History::Hidden(ids) => (ids, false),
            History::Partial(ids) => (ids, true),
        };
        if versions.is_empty() {
            return Ok(PurgeOutcome::Verified);
        }
        if referenced {
            return Ok(PurgeOutcome::Referenced);
        }
        let path = Objects::path(key)?;
        // Suspending versioning lets a subsequent PUT replace the mutable
        // null version after listing. Never issue a DELETE for that ID.
        if versions.iter().any(|id| id == "null") {
            return Ok(PurgeOutcome::NullVersion);
        }
        let batch = &versions[..versions.len().min(VERSION_BATCH)];
        for id in batch {
            self.version_request(Method::DELETE, &path, &[("versionId", id)])
                .await?;
        }
        // A successful HTTP response alone cannot establish progress.
        match self.hidden(key).await? {
            History::Live => Ok(PurgeOutcome::Replaced),
            History::Hidden(ids) if ids.is_empty() => Ok(PurgeOutcome::Verified),
            History::Hidden(ids) | History::Partial(ids)
                if more && !batch.iter().any(|id| ids.contains(id)) =>
            {
                Ok(PurgeOutcome::More)
            }
            _ => Err(StoreError::Storage),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    fn hidden_versions(xml: &str, key: &str) -> Result<History, StoreError> {
        history_page(xml, key, false)?
            .break_value()
            .ok_or(StoreError::Storage)
    }

    #[test]
    fn continuation_requires_evidence_for_the_exact_key() {
        let page = |entries: &str| {
            format!("<ListVersionsResult><IsTruncated>false</IsTruncated>{entries}</ListVersionsResult>")
        };
        let marker = "<DeleteMarker><Key>k</Key><IsLatest>false</IsLatest></DeleteMarker>";
        for xml in [page(""), page(&marker.replace(">k<", ">k2<"))] {
            assert_eq!(hidden_versions(&xml, "k").unwrap(), History::Hidden(vec![]));
            assert!(history_page(&xml, "k", true).is_err());
        }
        assert_eq!(
            history_page(&page(marker), "k", true).unwrap(),
            Done(History::Hidden(vec![]))
        );
        let truncated = format!("<ListVersionsResult><IsTruncated>true</IsTruncated><NextKeyMarker>k</NextKeyMarker><NextVersionIdMarker>m</NextVersionIdMarker>{marker}</ListVersionsResult>");
        assert_eq!(
            history_page(&truncated, "k", true).unwrap(),
            Next("m".into())
        );
        assert!(history_page(&truncated, "k", false).is_err());
        assert!(history_page(&truncated.replace(marker, ""), "k", true).is_err());
    }

    #[test]
    fn purge_only_exact_hidden_versions() {
        let xml = "<ListVersionsResult><IsTruncated>false</IsTruncated>
        <DeleteMarker><Key>k</Key><IsLatest>true</IsLatest></DeleteMarker>
        <Version><Key>k</Key><VersionId>old</VersionId><IsLatest>false</IsLatest></Version>
        <Version><Key>k2</Key><VersionId>other</VersionId><IsLatest>true</IsLatest></Version>
        </ListVersionsResult>";
        assert_eq!(
            hidden_versions(xml, "k").unwrap(),
            History::Hidden(vec!["old".into()])
        );
        assert_eq!(
            hidden_versions(&xml.replace("old", "null"), "k").unwrap(),
            History::Hidden(vec!["null".into()])
        );
        assert_eq!(hidden_versions(xml, "k2").unwrap(), History::Live);
        for bad in [
            xml.replace("false", "true"),
            xml.replace("true", "false"),
            xml.replace("old", ""),
            xml.replace("k2", "k"),
            xml.replace("IsTruncated>false", "IsTruncated>true"),
        ] {
            assert!(hidden_versions(&bad, "k").is_err());
        }
    }
}
