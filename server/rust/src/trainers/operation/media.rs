//! Validate inline content and uploaded media once, before queueing work.
//! Only private workspace object URLs reach workers.
use super::*;
use std::collections::BTreeMap;

fn invalid_media() -> Problem {
    invalid(
        "invalid_media",
        "Use an uploaded media ID or inline base64 PNG, JPEG, WebP or WAV.",
    )
}

#[derive(Default)]
struct Media {
    refs: BTreeMap<String, &'static str>,
    bytes: usize,
}

impl Media {
    fn item(
        &mut self,
        kind: &'static str,
        mime: &str,
        data: Option<&str>,
        id: Option<&str>,
    ) -> Result<()> {
        match (data, id) {
            (Some(b64), None) => {
                let decoded = STANDARD.decode(b64).map_err(|_| invalid_media())?;
                crate::media::inspect(kind, mime, &decoded)?;
                self.bytes += decoded.len();
                if self.bytes > 20 * 1024 * 1024 {
                    return Err(invalid(
                        "media_too_large",
                        "Maximum inline media per operation is 20 MiB.",
                    ));
                }
            }
            (None, Some(id))
                if id
                    .strip_prefix("med_")
                    .is_some_and(|s| s.len() == 24 && s.bytes().all(|b| b.is_ascii_hexdigit())) =>
            {
                if self
                    .refs
                    .insert(id.to_owned(), kind)
                    .is_some_and(|other| other != kind)
                {
                    return Err(invalid_media());
                }
            }
            _ => return Err(invalid_media()),
        }
        Ok(())
    }

    fn image(&mut self, url: &str) -> Result<()> {
        if let Some(id) = url.strip_prefix("grad://media/") {
            return self.item("image", "", None, Some(id));
        }
        let (mime, data) = url
            .strip_prefix("data:")
            .and_then(|s| s.split_once(";base64,"))
            .ok_or_else(invalid_media)?;
        self.item("image", mime, Some(data), None)
    }

    fn datum(&mut self, trainer: &Value, row: &Value) -> Result<()> {
        let mut images = 0;
        let mut audio = 0;
        if let Some(items) = row.get("media") {
            for item in items.as_array().ok_or_else(invalid_media)? {
                let kind = match item["kind"].as_str() {
                    Some("image") => {
                        images += 1;
                        "image"
                    }
                    Some("audio") => {
                        audio += 1;
                        "audio"
                    }
                    _ => return Err(invalid_media()),
                };
                let mime = item["mime"].as_str().ok_or_else(invalid_media)?;
                if !matches!(
                    (kind, mime),
                    ("image", "image/png" | "image/jpeg" | "image/webp") | ("audio", "audio/wav")
                ) {
                    return Err(invalid_media());
                }
                self.item(kind, mime, item["data"].as_str(), item["media_id"].as_str())?;
            }
        }
        let messages = row.get("continue").unwrap_or(row)["messages"].as_array();
        for msg in messages.into_iter().flatten() {
            for part in msg["content"].as_array().into_iter().flatten() {
                let Some(kind) = part["type"].as_str().filter(|k| *k != "text") else {
                    continue;
                };
                if !matches!(msg["role"].as_str(), Some("user" | "tool")) {
                    return Err(invalid(
                        "invalid_media_role",
                        "Media belongs in user or tool messages.",
                    ));
                }
                match kind {
                    "image_url" => {
                        images += 1;
                        self.image(
                            part["image_url"]["url"]
                                .as_str()
                                .ok_or_else(invalid_media)?,
                        )?;
                    }
                    "input_audio" => {
                        audio += 1;
                        let source = &part["input_audio"];
                        if source["format"] != "wav" {
                            return Err(invalid_media());
                        }
                        self.item(
                            "audio",
                            "audio/wav",
                            source["data"].as_str(),
                            source["media_id"].as_str(),
                        )?;
                    }
                    _ => return Err(invalid_media()),
                }
            }
        }
        if images + audio > 8 || audio > 4 {
            return Err(invalid(
                "too_many_media_items",
                "Provide at most 8 media items, including at most 4 audio clips.",
            ));
        }
        for (kind, count) in [("image", images), ("audio", audio)] {
            if count > 0
                && !trainer["modalities"]
                    .as_array()
                    .is_some_and(|list| list.iter().any(|m| m == kind))
            {
                return Err(invalid(
                    "unsupported_modality",
                    format!("This trainer does not support {kind} inputs."),
                ));
            }
        }
        Ok(())
    }
}

pub(super) async fn validate(
    state: &AppState,
    ws: &str,
    trainer: &Value,
    body: &Value,
) -> Result<Vec<String>> {
    let mut media = Media::default();
    for row in body
        .get("data")
        .or_else(|| body.get("prompts"))
        .and_then(Value::as_array)
        .into_iter()
        .flatten()
    {
        media.datum(trainer, row)?;
    }
    let ids: Vec<_> = media.refs.keys().cloned().collect();
    if !ids.is_empty() {
        let stored = state
            .store
            .trainer_media(ws, &ids)
            .await
            .map_err(|e| match e {
                StoreError::NotFound => {
                    Problem::missing("media", "media_not_found", "referenced media")
                }
                _ => e.into(),
            })?;
        for id in &ids {
            if stored[id]["kind"] != media.refs[id] {
                return Err(invalid_media());
            }
        }
    }
    Ok(ids)
}

/// Base64 data contributes a bounded media reservation, never a token for
/// every byte of the encoded image or audio clip.
pub(super) fn token_bound(chat: &Value) -> usize {
    let mut text = 0;
    let mut reserve = 0;
    for msg in chat.as_array().into_iter().flatten() {
        if let Some(parts) = msg["content"].as_array() {
            let rest: BTreeMap<_, _> = msg
                .as_object()
                .into_iter()
                .flatten()
                .filter(|(k, _)| *k != "content")
                .collect();
            text += serde_json::to_vec(&rest).map_or(0, |v| v.len());
            for part in parts {
                match part["type"].as_str() {
                    Some("image_url") => reserve += 4096,
                    Some("input_audio") => reserve += 1024,
                    _ => text += part.to_string().len(),
                }
            }
        } else {
            text += msg.to_string().len();
        }
    }
    if reserve == 0 {
        chat.to_string().len()
    } else {
        text + reserve
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    const ID: &str = "med_abcde12345abcde12345abcd";
    #[test]
    fn inline_images_and_uploaded_audio_have_bounded_cost() {
        let all = json!({"modalities":["text","image","audio"]});
        let mut media = Media::default();
        let image =
            json!({"type":"image_url","image_url":{"url":"data:image/png;base64,iVBORw0KGgo="}});
        let audio = json!({"type":"input_audio","input_audio":{"format":"wav","media_id":ID}});
        let mut item = json!({"messages":[{"role":"user","content":[image,audio,{"type":"text","text":"q"}]}]});
        media.datum(&all, &item).unwrap();
        assert_eq!(media.refs[ID], "audio");
        assert_eq!(media.bytes, 8);
        let bound = token_bound(&item["messages"]);
        assert!((5120..5300).contains(&bound));
        item["messages"][0]["content"][0]["image_url"]["url"] = "x".repeat(4096).into();
        assert_eq!(token_bound(&item["messages"]), bound);
        assert!(media.datum(&all, &item).is_err());
        assert!(media.image(&format!("grad://media/{ID}")).is_err());
        for part in [
            json!({"type":"input_audio","input_audio":{"format":"mp3","media_id":ID}}),
            json!({"type":"video"}),
            json!({"type":"image_url","image_url":{"url":"https://example.invalid"}}),
        ] {
            assert!(media
                .datum(
                    &all,
                    &json!({"messages":[{"role":"tool","content":[part]}]})
                )
                .is_err());
        }
        assert!(media
            .datum(
                &all,
                &json!({"messages":[{"role":"assistant","content":[image]}]})
            )
            .is_err());
        assert!(media
            .datum(
                &json!({"modalities":["text"]}),
                &json!({"messages":[{"role":"user","content":[image]}]})
            )
            .is_err());
    }

    #[test]
    fn token_inputs_validate_kind_signature_and_aggregate_limits() {
        let all = json!({"modalities":["text","image","audio"]});
        let mut media = Media::default();
        let wav =
            json!({"kind":"audio","mime":"audio/wav","data":STANDARD.encode(b"RIFF0000WAVE")});
        let pic = json!({"kind":"image","mime":"image/png","media_id":ID});
        media.datum(&all, &json!({"media":[pic,wav]})).unwrap();
        assert_eq!(media.bytes, 12);
        assert_eq!(media.refs[ID], "image");
        for bad in [
            vec![wav.clone(); 5],
            vec![pic; 9],
            vec![json!({"kind":"unknown"})],
            vec![json!({"kind":"image","mime":"audio/wav"})],
            vec![json!({"kind":"audio","mime":"audio/wav","media_id":"bad"})],
            vec![json!({"kind":"audio","mime":"audio/wav","data":"???","media_id":ID})],
        ] {
            assert!(media.datum(&all, &json!({"media":bad})).is_err());
        }
        media.bytes = 20 * 1024 * 1024;
        assert!(media.datum(&all, &json!({"media":[wav]})).is_err());
    }
}
