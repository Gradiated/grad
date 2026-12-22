//! Validate inline media without decoding or copying large payloads.
//! Planning uses the model's image marker, while the trainer receives the original bytes.
use crate::{invalid, render::array, request::Recipe, Result};
use serde_json::Value;

const MAX_IMAGE_BYTES: usize = 5 * 1024 * 1024;
const MAX_IMAGES: usize = 8;
pub const IMAGE: &str = "<|vision_start|><|image_pad|><|vision_end|>";

fn image_uri(url: &str) -> Result<()> {
    let (mime, data) = url.split_once(";base64,")
        .filter(|(mime,_)| matches!(*mime, "data:image/png" | "data:image/jpeg" | "data:image/jpg" | "data:image/webp"))
        .ok_or_else(||invalid("Embed a PNG, JPEG or WebP image as a base64 data URI. Remote URLs are not fetched."))?;
    let payload = data.trim_end_matches('=');
    let padding = data.len() - payload.len();
    if data.len() < 4
        || data.len() % 4 != 0
        || padding > 2
        || !payload
            .bytes()
            .all(|c| c.is_ascii_alphanumeric() || matches!(c, b'+' | b'/'))
    {
        return Err(invalid(format!("Invalid {mime} base64 data")));
    }
    if data.len() / 4 * 3 - padding > MAX_IMAGE_BYTES {
        return Err(invalid("Each image must be at most 5 MiB"));
    }
    Ok(())
}

pub fn validate(record: &Value, recipe: &Recipe, model: &Value) -> Result<()> {
    let mut images = 0;
    for field in [
        &record["messages"],
        &record["input"]["messages"],
        &record["output"]["turns"],
        &record["prompt"],
        &record["completion"],
        &record["chosen"],
        &record["rejected"],
        &record["expected_output"],
    ] {
        let turns = field.get("messages").unwrap_or(field);
        let mut count = 0;
        for m in turns
            .as_array()
            .map(Vec::as_slice)
            .unwrap_or_else(|| std::slice::from_ref(turns))
        {
            for part in array(&m["content"]) {
                match part["type"].as_str() {
                    None | Some("text") => continue,
                    Some("input_text") if model["template_revision"] == "inkling2@1" => continue,
                    Some("image_url") => {}
                    _ => {
                        return Err(invalid(
                            "The selected model does not support this media type",
                        ))
                    }
                }
                if !matches!(m["role"].as_str(), Some("user" | "tool")) {
                    return Err(invalid("Only user and tool messages can include images"));
                }
                if !(matches!(recipe.kind.as_str(), "sft" | "dpo" | "reward" | "grpo")
                    || recipe.off_policy())
                    || !array(&model["modalities"]).iter().any(|m| m == "image")
                {
                    return Err(invalid("Image records require an image-capable model with SFT, DPO, reward, GRPO or off-policy distillation"));
                }
                image_uri(part["image_url"]["url"].as_str().unwrap_or_default())?;
                count += 1;
            }
        }
        images += count;
    }
    if images > MAX_IMAGES {
        return Err(invalid("A training example may include at most 8 images"));
    }
    Ok(())
}
