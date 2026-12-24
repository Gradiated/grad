//! Validate inline media and inspect image headers without decoding pixels.
//! Planning uses the model's image marker, while the trainer receives the original bytes.
use crate::{invalid, render::array, request::Recipe, Result};
use base64::Engine;
use serde_json::Value;

const MAX_IMAGE_BYTES: usize = 5 * 1024 * 1024;
const MAX_IMAGES: usize = 8;
pub const IMAGE: &str = "<|vision_start|><|image_pad|><|vision_end|>";

/// Parse an inline header once, even when an eval uses multiple models.
pub struct ImageEstimate(Option<imagesize::ImageSize>);

impl ImageEstimate {
    pub fn from_part(part: &Value) -> Self {
        Self(dimensions(part))
    }

    pub fn tokens(&self, template: &str) -> usize {
        let Some(imagesize::ImageSize { width, height }) = self.0 else {
            return 512;
        };
        match template {
            "qwen3.5@1" | "qwen3.6@1" | "qwen3.8@1" => qwen_grid(width, height).unwrap_or(512),
            "gemma4@1" | "gemma4-e@1" => gemma_grid(width, height),
            _ => 512,
        }
    }
}

fn dimensions(part: &Value) -> Option<imagesize::ImageSize> {
    let (_, data) = part["image_url"]["url"].as_str()?.split_once(";base64,")?;
    // Scan progressively so normal headers stay cheap but JPEG metadata can
    // span the whole validated image. Match image_uri's padding-bit tolerance.
    const ENGINE: base64::engine::GeneralPurpose = base64::engine::GeneralPurpose::new(
        &base64::alphabet::STANDARD,
        base64::engine::general_purpose::PAD.with_decode_allow_trailing_bits(true),
    );
    let limit = data.len().min(MAX_IMAGE_BYTES.div_ceil(3) * 4);
    let mut end = 128.min(limit);
    let size = loop {
        let header = ENGINE.decode(&data.as_bytes()[..end]).ok()?;
        if let Ok(size) = imagesize::blob_size(&header) {
            break size;
        }
        if end == limit || !header.starts_with(&[0xff, 0xd8]) {
            return None;
        }
        end = (end * 8).min(limit);
    };
    // External eval targets may resize images above the trainer's pixel
    // limit. Probe only dimensions here and leave training limits intact.
    (size.width.checked_mul(size.height)? > 0).then_some(size)
}

// Gemma4 and Gemma4Unified scale to a 280-token budget, then round
// each side down to a multiple of 3 pooled patches of 16 pixels.
fn gemma_grid(width: usize, height: usize) -> usize {
    let factor = (280. * 48. * 48. / (width * height) as f64).sqrt();
    let w = (width as f64 * factor / 48.).floor() as usize;
    let h = (height as f64 * factor / 48.).floor() as usize;
    if w == 0 || h == 0 {
        280
    } else {
        w * h
    }
}

// Qwen3.5/3.6/3.8 use the Qwen2-VL smart resize with 16px patches
// merged 2x2. The processor's shortest/longest edges are *areas*.
fn qwen_grid(width: usize, height: usize) -> Option<usize> {
    const FACTOR: f64 = 32.0;
    const MIN_PIXELS: f64 = 65_536.0;
    const MAX_PIXELS: f64 = 16_777_216.0;
    let pixels = width.checked_mul(height)? as f64;
    if pixels == 0.0 || width.max(height) as f64 / width.min(height) as f64 > 200.0 {
        return None;
    }
    let (w, h) = (width as f64 / FACTOR, height as f64 / FACTOR);
    let rounded = w.round_ties_even() * h.round_ties_even();
    let area = rounded * FACTOR * FACTOR;
    let tokens = if area < MIN_PIXELS {
        let scale = (MIN_PIXELS / pixels).sqrt();
        (w * scale).ceil() * (h * scale).ceil()
    } else if area > MAX_PIXELS {
        let scale = (pixels / MAX_PIXELS).sqrt();
        (w / scale).floor().max(1.0) * (h / scale).floor().max(1.0)
    } else {
        rounded
    };
    Some(tokens as usize)
}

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

fn messages(record: &Value) -> impl Iterator<Item = &Value> {
    [
        &record["messages"],
        &record["input"]["messages"],
        &record["output"]["turns"],
        &record["prompt"],
        &record["completion"],
        &record["chosen"],
        &record["rejected"],
        &record["expected_output"],
    ]
    .into_iter()
    .flat_map(|field| {
        let turns = field.get("messages").unwrap_or(field);
        turns
            .as_array()
            .map(Vec::as_slice)
            .unwrap_or_else(|| std::slice::from_ref(turns))
    })
}

/// Check already validated records against text-only engine capabilities.
pub fn record_has_images(record: &Value) -> bool {
    messages(record).any(|m| {
        array(&m["content"])
            .iter()
            .any(|part| part["type"] == "image_url")
    })
}

pub fn validate(record: &Value, recipe: &Recipe, model: &Value) -> Result<bool> {
    let mut images = 0;
    for m in messages(record) {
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
            images += 1;
        }
    }
    if images > MAX_IMAGES {
        return Err(invalid("A training example may include at most 8 images"));
    }
    Ok(images > 0)
}

#[cfg(test)]
mod tests {
    use super::*;
    use base64::engine::general_purpose::STANDARD;

    #[test]
    fn text_only_engine_checks_structured_messages_only() {
        use serde_json::json;
        let msg = json!({"role":"user","content":[{"type":"image_url"}]});
        assert!(record_has_images(&json!({"input":{"messages":[msg]}})));
        assert!(record_has_images(&json!({"messages":[msg]})));
        assert!(!record_has_images(
            &json!({"messages":[{"content":"image_url"}],"metadata":msg})
        ));
    }

    #[test]
    fn jpeg_frame_after_large_metadata_uses_real_dimensions() {
        let mut bytes = vec![0xff, 0xd8];
        for _ in 0..5 {
            bytes.extend([0xff, 0xed, 0xff, 0xff]);
            bytes.resize(bytes.len() + 65533, 0);
        }
        bytes.extend([0xff, 0xc0, 0, 11, 8, 8, 192, 5, 0, 1, 1, 17, 0, 0xff, 0xd9]);
        let url = format!("data:image/jpeg;base64,{}", STANDARD.encode(bytes));
        let image = ImageEstimate::from_part(&serde_json::json!({"image_url":{"url":url}}));
        assert_eq!(image.tokens("qwen3.5@1"), 2800);
    }

    #[test]
    fn large_eval_images_are_resized_to_the_model_budget() {
        let mut header = b"\x89PNG\r\n\x1a\n\0\0\0\rIHDR".to_vec();
        header.extend(6000u32.to_be_bytes());
        header.extend(4000u32.to_be_bytes());
        let url = format!("data:image/png;base64,{}", STANDARD.encode(header));
        let image = ImageEstimate::from_part(&serde_json::json!({"image_url":{"url":url}}));
        assert_eq!(image.tokens("qwen3.5@1"), 16_224);
        assert_eq!(image.tokens("gemma4@1"), 260);
    }

    #[test]
    fn qwen_resize_matches_processor_grid() {
        assert_eq!(qwen_grid(1280, 2240), Some(2800));
        assert_eq!(qwen_grid(2240, 1280), Some(2800));
        // Transformers 5.25.1 smart_resize rounds before the minimum-area test.
        assert_eq!(qwen_grid(16, 2048), Some(91));
        assert_eq!(qwen_grid(256, 128), Some(12 * 6));
        assert_eq!(qwen_grid(336, 368), Some(10 * 12)); // round ties to even
        assert_eq!(qwen_grid(4096, 4096), Some(16_384));
        assert_eq!(qwen_grid(0, 512), None);
        assert_eq!(qwen_grid(512, 1), None);
        assert_eq!(qwen_grid(usize::MAX, usize::MAX), None);
    }
}
