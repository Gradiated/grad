package grad

import (
	"bytes"
	"context"
	"encoding/base64"
	"os"
	"regexp"
	"strings"

	"github.com/Gradiated/grad/sdks/go/generated"
)

// Multimodal wire types re-exported for convenience.
type (
	// MediaItem is an inline base64-encoded or content-addressed (`MediaID`) image or WAV audio payload.
	MediaItem = generated.MediaItem
	// MediaItemKind is "image" or "audio".
	MediaItemKind = generated.MediaItemKind
	// MediaItemMime is one of "image/png", "image/jpeg", "image/webp", or "audio/wav".
	MediaItemMime = generated.MediaItemMime
	// MediaObject is metadata returned by POST/GET /v1/media.
	MediaObject = generated.MediaObject
	// MediaKind is "image" or "audio".
	MediaKind = generated.MediaKind
	// MediaMime is one of "image/png", "image/jpeg", "image/webp", or "audio/wav".
	MediaMime = generated.MediaMime
	// UploadMediaRequest uploads inline base64 media to POST /v1/media.
	UploadMediaRequest = generated.UploadMediaRequest
	// Modality is one of "text", "image", or "audio".
	Modality = generated.Modality
)

// Modality and media constants.
const (
	ModalityText  = generated.ModalityText
	ModalityImage = generated.ModalityImage
	ModalityAudio = generated.ModalityAudio

	MediaItemKindImage     = generated.MediaItemKindImage
	MediaItemKindAudio     = generated.MediaItemKindAudio
	MediaItemMimeImagePng  = generated.MediaItemMimeImagePng
	MediaItemMimeImageJpeg = generated.MediaItemMimeImageJpeg
	MediaItemMimeImageWebp = generated.MediaItemMimeImageWebp
	MediaItemMimeAudioWav  = generated.MediaItemMimeAudioWav
)

var (
	pngMagic  = []byte{0x89, 0x50, 0x4e, 0x47, 0x0d, 0x0a, 0x1a, 0x0a}
	jpegMagic = []byte{0xff, 0xd8, 0xff}
	riffMagic = []byte("RIFF")
	webpMagic = []byte("WEBP")
	waveMagic = []byte("WAVE")

	imageDataURIRe = regexp.MustCompile(`(?i)^data:image/(png|jpeg|jpg|webp);base64,([A-Za-z0-9+/=\s]+)$`)
	mediaRefRe     = regexp.MustCompile(`^grad://media/(med_[a-f0-9]{24})$`)
	mediaIDRe      = regexp.MustCompile(`^med_[a-f0-9]{24}$`)
)

// MediaService uploads and inspects content-addressed multimodal media (`POST/GET /v1/media`).
type MediaService struct{ c *Client }

// Upload uploads a base64-encoded image or WAV audio payload and returns its deduplicated MediaObject.
func (s *MediaService) Upload(ctx context.Context, req UploadMediaRequest) (*MediaObject, error) {
	api, err := s.c.api()
	if err != nil {
		return nil, err
	}
	return api.UploadMedia(ctx, &req)
}

// UploadBytes sniffs (or validates) image/WAV bytes and uploads them to POST /v1/media.
func (s *MediaService) UploadBytes(ctx context.Context, data []byte, mime string) (*MediaObject, error) {
	if len(data) == 0 {
		return nil, newError("invalid_media", "media data must be non-empty")
	}
	var (
		kind     MediaKind
		resolved MediaMime
	)
	if strings.EqualFold(strings.TrimSpace(mime), "audio/wav") || (mime == "" && isWAVBytes(data)) {
		if !isWAVBytes(data) {
			return nil, newError("invalid_media", "audio data must be a valid RIFF/WAVE (.wav) file")
		}
		kind = generated.MediaKindAudio
		resolved = generated.MediaMimeAudioWav
	} else {
		var imgMime MediaItemMime
		var err error
		if mime != "" {
			imgMime, err = normalizeImageMime(mime)
			if err != nil {
				return nil, err
			}
		} else {
			imgMime = sniffImageMime(data)
			if imgMime == "" {
				return nil, newError("invalid_media", "could not detect media format from magic bytes; expected PNG, JPEG, WebP, or WAV")
			}
		}
		kind = generated.MediaKindImage
		resolved = MediaMime(imgMime)
	}
	return s.Upload(ctx, UploadMediaRequest{
		Kind: kind,
		Mime: resolved,
		Data: base64.StdEncoding.EncodeToString(data),
	})
}

// Get fetches metadata for a previously uploaded media object (`med_...`).
func (s *MediaService) Get(ctx context.Context, id string) (*MediaObject, error) {
	api, err := s.c.api()
	if err != nil {
		return nil, err
	}
	return api.GetMedia(ctx, id)
}

// MediaImagePart builds an OpenAI-compatible `image_url` content part referencing an uploaded media id (`med_...`).
func MediaImagePart(mediaID string) map[string]any {
	return map[string]any{
		"type":      "image_url",
		"image_url": map[string]any{"url": "grad://media/" + mediaID},
	}
}

// MediaAudioPart builds an OpenAI-compatible `input_audio` content part referencing an uploaded WAV media id (`med_...`).
func MediaAudioPart(mediaID string) map[string]any {
	return map[string]any{
		"type": "input_audio",
		"input_audio": map[string]any{
			"media_id": mediaID,
			"format":   "wav",
		},
	}
}

func sniffImageMime(data []byte) MediaItemMime {
	if len(data) >= 8 && bytes.Equal(data[:8], pngMagic) {
		return MediaItemMimeImagePng
	}
	if len(data) >= 3 && bytes.Equal(data[:3], jpegMagic) {
		return MediaItemMimeImageJpeg
	}
	if len(data) >= 12 && bytes.Equal(data[:4], riffMagic) && bytes.Equal(data[8:12], webpMagic) {
		return MediaItemMimeImageWebp
	}
	return ""
}

func isWAVBytes(data []byte) bool {
	return len(data) >= 12 && bytes.Equal(data[:4], riffMagic) && bytes.Equal(data[8:12], waveMagic)
}

func normalizeImageMime(raw string) (MediaItemMime, error) {
	switch strings.ToLower(strings.TrimSpace(raw)) {
	case "image/png":
		return MediaItemMimeImagePng, nil
	case "image/jpeg", "image/jpg":
		return MediaItemMimeImageJpeg, nil
	case "image/webp":
		return MediaItemMimeImageWebp, nil
	default:
		return "", newError("invalid_media", "unsupported image MIME type %q; expected image/png, image/jpeg, or image/webp", raw)
	}
}

// ImagePart builds an OpenAI-compatible `image_url` content part from PNG, JPEG, or WebP bytes.
// If mime is "", the format is inferred from the image magic bytes.
func ImagePart(data []byte, mime string) (map[string]any, error) {
	if len(data) == 0 {
		return nil, newError("invalid_media", "image data must be non-empty")
	}
	var resolved MediaItemMime
	var err error
	if mime != "" {
		resolved, err = normalizeImageMime(mime)
		if err != nil {
			return nil, err
		}
	} else {
		resolved = sniffImageMime(data)
		if resolved == "" {
			return nil, newError("invalid_media", "could not detect image format from magic bytes; expected PNG, JPEG, or WebP")
		}
	}
	uri := "data:" + string(resolved) + ";base64," + base64.StdEncoding.EncodeToString(data)
	return map[string]any{
		"type":      "image_url",
		"image_url": map[string]any{"url": uri},
	}, nil
}

// ImagePartFromFile reads a local PNG, JPEG, or WebP file and returns an OpenAI-compatible `image_url` content part.
func ImagePartFromFile(path string, mime ...string) (map[string]any, error) {
	data, err := os.ReadFile(path)
	if err != nil {
		return nil, newError("file_not_found", "read image %s: %v", path, err)
	}
	m := ""
	if len(mime) > 0 {
		m = mime[0]
	}
	return ImagePart(data, m)
}

// AudioPart builds an OpenAI-compatible `input_audio` WAV content part from RIFF/WAVE bytes.
func AudioPart(data []byte) (map[string]any, error) {
	if !isWAVBytes(data) {
		return nil, newError("invalid_media", "audio data must be a valid RIFF/WAVE (.wav) file")
	}
	return map[string]any{
		"type": "input_audio",
		"input_audio": map[string]any{
			"data":   base64.StdEncoding.EncodeToString(data),
			"format": "wav",
		},
	}, nil
}

// AudioPartFromFile reads a local RIFF/WAVE file and returns an OpenAI-compatible `input_audio` content part.
func AudioPartFromFile(path string) (map[string]any, error) {
	data, err := os.ReadFile(path)
	if err != nil {
		return nil, newError("file_not_found", "read audio %s: %v", path, err)
	}
	return AudioPart(data)
}

func extractPartMedia(part map[string]any) (MediaItem, bool) {
	typ, _ := part["type"].(string)
	switch typ {
	case "image_url":
		img, _ := part["image_url"].(map[string]any)
		url, _ := img["url"].(string)
		if ref := mediaRefRe.FindStringSubmatch(strings.TrimSpace(url)); ref != nil {
			id := ref[1]
			return MediaItem{
				Kind:    MediaItemKindImage,
				Mime:    MediaItemMimeImagePng,
				MediaID: &id,
			}, true
		}
		m := imageDataURIRe.FindStringSubmatch(url)
		if m == nil {
			return MediaItem{}, false
		}
		sub := strings.ToLower(m[1])
		if sub == "jpg" {
			sub = "jpeg"
		}
		data := strings.Join(strings.Fields(m[2]), "")
		return MediaItem{
			Kind: MediaItemKindImage,
			Mime: MediaItemMime("image/" + sub),
			Data: &data,
		}, true
	case "input_audio":
		aud, _ := part["input_audio"].(map[string]any)
		if mediaID, _ := aud["media_id"].(string); mediaIDRe.MatchString(strings.TrimSpace(mediaID)) {
			id := strings.TrimSpace(mediaID)
			return MediaItem{
				Kind:    MediaItemKindAudio,
				Mime:    MediaItemMimeAudioWav,
				MediaID: &id,
			}, true
		}
		data, _ := aud["data"].(string)
		if data == "" {
			return MediaItem{}, false
		}
		cleaned := strings.Join(strings.Fields(data), "")
		return MediaItem{
			Kind: MediaItemKindAudio,
			Mime: MediaItemMimeAudioWav,
			Data: &cleaned,
		}, true
	default:
		return MediaItem{}, false
	}
}

// ExtractMedia extracts inline MediaItem payloads from chat messages in left-to-right appearance order.
func ExtractMedia(messages []Message) []MediaItem {
	var out []MediaItem
	for _, msg := range messages {
		switch parts := msg.Content.(type) {
		case []any:
			for _, raw := range parts {
				if part, ok := raw.(map[string]any); ok {
					if item, ok := extractPartMedia(part); ok {
						out = append(out, item)
					}
				}
			}
		case []map[string]any:
			for _, part := range parts {
				if item, ok := extractPartMedia(part); ok {
					out = append(out, item)
				}
			}
		}
	}
	return out
}

func promptMediaList(prompts []Prompt) [][]MediaItem {
	out := make([][]MediaItem, len(prompts))
	for i, p := range prompts {
		switch {
		case p.Continue != nil:
			out[i] = ExtractMedia(p.Continue.Messages)
		case len(p.Messages) > 0:
			out[i] = ExtractMedia(p.Messages)
		case len(p.Media) > 0:
			cp := make([]MediaItem, len(p.Media))
			copy(cp, p.Media)
			out[i] = cp
		}
	}
	return out
}
