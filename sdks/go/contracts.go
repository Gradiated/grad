package grad

import (
	"bytes"
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"errors"
	"fmt"
	"maps"
	"sort"
	"strconv"
	"strings"
	"unicode/utf8"
)

// Deployed-model contracts (docs/MODEL_CONTRACTS.md): what a deployed version takes and answers,
// its fingerprint, and the check of your local typing against it.

// Errors a deployed-model handle returns; match them with errors.Is. Every one is a
// *DeployedModelError, whose Cause is the underlying error.
var (
	// ErrModelNotFound: the model or version doesn't exist, isn't this shape, has no production
	// version, or the server isn't Gradiated Cloud (Code "cloud_only").
	ErrModelNotFound = errors.New("grad: model not found")
	// ErrContractMismatch: your schema or candidates differ structurally from the deployed version.
	ErrContractMismatch = errors.New("grad: contract mismatch")
	// ErrRateLimited: 429 after retries.
	ErrRateLimited = errors.New("grad: rate limited")
	// ErrUnavailable: 5xx, connection failures or invalid answers after retries.
	ErrUnavailable = errors.New("grad: model unavailable")
	// ErrDeadlineExceeded: the call's timeout passed; it also matches ErrUnavailable.
	ErrDeadlineExceeded = errors.New("grad: deadline exceeded")
	// ErrInvalidInput: the request was rejected (400/422) or the arguments don't fit the model.
	ErrInvalidInput = errors.New("grad: invalid input")
)

// DeployedModelError is every error a deployed-model handle returns. Kind is one of the Err*
// sentinels; Check is set for ErrContractMismatch.
type DeployedModelError struct {
	*GradError
	Kind  error
	Check *ContractCheck
}

// Unwrap exposes the embedded *GradError (and through it the cause).
func (e *DeployedModelError) Unwrap() error { return e.GradError }

// Is matches the error's kind (ErrDeadlineExceeded also matches ErrUnavailable).
func (e *DeployedModelError) Is(target error) bool {
	return target == e.Kind || (e.Kind == ErrDeadlineExceeded && target == ErrUnavailable)
}

func modelError(kind error, code, message string, cause error) *DeployedModelError {
	status := 0
	var apiErr *APIError
	if errors.As(cause, &apiErr) {
		status = apiErr.Status
	}
	return &DeployedModelError{GradError: &GradError{Status: status, Code: code, Message: message, Cause: cause}, Kind: kind}
}

// ContractQuestion is a trained decision question: its type, options in trained order, and the
// trained wording (Defined is false when the wording couldn't be read).
type ContractQuestion struct {
	Name         string
	Type         string
	Options      []string
	Instructions any
	Criteria     any
	Defined      bool
	// Levels (score trained from a schema): each level's native value, in level order; labels and
	// answers map by value.
	Levels []any
}

// Contract is a deployed version's contract.
type Contract struct {
	Kind        string
	Model       string
	Version     string
	VersionID   string
	Fingerprint string
	Input       string
	// Questions (decision): the trained questions, in trained order.
	Questions []ContractQuestion
	// Candidates (router): in trained order; Fallback: the trained fallback model.
	Candidates []string
	Fallback   string
	BaseModel  string
	Embedding  map[string]any
	// Artifact is the grad artifact the version serves (name@version), when known.
	Artifact string
	// ServedAs is the gateway model id of this version: org/model/version.
	ServedAs string
}

func (c *Contract) question(name string) *ContractQuestion {
	for i := range c.Questions {
		if c.Questions[i].Name == name {
			return &c.Questions[i]
		}
	}
	return nil
}

// JSON is the contract in its documented JSON form.
func (c *Contract) JSON() map[string]any {
	out := map[string]any{"kind": c.Kind, "model": c.Model, "version": c.Version, "version_id": c.VersionID, "fingerprint": c.Fingerprint, "input": c.Input}
	switch c.Kind {
	case "decision":
		qs := map[string]any{}
		for _, q := range c.Questions {
			question := map[string]any{"type": q.Type, "options": q.Options, "instructions": q.Instructions, "criteria": q.Criteria}
			if q.Levels != nil {
				question["levels"] = q.Levels
			}
			qs[q.Name] = question
		}
		out["decision"] = map[string]any{"questions": qs}
	case "router":
		out["router"] = map[string]any{"candidates": c.Candidates, "fallback": nullable(c.Fallback)}
	case "embedding":
		out["embedding"] = maps.Clone(c.Embedding)
	default:
		out["chat"] = map[string]any{"base_model": nullable(c.BaseModel)}
	}
	return out
}

// ContractCheck is your typing compared with a contract: Errors are structural, Warnings harmless.
type ContractCheck struct {
	Contract         *Contract
	LocalFingerprint string
	Errors           []string
	Warnings         []string
}

// OK reports whether there are no structural differences.
func (c *ContractCheck) OK() bool { return len(c.Errors) == 0 }

// Report is one line per difference, as `grad check` prints it.
func (c *ContractCheck) Report() string {
	mark := "✓"
	if !c.OK() {
		mark = "✗"
	}
	fp := c.Contract.Fingerprint
	if len(fp) > 12 {
		fp = fp[:12]
	}
	lines := []string{fmt.Sprintf("%s %s@%s (%s, fingerprint %s)", mark, c.Contract.Model, c.Contract.Version, c.Contract.Kind, fp)}
	for _, e := range c.Errors {
		lines = append(lines, "  error: "+e)
	}
	for _, w := range c.Warnings {
		lines = append(lines, "  warning: "+w)
	}
	return strings.Join(lines, "\n")
}

func (c *ContractCheck) mismatch() error {
	if c.OK() {
		return nil
	}
	lines := make([]string, len(c.Errors))
	for i, e := range c.Errors {
		lines[i] = "  - " + e
	}
	err := modelError(ErrContractMismatch, "contract_mismatch",
		fmt.Sprintf("%s@%s doesn't match your %s typing:\n%s", c.Contract.Model, c.Contract.Version, c.Contract.Kind, strings.Join(lines, "\n")), nil)
	err.Check = c
	return err
}

// CanonicalJSON encodes v with object keys sorted by code point, no whitespace, and only `"`,
// `\` and control characters escaped (as JSON.stringify and Python's json.dumps(...,
// ensure_ascii=False) do). v holds maps, slices, strings, bools, nil and numbers.
func CanonicalJSON(v any) string {
	var b strings.Builder
	writeCanonical(&b, v)
	return b.String()
}

func writeCanonical(b *strings.Builder, v any) {
	switch x := v.(type) {
	case nil:
		b.WriteString("null")
	case string:
		writeString(b, x)
	case bool:
		b.WriteString(strconv.FormatBool(x))
	case json.Number:
		b.WriteString(x.String())
	case int:
		b.WriteString(strconv.Itoa(x))
	case float64:
		b.WriteString(strconv.FormatFloat(x, 'f', -1, 64))
	case []string:
		b.WriteByte('[')
		for i, s := range x {
			if i > 0 {
				b.WriteByte(',')
			}
			writeString(b, s)
		}
		b.WriteByte(']')
	case []any:
		b.WriteByte('[')
		for i, item := range x {
			if i > 0 {
				b.WriteByte(',')
			}
			writeCanonical(b, item)
		}
		b.WriteByte(']')
	case *omap:
		writeCanonical(b, x.vals)
	case map[string]any:
		keys := make([]string, 0, len(x))
		for k := range x {
			keys = append(keys, k)
		}
		sort.Strings(keys) // Byte order of UTF-8 is code point order.
		b.WriteByte('{')
		for i, k := range keys {
			if i > 0 {
				b.WriteByte(',')
			}
			writeString(b, k)
			b.WriteByte(':')
			writeCanonical(b, x[k])
		}
		b.WriteByte('}')
	default:
		data, _ := json.Marshal(x)
		var generic any
		_ = json.Unmarshal(data, &generic)
		writeCanonical(b, generic)
	}
}

func writeString(b *strings.Builder, s string) {
	b.WriteByte('"')
	for _, r := range s {
		switch r {
		case '"':
			b.WriteString(`\"`)
		case '\\':
			b.WriteString(`\\`)
		case '\b':
			b.WriteString(`\b`)
		case '\f':
			b.WriteString(`\f`)
		case '\n':
			b.WriteString(`\n`)
		case '\r':
			b.WriteString(`\r`)
		case '\t':
			b.WriteString(`\t`)
		default:
			if r < 0x20 {
				fmt.Fprintf(b, `\u%04x`, r)
			} else if r == utf8.RuneError {
				b.WriteRune(r)
			} else {
				b.WriteRune(r)
			}
		}
	}
	b.WriteByte('"')
}

// Fingerprint is the lowercase hex SHA-256 of structure's canonical JSON.
func Fingerprint(structure any) string {
	sum := sha256.Sum256([]byte(CanonicalJSON(structure)))
	return hex.EncodeToString(sum[:])
}

func decisionStructure(questions []ContractQuestion) map[string]any {
	out := map[string]any{}
	for _, q := range questions {
		out[q.Name] = map[string]any{"type": q.Type, "options": q.Options}
	}
	return out
}

func routerStructure(candidates []string, fallback string) map[string]any {
	sorted := append([]string(nil), candidates...)
	sort.Strings(sorted)
	return map[string]any{"candidates": sorted, "fallback": nullable(fallback)}
}

func nullable(s string) any {
	if s == "" {
		return nil
	}
	return s
}

// ---------------------------------------------------------------- ordered JSON

// omap is a JSON object that remembers its key order.
type omap struct {
	keys []string
	vals map[string]any
}

func (m *omap) get(key string) any {
	if m == nil {
		return nil
	}
	return m.vals[key]
}

func (m *omap) has(key string) bool {
	if m == nil {
		return false
	}
	_, ok := m.vals[key]
	return ok
}

func (m *omap) set(key string, v any) {
	if _, ok := m.vals[key]; !ok {
		m.keys = append(m.keys, key)
	}
	m.vals[key] = v
}

func newOmap() *omap { return &omap{vals: map[string]any{}} }

// decodeOrdered decodes JSON keeping object key order (objects become *omap, numbers json.Number).
func decodeOrdered(data []byte) (any, error) {
	dec := json.NewDecoder(bytes.NewReader(data))
	dec.UseNumber()
	return decodeValue(dec)
}

func decodeValue(dec *json.Decoder) (any, error) {
	tok, err := dec.Token()
	if err != nil {
		return nil, err
	}
	switch t := tok.(type) {
	case json.Delim:
		switch t {
		case '{':
			m := newOmap()
			for dec.More() {
				keyTok, err := dec.Token()
				if err != nil {
					return nil, err
				}
				v, err := decodeValue(dec)
				if err != nil {
					return nil, err
				}
				m.set(keyTok.(string), v)
			}
			_, err := dec.Token()
			return m, err
		case '[':
			list := []any{}
			for dec.More() {
				v, err := decodeValue(dec)
				if err != nil {
					return nil, err
				}
				list = append(list, v)
			}
			_, err := dec.Token()
			return list, err
		}
	}
	return tok, nil
}

// plain converts ordered values back to maps (for comparisons and canonical JSON).
func plain(v any) any {
	switch x := v.(type) {
	case *omap:
		out := map[string]any{}
		for _, k := range x.keys {
			out[k] = plain(x.vals[k])
		}
		return out
	case []any:
		out := make([]any, len(x))
		for i, item := range x {
			out[i] = plain(item)
		}
		return out
	}
	return v
}

func asOmap(v any) *omap {
	if m, ok := v.(*omap); ok {
		return m
	}
	return newOmap()
}

func asString(v any) string {
	s, _ := v.(string)
	return s
}

func asStrings(v any) []string {
	list, ok := v.([]any)
	if !ok {
		return nil
	}
	out := make([]string, 0, len(list))
	for _, item := range list {
		if s, ok := item.(string); ok {
			out = append(out, s)
		} else {
			out = append(out, fmt.Sprint(item))
		}
	}
	return out
}

var contractKinds = map[string]string{"decision_bundle": "decision", "router_bundle": "router", "encoder_safetensors": "embedding"}

// contractFromVersion is a version's contract: its contract field when the server sends one,
// else derived from its adapter (and definitions: the artifact manifest's question wording).
func contractFromVersion(model, org string, version *omap, definitions *omap) (*Contract, error) {
	name := asString(version.get("name"))
	if name == "" {
		name = asString(version.get("id"))
	}
	adapter := asOmap(version.get("adapter"))
	sent, fromServer := version.get("contract").(*omap)
	fromServer = fromServer && asString(sent.get("kind")) != ""
	c := &Contract{Model: model, Version: name, VersionID: asString(version.get("id")), Artifact: asString(asOmap(adapter.get("source")).get("artifact_id"))}
	if fromServer {
		c.Kind = asString(sent.get("kind"))
		if v := asString(sent.get("version")); v != "" {
			c.Version = v
		}
		if v := asString(sent.get("version_id")); v != "" {
			c.VersionID = v
		}
	} else if kind, ok := contractKinds[asString(adapter.get("format"))]; ok {
		c.Kind = kind
	} else {
		c.Kind = "chat"
	}
	switch c.Kind {
	case "decision":
		raw := asOmap(adapter.get("questions"))
		if fromServer {
			raw = asOmap(asOmap(sent.get("decision")).get("questions"))
		}
		if len(raw.keys) == 0 {
			return nil, fmt.Errorf("grad: %s's version %s lists no trained questions", model, name)
		}
		for _, q := range raw.keys {
			var def any
			if definitions != nil {
				def = definitions.get(q)
			}
			question, err := contractQuestion(q, raw.get(q), def)
			if err != nil {
				return nil, err
			}
			c.Questions = append(c.Questions, question)
		}
		c.Fingerprint = Fingerprint(decisionStructure(c.Questions))
	case "router":
		candidates, fallback := adapter.get("candidates"), asString(adapter.get("fallback_model"))
		if fromServer {
			block := asOmap(sent.get("router"))
			candidates, fallback = block.get("candidates"), asString(block.get("fallback"))
		}
		c.Candidates, c.Fallback = asStrings(candidates), fallback
		if len(c.Candidates) == 0 {
			return nil, fmt.Errorf("grad: %s's version %s lists no router candidates", model, name)
		}
		c.Fingerprint = Fingerprint(routerStructure(c.Candidates, c.Fallback))
	case "embedding":
		fields := adapter
		c.BaseModel = asString(version.get("base_model_id"))
		if fromServer {
			fields = asOmap(sent.get("embedding"))
			c.BaseModel = asString(fields.get("base_model"))
		}
		c.Embedding = map[string]any{
			"base_model": nullable(c.BaseModel), "dimensions": fields.get("dimensions"),
			"max_seq_length": fields.get("max_seq_length"), "normalize": fields.get("normalize"),
			"pooling": fields.get("pooling"),
		}
		c.Fingerprint = Fingerprint(c.Embedding)
	default:
		c.BaseModel = asString(version.get("base_model_id"))
		if fromServer {
			c.BaseModel = asString(asOmap(sent.get("chat")).get("base_model"))
		}
		c.Fingerprint = Fingerprint(map[string]any{"base_model": nullable(c.BaseModel)})
	}
	c.Input = "messages"
	if c.Kind == "decision" {
		c.Input = "state"
	} else if c.Kind == "embedding" {
		c.Input = "text"
	}
	c.ServedAs = org + "/" + model + "/" + name
	return c, nil
}

func contractQuestion(name string, raw, definition any) (ContractQuestion, error) {
	q := asOmap(raw)
	kind, options := asString(q.get("type")), asStrings(q.get("options"))
	if (kind != "choice" && kind != "noul" && kind != "score") || len(options) == 0 {
		return ContractQuestion{}, fmt.Errorf("grad: the deployed question %q is malformed", name)
	}
	wording := q
	if !q.has("criteria") {
		wording = asOmap(definition)
	}
	rawLevels := plain(q.get("levels"))
	if rawLevels == nil {
		rawLevels = plain(asOmap(definition).get("levels"))
	}
	var levels []any
	if rawLevels != nil {
		list, ok := rawLevels.([]any)
		if kind != "score" || !ok || len(list) != len(options) {
			// A malformed scale can't be checked; dropping it would pass a mismatch silently.
			return ContractQuestion{}, fmt.Errorf("grad: the deployed question %q has malformed levels (one per option, score questions only)", name)
		}
		levels = list
	}
	if !wording.has("criteria") {
		return ContractQuestion{Name: name, Type: kind, Options: options, Levels: levels}, nil
	}
	return ContractQuestion{Name: name, Type: kind, Options: options, Instructions: plain(wording.get("instructions")), Criteria: plain(wording.get("criteria")), Defined: true, Levels: levels}, nil
}

// checkRouterCandidates compares your candidates with the deployed router's: one it can't choose
// is an error; trained ones you leave out are a warning (never offered).
func checkRouterCandidates(local []string, contract *Contract, fallback string) *ContractCheck {
	mine := local
	if mine == nil {
		mine = contract.Candidates
	}
	check := &ContractCheck{Contract: contract}
	for _, c := range mine {
		if !contains(contract.Candidates, c) {
			check.Errors = append(check.Errors, fmt.Sprintf("'%s' is not a candidate the deployed router was trained on (trained: %s)", c, strings.Join(contract.Candidates, ", ")))
		}
	}
	for _, c := range contract.Candidates {
		if !contains(mine, c) {
			check.Warnings = append(check.Warnings, fmt.Sprintf("'%s' is a trained candidate your candidates leave out (never offered)", c))
		}
	}
	if fallback != "" && contract.Fallback != "" && fallback != contract.Fallback {
		check.Warnings = append(check.Warnings, fmt.Sprintf("the router was trained with fallback '%s'; this handle falls back to '%s'", contract.Fallback, fallback))
	}
	fb := fallback
	if fb == "" {
		fb = contract.Fallback
	}
	check.LocalFingerprint = Fingerprint(routerStructure(mine, fb))
	return check
}
