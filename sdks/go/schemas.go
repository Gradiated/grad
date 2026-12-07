package grad

import (
	"encoding/json"
	"fmt"
	"math"
	"reflect"
	"sort"
	"strconv"
	"strings"
)

// Decision schemas: your struct's fields are the questions. A training schema's field
// descriptions supply their wording. An inference schema can reuse the deployed wording.
// Through JSON Schema (as every SDK converts it, see tests/fixtures/contracts):
//
//   - bool is a yes/no question (SystemOne noul);
//   - a string with enum values is a choice: `jsonschema:"enum=billing,enum=technical"`, or a type
//     with a `Values() []T` method listing its constants;
//   - an int with bounds is a score: `jsonschema:"minimum=1,maximum=5"` (or int enum values);
//   - `grad:"ordinal"` makes string levels a score; `grad_options:"billing=Charges, refunds;technical=Broken"`
//     describes options.
//
// The description comes from `jsonschema:"description=..."` or `jsonschema_description:"..."`.
// The question name is the field's json name. Anything else is a *DecisionSchemaError naming the field.
//
//	type Triage struct {
//		Escalate bool   `json:"escalate" jsonschema_description:"Does this ticket need a human right now?"`
//		Category string `json:"category" jsonschema:"enum=billing,enum=technical,enum=account" jsonschema_description:"Which team should handle it?"`
//		Urgency  int    `json:"urgency" jsonschema:"minimum=1,maximum=5" jsonschema_description:"How urgent is it?"`
//	}

const maxDecisionQuestions = 64

// ReservedNames are field names a decision result keeps for its metadata in the SDKs that read
// answers as attributes (Python, TypeScript); every SDK rejects them so a schema works in all four.
var ReservedNames = []string{"answers", "data", "fallback", "id", "model", "usage", "value", "values", "version"}

// DecisionSchemaError means a schema field can't be a decision question (Field names it).
type DecisionSchemaError struct {
	Field   string
	Message string
}

func (e *DecisionSchemaError) Error() string { return e.Message }

// LocalQuestion is one question from your schema: its SystemOne type, option keys, wording, and
// the native value of each option (Values).
type LocalQuestion struct {
	Name         string
	Kind         string // yes_no, choice or score
	Type         string // noul, choice or score
	Options      []string
	Instructions string
	Criteria     any
	Values       []any
}

// JSON is the question as SystemOne takes it (what training with a schema sends).
func (q LocalQuestion) JSON() map[string]any {
	out := map[string]any{"type": q.Type, "instructions": q.Instructions}
	if q.Criteria != nil {
		out["criteria"] = q.Criteria
	}
	return out
}

// DecisionQuestionsFromJSONSchema converts a JSON Schema document to decision questions.
func DecisionQuestionsFromJSONSchema(schema []byte) ([]LocalQuestion, error) {
	root, err := decodeOrdered(schema)
	if err != nil {
		return nil, fmt.Errorf("grad: invalid JSON Schema: %w", err)
	}
	return decisionQuestions(asOmap(root), false)
}

// DecisionQuestionsOf converts struct type T to decision questions.
func DecisionQuestionsOf[T any]() ([]LocalQuestion, error) {
	return decisionQuestionsOf[T](false)
}

func decisionQuestionsOf[T any](allowMissingDescription bool) ([]LocalQuestion, error) {
	schema, err := structSchema(reflect.TypeOf((*T)(nil)).Elem())
	if err != nil {
		return nil, err
	}
	return decisionQuestions(schema, allowMissingDescription)
}

func decisionQuestions(root *omap, allowMissingDescription bool) ([]LocalQuestion, error) {
	title := asString(root.get("title"))
	if title == "" {
		title = "schema"
	}
	resolved := resolveSchema(root, root, 0)
	props := asOmap(resolved.get("properties"))
	if t := resolved.get("type"); (t != nil && t != "object") || len(props.keys) == 0 {
		return nil, &DecisionSchemaError{Message: title + ": a decision schema is an object with at least one field."}
	}
	if len(props.keys) > maxDecisionQuestions {
		return nil, &DecisionSchemaError{Message: fmt.Sprintf("%s has %d fields; a decision model answers at most %d questions.", title, len(props.keys), maxDecisionQuestions)}
	}
	out := make([]LocalQuestion, 0, len(props.keys))
	for _, name := range props.keys {
		q, err := toQuestion(name, props.get(name), root, allowMissingDescription)
		if err != nil {
			return nil, err
		}
		out = append(out, q)
	}
	return out, nil
}

func levelKeys(n int) []string {
	out := make([]string, n)
	for i := range out {
		out[i] = strconv.Itoa(i)
	}
	return out
}

func toQuestion(name string, prop any, root *omap, allowMissingDescription bool) (LocalQuestion, error) {
	fail := func(format string, args ...any) (LocalQuestion, error) {
		return LocalQuestion{}, &DecisionSchemaError{Field: name, Message: fmt.Sprintf(format, args...)}
	}
	if len(name) < 1 || len([]rune(name)) > 200 || strings.Contains(name, ".") {
		return fail("Field '%s': question names are 1 to 200 characters without '.'.", name)
	}
	if contains(ReservedNames, name) {
		return fail("Field '%s' is reserved for a decision's metadata (%s); rename the field.", name, strings.Join(ReservedNames, ", "))
	}
	schema := resolveSchema(prop, root, 0)
	description := asString(schema.get("description"))
	if !allowMissingDescription && strings.TrimSpace(description) == "" {
		return fail("Field '%s' needs a description: it is the question the model answers (jsonschema_description).", name)
	}
	described := asOmap(schema.get("x-grad-options"))
	kind := schema.get("type")
	values, hasEnum := schema.get("enum").([]any)
	if !hasEnum && schema.has("const") {
		values, hasEnum = []any{schema.get("const")}, true
	}

	if kind == "boolean" && !hasEnum {
		if err := knownOptions(name, described, []string{"true", "false"}); err != nil {
			return LocalQuestion{}, err
		}
		var criteria any
		if len(described.keys) > 0 {
			m := map[string]any{}
			for _, k := range []string{"true", "false"} {
				if described.has(k) {
					m[k] = plain(described.get(k))
				}
			}
			criteria = m
		}
		return LocalQuestion{Name: name, Kind: "yes_no", Type: "noul", Options: []string{"true", "false"}, Instructions: description, Criteria: criteria, Values: []any{true, false}}, nil
	}
	if hasEnum && len(values) > 0 && allStrings(values) {
		strs := asStrings(values)
		if !distinct(strs) || len(strs) < 2 || len(strs) > 255 {
			return fail("Field '%s': a choice needs 2 to 255 distinct options.", name)
		}
		if err := knownOptions(name, described, strs); err != nil {
			return LocalQuestion{}, err
		}
		native := make([]any, len(strs))
		for i, s := range strs {
			native[i] = s
		}
		if schema.get("x-grad-ordinal") == true {
			levels := make([]any, len(strs))
			for i, s := range strs {
				levels[i] = describedOr(described, s, s)
			}
			return LocalQuestion{Name: name, Kind: "score", Type: "score", Options: levelKeys(len(strs)), Instructions: description, Criteria: levels, Values: native}, nil
		}
		criteria := map[string]any{}
		for _, s := range strs {
			criteria[s] = plain(described.get(s))
		}
		return LocalQuestion{Name: name, Kind: "choice", Type: "choice", Options: strs, Instructions: description, Criteria: criteria, Values: native}, nil
	}
	if hasEnum && len(values) > 0 {
		ints := []int{}
		for _, v := range values {
			n, ok := integer(v)
			if !ok {
				return fail("Field '%s': enum values must all be strings or all integers.", name)
			}
			ints = append(ints, n)
		}
		sort.Ints(ints)
		return scoreQuestion(name, description, dedupe(ints), described)
	}
	if kind == "integer" {
		low, okLow := bound(schema, "minimum", "exclusiveMinimum", 1)
		high, okHigh := bound(schema, "maximum", "exclusiveMaximum", -1)
		if !okLow || !okHigh {
			return fail("Field '%s': an int is a score question only with bounds (jsonschema:\"minimum=1,maximum=5\") or enum values.", name)
		}
		// Checked before building the levels: an unbounded int has billions.
		if count := high - low + 1; count < 2 || count > 255 {
			return fail("Field '%s': a score needs 2 to 255 levels, got %d.", name, count)
		}
		levels := []int{}
		for i := low; i <= high; i++ {
			levels = append(levels, i)
		}
		return scoreQuestion(name, description, levels, described)
	}
	shown, _ := kind.(string)
	if shown == "" {
		shown = "this type"
		if schema.has("properties") {
			shown = "object"
		}
	}
	return fail("Field '%s' (%s) can't be a decision question: use bool (yes/no), string enum values (choice), or a bounded int (score).", name, shown)
}

func scoreQuestion(name, description string, values []int, described *omap) (LocalQuestion, error) {
	if len(values) < 2 || len(values) > 255 {
		return LocalQuestion{}, &DecisionSchemaError{Field: name, Message: fmt.Sprintf("Field '%s': a score needs 2 to 255 levels, got %d.", name, len(values))}
	}
	keys := make([]string, len(values))
	for i, v := range values {
		keys[i] = strconv.Itoa(v)
	}
	if err := knownOptions(name, described, keys); err != nil {
		return LocalQuestion{}, err
	}
	levels := make([]any, len(values))
	native := make([]any, len(values))
	for i, v := range values {
		levels[i] = describedOr(described, keys[i], keys[i])
		native[i] = v
	}
	return LocalQuestion{Name: name, Kind: "score", Type: "score", Options: levelKeys(len(values)), Instructions: description, Criteria: levels, Values: native}, nil
}

func describedOr(described *omap, key, fallback string) any {
	if s := asString(described.get(key)); s != "" {
		return s
	}
	return fallback
}

func knownOptions(name string, described *omap, keys []string) error {
	unknown := []string{}
	for _, k := range described.keys {
		if !contains(keys, k) {
			unknown = append(unknown, k)
		}
	}
	if len(unknown) > 0 {
		return &DecisionSchemaError{Field: name, Message: fmt.Sprintf("Field '%s': grad options name %v, which aren't its options %v.", name, unknown, keys)}
	}
	return nil
}

func bound(schema *omap, inclusive, exclusive string, step int) (int, bool) {
	if n, ok := integer(schema.get(inclusive)); ok {
		return n, true
	}
	if n, ok := integer(schema.get(exclusive)); ok {
		return n + step, true
	}
	return 0, false
}

func integer(v any) (int, bool) {
	switch x := v.(type) {
	case json.Number:
		f, err := x.Float64()
		if err != nil || f != math.Trunc(f) {
			return 0, false
		}
		return int(f), true
	case int:
		return x, true
	case float64:
		return int(x), x == math.Trunc(x)
	}
	return 0, false
}

func allStrings(values []any) bool {
	for _, v := range values {
		if _, ok := v.(string); !ok {
			return false
		}
	}
	return true
}

func distinct(values []string) bool {
	seen := map[string]bool{}
	for _, v := range values {
		if seen[v] {
			return false
		}
		seen[v] = true
	}
	return true
}

func dedupe(values []int) []int {
	out := []int{}
	for i, v := range values {
		if i == 0 || v != values[i-1] {
			out = append(out, v)
		}
	}
	return out
}

// resolveSchema unwraps $ref, single allOf and nullable anyOf/oneOf; outer keys win.
func resolveSchema(schema any, root *omap, depth int) *omap {
	s, ok := schema.(*omap)
	if !ok || depth > 16 {
		return newOmap()
	}
	out := newOmap()
	inner := newOmap()
	if ref := asString(s.get("$ref")); ref != "" {
		inner = resolveSchema(pointer(root, ref), root, depth+1)
	}
	union := false
	for _, key := range []string{"allOf", "anyOf", "oneOf"} {
		parts, ok := s.get(key).([]any)
		if !ok {
			continue
		}
		real := []any{}
		for _, p := range parts {
			if asString(asOmap(p).get("type")) != "null" {
				real = append(real, p)
			}
		}
		if len(real) == 1 {
			inner = resolveSchema(real[0], root, depth+1)
		} else if len(real) > 1 {
			union = true
		}
	}
	for _, k := range inner.keys {
		out.set(k, inner.get(k))
	}
	for _, k := range s.keys {
		if k == "$ref" || k == "allOf" || k == "anyOf" || k == "oneOf" {
			continue
		}
		out.set(k, s.get(k))
	}
	if types, ok := out.get("type").([]any); ok {
		kept := []any{}
		for _, t := range types {
			if t != "null" {
				kept = append(kept, t)
			}
		}
		if len(kept) == 1 {
			out.set("type", kept[0])
		} else {
			out.set("type", "union")
		}
	}
	if union {
		out.set("type", "union")
	}
	return out
}

func pointer(root *omap, ref string) any {
	if !strings.HasPrefix(ref, "#/") {
		return nil
	}
	var node any = root
	for _, part := range strings.Split(ref[2:], "/") {
		part = strings.ReplaceAll(strings.ReplaceAll(part, "~1", "/"), "~0", "~")
		m, ok := node.(*omap)
		if !ok || !m.has(part) {
			return nil
		}
		node = m.get(part)
	}
	return node
}

// ---------------------------------------------------------------- struct tags

// structSchema builds the JSON Schema of struct type t from its tags (fields in declaration order).
func structSchema(t reflect.Type) (*omap, error) {
	for t.Kind() == reflect.Pointer {
		t = t.Elem()
	}
	if t.Kind() != reflect.Struct {
		return nil, &DecisionSchemaError{Message: fmt.Sprintf("a decision schema is a struct, got %s", t)}
	}
	root := newOmap()
	root.set("title", t.Name())
	root.set("type", "object")
	props := newOmap()
	for i := 0; i < t.NumField(); i++ {
		f := t.Field(i)
		if !f.IsExported() {
			continue
		}
		name := f.Name
		if tag := f.Tag.Get("json"); tag != "" {
			if tag == "-" {
				continue
			}
			if n := strings.Split(tag, ",")[0]; n != "" {
				name = n
			}
		}
		props.set(name, fieldSchema(f))
	}
	root.set("properties", props)
	return root, nil
}

func fieldSchema(f reflect.StructField) *omap {
	s := newOmap()
	t := f.Type
	for t.Kind() == reflect.Pointer {
		t = t.Elem()
	}
	switch t.Kind() {
	case reflect.Bool:
		s.set("type", "boolean")
	case reflect.String:
		s.set("type", "string")
	case reflect.Int, reflect.Int8, reflect.Int16, reflect.Int32, reflect.Int64, reflect.Uint, reflect.Uint8, reflect.Uint16, reflect.Uint32, reflect.Uint64:
		s.set("type", "integer")
	case reflect.Float32, reflect.Float64:
		s.set("type", "number")
	case reflect.Struct, reflect.Map:
		s.set("type", "object")
	case reflect.Slice, reflect.Array:
		s.set("type", "array")
	}
	enum := []any{}
	for _, part := range splitTag(f.Tag.Get("jsonschema")) {
		key, value, _ := strings.Cut(part, "=")
		switch key {
		case "description":
			s.set("description", value)
		case "enum":
			if s.get("type") == "integer" {
				if n, err := strconv.Atoi(value); err == nil {
					enum = append(enum, json.Number(strconv.Itoa(n)))
					continue
				}
			}
			enum = append(enum, value)
		case "minimum", "maximum", "exclusiveMinimum", "exclusiveMaximum":
			s.set(key, json.Number(value))
		}
	}
	if d := f.Tag.Get("jsonschema_description"); d != "" {
		s.set("description", d)
	}
	if len(enum) == 0 {
		enum = valuesOf(t)
	}
	if len(enum) > 0 {
		s.set("enum", enum)
	}
	for _, part := range splitTag(f.Tag.Get("grad")) {
		if part == "ordinal" {
			s.set("x-grad-ordinal", true)
		}
	}
	if opts := f.Tag.Get("grad_options"); opts != "" {
		described := newOmap()
		for _, pair := range strings.Split(opts, ";") {
			key, value, _ := strings.Cut(pair, "=")
			if key = strings.TrimSpace(key); key != "" {
				described.set(key, strings.TrimSpace(value))
			}
		}
		s.set("x-grad-options", described)
	}
	return s
}

// valuesOf lists a type's constants through its `Values() []T` method, if it has one.
func valuesOf(t reflect.Type) []any {
	method, ok := t.MethodByName("Values")
	if !ok || method.Type.NumIn() != 1 || method.Type.NumOut() != 1 || method.Type.Out(0).Kind() != reflect.Slice {
		return nil
	}
	list := method.Func.Call([]reflect.Value{reflect.Zero(t)})[0]
	out := make([]any, 0, list.Len())
	for i := 0; i < list.Len(); i++ {
		v := list.Index(i)
		switch v.Kind() {
		case reflect.String:
			out = append(out, v.String())
		case reflect.Int, reflect.Int8, reflect.Int16, reflect.Int32, reflect.Int64:
			out = append(out, json.Number(strconv.FormatInt(v.Int(), 10)))
		default:
			out = append(out, fmt.Sprint(v.Interface()))
		}
	}
	return out
}

func splitTag(tag string) []string {
	if tag == "" {
		return nil
	}
	return strings.Split(tag, ",")
}

func localFingerprint(questions []LocalQuestion) string {
	cq := make([]ContractQuestion, len(questions))
	for i, q := range questions {
		cq[i] = ContractQuestion{Name: q.Name, Type: q.Type, Options: q.Options}
	}
	return Fingerprint(decisionStructure(cq))
}
