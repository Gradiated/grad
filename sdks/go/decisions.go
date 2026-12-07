package grad

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"log/slog"
	"reflect"
	"regexp"
	"slices"
	"sort"
	"strconv"
	"strings"
	"time"
)

// DecisionModel is a decision model deployed on Gradiated Cloud, typed by your struct T (see
// schemas.go for how fields map to questions). Create it with Decision.
type DecisionModel[T any] struct {
	*DeployedModel
	Questions  []LocalQuestion
	Logger     *slog.Logger
	thresholds map[string]float64
}

// DecisionOptions configures a decision model handle.
type DecisionOptions struct {
	// Thresholds sets per-question yes/no cutoffs using the schema's question names.
	// Each value must be between 0 and 1 inclusive. Omitted questions use 0.5.
	Thresholds map[string]float64
}

// Decision returns a handle for decision model name ("support-triage", "support-triage@v3")
// typed by T. It reads T's questions (a *DecisionSchemaError names an unsupported field) and
// makes no network call. The first Decide checks T against the deployed version. Field descriptions
// are optional when the deployed version provides the trained wording.
//
//	triage, err := grad.Decision[Triage](client, "support-triage")
//	r, err := triage.Decide(ctx, ticket, nil)
//	if r.Data.Escalate { route(r.Data.Category) }
func Decision[T any](c *Client, name string, opts ...DecisionOptions) (*DecisionModel[T], error) {
	questions, err := decisionQuestionsOf[T](true)
	if err != nil {
		return nil, err
	}
	thresholds := make(map[string]float64)
	for _, option := range opts {
		for name, threshold := range option.Thresholds {
			if !slices.ContainsFunc(questions, func(question LocalQuestion) bool {
				return question.Name == name && question.Kind == "yes_no"
			}) {
				return nil, modelError(ErrInvalidInput, "invalid_threshold", fmt.Sprintf("grad: threshold %q must name a yes/no question in the schema", name), nil)
			}
			if !isProbability(&threshold) {
				return nil, modelError(ErrInvalidInput, "invalid_threshold", fmt.Sprintf("grad: threshold for %q must be between 0 and 1 inclusive", name), nil)
			}
			thresholds[name] = threshold
		}
	}
	base, err := newDeployedModel(c, name, "decision")
	if err != nil {
		return nil, err
	}
	return &DecisionModel[T]{DeployedModel: base, Questions: questions, Logger: slog.Default(), thresholds: thresholds}, nil
}

// DecideOptions customizes one Decide call.
type DecideOptions[T any] struct {
	// Only asks a subset of the fields (their question names).
	Only []string
	// Default is returned (Fallback true, a warning logged) when the deployed model can't answer
	// (ErrModelNotFound, ErrRateLimited, ErrUnavailable, or ErrInvalidInput from the server).
	// ErrContractMismatch and argument errors are always returned: a default would hide a bug.
	Default *T
	// Timeout bounds the whole call (default the handle's, 30 s).
	Timeout time.Duration
}

// YesNoAnswer is a yes/no answer. Value is true when Probability meets or exceeds the
// question's threshold (0.5 by default).
type YesNoAnswer struct {
	Value       bool
	Probability float64
}

// ChoiceAnswer is a choice: Value is the most likely option, Confidence its probability.
type ChoiceAnswer struct {
	Value         string
	Confidence    float64
	Probabilities map[string]float64
}

// ScoreAnswer is a score: Value is the most likely level (your levels' value), Expected the
// probability-weighted mean when levels are numbers.
type ScoreAnswer struct {
	Value         any
	Expected      *float64
	Confidence    float64
	Probabilities map[string]float64
}

// Answer is one question's answer: exactly one of the pointers is set.
type Answer struct {
	Kind   string
	YesNo  *YesNoAnswer
	Choice *ChoiceAnswer
	Score  *ScoreAnswer
}

// DecisionResult is one decision: Data is your struct with the answers filled in.
type DecisionResult[T any] struct {
	// Data is your struct with the answers filled in.
	Data    T
	Answers map[string]Answer
	// ID is the gateway's generation ID: log it beside your own outcome.
	ID string
	// RequestID identifies the inference request, when reported by the server.
	RequestID string
	// ServerLatencyMS is the inference server's reported latency in milliseconds.
	ServerLatencyMS *float64
	// Version is the version that answered.
	Version  string
	Model    string
	Usage    ModelUsage
	Fallback bool
	// FallbackReason describes the error when Default answered in place of the model.
	FallbackReason string
}

// Decide answers T's questions about x: text, a JSON-serializable object or a list such as chat messages.
func (d *DecisionModel[T]) Decide(ctx context.Context, x any, opts *DecideOptions[T]) (*DecisionResult[T], error) {
	if opts == nil {
		opts = &DecideOptions[T]{}
	}
	asked, err := d.asked(opts.Only)
	if err != nil {
		return nil, err
	}
	if x == nil {
		return nil, modelError(ErrInvalidInput, "invalid_state", "grad: Decide needs a state: text, a JSON object or a list", nil)
	}
	ctx, cancel := d.withTimeout(ctx, opts.Timeout)
	defer cancel()
	result, err := d.decide(ctx, x, asked)
	// Contract mismatches and local validation errors always return to the caller.
	var modelErr *DeployedModelError
	rejected := errors.Is(err, ErrInvalidInput) && errors.As(err, &modelErr) && modelErr.Status != 0
	outage := errors.Is(err, ErrModelNotFound) || errors.Is(err, ErrRateLimited) || errors.Is(err, ErrUnavailable) || rejected
	if err != nil && opts.Default != nil && !errors.Is(err, ErrContractMismatch) {
		if outage {
			reason := err.Error()
			d.Logger.Warn("grad: decision model failed; using default", "model", d.Ref.String(), "reason", reason)
			return &DecisionResult[T]{Data: *opts.Default, Answers: map[string]Answer{}, Model: d.Ref.Model, Fallback: true, FallbackReason: reason}, nil
		}
	}
	return result, err
}

// DecideMany decides each of xs, opts.Concurrency at a time; results in input order.
func (d *DecisionModel[T]) DecideMany(ctx context.Context, xs []any, opts *DecideOptions[T], concurrency int) ([]*DecisionResult[T], error) {
	return runMany(ctx, xs, concurrency, func(ctx context.Context, x any) (*DecisionResult[T], error) { return d.Decide(ctx, x, opts) })
}

// Check compares T with the deployed version's contract (what `grad check` runs).
func (d *DecisionModel[T]) Check(ctx context.Context) (*ContractCheck, error) {
	contract, err := d.Contract(ctx, false)
	if err != nil {
		return nil, err
	}
	return CheckDecision(d.Questions, contract), nil
}

func (d *DecisionModel[T]) asked(only []string) ([]LocalQuestion, error) {
	if only == nil {
		return d.Questions, nil
	}
	out := []LocalQuestion{}
	seen := map[string]bool{}
	for _, name := range only {
		var found *LocalQuestion
		for i := range d.Questions {
			if d.Questions[i].Name == name {
				found = &d.Questions[i]
			}
		}
		if found == nil || seen[name] {
			return nil, modelError(ErrInvalidInput, "invalid_only", fmt.Sprintf("grad: Only must name distinct fields of the schema; got %v", only), nil)
		}
		seen[name] = true
		out = append(out, *found)
	}
	if len(out) == 0 {
		return nil, modelError(ErrInvalidInput, "invalid_only", "grad: Only must name at least one field", nil)
	}
	return out, nil
}

func (d *DecisionModel[T]) decide(ctx context.Context, x any, asked []LocalQuestion) (*DecisionResult[T], error) {
	contract, err := d.checkedContract(ctx, func(c *Contract) *ContractCheck { return CheckDecision(d.Questions, c) }, func(w string) { d.Logger.Warn("grad: " + w) })
	if err != nil {
		return nil, err
	}
	questions := map[string]any{}
	for _, q := range asked {
		trained := contract.question(q.Name)
		if !trained.Defined {
			if strings.TrimSpace(q.Instructions) == "" {
				return nil, modelError(ErrInvalidInput, "missing_question_description", fmt.Sprintf("grad: the deployed version does not provide trained wording for question %q. Add a jsonschema_description tag to the field or redeploy a version with its trained wording.", q.Name), nil)
			}
			d.Logger.Warn("grad: the trained wording is unavailable; sending your schema's", "model", d.Ref.String(), "question", q.Name)
			questions[q.Name] = q.JSON()
			continue
		}
		wording := map[string]any{"type": trained.Type}
		if trained.Instructions != nil {
			wording["instructions"] = trained.Instructions
		}
		if trained.Criteria != nil {
			wording["criteria"] = trained.Criteria
		}
		questions[q.Name] = wording
	}
	var out struct {
		Answers   map[string]json.RawMessage `json:"answers"`
		Usage     ModelUsage                 `json:"usage"`
		LatencyMS json.RawMessage            `json:"latency_ms"`
	}
	header, err := d.post(ctx, "/v1/systemone", map[string]any{"model": contract.ServedAs, "state": x, "questions": questions}, &out)
	if err != nil {
		return nil, err
	}
	if out.Answers == nil {
		return nil, d.invalid("the answers are missing")
	}
	var latency *float64
	if json.Unmarshal(out.LatencyMS, &latency) != nil {
		latency = nil
	}
	result := &DecisionResult[T]{
		Answers: map[string]Answer{}, ID: header.Get(generationIDHeader),
		RequestID: systemOneRequestID(header), ServerLatencyMS: systemOneLatency(latency, header),
		Version: contract.Version, Model: contract.Model, Usage: out.Usage,
	}
	values := map[string]any{}
	for _, q := range asked {
		answer, err := d.answer(q, contract.question(q.Name), out.Answers[q.Name])
		if err != nil {
			return nil, err
		}
		result.Answers[q.Name] = answer
		switch {
		case answer.YesNo != nil:
			values[q.Name] = answer.YesNo.Value
		case answer.Choice != nil:
			values[q.Name] = answer.Choice.Value
		default:
			values[q.Name] = answer.Score.Value
		}
	}
	data, _ := json.Marshal(values)
	if err := json.Unmarshal(data, &result.Data); err != nil {
		return nil, d.invalid(fmt.Sprintf("the answers don't fit %s: %v", reflect.TypeOf(result.Data), err))
	}
	return result, nil
}

func (d *DecisionModel[T]) invalid(what string) error {
	return modelError(ErrUnavailable, "invalid_answer", fmt.Sprintf("grad: %s answered invalidly: %s", d.Ref, what), nil)
}

func (d *DecisionModel[T]) answer(local LocalQuestion, trained *ContractQuestion, raw json.RawMessage) (Answer, error) {
	var a struct {
		Type          string             `json:"type"`
		Noul          *float64           `json:"noul"`
		Choice        *string            `json:"choice"`
		Confidence    *float64           `json:"confidence"`
		Probabilities map[string]float64 `json:"probabilities"`
	}
	if err := json.Unmarshal(raw, &a); err != nil || a.Type != trained.Type {
		return Answer{}, d.invalid(local.Name + "'s answer type is invalid")
	}
	if trained.Type == "noul" {
		if !isProbability(a.Noul) {
			return Answer{}, d.invalid(local.Name + "'s probability is invalid")
		}
		threshold, configured := d.thresholds[local.Name]
		if !configured {
			threshold = 0.5
		}
		return Answer{Kind: "yes_no", YesNo: &YesNoAnswer{Value: *a.Noul >= threshold, Probability: *a.Noul}}, nil
	}
	if !isProbability(a.Confidence) || len(a.Probabilities) == 0 {
		return Answer{}, d.invalid(local.Name + "'s probabilities are invalid")
	}
	for k, p := range a.Probabilities {
		if !contains(trained.Options, k) || !isProbability(&p) {
			return Answer{}, d.invalid(local.Name + "'s probabilities are invalid")
		}
	}
	if trained.Type == "choice" {
		if a.Choice == nil || !contains(trained.Options, *a.Choice) || !contains(local.Options, *a.Choice) {
			return Answer{}, d.invalid(local.Name + "'s choice is invalid")
		}
		return Answer{Kind: "choice", Choice: &ChoiceAnswer{Value: *a.Choice, Confidence: *a.Confidence, Probabilities: a.Probabilities}}, nil
	}
	levels := make([]int, 0, len(a.Probabilities))
	for k := range a.Probabilities {
		i, _ := strconv.Atoi(k)
		levels = append(levels, i)
	}
	sort.Ints(levels)
	best, numeric, total, weighted := levels[0], true, 0.0, 0.0
	probs := map[string]float64{}
	for _, i := range levels {
		p := a.Probabilities[strconv.Itoa(i)]
		if i >= len(local.Values) {
			return Answer{}, d.invalid(local.Name + "'s levels are invalid")
		}
		if p > a.Probabilities[strconv.Itoa(best)] {
			best = i
		}
		probs[fmt.Sprint(local.Values[i])] = p
		n, ok := local.Values[i].(int)
		numeric = numeric && ok
		total += p
		weighted += p * float64(n)
	}
	score := &ScoreAnswer{Value: local.Values[best], Confidence: *a.Confidence, Probabilities: probs}
	if numeric && total > 0 {
		expected := weighted / total
		score.Expected = &expected
	}
	return Answer{Kind: "score", Score: score}, nil
}

// CheckDecision compares your questions with a decision contract: structural differences are
// Errors, harmless ones (wording, order, questions you don't ask) Warnings.
func CheckDecision(local []LocalQuestion, contract *Contract) *ContractCheck {
	check := &ContractCheck{Contract: contract, LocalFingerprint: localFingerprint(local)}
	names := make([]string, len(contract.Questions))
	for i, q := range contract.Questions {
		names[i] = q.Name
	}
	warn := func(w string) {
		if !contains(check.Warnings, w) {
			check.Warnings = append(check.Warnings, w)
		}
	}
	for _, q := range local {
		trained := contract.question(q.Name)
		if trained == nil {
			check.Errors = append(check.Errors, fmt.Sprintf("%s: not a question the deployed model was trained on (trained: %s)", q.Name, joinComma(names)))
			continue
		}
		if trained.Type != q.Type {
			kind := trained.Type
			if kind == "noul" {
				kind = "yes_no"
			}
			check.Errors = append(check.Errors, fmt.Sprintf("%s: trained as %s, your schema makes it %s", q.Name, kind, q.Kind))
			continue
		}
		switch {
		case q.Type == "choice":
			extra, missing := 0, 0
			for _, o := range q.Options {
				if !contains(trained.Options, o) {
					extra++
					check.Errors = append(check.Errors, fmt.Sprintf("%s: '%s' is not an option the deployed model was trained on", q.Name, o))
				}
			}
			for _, o := range trained.Options {
				if !contains(q.Options, o) {
					missing++
					check.Errors = append(check.Errors, fmt.Sprintf("%s: the deployed model can answer '%s', which your schema doesn't allow", q.Name, o))
				}
			}
			if extra == 0 && missing == 0 && !sameStrings(q.Options, trained.Options) {
				warn(q.Name + ": options are in another order than training (harmless)")
			}
			if trained.Defined && wordingDiffers(q, trained) {
				warn(q.Name + ": the wording differs from training; the trained wording is sent")
			}
		case q.Type == "score" && len(q.Options) != len(trained.Options):
			check.Errors = append(check.Errors, fmt.Sprintf("%s: trained with %d levels, your schema has %d", q.Name, len(trained.Options), len(q.Options)))
		case q.Type == "score" && scaleError(q, trained) != "":
			check.Errors = append(check.Errors, scaleError(q, trained))
		case trained.Defined && wordingDiffers(q, trained):
			warn(q.Name + ": the wording differs from training; the trained wording is sent")
		}
	}
	for _, name := range names {
		found := false
		for _, q := range local {
			found = found || q.Name == name
		}
		if !found {
			warn(name + ": trained, but not in your schema (never asked)")
		}
	}
	return check
}

var numberName = regexp.MustCompile(`^-?[0-9]+(?:\.[0-9]+)?$`)

// levelKey compares a level value across languages: numbers by value, everything else as text.
func levelKey(v any) string {
	switch x := v.(type) {
	case int:
		return "n:" + strconv.FormatFloat(float64(x), 'f', -1, 64)
	case float64:
		return "n:" + strconv.FormatFloat(x, 'f', -1, 64)
	case json.Number:
		f, _ := x.Float64()
		return "n:" + strconv.FormatFloat(f, 'f', -1, 64)
	case string:
		if numberName.MatchString(x) {
			f, _ := strconv.ParseFloat(x, 64)
			return "n:" + strconv.FormatFloat(f, 'f', -1, 64)
		}
		return "s:" + x
	}
	return "s:" + fmt.Sprint(v)
}

// scaleError reports a score whose levels mean other values than your schema's (renumbered,
// reversed, shifted): every answer would map to the wrong level. Trained values come from Levels
// (a schema-trained model), else from undescribed numeric level names.
// numberedName matches a level name that numbers its level: "2", "1 - calm", "3: furious", "1. low"
// (not "1-2 issues").
var numberedName = regexp.MustCompile(`^(-?[0-9]+(?:\.[0-9]+)?)\s*(?:[-\x{2013}\x{2014}:.)]\s+\S(?s:.*)|\s+\S(?s:.*))?$`)

func levelText(v any) string {
	if s, ok := v.(string); ok {
		return s
	}
	b, _ := json.Marshal(v)
	return string(b)
}

func texts(values []any) []string {
	out := make([]string, len(values))
	for i, v := range values {
		out[i] = levelText(v)
	}
	return out
}

// scaleError reports a score whose levels mean other values than the schema's (renumbered,
// reversed, shifted): it maps every answer to the wrong level, so it's an error, not a wording
// difference.
//
// With Levels (a schema-trained model) the trained values are compared with yours. Without them,
// the trained level names are: identical wording in order is the same scale; numeric names, or
// names that start with a number ("1 - calm"), must number the levels as your values do; the same
// names in another order is a reordered scale; and an undescribed string ordinal's values are its
// level names, so they must match in order.
func scaleError(local LocalQuestion, trained *ContractQuestion) string {
	mismatch := func(values any) string {
		trainedJSON, _ := json.Marshal(values)
		localJSON, _ := json.Marshal(local.Values)
		return fmt.Sprintf("%s: trained on levels %s, your schema's are %s (a renumbered or reordered scale maps answers to the wrong level)", local.Name, trainedJSON, localJSON)
	}
	if trained.Levels != nil {
		same := len(trained.Levels) == len(local.Values)
		for i := 0; same && i < len(trained.Levels); i++ {
			same = levelKey(trained.Levels[i]) == levelKey(local.Values[i])
		}
		if same {
			return ""
		}
		return mismatch(trained.Levels)
	}
	criteria, ok := trained.Criteria.([]any)
	if !trained.Defined || !ok || len(criteria) != len(local.Values) {
		return ""
	}
	names := texts(criteria)
	localCriteria, hasLocal := local.Criteria.([]any)
	var localNames []string
	if hasLocal {
		localNames = texts(localCriteria)
		if sameStrings(names, localNames) {
			return ""
		}
	}
	numbered := false
	for i, n := range names {
		m := numberedName.FindStringSubmatch(strings.TrimSpace(n))
		if m == nil {
			continue
		}
		numbered = true
		if levelKey(m[1]) != levelKey(local.Values[i]) {
			return mismatch(names)
		}
	}
	if numbered {
		return ""
	}
	if hasLocal {
		a, b := append([]string(nil), names...), append([]string(nil), localNames...)
		sort.Strings(a)
		sort.Strings(b)
		if sameStrings(a, b) {
			return mismatch(names)
		}
		allStrings := true
		for _, v := range local.Values {
			if _, ok := v.(string); !ok {
				allStrings = false
			}
		}
		if allStrings && sameStrings(localNames, texts(local.Values)) {
			return mismatch(names)
		}
	}
	return ""
}

func wordingDiffers(local LocalQuestion, trained *ContractQuestion) bool {
	if strings.TrimSpace(local.Instructions) == "" {
		return false
	}
	same := func(a, b any) bool { return CanonicalJSON(normalize(a)) == CanonicalJSON(normalize(b)) }
	if !same(local.Instructions, trained.Instructions) {
		return true
	}
	if local.Type == "choice" {
		l, _ := normalize(local.Criteria).(map[string]any)
		t, _ := normalize(trained.Criteria).(map[string]any)
		for _, o := range trained.Options {
			if !same(l[o], t[o]) {
				return true
			}
		}
		return false
	}
	return !same(local.Criteria, trained.Criteria)
}

func normalize(v any) any {
	data, _ := json.Marshal(plain(v))
	var out any
	_ = json.Unmarshal(data, &out)
	return out
}

func sameStrings(a, b []string) bool {
	if len(a) != len(b) {
		return false
	}
	for i := range a {
		if a[i] != b[i] {
			return false
		}
	}
	return true
}

func joinComma(list []string) string {
	out := ""
	for i, s := range list {
		if i > 0 {
			out += ", "
		}
		out += s
	}
	return out
}
