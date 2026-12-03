import { describe, expect, it } from "vitest";
import { readFileSync } from "node:fs";
import { fileURLToPath } from "node:url";
import { RouterPolicy, type RouterEvalRow, type RouterPolicyConfig } from "../src/index.js";

const utilityConfig = (overrides: Partial<RouterPolicyConfig> = {}): RouterPolicyConfig => ({
  format: "router_bundle",
  format_version: 2,
  candidates: ["ultra_cheap", "near_strong", "strong"],
  route_order: ["ultra_cheap", "near_strong"],
  fallback_model: "strong",
  policy: "utility",
  lambda: 15,
  threshold: null,
  temperature: 1.0,
  temperatures: { ultra_cheap: 2.0, near_strong: 0.5, strong: 1.0 },
  pricing: { ultra_cheap: 0.001, near_strong: 0.019, strong: 0.020 },
  max_quality_drop: 0.02,
  calibrated: true,
  ...overrides,
});

describe("RouterPolicy", () => {
  it("loads legacy v1/v2 threshold configs without policy/lambda/temperatures", () => {
    const policy = RouterPolicy.fromConfig({
      candidates: ["cheap", "strong"],
      fallback_model: "strong",
      pricing: { cheap: 0.001, strong: 0.01 },
      threshold: 0.75,
      temperature: 2.0,
      calibrated: true,
    });

    expect(policy.policy).toBe("threshold");
    expect(policy.lambda).toBeNull();
    expect(policy.threshold).toBe(0.75);
    expect(policy.routeOrder).toEqual(["cheap"]);
    expect(policy.temperatures).toEqual({ cheap: 2.0, strong: 2.0 });

    const probs = policy.probabilities([2.0, -2.0]);
    expect(probs.cheap).toBeCloseTo(1 / (1 + Math.exp(-1)), 12);
    expect(probs.strong).toBeCloseTo(1 / (1 + Math.exp(1)), 12);
    expect(policy.route({ cheap: 0.75, strong: 0.99 })).toBe("cheap");
    expect(policy.route({ cheap: 0.74, strong: 0.99 })).toBe("strong");

    const uncal = RouterPolicy.fromConfig({
      candidates: ["cheap", "strong"],
      fallback_model: "strong",
      threshold: null,
      calibrated: false,
    });
    expect(uncal.route({ cheap: 1.0, strong: 0.0 })).toBe("strong");
  });

  it("computes calibrated probabilities from array or record logits with per-candidate temperatures", () => {
    const policy = RouterPolicy.fromConfig(utilityConfig());
    const fromArr = policy.probabilities([2.0, 1.0, -1.0]);
    const fromMap = policy.probabilities({ ultra_cheap: 2.0, near_strong: 1.0, strong: -1.0 });

    expect(fromArr).toEqual(fromMap);
    expect(fromArr.ultra_cheap).toBeCloseTo(1 / (1 + Math.exp(-1.0)), 12);
    expect(fromArr.near_strong).toBeCloseTo(1 / (1 + Math.exp(-2.0)), 12);
    expect(fromArr.strong).toBeCloseTo(Math.exp(-1.0) / (1 + Math.exp(-1.0)), 12);

    expect(() => policy.probabilities([1.0, 2.0])).toThrow(/Expected 3 logits/);
    expect(() => policy.probabilities({ ultra_cheap: 1.0 })).toThrow(/Missing logit/);
  });

  it("applies utility decision rule, deterministic tie-breakers, and live overrides", () => {
    const neverOffload = RouterPolicy.fromConfig(utilityConfig({ lambda: null }));
    expect(neverOffload.route({ ultra_cheap: 0.99, near_strong: 0.99, strong: 0.1 })).toBe("strong");

    const policy = RouterPolicy.fromConfig(utilityConfig());
    expect(policy.route({ ultra_cheap: 0.85, near_strong: 0.88, strong: 0.95 })).toBe("ultra_cheap");
    expect(policy.route({ ultra_cheap: 0.85, near_strong: 0.88, strong: 0.95 }, { lambda: null })).toBe("strong");
    expect(
      policy.route(
        { ultra_cheap: 0.85, near_strong: 0.88, strong: 0.95 },
        { costs: { ultra_cheap: 0.1, near_strong: 0.019, strong: 0.02 } },
      ),
    ).toBe("strong");
    expect(policy.route({ ultra_cheap: 0.85, near_strong: 0.88, strong: 0.95 }, { threshold: 0.86 })).toBe("near_strong");
    expect(policy.route({ ultra_cheap: 0.85, near_strong: 0.88, strong: 0.95 }, { threshold: null })).toBe("strong");

    // Tie-breaking: cheaper cost -> fallback -> route_order.
    const tiePolicy = RouterPolicy.fromConfig({
      candidates: ["a", "b", "fb"],
      route_order: ["a", "b"],
      fallback_model: "fb",
      policy: "utility",
      lambda: 0,
      pricing: { a: 1, b: 1, fb: 1 },
    });
    expect(tiePolicy.route({ a: 0.8, b: 0.8, fb: 0.8 })).toBe("fb");
    expect(tiePolicy.route({ a: 0.8, b: 0.8, fb: 0.2 })).toBe("a");
    expect(tiePolicy.route({ a: 0.8, b: 0.8, fb: 0.8 }, { costs: { a: 2, b: 1, fb: 2 } })).toBe("b");

    // Utility policy with pricing=null safely returns fallback.
    const unpriced = RouterPolicy.fromConfig(utilityConfig({ pricing: null }));
    expect(unpriced.route({ ultra_cheap: 0.99, near_strong: 0.99, strong: 0.1 })).toBe("strong");
  });

  it("matches exact multi-tier breakpoint calibration, evaluate, and Pareto sweep", () => {
    const policy = RouterPolicy.fromConfig(utilityConfig());
    const rows: RouterEvalRow[] = [
      ...Array.from({ length: 60 }, (): RouterEvalRow => [
        { ultra_cheap: 0.85, near_strong: 0.88, strong: 0.95 },
        { ultra_cheap: 1.0, near_strong: 1.0, strong: 1.0 },
      ]),
      ...Array.from({ length: 40 }, (): RouterEvalRow => ({
        probs: { ultra_cheap: 0.2, near_strong: 0.86, strong: 0.99 },
        scores: { ultra_cheap: 0.0, near_strong: 0.0, strong: 1.0 },
      })),
    ];

    const lam = policy.chooseLambda(rows, { maxQualityDrop: 0.02 });
    expect(lam).not.toBeNull();

    const res = policy.evaluate(rows, { lambda: lam });
    expect(res.quality).toBeCloseTo(1.0, 12);
    expect(res.routedQuality).toBeCloseTo(1.0, 12);
    expect(res.fallbackQuality).toBeCloseTo(1.0, 12);
    expect(res.qualityDrop).toBeCloseTo(0.0, 12);
    expect(res.offloadRate).toBeCloseTo(0.6, 12);
    expect(res.costSavingsPct).toBeCloseTo(0.6 * (1 - 0.001 / 0.02), 12);
    expect(res.routedShares.ultra_cheap).toBeCloseTo(0.6, 12);
    expect(res.routedShares.strong).toBeCloseTo(0.4, 12);

    const frontier = policy.sweep(rows);
    expect(frontier.length).toBeGreaterThanOrEqual(2);
    for (let i = 1; i < frontier.length; i += 1) {
      expect(frontier[i]!.qualityDrop).toBeGreaterThan(frontier[i - 1]!.qualityDrop);
      expect(frontier[i]!.costSavingsPct!).toBeGreaterThan(frontier[i - 1]!.costSavingsPct!);
    }

    const filtered = policy.sweep(rows, { maxQualityDrop: 0.02 });
    expect(filtered.every((pt) => pt.qualityDrop <= 0.02 + 1e-12)).toBe(true);
    expect(policy.sweep(rows, { maxPoints: 1 })).toHaveLength(1);
    expect(policy.sweep(rows, { maxPoints: 2 }).length).toBeLessThanOrEqual(2);
    expect(policy.sweep([])).toEqual([]);

    const empty = policy.evaluate([]);
    expect(empty.quality).toBeNull();
    expect(empty.routedShares).toEqual({ ultra_cheap: 0, near_strong: 0, strong: 0 });

    // Never offload when lambda = 0 violates maxQualityDrop.
    const bad: RouterEvalRow[] = Array.from({ length: 10 }, () => ({
      probs: { ultra_cheap: 0.99, near_strong: 0.1, strong: 0.2 },
      scores: { ultra_cheap: 0.0, near_strong: 0.0, strong: 1.0 },
    }));
    expect(policy.chooseLambda(bad, { maxQualityDrop: 0.02 })).toBeNull();
    expect(policy.chooseLambda([], { maxQualityDrop: 0.02 })).toBeNull();
    expect(
      policy.chooseLambda(rows, {
        maxQualityDrop: 0.02,
        costs: { ultra_cheap: 0, near_strong: 0, strong: 0 },
      }),
    ).toBeNull();
  });

  it("supports threshold sweep and live pricing overrides", () => {
    const policy = RouterPolicy.fromConfig({
      candidates: ["cheap", "strong"],
      route_order: ["cheap"],
      fallback_model: "strong",
      policy: "threshold",
      threshold: 0.7,
      pricing: null,
    });
    const rows: RouterEvalRow[] = [
      [{ cheap: 0.9, strong: 0.9 }, { cheap: 1.0, strong: 1.0 }],
      [{ cheap: 0.5, strong: 0.9 }, { cheap: 0.0, strong: 1.0 }],
    ];

    const ev = policy.evaluate(rows);
    expect(ev.offloadRate).toBeCloseTo(0.5, 12);
    expect(ev.qualityDrop).toBeCloseTo(0.0, 12);
    expect(ev.costSavingsPct).toBeNull();
    // Boolean scores count as 1 and 0.
    const flags: RouterEvalRow[] = [
      [{ cheap: 0.9, strong: 0.9 }, { cheap: true, strong: true }],
      [{ cheap: 0.5, strong: 0.9 }, { cheap: false, strong: true }],
    ];
    expect(policy.evaluate(flags)).toEqual(ev);

    const sw = policy.sweep(rows);
    expect(sw.length).toBeGreaterThanOrEqual(2);
    expect(sw[0]!.policy).toBe("threshold");
    expect(sw[0]!.lambda).toBeNull();

    const swPriced = policy.sweep(rows, { costs: { cheap: 1, strong: 10 } });
    expect(swPriced[swPriced.length - 1]!.costSavingsPct).not.toBeNull();
  });

  it("handles envelope domination and rejects invalid inputs", () => {
    const policy = RouterPolicy.fromConfig({
      candidates: ["c", "b", "a"],
      route_order: ["c", "b"],
      fallback_model: "a",
      policy: "utility",
      lambda: 0,
      pricing: { a: 10, b: 5, c: 1 },
    });
    const rows: RouterEvalRow[] = [
      [{ a: 0.9, b: 0.5, c: 0.6 }, { a: 1.0, b: 0.5, c: 1.0 }],
    ];
    for (const pt of policy.sweep(rows)) {
      const direct = policy.evaluate(rows, { lambda: pt.lambda });
      expect(pt.qualityDrop).toBeCloseTo(direct.qualityDrop!, 12);
      expect(pt.offloadRate).toBeCloseTo(direct.offloadRate!, 12);
    }

    expect(() => policy.route({ a: 0.5, b: 0.5, c: 0.5 }, { lambda: 1, threshold: 0.5 })).toThrow();
    expect(() => policy.route({ a: 0.5, b: 0.5, c: 0.5 }, { lambda: -1 })).toThrow();
    expect(() => policy.route({ a: 0.5, b: 0.5, c: 0.5 }, { costs: { a: 1 } })).toThrow(/Missing costs/);
    expect(() => RouterPolicy.fromConfig({ candidates: [], fallback_model: "a" })).toThrow();
    expect(() => RouterPolicy.fromConfig({ candidates: ["a", "b"], fallback_model: "" })).toThrow();
    expect(() => RouterPolicy.fromConfig({ candidates: ["a", "b"], fallback_model: "c" })).toThrow();
    expect(() =>
      RouterPolicy.fromConfig({ candidates: ["a", "b"], fallback_model: "b", policy: "bad" as "utility" }),
    ).toThrow();
    expect(() =>
      RouterPolicy.fromConfig({ candidates: ["a", "b"], fallback_model: "b", temperature: 0 }),
    ).toThrow();
    expect(() =>
      RouterPolicy.fromConfig({ candidates: ["a", "b"], fallback_model: "b", threshold: Number.NaN }),
    ).toThrow();
    expect(() =>
      RouterPolicy.fromConfig({ candidates: ["a", "b"], fallback_model: "b", pricing: { a: -1, b: 1 } }),
    ).toThrow();

    const noPrice = RouterPolicy.fromConfig({
      candidates: ["a", "b"],
      fallback_model: "b",
      policy: "utility",
      pricing: null,
    });
    expect(() => noPrice.chooseLambda(rows, { maxQualityDrop: 0.02 })).toThrow(/requires per-candidate pricing/);
  });
});

interface PolicyFixtureCase {
  name: string;
  config: RouterPolicyConfig;
  logits: number[];
  allowed?: string[];
  expected: { choice: string; confidence: number; probabilities: Record<string, number> };
}

describe("RouterPolicy shared fixtures (spec/fixtures/router_policy.json)", () => {
  const fixtures = JSON.parse(
    readFileSync(fileURLToPath(new URL("../../../spec/fixtures/router_policy.json", import.meta.url)), "utf8"),
  ) as { cases: PolicyFixtureCase[] };

  for (const c of fixtures.cases) {
    it(c.name, () => {
      const got = RouterPolicy.fromConfig(c.config).decide(c.logits, c.allowed ? { allowed: c.allowed } : undefined);
      expect(got.choice).toBe(c.expected.choice);
      expect(Object.keys(got.probabilities)).toEqual(Object.keys(c.expected.probabilities));
      for (const [model, prob] of Object.entries(c.expected.probabilities)) {
        expect(Math.abs(got.probabilities[model]! - prob)).toBeLessThan(1e-12);
      }
      expect(Math.abs(got.confidence - c.expected.confidence)).toBeLessThan(1e-12);
    });
  }

  it("rejects unknown, empty and repeated candidates", () => {
    const policy = RouterPolicy.fromConfig(utilityConfig());
    expect(() => policy.decide([0, 0, 0], { allowed: ["gpt-x"] })).toThrow(/Unknown candidates gpt-x/);
    expect(() => policy.decide([0, 0, 0], { allowed: [] })).toThrow(/at least one/);
    expect(() => policy.decide([0, 0, 0], { allowed: ["strong", "strong"] })).toThrow(/repeat/);
  });
});
