import { describe, expect, it } from "vitest";

import { assertFitsOneGpu } from "../src/gpu-profile.js";
import { ApiError } from "../src/errors.js";
import type { TrainableModel } from "../src/contracts.js";

const model = { id: "test/base" } as TrainableModel;

describe("assertFitsOneGpu", () => {
  it("accepts a run an '80 GB' H100 can claim (it reports 79.6 GB)", () => {
    expect(() => assertFitsOneGpu("sft", model, null, 79)).not.toThrow();
  });

  it("refuses a run needing 80 GB, which no 80 GB H100 would ever claim", () => {
    let error: unknown;
    try {
      assertFitsOneGpu("sft", model, null, 80);
    } catch (caught) {
      error = caught;
    }

    expect(error).toBeInstanceOf(ApiError);
    expect((error as ApiError).code).toBe("model_exceeds_gpu_memory");
  });
});
