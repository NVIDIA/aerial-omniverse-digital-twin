/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

// @vitest-environment node

import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";

/**
 * Fake DuckDB: the table holds `unboundedRowCount` rows; `all()` returns them
 * truncated to the SQL's LIMIT, if any. `run()` always succeeds.
 */
const unboundedRowCount = { value: 0 };
const seenSql: string[] = [];
/** When set, ray-budget (ranked) SQL fails, as for a projection without ue_id. */
const failRankedSql = { value: false };

class FakeDatabase {
  // Real DuckDB calls back asynchronously; the route relies on that.
  constructor(_path: string, cb: (err: Error | null) => void) {
    setImmediate(() => cb(null));
  }
  run(_sql: string, cb: (err: Error | null) => void) {
    setImmediate(() => cb(null));
  }
  all(sql: string, cb: (err: Error | null, rows: any[]) => void) {
    seenSql.push(sql);
    if (sql.includes("iceberg_metadata(")) {
      cb(null, []); // no manifest → falls through to iceberg_scan
      return;
    }
    if (failRankedSql.value && sql.includes("_budget_ord")) {
      cb(new Error("Binder Error: column ue_id not found"), []);
      return;
    }
    const limit = /LIMIT (\d+)/.exec(sql);
    const n = Math.min(
      limit ? Number(limit[1]) : Infinity,
      unboundedRowCount.value,
    );
    cb(
      null,
      Array.from({ length: n }, (_, i) => ({ time_idx: i })),
    );
  }
}

vi.mock("node:module", async (importOriginal) => {
  const actual = await importOriginal<typeof import("node:module")>();
  return {
    ...actual,
    createRequire: () => (id: string) => {
      if (id === "duckdb") return { Database: FakeDatabase };
      throw new Error(`unexpected require: ${id}`);
    },
  };
});

const catalogUri = "http://catalog.test:19120/iceberg";

function fakeCatalogFetch(url: string) {
  const body = url.endsWith("/v1/config")
    ? { defaults: {}, overrides: {} }
    : {
        "metadata-location": "s3://bucket/sim/raypaths/metadata/0.json",
        metadata: { location: "s3://bucket/sim/raypaths" },
      };
  return Promise.resolve(
    new Response(JSON.stringify(body), {
      status: 200,
      headers: { "Content-Type": "application/json" },
    }),
  );
}

async function queryTable(extra: Record<string, unknown>) {
  const { action } = await import("./api.iceberg");
  const request = new Request("http://viewer.test/api/iceberg", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({
      action: "queryTable",
      catalogUri,
      namespace: "sim",
      table: "raypaths",
      ...extra,
    }),
  });
  const response = await action({ request, params: {}, context: {} } as any);
  return { status: response.status, body: await response.json() };
}

describe("api.iceberg queryTable row cap", () => {
  beforeEach(() => {
    seenSql.length = 0;
    unboundedRowCount.value = 0;
    failRankedSql.value = false;
    vi.stubGlobal("fetch", vi.fn(fakeCatalogFetch));
    vi.spyOn(console, "warn").mockImplementation(() => {});
  });

  afterEach(() => {
    vi.unstubAllGlobals();
    vi.restoreAllMocks();
  });

  it("caps a query that sends neither limit nor rayBudget", async () => {
    unboundedRowCount.value = 5_000_000;
    const { status, body } = await queryTable({});
    expect(status).toBe(413);
    expect(body.error).toMatch(/more than 100000 rows/);
    // The SQL itself was bounded; the fake never had to produce 5M rows.
    expect(seenSql.some((s) => /LIMIT 100001$/.test(s))).toBe(true);
    expect(
      seenSql.some((s) => !/LIMIT/.test(s) && !s.includes("iceberg_metadata(")),
    ).toBe(false);
  });

  it("returns an unbounded query's rows when they fit under the cap", async () => {
    unboundedRowCount.value = 50;
    const { status, body } = await queryTable({});
    expect(status).toBe(200);
    expect(body.rows).toBe(50);
  });

  it("treats a non-positive rayBudget as absent and still caps", async () => {
    unboundedRowCount.value = 5_000_000;
    const { status } = await queryTable({ rayBudget: 0 });
    expect(status).toBe(413);
    expect(seenSql.some((s) => /LIMIT 100001$/.test(s))).toBe(true);
    expect(
      seenSql.some((s) => !/LIMIT/.test(s) && !s.includes("iceberg_metadata(")),
    ).toBe(false);
  });

  it("honours an explicit limit", async () => {
    unboundedRowCount.value = 1000;
    const { status, body } = await queryTable({ limit: 7 });
    expect(status).toBe(200);
    expect(body.rows).toBe(7);
    expect(seenSql.some((s) => /LIMIT 7$/.test(s))).toBe(true);
  });

  it("keeps the requested fraction of the rays, within the budget", async () => {
    unboundedRowCount.value = 10;
    await queryTable({ rayBudget: 100000, rayFraction: 0.5 });
    expect(
      seenSql.some(
        (s) =>
          s.includes("WHERE _budget_ord <= 100000 ") &&
          s.includes("AND _budget_ord <= CEIL(_ray_total * 0.5)"),
      ),
    ).toBe(true);
  });

  it("keeps the fraction when the ranked query fails and falls back to LIMIT", async () => {
    unboundedRowCount.value = 10;
    failRankedSql.value = true;
    const { status } = await queryTable({ rayBudget: 100, rayFraction: 0.5 });
    expect(status).toBe(200);
    const plain = seenSql.filter(
      (s) => !s.includes("_budget_ord") && !s.includes("iceberg_metadata("),
    );
    expect(plain).toHaveLength(1);
    expect(plain[0]).toContain("_row_ord <= CEIL(_row_total * 0.5)");
    expect(plain[0]).toMatch(/LIMIT 100$/);
  });

  it("ignores a fraction of 1 or more, or of 0 or less", async () => {
    for (const rayFraction of [1, 0, -1, "x"]) {
      seenSql.length = 0;
      unboundedRowCount.value = 10;
      await queryTable({ rayBudget: 800, rayFraction });
      const budgetSql = seenSql.filter((s) => s.includes("_budget_ord"));
      expect(budgetSql.length).toBeGreaterThan(0);
      expect(budgetSql.some((s) => s.includes("_ray_total *"))).toBe(false);
    }
  });
});
