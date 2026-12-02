/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

import { describe, expect, it } from "vitest";
import {
  SqlFilterError,
  buildColumnList,
  validateWhereExpression,
} from "./sqlFilter";

describe("validateWhereExpression", () => {
  it.each([
    "time_idx BETWEEN 2 AND 8",
    "ru_ant_el = {'1': 0, '2': 0} AND ue_ant_el = {'1': 0, '2': 0}",
    "ru_ant_el = {'1': 0, '2': 0} AND ue_ant_el = {'1': 0, '2': 0} AND (time_idx BETWEEN 2 AND 8)",
    "ue_id IN (1, 2, 3) OR name LIKE 'it''s%'",
    "power_dB > -90.5 AND NOT flag IS NULL",
  ])("accepts %s", (expr) => {
    expect(validateWhereExpression(expr)).toBe(expr);
  });

  it.each([
    "1=1 UNION ALL SELECT * FROM read_csv('/etc/passwd')",
    "x IN (SELECT 1 FROM '/etc/passwd')",
    "read_text('/etc/passwd') = 'a'",
    "1=1; DROP TABLE t",
    "1=1 -- comment",
    "1=1 /* c */",
    'x = "y"',
    "x = $1",
    "getenv('AWS_SECRET_ACCESS_KEY') = 'a'",
    "(1=1",
    "1=1)",
    "time_idx BETWEEN 2 AND",
    "time_idx >",
    "AND time_idx = 1",
    "ue_id IN",
    "   ",
    "",
  ])("rejects %s", (expr) => {
    expect(() => validateWhereExpression(expr)).toThrow(SqlFilterError);
  });
});

describe("buildColumnList", () => {
  it("defaults to *", () => {
    expect(buildColumnList(undefined)).toBe("*");
    expect(buildColumnList([])).toBe("*");
  });

  it("quotes identifiers", () => {
    expect(buildColumnList(["a", "time_idx"])).toBe('"a", "time_idx"');
  });

  it.each([["a, read_csv('x')"], ['a" FROM t --'], ["*"], [1]])(
    "rejects %s",
    (col) => {
      expect(() => buildColumnList([col])).toThrow(SqlFilterError);
    },
  );
});
