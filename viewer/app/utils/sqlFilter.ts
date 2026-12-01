/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

/**
 * Validation for the row filter and column list the viewer sends to the
 * Iceberg route, which splices them into a DuckDB query. Both are restricted
 * to a small grammar (column references, literals, comparison and boolean
 * operators, BETWEEN / IN / LIKE / IS NULL) so they cannot call functions,
 * open subqueries, read files, or terminate the statement.
 */

const IDENTIFIER = /^[A-Za-z_][A-Za-z0-9_]*$/;

/** Words a filter expression may use besides column names. */
const ALLOWED_KEYWORDS = new Set([
  "AND",
  "OR",
  "NOT",
  "BETWEEN",
  "IN",
  "IS",
  "NULL",
  "TRUE",
  "FALSE",
  "LIKE",
  "ILIKE",
]);

/**
 * Words that can start a subquery or a table source. A string literal after
 * FROM/JOIN is read by DuckDB as a file, so none of these may appear.
 */
const FORBIDDEN_WORDS = new Set([
  "SELECT",
  "FROM",
  "JOIN",
  "UNION",
  "INTERSECT",
  "EXCEPT",
  "WITH",
  "VALUES",
  "TABLE",
  "USING",
  "LATERAL",
  "PIVOT",
  "UNPIVOT",
  "COPY",
  "ATTACH",
  "DETACH",
  "INSTALL",
  "LOAD",
  "SET",
  "PRAGMA",
  "CALL",
  "EXPORT",
  "IMPORT",
  "CREATE",
  "DROP",
  "ALTER",
  "INSERT",
  "UPDATE",
  "DELETE",
  "DESCRIBE",
  "SUMMARIZE",
  "SHOW",
]);

const MAX_FILTER_LENGTH = 4096;
const MAX_COLUMNS = 256;

export class SqlFilterError extends Error {}

/** Tokens are matched at the current position; the first matching rule wins. */
const TOKEN_RULES: Array<[string, RegExp]> = [
  ["space", /^\s+/],
  ["string", /^'(?:[^']|'')*'/],
  ["number", /^(?:\d+\.?\d*|\.\d+)(?:[eE][+-]?\d+)?/],
  ["word", /^[A-Za-z_][A-Za-z0-9_]*/],
  ["op", /^(?:<=|>=|<>|!=|==|=|<|>|\+|-|\*|\/|%)/],
  ["punct", /^[(){}\[\],:.]/],
];

function tokenize(input: string): Array<{ kind: string; text: string }> {
  const tokens: Array<{ kind: string; text: string }> = [];
  let rest = input;
  while (rest.length > 0) {
    if (rest.startsWith("--") || rest.startsWith("/*")) {
      throw new SqlFilterError("Comments are not allowed in filter");
    }
    let matched = false;
    for (const [kind, re] of TOKEN_RULES) {
      const m = re.exec(rest);
      if (m) {
        if (kind !== "space") tokens.push({ kind, text: m[0] });
        rest = rest.slice(m[0].length);
        matched = true;
        break;
      }
    }
    if (!matched) {
      throw new SqlFilterError(
        `Unsupported character in filter: ${JSON.stringify(rest[0])}`,
      );
    }
  }
  return tokens;
}

/** Keywords that need a right-hand operand, so they cannot end a filter. */
const OPERAND_KEYWORDS = new Set([
  "AND",
  "OR",
  "NOT",
  "BETWEEN",
  "IN",
  "IS",
  "LIKE",
  "ILIKE",
]);

/**
 * Rejects an empty filter or one that starts or ends where an operand is
 * still missing (`time_idx BETWEEN 2 AND`), so these fail as a 400 instead of
 * surfacing later as a failed query.
 */
function assertNotDangling(tokens: Array<{ kind: string; text: string }>) {
  const first = tokens[0];
  const last = tokens[tokens.length - 1];
  if (!first || !last) throw new SqlFilterError("Filter is empty");
  const needsOperand = (t: { kind: string; text: string }) =>
    t.kind === "op" ||
    (t.kind === "word" && OPERAND_KEYWORDS.has(t.text.toUpperCase())) ||
    (t.kind === "punct" && [",", ":", ".", "(", "[", "{"].includes(t.text));
  const startsAfterOperand = (t: { kind: string; text: string }) =>
    (t.kind === "op" && !["-", "+"].includes(t.text)) ||
    (t.kind === "word" &&
      ["AND", "OR", "BETWEEN", "IN", "IS", "LIKE", "ILIKE"].includes(
        t.text.toUpperCase(),
      )) ||
    (t.kind === "punct" && [",", ":", ".", ")", "]", "}"].includes(t.text));
  if (needsOperand(last) || startsAfterOperand(first)) {
    throw new SqlFilterError("Filter is incomplete");
  }
}

/**
 * Returns `expression` unchanged when it only uses the allowed grammar;
 * throws SqlFilterError otherwise.
 */
export function validateWhereExpression(expression: string): string {
  if (expression.length > MAX_FILTER_LENGTH) {
    throw new SqlFilterError("Filter is too long");
  }
  const tokens = tokenize(expression);
  let depth = 0;
  tokens.forEach((tok, i) => {
    if (tok.kind === "word") {
      const upper = tok.text.toUpperCase();
      if (FORBIDDEN_WORDS.has(upper)) {
        throw new SqlFilterError(`Keyword not allowed in filter: ${tok.text}`);
      }
      const next = tokens[i + 1];
      // A column or function name directly followed by "(" is a call;
      // keywords such as AND (...) and IN (...) are not.
      if (next?.text === "(" && !ALLOWED_KEYWORDS.has(upper)) {
        throw new SqlFilterError(
          `Function calls are not allowed in filter: ${tok.text}`,
        );
      }
      if (!ALLOWED_KEYWORDS.has(upper) && !IDENTIFIER.test(tok.text)) {
        throw new SqlFilterError(`Invalid identifier in filter: ${tok.text}`);
      }
    } else if (tok.kind === "punct") {
      if (tok.text === "(" || tok.text === "[" || tok.text === "{") depth++;
      if (tok.text === ")" || tok.text === "]" || tok.text === "}") depth--;
      if (depth < 0) throw new SqlFilterError("Unbalanced brackets in filter");
    }
  });
  if (depth !== 0) throw new SqlFilterError("Unbalanced brackets in filter");
  assertNotDangling(tokens);
  return expression;
}

/** Validates a column list and returns the comma-joined, quoted projection. */
export function buildColumnList(columns: unknown): string {
  if (columns == null) return "*";
  if (!Array.isArray(columns) || columns.length > MAX_COLUMNS) {
    throw new SqlFilterError("columns must be an array of column names");
  }
  if (columns.length === 0) return "*";
  return columns
    .map((c) => {
      if (typeof c !== "string" || !IDENTIFIER.test(c)) {
        throw new SqlFilterError(`Invalid column name: ${String(c)}`);
      }
      return `"${c}"`;
    })
    .join(", ");
}
