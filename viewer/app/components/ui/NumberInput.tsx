/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

import { useId, useRef, useState, type InputHTMLAttributes } from "react";

type NumberInputProps = Omit<
  InputHTMLAttributes<HTMLInputElement>,
  "type" | "value" | "defaultValue"
> & {
  value?: number | string;
  defaultValue?: number | string;
  /** Accept whole numbers only; `step` is otherwise just the spinner increment. */
  integer?: boolean;
};

function toBound(bound: number | string | undefined): number | undefined {
  if (bound === undefined || bound === "") return undefined;
  const n = Number(bound);
  return Number.isFinite(n) ? n : undefined;
}

function inRange(
  text: string,
  min: number | undefined,
  max: number | undefined,
  integer: boolean,
): boolean {
  const n = text.trim() === "" ? NaN : Number(text);
  return (
    Number.isFinite(n) &&
    (!integer || Number.isInteger(n)) &&
    (min === undefined || n >= min) &&
    (max === undefined || n <= max)
  );
}

function rangeHint(
  min: number | undefined,
  max: number | undefined,
  integer: boolean,
): string {
  const kind = integer ? "whole number" : "number";
  if (min !== undefined && max !== undefined) {
    return `Valid range: ${kind} from ${min} to ${max}`;
  }
  if (min !== undefined) return `Must be a ${kind} ≥ ${min}`;
  if (max !== undefined) return `Must be a ${kind} ≤ ${max}`;
  return `Enter a ${kind}`;
}

/**
 * Number input that only passes valid, in-range edits to its handlers.
 *
 * Invalid or out-of-range text is kept as a draft, shown with a red border and
 * the valid range, and reverted to the last valid value on blur or Enter.
 */
export function NumberInput({
  value,
  defaultValue,
  min,
  max,
  step,
  integer = false,
  className,
  onChange,
  onBlur,
  onKeyDown,
  "aria-describedby": describedBy,
  ...props
}: NumberInputProps) {
  const hintId = useId();
  const initial = String(value ?? defaultValue ?? "");
  const [draft, setDraft] = useState(initial);
  // Revert target for uncontrolled inputs; written only in event handlers.
  const lastValid = useRef(initial);

  // Follow external value changes (e.g. another entity selected).
  const [prevValue, setPrevValue] = useState(value);
  if (value !== prevValue) {
    setPrevValue(value);
    if (
      value !== undefined &&
      (Number(draft) !== Number(value) || draft === "")
    ) {
      setDraft(String(value));
    }
  }

  const lo = toBound(min);
  const hi = toBound(max);
  const valid = inRange(draft, lo, hi, integer);

  return (
    <>
      <input
        {...props}
        type="number"
        min={min}
        max={max}
        step={step ?? (integer ? 1 : undefined)}
        value={draft}
        aria-invalid={!valid}
        aria-describedby={
          [describedBy, valid ? undefined : hintId].filter(Boolean).join(" ") ||
          undefined
        }
        className={valid ? className : `${className ?? ""} border-red-500!`}
        onChange={(event) => {
          const text = event.currentTarget.value;
          setDraft(text);
          if (inRange(text, lo, hi, integer)) {
            lastValid.current = text;
            onChange?.(event);
          }
        }}
        onBlur={(event) => {
          if (!valid) {
            // Controlled inputs revert to the committed value. Revert in the
            // DOM too, so onBlur handlers read the valid value.
            const revert =
              value !== undefined ? String(value) : lastValid.current;
            event.currentTarget.value = revert;
            setDraft(revert);
          }
          onBlur?.(event);
        }}
        onKeyDown={(event) => {
          if (event.key === "Enter") event.currentTarget.blur();
          onKeyDown?.(event);
        }}
      />
      {!valid && (
        <p id={hintId} className="mt-1 text-[10px] text-red-400">
          {rangeHint(lo, hi, integer)}
        </p>
      )}
    </>
  );
}
