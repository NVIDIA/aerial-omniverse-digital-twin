/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

import { render, screen } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { useState } from "react";
import { describe, expect, it, vi } from "vitest";
import { NumberInput } from "./NumberInput";

function Editor({
  initial,
  min,
  max,
  integer,
  save,
}: {
  initial: number;
  min?: string;
  max?: string;
  integer?: boolean;
  save: (value: number) => void;
}) {
  const [value, setValue] = useState(initial);
  return (
    <NumberInput
      min={min}
      max={max}
      integer={integer}
      value={value}
      onChange={(event) => {
        save(event.target.valueAsNumber);
        setValue(event.target.valueAsNumber);
      }}
    />
  );
}

describe("NumberInput", () => {
  it("flags out-of-range edits without saving and reverts on blur", async () => {
    const user = userEvent.setup();
    const save = vi.fn();
    render(<Editor initial={43} min="-20" max="80" save={save} />);
    const input = screen.getByRole("spinbutton");

    await user.clear(input);
    await user.type(input, "500");
    expect(input).toHaveValue(500);
    expect(input).toHaveAttribute("aria-invalid", "true");
    expect(
      screen.getByText("Valid range: number from -20 to 80"),
    ).toBeInTheDocument();
    expect(save).not.toHaveBeenCalledWith(500);

    await user.tab();
    expect(input).toHaveValue(50);
    expect(input).toHaveAttribute("aria-invalid", "false");
    expect(screen.queryByText(/Valid range/)).not.toBeInTheDocument();
  });

  it("allows typing through a below-min prefix", async () => {
    const user = userEvent.setup();
    const save = vi.fn();
    render(<Editor initial={2.5} min="0.5" max="100" save={save} />);
    const input = screen.getByRole("spinbutton");

    await user.clear(input);
    await user.type(input, "0.7");
    expect(input).toHaveValue(0.7);
    expect(save).toHaveBeenLastCalledWith(0.7);
    expect(save).not.toHaveBeenCalledWith(0);
    expect(screen.queryByText(/Valid range/)).not.toBeInTheDocument();
  });

  it("does not save an empty box and reverts it on Enter", async () => {
    const user = userEvent.setup();
    const save = vi.fn();
    render(<Editor initial={43} min="-20" max="80" save={save} />);
    const input = screen.getByRole("spinbutton");

    await user.clear(input);
    expect(
      screen.getByText("Valid range: number from -20 to 80"),
    ).toBeInTheDocument();
    await user.type(input, "{Enter}");
    expect(input).not.toHaveFocus();
    expect(input).toHaveValue(43);
    expect(save).not.toHaveBeenCalled();
  });

  it("passes the reverted value to blur handlers of default-value inputs", async () => {
    const user = userEvent.setup();
    const commit = vi.fn();
    render(
      <NumberInput
        min="0"
        defaultValue={10}
        onBlur={(event) => commit(event.target.valueAsNumber)}
      />,
    );
    const input = screen.getByRole("spinbutton");

    await user.clear(input);
    await user.type(input, "-5");
    expect(screen.getByText("Must be a number ≥ 0")).toBeInTheDocument();
    await user.tab();
    expect(commit).toHaveBeenCalledWith(10);
  });

  it("flags fractional edits in whole-number fields and reverts on blur", async () => {
    const user = userEvent.setup();
    const save = vi.fn();
    render(<Editor initial={4} min="1" max="8" integer save={save} />);
    const input = screen.getByRole("spinbutton");

    await user.clear(input);
    await user.type(input, "2.5");
    expect(input).toHaveAttribute("aria-invalid", "true");
    expect(
      screen.getByText("Valid range: whole number from 1 to 8"),
    ).toBeInTheDocument();
    expect(save).not.toHaveBeenCalledWith(2.5);

    await user.tab();
    expect(input).toHaveValue(2);
    expect(save).toHaveBeenLastCalledWith(2);
  });

  it("accepts fractions when integer is not set", async () => {
    const user = userEvent.setup();
    const save = vi.fn();
    render(<Editor initial={4} min="1" max="8" save={save} />);
    const input = screen.getByRole("spinbutton");

    await user.clear(input);
    await user.type(input, "2.5");
    expect(input).toHaveAttribute("aria-invalid", "false");
    expect(save).toHaveBeenLastCalledWith(2.5);
  });

  it("reverts invalid edits to the latest external value", async () => {
    const user = userEvent.setup();
    const { rerender } = render(
      <NumberInput value={1} min="0" max="10" onChange={vi.fn()} />,
    );
    rerender(<NumberInput value={7} min="0" max="10" onChange={vi.fn()} />);
    const input = screen.getByRole("spinbutton");

    await user.clear(input);
    await user.type(input, "500");
    await user.tab();
    expect(input).toHaveValue(7);
  });

  it("describes the input with the range hint while invalid", async () => {
    const user = userEvent.setup();
    render(
      <>
        <p id="note">Applied on refresh.</p>
        <NumberInput
          value={4}
          min="1"
          max="8"
          integer
          aria-describedby="note"
          onChange={vi.fn()}
        />
      </>,
    );
    const input = screen.getByRole("spinbutton");
    expect(input).toHaveAttribute("aria-describedby", "note");

    await user.clear(input);
    await user.type(input, "2.5");
    expect(input).toHaveAccessibleDescription(
      "Applied on refresh. Valid range: whole number from 1 to 8",
    );

    await user.tab();
    expect(input).toHaveAttribute("aria-describedby", "note");
  });

  it("follows external value changes", () => {
    const { rerender } = render(<NumberInput value={1} onChange={vi.fn()} />);
    rerender(<NumberInput value={7} onChange={vi.fn()} />);
    expect(screen.getByRole("spinbutton")).toHaveValue(7);
  });
});
